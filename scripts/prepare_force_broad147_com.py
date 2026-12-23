#!/usr/bin/env python3
"""Apply the frozen softer COM preparation to both broad147 source partitions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_force_broad147 import ROOT, audit_splits, read, require, sha


def finalize(root, selection, config, base, parts, output):
    """Merge all completed workers without accepting missing clips or stale inputs."""
    expected = {r['file']:r for r in selection['motions']}
    for path, expected_hash in selection['protected_manifests'].items():
        require(sha(root/path)==expected_hash, f'Protected provenance changed: {path}')
    require(selection['com_preparation']['max_shift_m']==.025 and
            selection['com_preparation']['ik_iterations']==6, 'Unexpected broad147 COM recipe')
    repaired = {}
    generator_hash = sha(root/'scripts/repair_force_com.py')
    for manifest_path in sorted(parts.glob('part*/manifest.json')):
        manifest = read(manifest_path)
        require(manifest['complete'], f'Incomplete COM worker: {manifest_path}')
        require(manifest['script_sha256']==generator_hash, f'Changed COM generator: {manifest_path}')
        for key, value in [('max_shift_m',.025), ('ik_iterations',6), ('foot_xy_lock',False)]:
            require(manifest['settings'][key]==value, f'COM settings mismatch: {key}')
        for result in manifest['motions']:
            name = result['file']
            require(name in expected and name not in repaired, f'Unknown/duplicate COM result: {name}')
            row = expected[name]
            require(result['source_sha256']==row['sha256']==sha(base/row['split']/name), f'Stale COM input: {name}')
            require(result['frames']==row['frames'], f'COM timing changed: {name}')
            source = manifest_path.parent/name
            require(sha(source)==result['sha256'], f'COM output hash mismatch: {name}')
            repaired[name] = (source,result)
    require(set(repaired)==set(expected), f'Missing COM outputs: {sorted(set(expected)-set(repaired))}')
    require(len({r[1]['sha256'] for r in repaired.values()})==len(expected), 'Duplicated repaired payload')
    frozen = {r['file']:r for r in read(root/'configs/hdm05_split_v1.json')['recordings']}
    split_audit = audit_splits(selection,frozen)
    for name, result in repaired.items():
        if expected[name]['split']=='train':
            require(result[1]['sha256'] not in {r['sha256'] for r in selection['protected_hard16']},
                    'Held-out hard16 payload in repaired training data')
    groups = {'train':[r for r in expected.values() if r['split']=='train'],
              'eval':[r for r in expected.values() if r['split']=='eval'],
              'eval_panel':[expected[name] for name in selection['heldout_panel']]}
    # Validate every source and destination before any copies.
    for split, rows in groups.items():
        require(not ({p.name for p in (output/split).glob('*.npz')}-{r['file'] for r in rows}), 'Unselected output NPZ')
        for row in rows:
            target=output/split/row['file']
            require(not target.exists() or sha(target)==repaired[row['file']][1]['sha256'], f'Refusing changed output: {target}')
    sys.path.insert(0,str(root/'source/whole_body_tracking/whole_body_tracking/utils'))
    from motion_library import MotionLibrary
    summaries = {}
    for split, rows in groups.items():
        destination=output/split
        destination.mkdir(parents=True,exist_ok=True)
        records=[]
        for row in rows:
            source, result=repaired[row['file']]
            target=destination/row['file']
            if not target.exists():
                shutil.copy2(source,target)
            require(sha(target)==result['sha256'], f'Copy mismatch: {target}')
            records.append({**row,'base_sha256':row['sha256'],'sha256':result['sha256'],
                            'bytes':target.stat().st_size,'duration_s':row['frames']/row['fps'],
                            'com_repair':result})
        library=MotionLibrary(destination,device='cpu')
        require(library.num_clips==len(rows) and library.time_step_total==sum(r['frames'] for r in rows), 'Loader count/frame mismatch')
        summary=dict(count=len(rows),total_frames=library.time_step_total,
                     total_seconds=sum(r['duration_s'] for r in records),total_bytes=sum(r['bytes'] for r in records),
                     family_counts=dict(Counter(r['family'] for r in rows)),
                     repair_status=dict(Counter(r['com_repair']['status'] for r in records)),
                     repair_warnings=dict(Counter(w for r in records for w in r['com_repair']['warnings'])),
                     max_actual_com_shift_m=max(r['com_repair'].get('actual_com_shift_max_m',0.) for r in records),
                     max_foot_displacement_m=max(r['com_repair'].get('foot_displacement_max_m',0.) for r in records))
        summaries[split]=summary
        manifest=dict(library_id=selection['library_id']+'_'+split,split=split,complete=True,
                      completion_meaning='All selected sources exported and loader verified, including original fallbacks; not policy success.',
                      selection_config=selection['selection_config'],selection_config_sha256=sha(config),
                      preparation=selection['com_preparation'],generator_sha256=generator_hash,
                      sampling=selection['sampling'],held_out_scope=selection['held_out_scope'],split_audit=split_audit,
                      validation={'hashes':True,'motion_library_cpu':True,'all_selected_exported':True},
                      **summary,motions=records)
        (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        del library
    training_hashes={repaired[r['file']][1]['sha256'] for r in groups['train']}
    relations=[]
    for row in selection['hard16_relationships']:
        relation=row['restart_relationship']
        if row['suite_split']=='trained':
            relation='exact_training_payload' if row['sha256'] in training_hashes else 'training_source_variant_or_excerpt'
        relations.append({**row,'base_relationship':row['restart_relationship'],'restart_relationship':relation})
    (output/'summary.json').write_text(json.dumps(dict(selection_config_sha256=sha(config),
        preparation=selection['com_preparation'],split_audit=split_audit,splits=summaries,hard16_relationships=relations),indent=2)+'\n')
    print(json.dumps({'splits':summaries,'split_audit':split_audit},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',type=Path,default=ROOT)
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--base-library',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--work',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--reuse-parts',type=Path,help='Merge already completed worker directories after verifying hashes/settings')
    args=parser.parse_args()
    root=args.repository.resolve()
    config=args.selection or root/'configs/force_broad147_v1.json'
    selection=read(config)
    output=args.output or root/selection['target']
    base=args.base_library or root/(selection['target']+'_pre_com')
    work=args.work or root/'outputs/motion_preparation/force_broad147_com_v1'
    require(args.workers>0,'Workers must be positive')
    require(base.resolve()!=output.resolve(),'Keep prepared originals separate from corrected outputs')
    # One command builds/verifies the original selection before COM preparation.
    if not all((base/split/'manifest.json').is_file() for split in ('train','eval')):
        subprocess.run([sys.executable,str(root/'scripts/prepare_force_broad147.py'),
                        '--repository',str(root),'--selection',str(config.resolve()),
                        '--output',str(base.resolve())],cwd=root,check=True)
    if args.reuse_parts:
        finalize(root,selection,config,base,args.reuse_parts,output)
        return
    inputs=work/'inputs'; inputs.mkdir(parents=True,exist_ok=True)
    require(not ({p.name for p in inputs.glob('*.npz')}-{r['file'] for r in selection['motions']}),'Unexpected COM inputs')
    for row in selection['motions']:
        source=base/row['split']/row['file']; target=inputs/row['file']
        require(sha(source)==row['sha256'],'Base source differs from frozen selection')
        if not target.exists(): shutil.copy2(source,target)
        require(sha(target)==row['sha256'],'COM input differs from frozen selection')
    (inputs/'manifest.json').write_text(json.dumps({'motions':selection['motions']},indent=2)+'\n')
    groups=[[] for _ in range(min(args.workers*2,len(selection['motions'])))]
    totals=[0]*len(groups)
    for row in sorted(selection['motions'],key=lambda r:r['frames'],reverse=True):
        i=min(range(len(groups)),key=totals.__getitem__)
        groups[i].append(Path(row['file']).stem); totals[i]+=row['frames']
    parts=work/'parts'; parts.mkdir(exist_ok=True)
    def run(index,names):
        command=[sys.executable,'-u',str(root/'scripts/repair_force_com.py'),'--motions',str(inputs),
                 '--output',str(parts/f'part{index:02d}'),'--max-shift','0.025','--ik-iterations','6','--only',*names]
        environment={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        with (parts/f'part{index:02d}.log').open('w') as stream:
            subprocess.run(command,cwd=root,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print(f'Finished COM group {index+1}/{len(groups)}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,i,names) for i,names in enumerate(groups)]
        for future in as_completed(futures): future.result()
    finalize(root,selection,config,base,parts,output)


if __name__=='__main__':
    main()
