#!/usr/bin/env python3
"""Copy and verify the frozen broad FORCE library, preserving its source split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_splits(selection, frozen_split):
    rows = selection['motions']
    require(dict(Counter(r['split'] for r in rows)) == selection['counts'], 'Split count mismatch')
    require(len({(r['split'], r['file']) for r in rows}) == len(rows), 'Duplicate filename')
    require(len({r['sha256'] for r in rows}) == len(rows), 'Duplicate payload within/between splits')
    for r in rows:
        require(Path(r['file']).name == r['file'] and r['file'].endswith('.npz'), 'Unsafe filename')
        require(not Path(r['source']).is_absolute() and '..' not in Path(r['source']).parts, 'Unsafe source')
        name = Path(r['origin']).name
        if name.startswith('HDM_'):
            require(name in frozen_split, f'Unknown HDM source: {name}')
            original = frozen_split[name]
            require(original['split'] == r['split'], f'Frozen split violation: {name}')
            require(original['split_group'] == r['split_group'], f'Incorrect source group: {name}')
            require(original['source_sha256'] == r['origin_sha256'], f'Incorrect source hash: {name}')
    train, heldout = ([r for r in rows if r['split'] == split] for split in ('train', 'eval'))
    for key in ('origin', 'origin_sha256', 'split_group'):
        left = {r[key] for r in train if r.get(key)}
        right = {r[key] for r in heldout if r.get(key)}
        require(not left.intersection(right), f'Train/eval {key} overlap')
    for protected in selection['protected_hard16']:
        for row in train:
            for key in ('sha256', 'origin', 'origin_sha256'):
                require(not protected.get(key) or protected[key] != row.get(key),
                        f'Hard16 held-out {key} in training: {row["file"]}')
    return dict(payload_overlap=0, source_overlap=0, source_group_overlap=0,
                hard16_heldout_overlap=0, hdm_heldout_recordings=len(heldout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=ROOT)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.repository.resolve()
    config = args.selection or root / 'configs/force_broad147_v1.json'
    selection = read(config)
    output = args.output or root / (selection['target']+'_pre_com')
    frozen = {r['file']: r for r in read(root/'configs/hdm05_split_v1.json')['recordings']}
    split_audit = audit_splits(selection, frozen)
    for path, expected in selection['protected_manifests'].items():
        require(sha(root/path) == expected, f'Protected provenance changed: {path}')
    for split in ('train', 'eval'):
        expected = {r['file'] for r in selection['motions'] if r['split'] == split}
        require(not ({p.name for p in (output/split).glob('*.npz')} - expected), 'Unselected output NPZ')
    panel = set(selection['heldout_panel'])
    require(panel <= {r['file'] for r in selection['motions'] if r['split']=='eval'}, 'Panel outside heldout split')
    require(not ({p.name for p in (output/'eval_panel').glob('*.npz')} - panel), 'Unselected panel NPZ')
    manifests, ordering, records = {}, None, []
    # Complete source validation before exporting. Quality issues remain diagnostics.
    for row in selection['motions']:
        source, manifest_path = root/row['source'], root/row['source_manifest']
        if manifest_path not in manifests:
            require(sha(manifest_path) == row['source_manifest_sha256'], f'Changed manifest: {manifest_path}')
            manifests[manifest_path] = {r['file']: r for r in read(manifest_path)['motions']}
        original = manifests[manifest_path][source.name]
        require(sha(source) == row['sha256'] == original['sha256'], f'Payload mismatch: {source}')
        require(row['prepared_from'] == original['source'], f'Provenance mismatch: {source}')
        target = output/row['split']/row['file']
        require(not target.exists() or sha(target) == row['sha256'], f'Refusing changed output: {target}')
        if row['file'] in panel:
            panel_target = output/'eval_panel'/row['file']
            require(not panel_target.exists() or sha(panel_target)==row['sha256'], f'Refusing changed panel: {panel_target}')
        with np.load(source, allow_pickle=False) as z:
            frames, fps = len(z['joint_pos']), float(z['fps'].item())
            require(frames == row['frames'] and fps == row['fps'] == 50., f'Timing mismatch: {source}')
            names = (tuple(z['joint_names'].tolist()), tuple(z['body_names'].tolist()))
            require(ordering is None or names == ordering, f'Joint/body order mismatch: {source}')
            ordering = names
            shapes = {'joint_pos':(frames,len(names[0])), 'joint_vel':(frames,len(names[0])),
                      'body_pos_w':(frames,len(names[1]),3), 'body_quat_w':(frames,len(names[1]),4),
                      'body_lin_vel_w':(frames,len(names[1]),3), 'body_ang_vel_w':(frames,len(names[1]),3)}
            for field, shape in shapes.items():
                require(z[field].shape == shape and np.isfinite(z[field]).all(), f'Bad array {field}: {source}')
            require(np.max(np.abs(np.linalg.norm(z['body_quat_w'],axis=-1)-1)) < 1e-5,
                    f'Nonunit quaternion: {source}')
            diagnostics = {'max_abs_joint_velocity_rad_s':float(np.max(np.abs(z['joint_vel']))),
                           'max_body_linear_speed_m_s':float(np.max(np.linalg.norm(z['body_lin_vel_w'],axis=-1))),
                           'source_quality_flags':row['quality_flags']}
        records.append({**row, 'duration_s':frames/fps, 'bytes':source.stat().st_size,
                        'source_record':original, 'diagnostics':diagnostics})
    for row in records:
        target = output/row['split']/row['file']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(root/row['source'], target)
        require(sha(target) == row['sha256'], f'Copy mismatch: {target}')
        if row['file'] in panel:
            target = output/'eval_panel'/row['file']
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(root/row['source'], target)
            require(sha(target) == row['sha256'], f'Panel copy mismatch: {target}')
    sys.path.insert(0, str(root/'source/whole_body_tracking/whole_body_tracking/utils'))
    from motion_library import MotionLibrary
    summaries = {}
    for split in ('train', 'eval', 'eval_panel'):
        selected = [r for r in records if (r['file'] in panel if split=='eval_panel' else r['split']==split)]
        library = MotionLibrary(output/split, device='cpu')
        require(library.num_clips == len(selected), f'Loader count mismatch: {split}')
        require(library.time_step_total == sum(r['frames'] for r in selected), f'Loader frame mismatch: {split}')
        summary = dict(count=len(selected), total_frames=library.time_step_total,
                       total_seconds=sum(r['duration_s'] for r in selected),
                       total_bytes=sum(r['bytes'] for r in selected),
                       family_counts=dict(Counter(r['family'] for r in selected)),
                       kind_counts=dict(Counter(r['kind'] for r in selected)),
                       source_quality_flags=dict(Counter(flag for r in selected for flag in r['quality_flags'])))
        summaries[split] = summary
        manifest = dict(library_id=selection['library_id']+'_'+split, split=split,
                        selection_config=selection['selection_config'], selection_config_sha256=sha(config),
                        complete=True, completion_meaning='Every selected payload copied and CPU loader verified; not policy success or dynamic feasibility.',
                        sampling=selection['sampling'], held_out_scope=selection['held_out_scope'],
                        split_audit=split_audit, validation={'hashes':True, 'finite_arrays':True,
                        'consistent_names_shapes_fps':True, 'unit_quaternions':True, 'motion_library_cpu':True},
                        **summary, motions=selected)
        (output/split/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        del library
    (output/'summary.json').write_text(json.dumps(dict(selection_config_sha256=sha(config),
          split_audit=split_audit, splits=summaries, hard16_relationships=selection['hard16_relationships']), indent=2)+'\n')
    print(json.dumps({'split_audit':split_audit, 'splits':summaries}, indent=2))


if __name__ == '__main__':
    main()
