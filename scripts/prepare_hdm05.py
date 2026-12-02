"""Retarget local HDM05 to T1 and freeze disjoint training/evaluation recordings.

Run in the GMR environment (locally: conda activate rl_lab). This CPU pipeline
does not launch Isaac Sim. The default feet-only profile excludes non-foot and
ambiguous support recordings and improves EVERY selected reference. Remaining
geometry or abruptness issues are warnings, never reasons to discard a motion.
See --help; build is resumable after interruption.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import fcntl
import hashlib
import inspect
from importlib import metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT/'source/whole_body_tracking/whole_body_tracking/utils'
ASSETS = UTILS.parent/'assets/booster/t1'
DEFAULT_PLAN = ROOT/'configs/hdm05_split_v1.json'
SCHEMA = ROOT/'configs/hdm05_t1_export.json'
FIELDS = ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')
PATTERN = re.compile(r'HDM_(?P<subject>[a-z]+)_(?P<sequence>\d+-\d+)_(?P<take>\d+)_\d+_stageii')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def atomic_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def known_training_sources():
    """Trace both manifest sources and embedded provenance in existing clips."""
    known = set()

    def visit(value):
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and 'HDM05/' in value and value.endswith('.npz'):
            known.add(Path(value).name)

    for name in ('training_list', 'training_static_end', 'training_spider'):
        directory = ROOT/'retargeted_motion'/name
        manifest = directory/'manifest.json'
        if manifest.exists():
            visit(json.loads(manifest.read_text()))
        for path in directory.glob('*.npz'):
            with np.load(path, allow_pickle=False) as data:
                if 'source_motion' in data:
                    visit(str(data['source_motion'].item()))
    return known


def inventory(source):
    rows, auxiliary = [], []
    for path in sorted(source.rglob('*.npz')):
        match = PATTERN.fullmatch(path.stem)
        with np.load(path, allow_pickle=False) as data:
            if 'trans' not in data:
                if path.name.endswith('_stagei.npz'):
                    auxiliary.append(str(path.relative_to(source)))
                    continue
                raise ValueError(f'Unexpected non-motion NPZ: {path}')
            if not match:
                raise ValueError(f'Unrecognized HDM recording name: {path}')
            frames = len(data['trans'])
            fps = float(data['mocap_frame_rate'].item())
            if frames < 2 or not np.isfinite(fps) or fps < 30:
                raise ValueError(f'Invalid recording duration/rate: {path}')
            for key, width in (('trans', 3), ('root_orient', 3), ('pose_body', 63)):
                if data[key].shape != (frames, width) or not np.isfinite(data[key]).all():
                    raise ValueError(f'Invalid {key}: {path}')
        rows.append(dict(source=str(path.relative_to(source)), file=path.name,
                         source_sha256=sha(path), source_frames=frames, source_fps=fps,
                         source_duration_s=(frames-1)/fps, source_bytes=path.stat().st_size,
                         **match.groupdict()))
    if not rows:
        raise ValueError(f'No HDM motion recordings found in {source}')
    return rows, auxiliary


def assign_split(rows, known, seed, train_fraction, mode='recording'):
    """Keep repeated takes and exact source duplicates in the same partition."""
    if not 0 < train_fraction < 1:
        raise ValueError('train fraction must be between 0 and 1')
    groups = defaultdict(list)
    for row in rows:
        key = row['sequence'] if mode == 'sequence' else row['subject']+'/'+row['sequence']
        groups[key].append(row)
    # Merge groups if duplicate source bytes occur under different names.
    owners = {}
    for key in list(groups):
        for row in list(groups.get(key, [])):
            owner = owners.get(row['source_sha256'])
            if owner is not None and owner != key:
                groups[owner].extend(groups.pop(key))
                for digest, value in list(owners.items()):
                    if value == key:
                        owners[digest] = owner
                key = owner
            owners[row['source_sha256']] = key
    pinned = {key for key, values in groups.items() if any(r['file'] in known for r in values)}
    target = round(len(rows)*(1-train_fraction))
    candidates = sorted(set(groups)-pinned, key=lambda key: hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest())
    # Subset sum selects whole groups while matching the requested clip count.
    choices = {0: ()}
    for key in candidates:
        size = len(groups[key])
        for count, selection in list(choices.items()):
            new_count = count+size
            if new_count <= target and new_count not in choices:
                choices[new_count] = selection+(key,)
    if target not in choices or not target or target == len(rows):
        raise ValueError('Cannot achieve the requested split with intact source groups and training exclusions; choose another fraction/version.')
    held_out = set(choices[target])
    result = []
    for key, values in groups.items():
        for row in values:
            result.append(dict(row, split='eval' if key in held_out else 'train',
                               split_group=key, previously_used_for_training=row['file'] in known,
                               group_pinned_to_train=key in pinned))
    return sorted(result, key=lambda row: row['source'])


def create_plan(args):
    rows, auxiliary = inventory(args.source)
    known = known_training_sources()
    records = assign_split(rows, known, args.seed, args.train_fraction, args.split_mode)
    estimated_frames = sum(math.floor(row['source_duration_s']*50)+1 for row in records)
    plan = dict(version=1, dataset='local_HDM05', split_mode=args.split_mode, seed=args.seed,
                train_fraction_requested=args.train_fraction, count_unit='source recordings, not frames or duration',
                grouping='subject + sequence code + all repeated takes' if args.split_mode == 'recording' else 'sequence code across all subjects and takes',
                held_out_scope='Unseen source recordings; subjects and motion types can overlap training.' if args.split_mode == 'recording' else 'Unseen HDM sequence codes; this is not a guarantee of disjoint semantic actions.',
                pinning_note='Known HDM training sources and their complete groups are pinned to train. Do not mix eval sources into future training or model selection.',
                auxiliary_files_excluded=auxiliary, recordings=records,
                counts=dict(Counter(row['split'] for row in records)),
                estimated_nominal_frames_50hz=estimated_frames,
                estimated_nominal_tensor_bytes_float32=estimated_frames*(2*23+24*13)*4,
                storage_note='Estimate before velocity-limit time scaling; compressed disk usage is measured after conversion.',
                known_training_sources=sorted(known))
    if args.plan.exists():
        if json.loads(args.plan.read_text()) != plan:
            raise ValueError('Existing split differs from the inventory/options. Keep it fixed or use a new --plan and --output directory.')
    else:
        atomic_json(args.plan, plan)
    return plan


def load_plan(args):
    if not args.plan.exists():
        return create_plan(args)
    plan = json.loads(args.plan.read_text())
    if (plan['seed'], plan['train_fraction_requested'], plan['split_mode']) != (args.seed, args.train_fraction, args.split_mode):
        raise ValueError('Requested split settings differ from the frozen plan')
    actual = {str(p.relative_to(args.source)) for p in args.source.rglob('*_stageii.npz')}
    if actual != {row['source'] for row in plan['recordings']}:
        raise ValueError('Source inventory changed; create a separately versioned plan')
    return plan


def build_settings(body_models):
    resources = [Path(__file__), SCHEMA, UTILS/'wbc_reference.py', UTILS/'wbc_acc_torch_model.py',
                 UTILS/'wbc_acc_contact_policy.py', ASSETS/'wbc_acc_dynamics.json', ASSETS/'wbc_acc_contacts.json',
                 ROOT/'GMR/general_motion_retargeting/motion_retarget.py',
                 ROOT/'GMR/general_motion_retargeting/utils/smpl.py',
                 ROOT/'GMR/general_motion_retargeting/ik_configs/smplx_to_t1.json',
                 ROOT/'GMR/assets/booster_t1/T1_serial.xml']
    schema = json.loads(SCHEMA.read_text())
    # Ignored historical calibration archives are not runtime dependencies.
    for path, expected in schema['provenance'].items():
        if path.endswith(('robots/t1.py', 'wbc_acc_dynamics.json')) and sha(ROOT/path) != expected:
            raise ValueError(f'T1 schema must be refreshed for changed robot asset: {path}')
    versions = {}
    for package in ('numpy', 'scipy', 'torch', 'smplx', 'mink', 'mujoco', 'daqp'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    models = sorted((body_models/'smplx').glob('SMPLX_*.npz'))
    if not models:
        raise FileNotFoundError(f'No SMPL-X body-model NPZs under {body_models}/smplx')
    return dict(retarget_fps=30, output_fps=50, smoothing_seconds=.03, maximum_velocity_fraction=.9,
                float_dtype='float32', mirrors=False, static_endings=False,
                dependency_versions=versions,
                body_model_hashes={str(path.relative_to(body_models)): sha(path) for path in models},
                resource_hashes={str(path.relative_to(ROOT)): sha(path) for path in resources})


def raw_settings(settings):
    """Separate expensive source IK provenance from cheap export/repair changes."""
    return dict(retarget_function_sha256=hashlib.sha256(inspect.getsource(retarget_raw).encode()).hexdigest(),
                retarget_fps=settings['retarget_fps'], dependency_versions=settings['dependency_versions'],
                body_model_hashes=settings['body_model_hashes'],
                resource_hashes={k: v for k, v in settings['resource_hashes'].items() if k.startswith('GMR/')})


def cached_raw(directory, row, signature):
    """Read only caches with verified generator, source and payload hashes."""
    if directory is None:
        return None
    build_path = directory/'raw_build.json'
    path = directory/'raw'/row['file']
    meta_path = path.with_suffix('.json')
    if not all(p.exists() for p in (build_path, path, meta_path)):
        return None
    build, meta = json.loads(build_path.read_text()), json.loads(meta_path.read_text())
    actual = hashlib.sha256(json.dumps(build['settings'], sort_keys=True).encode()).hexdigest()
    if actual != signature or build['signature'] != signature:
        return None
    current = meta.get('raw_signature') == signature
    legacy = bool(build.get('legacy_export_signature')) and meta.get('signature') == build['legacy_export_signature']
    if not (current or legacy) or meta.get('source_sha256') != row['source_sha256'] or meta.get('sha256') != sha(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def validate_values(values, schema):
    n = len(values['joint_pos'])
    shapes = dict(joint_pos=(n, 23), joint_vel=(n, 23), body_pos_w=(n, 24, 3),
                  body_quat_w=(n, 24, 4), body_lin_vel_w=(n, 24, 3), body_ang_vel_w=(n, 24, 3))
    if n < 2 or float(values['fps'].item()) != 50:
        raise ValueError('Expected at least two frames at 50 Hz')
    for key, shape in shapes.items():
        if values[key].shape != shape or not np.isfinite(values[key]).all():
            raise ValueError(f'Invalid exported {key}')
    if values['joint_names'].tolist() != schema['joint_names'] or values['body_names'].tolist() != schema['body_names']:
        raise ValueError('Exported ordering differs from the training schema')
    norms = np.linalg.norm(values['body_quat_w'], axis=-1)
    if np.max(np.abs(norms-1)) > 2e-6:
        raise ValueError('Invalid body quaternion norms')
    limits = np.asarray(schema['joint_limits_rad'])
    excess = np.maximum(limits[:, 0]-values['joint_pos'], values['joint_pos']-limits[:, 1]).max()
    velocity_fraction = float((np.abs(values['joint_vel'])/schema['velocity_limits_rad_s']).max())
    if excess > 2e-6 or velocity_fraction > 1.00001:
        raise ValueError(f'Export exceeds joint limits: {excess}, velocity fraction: {velocity_fraction}')
    from scipy.spatial.transform import Rotation
    contacts = json.loads((ASSETS/'wbc_acc_contacts.json').read_text())
    minimum = float('inf')
    for name in ('left_foot_link', 'right_foot_link'):
        index = schema['body_names'].index(name)
        rotation = Rotation.from_quat(values['body_quat_w'][:, index, [1, 2, 3, 0]]).as_matrix()
        points = np.asarray(contacts['bodies'][name]['sole_vertices'])
        heights = np.einsum('nij,vj->nvi', rotation, points)[..., 2]+values['body_pos_w'][:, index, 2, None]
        minimum = min(minimum, float(heights.min()))
    if minimum < -2e-5:
        raise ValueError(f'Exported sole penetrates floor: {minimum}')
    return dict(frames=n, fps=50., duration_s=n/50., minimum_sole_height_m=minimum,
                max_joint_speed_limit_fraction=velocity_fraction)


def retarget_raw(source, row, args):
    import torch
    import smplx
    import mujoco
    sys.path.insert(0, str(ROOT/'GMR'))
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast
    with np.load(source, allow_pickle=False) as data:
        stride = round(row['source_fps']/30)
        if not np.isclose(row['source_fps']/stride, 30):
            raise ValueError('Source frame rate must be an integer multiple of 30 Hz')
        ids = np.arange(0, row['source_frames'], stride)
        arrays = {key: data[key][ids] for key in ('trans', 'root_orient', 'pose_body')}
        betas = np.asarray(data['betas']).reshape(1, -1)
        gender = str(data['gender'].item())
    model = smplx.create(str(args.body_models), 'smplx', gender=gender, use_pca=False)
    height = float(1.66+.1*betas[0, 0])
    retargeter = GeneralMotionRetargeting(src_human='smplx', tgt_robot='booster_t1', actual_human_height=height, verbose=False)
    q = []
    # Bounded SMPL-X batches avoid materializing a full recording's mesh vertices.
    with torch.no_grad():
        for start in range(0, len(ids), args.smpl_batch):
            chunk = {key: value[start:start+args.smpl_batch] for key, value in arrays.items()}
            n = len(chunk['trans'])
            zeros = lambda width: torch.zeros((n, width), dtype=torch.float32)
            output = model(betas=torch.tensor(betas, dtype=torch.float32),
                           global_orient=torch.tensor(chunk['root_orient'], dtype=torch.float32),
                           body_pose=torch.tensor(chunk['pose_body'], dtype=torch.float32),
                           transl=torch.tensor(chunk['trans'], dtype=torch.float32),
                           left_hand_pose=zeros(45), right_hand_pose=zeros(45), jaw_pose=zeros(3),
                           leye_pose=zeros(3), reye_pose=zeros(3), return_full_pose=True)
            chunk['mocap_frame_rate'] = np.asarray(30.)
            # GMR's helper squeezes one-frame batches; duplicate that frame only
            # for conversion and discard the duplicate before solving IK.
            if n == 1:
                output.global_orient = output.global_orient.repeat(2, 1)
                output.full_pose = output.full_pose.repeat(2, 1)
                output.joints = output.joints.repeat(2, 1, 1)
                chunk['pose_body'] = np.repeat(chunk['pose_body'], 2, axis=0)
            frames, _ = get_smplx_data_offline_fast(chunk, model, output, tgt_fps=30)
            for frame in frames[:n]:
                if not q:
                    for _ in range(15):
                        retargeter.retarget(frame)
                q.append(retargeter.retarget(frame).copy())
            print(f'IK {min(start+n, len(ids))}/{len(ids)}', flush=True)
    names = [mujoco.mj_id2name(retargeter.model, mujoco.mjtObj.mjOBJ_JOINT, j)
             for j in range(retargeter.model.njnt) if retargeter.model.jnt_qposadr[j] >= 7]
    q = np.asarray(q)
    if q.shape != (len(ids), 30) or not np.isfinite(q).all():
        raise ValueError('IK produced invalid poses')
    return dict(q=q, joint_names=np.asarray(names), fps=np.asarray(30.), source_time_s=ids/row['source_fps'])


def assemble(raw, schema):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation, Slerp
    sys.path.insert(0, str(UTILS))
    from wbc_reference import prepare_wbc_reference
    q, fps = raw['q'], float(raw['fps'].item())
    times = np.arange(len(q))/fps
    position = gaussian_filter1d(q[:, :3], .03*fps, axis=0, mode='nearest')
    order = [raw['joint_names'].tolist().index(name) for name in schema['joint_names']]
    joints = gaussian_filter1d(q[:, 7:][:, order], .03*fps, axis=0, mode='nearest')
    limits = np.asarray(schema['joint_limits_rad'])
    clamped = np.clip(joints, limits[:, 0], limits[:, 1])
    maximum_clamp = float(np.abs(joints-clamped).max())
    joints = clamped
    quat = q[:, [4, 5, 6, 3]].copy()
    for i in range(1, len(quat)):
        if quat[i]@quat[i-1] < 0:
            quat[i] *= -1
    quat = gaussian_filter1d(quat, .03*fps, axis=0, mode='nearest')
    rotations = Rotation.from_quat(quat)
    # Bound interval slopes, not just centered gradients, before interpolation.
    ratio = float((np.abs(np.diff(joints, axis=0))*fps/schema['velocity_limits_rad_s']).max())
    scale = max(1., ratio/.9)
    sample = np.arange(math.floor(times[-1]*scale*50)+1)/50/scale
    sample = np.minimum(sample, times[-1])
    jp = np.column_stack([np.interp(sample, times, joints[:, j]) for j in range(23)])
    rp = np.column_stack([np.interp(sample, times, position[:, j]) for j in range(3)])
    rq = Slerp(times, rotations)(sample).as_quat()[:, [3, 0, 1, 2]]
    values, preparation = prepare_wbc_reference(jp, rp, rq, schema['joint_names'], schema['body_names'], limits, 50.)
    values = {key: value.astype(np.float32) for key, value in values.items()}
    values.update(fps=np.asarray([50.], dtype=np.float32), joint_names=np.asarray(schema['joint_names']),
                  body_names=np.asarray(schema['body_names']), source_time_s=sample.astype(np.float32))
    preparation.update(timing_scale=scale, max_preparation_joint_clamp_rad=maximum_clamp)
    return values, preparation


def worker(row, options, signature):
    args = argparse.Namespace(**options)
    source = args.source/row['source']
    stem = Path(row['file']).stem
    logfile = args.work/'logs'/(stem+'.log')
    logfile.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = dict(file=row['file'], source=row['source'], source_sha256=row['source_sha256'],
                  split=row['split'], split_group=row['split_group'], build_signature=signature)
    destination = args.output/row['split']/row['file']
    # Only scheduled when the existing export fails its hash/build checks.
    # A failed retry must not leave an old NPZ visible to a folder loader.
    destination.unlink(missing_ok=True)
    with logfile.open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            import torch
            torch.set_num_threads(args.threads)
            if sha(source) != row['source_sha256']:
                raise ValueError('Source hash differs from the frozen split')
            schema = json.loads(SCHEMA.read_text())
            raw_path = args.work/'raw'/(stem+'.npz')
            raw_meta = raw_path.with_suffix('.json')
            raw = cached_raw(args.work, row, args.raw_signature)
            if raw is None:
                raw = cached_raw(args.reuse_raw_from, row, args.raw_signature)
                if raw is not None:
                    result['raw_cache_reused_from'] = str(args.reuse_raw_from)
            if raw is None:
                raw = retarget_raw(source, row, args)
            atomic_npz(raw_path, raw)
            atomic_json(raw_meta, dict(signature=signature, raw_signature=args.raw_signature,
                                      source_sha256=row['source_sha256'], sha256=sha(raw_path)))
            values, preparation = assemble(raw, schema)
            values.update(source_motion=np.asarray('HDM05/'+row['source']),
                          source_motion_sha256=np.asarray(row['source_sha256']))
            if args.profile == 'feet-only':
                from hdm05_feet_only import screen_export
                values, clearance = screen_export(values, schema)
                preparation['foot_clearance'] = clearance
                preparation['timing_scale'] *= clearance['additional_timing_scale']
            quality = validate_values(values, schema)
            destination = args.output/row['split']/row['file']
            atomic_npz(destination, values)
            # Validate serialized arrays as the actual consumer will read them.
            with np.load(destination, allow_pickle=False) as data:
                validate_values(dict(data), schema)
            flags = list(preparation.get('foot_clearance', {}).get('warnings', []))
            if preparation['timing_scale'] > 2:
                flags.append('slowed_more_than_2x')
            if preparation['max_root_lift_m'] > .1:
                flags.append('floor_correction_over_10cm')
            result.update(status='complete', sha256=sha(destination), bytes=destination.stat().st_size,
                          preparation=preparation, quality_flags=flags, **quality)
        except Exception:
            destination.unlink(missing_ok=True)
            result.update(status='failed', error=traceback.format_exc())
            print(result['error'], flush=True)
    result['elapsed_s'] = time.monotonic()-started
    atomic_json(args.work/'records'/(stem+'.json'), result)
    return result


def matching_record(args, row, signature, validate=False):
    path = args.work/'records'/(Path(row['file']).stem+'.json')
    output = args.output/row['split']/row['file']
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get('build_signature') != signature or record['source_sha256'] != row['source_sha256']:
        return None
    if record.get('status') != 'complete' or not output.exists() or sha(output) != record['sha256']:
        return None
    if validate:
        with np.load(output, allow_pickle=False) as values:
            validate_values(dict(values), json.loads(SCHEMA.read_text()))
    return record


def write_manifests(args, plan, records, signature):
    for split in ('train', 'eval'):
        selected = [row for row in plan['recordings'] if row['split'] == split]
        completed = [records[row['file']] for row in selected if row['file'] in records and records[row['file']]['status'] == 'complete']
        finished = {r['file'] for r in completed}
        manifest = dict(dataset='HDM05', split=split, plan_sha256=sha(args.plan), build_signature=signature,
                        complete=len(finished) == len(selected), expected_recordings=len(selected),
                        exported_recordings=len(completed),
                        completion_meaning='Every selected source exported; remaining quality issues are diagnostics, not exclusions.',
                        sampling='equal probability per clip; split assignment is by recording, not duration',
                        motions=completed, total_frames=sum(row['frames'] for row in completed),
                        pending=[row['file'] for row in selected if row['file'] not in finished])
        atomic_json(args.output/split/'manifest.json', manifest)
    total_bytes = sum(row.get('bytes', 0) for row in records.values() if row['status'] == 'complete')
    summary = dict(complete=len(records) == len(plan['recordings']) and all(r['status'] == 'complete' for r in records.values()),
                   expected=plan['counts'], completed=dict(Counter(r['split'] for r in records.values() if r['status'] == 'complete')),
                   completion_meaning='Every selected source exported. Quality flags never remove a motion; extra-contact source exclusions are separate.',
                   excluded_recordings=plan.get('excluded_recordings', []),
                   failures=[dict(file=r['file'], error=r['error']) for r in records.values() if r['status'] == 'failed'],
                   dataset_bytes=total_bytes, dataset_mib=total_bytes/1024**2, heavy_for_git=total_bytes >= 100*1024**2,
                   nominal_size_estimate_mib=plan['estimated_nominal_tensor_bytes_float32']/1024**2,
                   quality_flagged=[dict(file=r['file'], flags=r['quality_flags']) for r in records.values() if r.get('quality_flags')],
                   limitations='Kinematic retargets, not demonstrated tracking successes or dynamic feasibility. Full recordings, no mirrors, no static ending edits. Held-out results apply only if eval sources are excluded from training and tuning.')
    atomic_json(args.output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('plan', 'build', 'validate'))
    parser.add_argument('--profile', choices=('feet-only', 'all'), default='feet-only',
                        help='Default: feet-only source selection, best-effort T1 repair, no quality filtering; all uses the unfiltered legacy preparation')
    parser.add_argument('--source', type=Path, default=ROOT/'HDM05')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--reuse-raw-from', type=Path, default=ROOT/'outputs/motion_preparation/hdm05_feet_only_v1',
                        help='Reuse compatible, hash-verified raw IK from a previous work directory')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--body-models', type=Path, default=ROOT/'GMR/assets/body_models')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-fraction', type=float, default=.75)
    parser.add_argument('--split-mode', choices=('recording', 'sequence'), default='recording')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--smpl-batch', type=int, default=128)
    parser.add_argument('--only', nargs='+', help='Smoke check specific source filenames; final summary remains incomplete')
    args = parser.parse_args()
    version = 'hdm05_feet_only_v2' if args.profile == 'feet-only' else 'hdm05'
    args.output = args.output or ROOT/'retargeted_motion'/version
    args.work = args.work or ROOT/'outputs/motion_preparation'/(
        version if args.profile == 'feet-only' else 'hdm05_v1')
    if min(args.workers, args.threads, args.smpl_batch) < 1:
        parser.error('Worker/thread/batch counts must be positive')
    for key in ('source', 'output', 'work', 'plan', 'body_models', 'reuse_raw_from'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = create_plan(args) if args.stage == 'plan' else load_plan(args)
        settings = build_settings(args.body_models)
        raw_config = raw_settings(settings)
        args.raw_signature = hashlib.sha256(json.dumps(raw_config, sort_keys=True).encode()).hexdigest()
        settings['profile'] = args.profile
        if args.profile == 'feet-only':
            from hdm05_feet_only import SELECTION, select_plan, settings as clearance_settings
            plan = select_plan(plan, json.loads(SELECTION.read_text()), sha(args.plan))
            settings['foot_clearance'] = clearance_settings()
        signature = hashlib.sha256(json.dumps(dict(settings=settings, plan_sha256=sha(args.plan)), sort_keys=True).encode()).hexdigest()
        existing = args.output/'build.json'
        build = dict(plan_sha256=sha(args.plan), signature=signature, settings=settings)
        if existing.exists() and json.loads(existing.read_text()) != build:
            if any(args.output.glob('*/*.npz')):
                raise ValueError('Build inputs changed. Use another output/work directory instead of mixing versions.')
        atomic_json(existing, build)
        atomic_json(args.work/'raw_build.json', dict(signature=args.raw_signature, settings=raw_config))
        for split in ('train', 'eval'):
            allowed = {row['file'] for row in plan['recordings'] if row['split'] == split}
            if {p.name for p in (args.output/split).glob('*.npz')}-allowed:
                raise ValueError(f'Unplanned NPZ files in {split}; refusing dataset contamination')
        records = {}
        for row in plan['recordings']:
            if args.stage != 'plan' and sha(args.source/row['source']) != row['source_sha256']:
                raise ValueError(f"Source changed since split creation: {row['source']}")
            record = matching_record(args, row, signature, validate=args.stage == 'validate')
            if record:
                records[row['file']] = record
        write_manifests(args, plan, records, signature)
        print(f"Frozen split: {plan['counts']}; nominal float32 tensors: {plan['estimated_nominal_tensor_bytes_float32']/1024**2:.1f} MiB", flush=True)
        if args.stage == 'build':
            if not args.body_models.exists():
                raise FileNotFoundError(f'SMPL-X body models not found: {args.body_models}')
            if args.only and set(args.only)-{row['file'] for row in plan['recordings']}:
                raise ValueError('--only names are not in the frozen source inventory')
            pending = [row for row in plan['recordings'] if row['file'] not in records and (not args.only or row['file'] in args.only)]
            for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[name] = str(args.threads)
            missing = [key for key, version in settings['dependency_versions'].items() if version is None]
            if missing:
                raise RuntimeError(f'Missing retargeting dependencies: {missing}. Activate the GMR environment (locally rl_lab).')
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                jobs = {pool.submit(worker, row, vars(args), signature): row for row in pending}
                for job in as_completed(jobs):
                    result = job.result()
                    records[result['file']] = result
                    write_manifests(args, plan, records, signature)
                    warning_count = len(result.get('quality_flags', []))
                    suffix = f'; {warning_count} quality warnings' if warning_count else ''
                    print(f"[{len(records)}/{len(plan['recordings'])}] {result['status']}: {result['file']} ({result['elapsed_s']:.1f}s{suffix})", flush=True)
        summary = write_manifests(args, plan, records, signature)
        print(json.dumps(dict(complete=summary['complete'], selected=summary['expected'],
                              exported=summary['completed'], quality_flagged=len(summary['quality_flagged']),
                              excluded=len(summary['excluded_recordings']), failed=len(summary['failures']),
                              dataset_mib=summary['dataset_mib'],
                              summary=str(args.output/'summary.json')), indent=2), flush=True)
        empty_split = any(summary['completed'].get(k, 0) == 0 for k in ('train', 'eval'))
        if args.stage != 'plan' and (summary['failures'] or (not args.only and (not summary['complete'] or empty_split))):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
