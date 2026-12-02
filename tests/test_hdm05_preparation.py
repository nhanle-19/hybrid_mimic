"""Dataset isolation, reproducibility, and export checks for the HDM05 batch."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare_hdm05', ROOT/'scripts/prepare_hdm05.py')
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


def source(subject, sequence, take, digest=None):
    name = f'HDM_{subject}_{sequence}_{take:02d}_120_stageii.npz'
    return dict(subject=subject, sequence=sequence, take=str(take), file=name,
                source=f'{subject}/{name}', source_sha256=digest or name)


def test_split_pins_seen_recordings_and_all_repeated_takes():
    rows = [source(subject, sequence, take) for subject in ('aa', 'bb')
            for sequence in ('01-01', '02-01', '03-01', '04-01') for take in (1, 2)]
    seen = {rows[0]['file']}
    first = batch.assign_split(rows, seen, 42, .75)
    second = batch.assign_split(list(reversed(rows)), seen, 42, .75)
    assert first == second
    assert sum(row['split'] == 'eval' for row in first) == 4
    for row in first:
        if row['subject'] == 'aa' and row['sequence'] == '01-01':
            assert row['split'] == 'train'
    train = {row['split_group'] for row in first if row['split'] == 'train'}
    held_out = {row['split_group'] for row in first if row['split'] == 'eval'}
    assert not train & held_out


def test_duplicate_sources_cannot_leak_between_splits():
    rows = [source('aa', f'{i:02d}-01', 1) for i in range(8)]
    rows[1]['source_sha256'] = rows[0]['source_sha256']
    for seed in range(10):
        result = batch.assign_split(rows, {rows[0]['file']}, seed, .75)
        assert {row['split'] for row in result if row['file'] in {rows[0]['file'], rows[1]['file']}} == {'train'}


def test_impossible_partition_never_splits_a_group_or_reassigns_seen_data():
    rows = [source('aa', '01-01', i) for i in range(4)]
    with pytest.raises(ValueError, match='intact source groups'):
        batch.assign_split(rows, set(), 42, .75)


def test_sequence_split_keeps_a_sequence_out_across_subjects():
    rows = [source(subject, sequence, 1) for subject in ('aa', 'bb')
            for sequence in ('01-01', '02-01', '03-01', '04-01')]
    result = batch.assign_split(rows, set(), 42, .75, mode='sequence')
    codes = {row['sequence'] for row in result if row['split'] == 'eval'}
    assert len(codes) == 1
    assert all(row['split'] == 'eval' for row in result if row['sequence'] in codes)


def test_inventory_skips_body_shape_files_but_rejects_unknown_npzs(tmp_path):
    np.savez(tmp_path/'male_stagei.npz', betas=np.zeros(16))
    name = 'HDM_aa_01-01_01_120_stageii.npz'
    np.savez(tmp_path/name, trans=np.zeros((8, 3)), root_orient=np.zeros((8, 3)),
             pose_body=np.zeros((8, 63)), mocap_frame_rate=120.)
    rows, auxiliary = batch.inventory(tmp_path)
    assert len(rows) == 1 and auxiliary == ['male_stagei.npz']
    np.savez(tmp_path/'unrecognized.npz', junk=np.zeros(4))
    with pytest.raises(ValueError, match='Unexpected non-motion'):
        batch.inventory(tmp_path)


def test_export_catches_corrupt_pose_and_velocity_arrays():
    import json
    schema = json.loads(batch.SCHEMA.read_text())
    with np.load(ROOT/'retargeted_motion/training_list/01_walk.npz', allow_pickle=False) as data:
        values = dict(data)
    batch.validate_values(values, schema)
    values['body_quat_w'] = values['body_quat_w'].copy()
    values['body_quat_w'][3, 2] = 0.
    with pytest.raises(ValueError, match='quaternion'):
        batch.validate_values(values, schema)
    with np.load(ROOT/'retargeted_motion/training_list/01_walk.npz', allow_pickle=False) as data:
        values = dict(data)
    values['joint_vel'] = values['joint_vel'].copy()
    values['joint_vel'][0, 0] = 1000.
    with pytest.raises(ValueError, match='joint limits'):
        batch.validate_values(values, schema)


def test_resume_rejects_corrupt_outputs_and_changed_builds(tmp_path):
    import argparse
    row = source('aa', '01-01', 1)
    row['split'] = 'train'
    args = argparse.Namespace(output=tmp_path/'dataset', work=tmp_path/'work')
    output = args.output/'train'/row['file']
    output.parent.mkdir(parents=True)
    output.write_bytes(b'original verified export')
    record = dict(status='complete', build_signature='build-one',
                  source_sha256=row['source_sha256'], sha256=batch.sha(output))
    batch.atomic_json(args.work/'records'/(Path(row['file']).stem+'.json'), record)
    assert batch.matching_record(args, row, 'build-one') == record
    assert batch.matching_record(args, row, 'build-two') is None
    output.write_bytes(b'corrupted export')
    assert batch.matching_record(args, row, 'build-one') is None
