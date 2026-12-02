"""Source isolation and non-filtering feasibility repair for the HDM rerun."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import prepare_hdm05 as batch
import hdm05_feet_only as feet


def test_selection_preserves_every_source_assignment_and_excludes_mixed_support():
    plan = json.loads(batch.DEFAULT_PLAN.read_text())
    selection = json.loads(feet.SELECTION.read_text())
    result = feet.select_plan(plan, selection, batch.sha(batch.DEFAULT_PLAN))
    assert result['counts'] == {'train': 118, 'eval': 50}
    assert len(result['excluded_recordings']) == 47
    original = {r['source']: r for r in plan['recordings']}
    for row in result['recordings']:
        assert row == original[row['source']]
        assert row['sequence'] not in {'03-03', '03-09', '04-01', '05-02', '05-03'}
    # Hands moving or manipulating props do not necessarily support body weight.
    assert any(r['sequence'] == '02-03' for r in result['recordings'])
    assert any(r['sequence'] == '07-01' for r in result['recordings'])


def test_selection_fails_closed_for_missing_sources_and_split_reassignment():
    plan = json.loads(batch.DEFAULT_PLAN.read_text())
    selection = json.loads(feet.SELECTION.read_text())
    digest = batch.sha(batch.DEFAULT_PLAN)
    changed = copy.deepcopy(selection)
    changed['recordings'].pop()
    with pytest.raises(ValueError, match='every frozen source'):
        feet.select_plan(plan, changed, digest)
    changed = copy.deepcopy(selection)
    changed['recordings'][0]['split'] = 'eval' if changed['recordings'][0]['split'] == 'train' else 'train'
    with pytest.raises(ValueError, match='source identity or frozen split'):
        feet.select_plan(plan, changed, digest)
    with pytest.raises(ValueError, match='different frozen split'):
        feet.select_plan(plan, selection, 'bad-hash')


def test_legacy_rejected_record_is_not_treated_as_a_completed_export(tmp_path):
    row = json.loads(batch.DEFAULT_PLAN.read_text())['recordings'][0]
    args = argparse.Namespace(output=tmp_path/'dataset', work=tmp_path/'work')
    candidate = args.work/'rejected'/row['split']/row['file']
    batch.atomic_npz(candidate, {'candidate': np.ones(3)})
    record = dict(status='rejected', build_signature='fixed', source_sha256=row['source_sha256'],
                  rejected_sha256=batch.sha(candidate))
    batch.atomic_json(args.work/'records'/(Path(row['file']).stem+'.json'), record)
    assert batch.matching_record(args, row, 'fixed') is None


def test_portable_collision_model_matches_current_robot():
    settings = feet.settings()
    assert not settings['foot_xy_lock']
    assert settings['sliding'] == 'allowed; diagnostic only'


def test_worker_publishes_quality_warnings_instead_of_quarantining(tmp_path, monkeypatch):
    source = tmp_path/'source'/'recording.npz'
    source.parent.mkdir()
    source.write_bytes(b'hashed source fixture')
    row = dict(file=source.name, source=source.name, source_sha256=batch.sha(source),
               split='train', split_group='fixture')
    options = dict(source=source.parent, output=tmp_path/'dataset', work=tmp_path/'work',
                   profile='feet-only', threads=1, raw_signature='raw-fixed', reuse_raw_from=None)
    destination = options['output']/'train'/source.name
    batch.atomic_npz(destination, {'stale': np.ones(1)})
    monkeypatch.setattr(batch, 'retarget_raw', lambda *args: {'q': np.zeros((3, 30))})
    with np.load(batch.ROOT/'retargeted_motion/training_list/01_walk.npz', allow_pickle=False) as data:
        values = dict(data)
    monkeypatch.setattr(batch, 'assemble', lambda *args: (values, dict(timing_scale=1., max_root_lift_m=0.)))

    def warn(*args):
        return values, dict(warnings=['other_self_collision'], additional_timing_scale=1.)

    monkeypatch.setattr(feet, 'screen_export', warn)
    record = batch.worker(row, options, 'fixed')
    assert record['status'] == 'complete' and record['elapsed_s'] >= 0
    assert record['quality_flags'] == ['other_self_collision']
    assert destination.exists()
    assert not (options['work']/'rejected').exists()
    assert batch.matching_record(argparse.Namespace(**options), row, 'fixed') == record


def test_corrected_training_clip_passes_with_consistent_fk_and_small_constant_lift():
    from repair_t1_foot_clearance import poses_from_values
    import mujoco as mj
    source = batch.ROOT/'retargeted_motion/training_list/20_side_step_left.npz'
    with np.load(source, allow_pickle=False) as data:
        values = dict(data)
    values['source_time_s'] = np.arange(len(values['joint_pos']), dtype=np.float32)/50
    schema = json.loads(batch.SCHEMA.read_text())
    exported, report = feet.screen_export(values, schema)
    json.dumps(report, allow_nan=False)  # must persist through the process-pool worker
    assert all(report['targets_met'].values())
    assert 0 < report['constant_floor_lift_m'] < .005
    assert report['after']['minimum_foot_clearance_m'] >= .004
    model = mj.MjModel.from_xml_path(str(feet.MODEL))
    before, after = poses_from_values(values, model), poses_from_values(exported, model)
    expected = np.column_stack([np.interp(exported['source_time_s'], values['source_time_s'], before[:, j])
                                for j in range(3)])
    np.testing.assert_allclose(after[:, :2], expected[:, :2], atol=2e-6)
    np.testing.assert_allclose(after[:, 2]-expected[:, 2], report['constant_floor_lift_m'], atol=2e-6)
    np.testing.assert_array_equal(exported['source_time_s'][[0, -1]], values['source_time_s'][[0, -1]])
    batch.validate_values(exported, schema)


def test_optimizer_failure_retains_motion_and_reports_it(monkeypatch):
    from repair_t1_foot_clearance import FootProjector
    with np.load(batch.ROOT/'retargeted_motion/training_list/01_walk.npz', allow_pickle=False) as data:
        values = dict(data)

    def fail(*args, **kwargs):
        raise ValueError('optimizer fixture failure')

    monkeypatch.setattr(FootProjector, 'repair', fail)
    exported, report = feet.screen_export(values, json.loads(batch.SCHEMA.read_text()))
    assert 'repair_fell_back_to_original' in report['warnings']
    assert len(exported['joint_pos']) >= len(values['joint_pos'])
    batch.validate_values(exported, json.loads(batch.SCHEMA.read_text()))


def test_raw_cache_requires_generator_source_and_payload_hashes(tmp_path):
    import hashlib
    row = dict(file='motion.npz', source_sha256='source-hash')
    settings = dict(generator='unchanged IK')
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    batch.atomic_json(tmp_path/'raw_build.json', dict(signature=signature, settings=settings,
                                                   legacy_export_signature='legacy-build'))
    raw_path = tmp_path/'raw'/row['file']
    batch.atomic_npz(raw_path, {'q': np.zeros((3, 30))})
    batch.atomic_json(raw_path.with_suffix('.json'), dict(signature='legacy-build',
                      source_sha256=row['source_sha256'], sha256=batch.sha(raw_path)))
    assert batch.cached_raw(tmp_path, row, signature)['q'].shape == (3, 30)
    assert batch.cached_raw(tmp_path, row, 'changed-generator') is None
    assert batch.cached_raw(tmp_path, dict(row, source_sha256='changed-source'), signature) is None
    raw_path.write_bytes(b'corrupt payload')
    assert batch.cached_raw(tmp_path, row, signature) is None


def test_bending_is_allowed_for_best_effort_repair():
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from repair_t1_foot_clearance import FootProjector
    projector = FootProjector(mj.MjModel.from_xml_path(str(feet.MODEL)))
    q = projector.model.qpos0.copy()
    q[2] = 1.5
    q[3:7] = Rotation.from_euler('y', 65, degrees=True).as_quat()[[3, 0, 1, 2]]
    repaired, report = projector.repair(np.tile(q, (3, 1)), 50., .005, best_effort=True)
    assert repaired.shape == (3, len(q)) and np.isfinite(repaired).all()
