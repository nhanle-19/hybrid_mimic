"""Calibrate review proxies against simple known trajectories."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_hdm05_quality import sole_motion, sustained, select_training


def test_brief_floor_crossings_are_excluded_from_stance_proxy():
    mask = np.r_[np.zeros(2), np.ones(3), np.zeros(1), np.ones(7), np.zeros(2)]
    result = sustained(mask, 5)
    assert result.sum() == 7
    assert not result[2:5].any()
    assert result[6:13].all()


def test_stationary_sliding_and_airborne_feet():
    n, fps = 50, 50
    quat = np.tile([1., 0., 0., 0.], (n, 1))
    sole = np.array([[-.1, -.05, -.03], [-.1, .05, -.03], [.1, -.05, -.03], [.1, .05, -.03]])
    pos = np.tile([0., 0., .03], (n, 1))
    height, speed, mask = sole_motion(pos, quat, sole, fps)
    assert np.max(np.abs(height)) < 1e-10
    assert np.max(speed) < 1e-10 and mask.all()
    pos[:, 0] = np.arange(n)/fps*.4
    _, speed, mask = sole_motion(pos, quat, sole, fps)
    np.testing.assert_allclose(speed, .4, atol=1e-10)
    assert mask.all()
    pos[:, 2] += .2
    _, _, mask = sole_motion(pos, quat, sole, fps)
    assert not mask.any()


def test_visual_selection_never_uses_held_out_clips_or_repeated_groups():
    rows = []
    for i in range(20):
        for split in ('train', 'eval'):
            rows.append(dict(file=f'HDM_aa_{i:02d}-01_01_120_stageii.npz', split=split,
                             sha256='test', events={}, frames=100, floor_lift_max_m=.01*i,
                             floor_lift_step_max_m=.01*i, slip_fraction=.02*i,
                             vertical_acceleration_max_m_s2=i))
    selected = select_training(rows)
    assert len(selected) == 10
    assert all(r['split'] == 'train' for r in selected)
    assert len({r['file'] for r in selected}) == 10
