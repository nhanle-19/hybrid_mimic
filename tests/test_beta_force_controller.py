"""Beta decoding must reach the physical QP and decoded-cap rewards unchanged."""
import copy

import pytest
import torch

from test_wbc_acc_gpu import cfg, threads, standing_state
from test_wbc_force_rewards import rewards as force_rewards
from test_wbc_force2_rewards import rewards, reward_config, swing_env
from wbc_acc_torch_model import WBCACCTorchModel
from wbc_force_gpu_control import WBCCornerForcePDGPUQP
from wbc_contact_mapping import encode_force_values


def test_beta_and_gaussian_interfaces_produce_same_qp_for_same_caps(cfg):
    cfg.point_force_max_body_weights = 1.
    cfg.learned_posture_gains = False
    state = standing_state(WBCACCTorchModel(), 3)
    caps = state['q'].new_tensor([[0., .01, .02, .4, .2, .3, .9, 1.], [0.]*4+[.5]*4, [.5]*8])
    masks, limits = torch.ones(3, 2, 4, dtype=torch.bool), caps.new_full((3, 23), 60.)
    old = WBCCornerForcePDGPUQP(cfg).solve(state, state, encode_force_values(caps), masks, limits)
    beta_cfg = copy.copy(cfg)
    beta_cfg.action_mapping = 'beta'
    solver = WBCCornerForcePDGPUQP(beta_cfg)
    new = solver.solve(state, state, encode_force_values(caps, 'beta'), masks, limits)
    assert not new['failed'].any()
    for name in ('normal_force_limits', 'torque', 'acceleration', 'point_forces'):
        torch.testing.assert_close(new[name], old[name], rtol=1e-6, atol=1e-7)
    assert new['point_forces'][caps.reshape(-1, 2, 4) == 0].count_nonzero() == 0
    assert solver.action_transform['type'] == 'beta_lower_dead_zone'
    for invalid in (-.01, 1.01, float('nan')):
        with pytest.raises(ValueError, match='in \\[0,1\\]'):
            solver.decode_policy(torch.full((1, 8), invalid))
    beta_cfg.learned_posture_gains = True
    with pytest.raises(ValueError, match='fixed posture gains'):
        WBCCornerForcePDGPUQP(beta_cfg)


def test_beta_rewards_use_caps_including_zero_and_cap_changes(rewards, reward_config):
    caps = torch.tensor([[0., .01, .05, .4, .2, .3, .9, 1.]]*2, dtype=torch.float64)
    clearance = [[.02]*8, [0.]*8]
    gaussian, beta = [swing_env(clearance, caps) for _ in range(2)]
    beta.action_manager.get_term('wbc_force').cfg.controller.action_mapping = 'beta'
    beta.action_manager.action = encode_force_values(caps, 'beta')
    for cls, config in ((rewards.SwingForcePenalty, reward_config.swing_force),
                        (rewards.FalseZeroPenalty, reward_config.false_zero),
                        (rewards.ForceActionChangePenalty, reward_config.action_change)):
        old, new = cls(config, gaussian), cls(config, beta)
        torch.testing.assert_close(new(beta), old(gaussian))
        next_caps = caps*.1
        gaussian.action_manager.action = encode_force_values(next_caps)
        beta.action_manager.action = encode_force_values(next_caps, 'beta')
        torch.testing.assert_close(new(beta), old(gaussian))
        if cls is rewards.ForceActionChangePenalty:
            new.reset()
            assert new(beta).count_nonzero() == 0
        gaussian.action_manager.action = encode_force_values(caps)
        beta.action_manager.action = encode_force_values(caps, 'beta')
