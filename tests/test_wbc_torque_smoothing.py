"""Total torque smoothing preserves physical constraints and episode boundaries."""
import copy
from types import SimpleNamespace

import pytest
import torch

from test_wbc_acc_gpu import cfg, threads, standing_state, action_modules
from test_wbc_force_objectives import force_cfg, checkpoint_feedback
from test_wbc_force2_gains import force2_action_module
from test_wbc_force2_state_noise import noisy_action
from wbc_acc_torch_model import WBCACCTorchModel, mv
from wbc_force_gpu_control import WBCCornerForcePDGPUQP, encode_force_capacities


def problem():
    state = standing_state(WBCACCTorchModel(), 2)
    ref = copy.deepcopy(state)
    ref['q'][:, 7:] += torch.linspace(-.03, .02, 23)
    caps = state['q'].new_full((2, 8), .8)
    caps[1, :4] = 0.
    actions = encode_force_capacities(caps, 8)
    masks = torch.ones((2, 2, 4), dtype=torch.bool)
    limits = actions.new_full((2, 23), 60.)
    external = actions.new_zeros((2, len(state['frames']), 6))
    external[:, 0, :3] = actions.new_tensor([2., -3., 4.])
    return state, ref, actions, masks, limits, external


def test_smoothing_preserves_optimum_when_previous_is_current_total_torque(force_cfg):
    args = problem()
    baseline = WBCCornerForcePDGPUQP(force_cfg).solve(*args)
    assert not baseline['failed'].any()
    force_cfg.torque_smoothing_weight = 1.
    solver = WBCCornerForcePDGPUQP(force_cfg)
    # No history means the first solve is exactly the original objective.
    first = solver.solve(*args)
    torch.testing.assert_close(first['torque'], baseline['torque'], atol=0., rtol=0.)
    # Includes gravity/Coriolis, contact forces and external-wrench bias.
    fixed = solver.solve(*args, previous_torque=baseline['torque'])
    assert not fixed['failed'].any()
    torch.testing.assert_close(fixed['torque'], baseline['torque'], atol=2e-3, rtol=1e-3)


def test_stronger_cost_reduces_torque_change_with_caps_and_dynamics_intact(force_cfg):
    args = problem()
    state, _, _, _, limits, external = args
    previous = limits.new_full(limits.shape, 3.)
    errors = []
    for weight in (0., .01, .1):
        force_cfg.torque_smoothing_weight = weight
        solver = WBCCornerForcePDGPUQP(force_cfg)
        result = solver.solve(*args, previous_torque=previous)
        assert not result['failed'].any()
        assert result['residual'].max() < 2e-5
        assert (result['torque'].abs() <= limits+2e-5).all()
        assert result['point_forces'][1, 0].count_nonzero() == 0
        assert (result['point_forces'][..., 2] <= result['normal_force_limits']+2e-5).all()
        gext = sum(mv(frame['J'].transpose(-1, -2), external[:, i])
                   for i, frame in enumerate(state['frames'].values()))
        inverse = mv(state['M'], result['acceleration'])+state['bias']-result['generalized_contact_force']-gext
        torch.testing.assert_close(inverse[:, :6], torch.zeros_like(inverse[:, :6]), atol=2e-5, rtol=0.)
        torch.testing.assert_close(inverse[:, 6:], result['torque'], atol=2e-5, rtol=0.)
        errors.append((result['torque']-previous).square().sum(-1))
        if weight:
            independent = WBCCornerForcePDGPUQP(force_cfg, backend='osqp').solve(*args, previous_torque=previous)
            assert not independent['failed'].any()
            torch.testing.assert_close(independent['torque'], result['torque'], atol=3e-3, rtol=1e-3)
    assert (errors[2] < errors[1]).all() and (errors[1] < errors[0]).all()


def test_reset_rows_have_no_smoothing_cost(force_cfg):
    args = problem()
    baseline = WBCCornerForcePDGPUQP(force_cfg).solve(*args)
    force_cfg.torque_smoothing_weight = .1
    solver = WBCCornerForcePDGPUQP(force_cfg)
    result = solver.solve(*args, previous_torque=torch.ones(2, 23, dtype=torch.float64)*15,
                          torque_history_valid=torch.tensor([False, True]))
    assert not result['failed'].any()
    torch.testing.assert_close(result['torque'][0], baseline['torque'][0], atol=1e-8, rtol=0.)
    assert (result['torque'][1]-baseline['torque'][1]).norm() > .1


@pytest.mark.parametrize('weight', [-1., float('nan'), float('inf')])
def test_invalid_weights_rejected(force_cfg, weight):
    force_cfg.torque_smoothing_weight = weight
    with pytest.raises(ValueError, match='torque_smoothing_weight'):
        WBCCornerForcePDGPUQP(force_cfg)


@pytest.mark.parametrize('saved_weight', [None, .01])
def test_archived_checkpoint_restores_its_smoothing_setting(saved_weight):
    controller = SimpleNamespace(torque_smoothing_weight=.1)
    saved = dict(com_position_gain=0., pelvis_weight=5.)
    if saved_weight is not None:
        saved['torque_smoothing_weight'] = saved_weight
    checkpoint_feedback()(controller, saved)
    assert controller.torque_smoothing_weight == (saved_weight or 0.)


def test_action_history_uses_sent_torque_joint_order_holds_and_partial_resets(noisy_action):
    term, _ = noisy_action
    term.solver.torque_smoothing_weight = .01
    seen = []
    original = term.solver.solve
    def solve(*args, **kwargs):
        seen.append({key: value.clone() if isinstance(value, torch.Tensor) else value
                     for key, value in kwargs.items()})
        return original(*args, **kwargs)
    term.solver.solve = solve
    term.process_actions(torch.zeros(3, 8))
    term.apply_actions()
    assert not seen[0]['torque_history_valid'].any()
    sent = term._torques.clone()
    for _ in range(9):
        term.apply_actions()
    assert len(seen) == 1
    term.reset(torch.tensor([1]))
    term.process_actions(torch.zeros(3, 8))
    term.apply_actions()
    assert seen[1]['torque_history_valid'].tolist() == [True, False, True]
    torch.testing.assert_close(seen[1]['previous_torque'][[0, 2]],
                               sent[[0, 2]][:, term.pin_to_sim].double(), atol=0., rtol=0.)
    assert not seen[1]['previous_torque'][1].any()
