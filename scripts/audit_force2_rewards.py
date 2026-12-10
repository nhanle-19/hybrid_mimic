"""CPU audit of FORCE2 reward sensitivity and existing physical recordings.

No policy or simulator runs. Archived comparison uses post-physics sole geometry
and interval measured load; it does not reconstruct unavailable substep contact
presence or the complete training reward. Reports are diagnostics, not evaluations.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source/whole_body_tracking/whole_body_tracking'
spec = importlib.util.spec_from_file_location('force2_audit_math', SOURCE/'utils/force2_physical_rewards.py')
reward = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reward
spec.loader.exec_module(reward)


def sensitivity():
    cfg = reward.PhysicalRewardCfg()
    cases = {}
    for name, scale, values in (
        ('contact_height', cfg.height_scale, [.01, .02, .05, .10, .20]),
        ('ground_velocity', cfg.velocity_scale, [.05, .10, .20, .50, 1.]),
        ('com_drift', cfg.com_scale, [.1, .2, .5, 1., 2.]),
    ):
        error = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        costs = reward.huber(error/scale)
        costs.sum().backward()
        assert torch.isfinite(costs).all() and torch.all(error.grad > 0.)
        assert torch.allclose(error.grad, torch.full_like(error, 1./scale))
        cases[name] = dict(error_beyond_tolerance=values, cost=costs.detach().tolist(),
                           cost_slope=error.grad.tolist(), scale=scale)
    # The former 1/(1+e^2) proposal rapidly lost sensitivity at large errors.
    cases['comparison'] = {}
    for e in (1., 2., 5., 10., 20.):
        cases['comparison'][str(e)] = dict(huber_tail_slope=1.,
            former_bounded_score_slope=2*e/(1+e*e)**2)
    return cases


def recorded_geometry(directory):
    cfg = reward.PhysicalRewardCfg()
    reports = []
    for path in sorted(directory.glob('*/diagnostics.npz')):
        with np.load(path, allow_pickle=False) as data:
            needed = ['audit_physical_sole_relative', 'audit_physical_com',
                      'audit_physical_reference_sole_relative', 'audit_physical_reference_com',
                      'audit_physical_reference_clearance', 'audit_physical_clearance',
                      'audit_physical_interval_load']
            if not all(key in data for key in needed):
                reports.append(dict(motion=path.parent.name, skipped='missing post-physics evidence'))
                continue
            valid = data['audit_post_valid'].astype(bool)
            actual = data[needed[0]][..., 2]+data[needed[1]][:, None, None, 2]
            reference = data[needed[2]][..., 2]+data[needed[3]][:, None, None, 2]
            reference -= (reference.min(-1)-data[needed[4]])[..., None]
            actual -= (actual.min(-1)-data[needed[5]])[..., None]
            reference, actual = torch.tensor(reference[valid]), torch.tensor(actual[valid])
            velocity = torch.zeros(*reference.shape, 3, dtype=reference.dtype)
            intent = reward.reference_intent(reference, velocity, cfg)
            # Isolate geometry: force-presence confirmation is unavailable at
            # physics-substep resolution in these recordings.
            cost = reward.contact_cost(actual, intent, torch.ones_like(actual[..., 0]), cfg)
            counterfactual = reward.contact_cost(torch.zeros_like(actual), intent,
                                                torch.ones_like(actual[..., 0]), cfg)
            active = (intent['ground'].amin(-1) < .1)  # Requested raised corners.
            metadata = json.loads(str(data['metadata_json']))
            reports.append(dict(motion=path.parent.name, completed=metadata['completed'],
                physical_frames=int(valid.sum()),
                geometry_cost_mean=float(cost.mean()), geometry_cost_max=float(cost.max()),
                geometry_cost_over_one_percent=float((cost > 1.).float().mean()*100),
                raised_corner_phase_cost_mean=float(cost[active].mean()) if active.any() else None,
                flat_foot_counterfactual_cost_mean=float(counterfactual[active].mean()) if active.any() else None,
                note='Flat-foot case changes measured geometry only; not a controller rollout.'))
    return reports


def reference_bands(directory):
    from scipy.spatial.transform import Rotation
    geometry = json.loads((SOURCE/'assets/booster/t1/wbc_acc_contacts.json').read_text())
    feet = ['left_foot_link', 'right_foot_link']
    points = np.array([geometry['bodies'][foot]['sole_vertices'] for foot in feet])
    cfg = reward.PhysicalRewardCfg()
    reports = []
    for path in sorted(directory.glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            ids = [list(data['body_names']).index(foot) for foot in feet]
            q = data['body_quat_w'][:, ids]
            rotation = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(len(q), 2, 3, 3)
            offset = np.einsum('nfij,fcj->nfci', rotation, points)
            height = data['body_pos_w'][:, ids][:, :, None, 2]+offset[..., 2]
            angular = data['body_ang_vel_w'][:, ids]
            velocity = data['body_lin_vel_w'][:, ids][:, :, None]+np.cross(angular[:, :, None], offset)
            speed = np.linalg.norm(velocity[..., :2], axis=-1)
            selected = (height <= cfg.contact_height) & (speed > .002)
            angle = np.linalg.norm(angular, axis=-1)*cfg.window_s
            rotating = angle > .001
            old_tolerance = .010+.20*speed
            new_tolerance = np.minimum(old_tolerance, .5*speed+cfg.velocity_noise_floor)
            reports.append(dict(motion=path.stem, scope='stored reference kinematics; no physics rollout',
                moving_speed_quantiles=np.quantile(speed[selected], [.1, .5, .9]).tolist() if selected.any() else None,
                rotation_window_degrees_quantiles=np.rad2deg(np.quantile(angle[rotating], [.1, .5, .9])).tolist() if rotating.any() else None,
                stationary_free_old_velocity_percent=float((speed[selected] <= old_tolerance[selected]).mean()*100) if selected.any() else None,
                stationary_free_new_velocity_percent=float((speed[selected] <= new_tolerance[selected]).mean()*100) if selected.any() else None,
                stationary_free_old_rotation_percent=float((angle[rotating] <= np.deg2rad(3.)).mean()*100) if rotating.any() else None,
                stationary_free_new_rotation_percent=float((angle[rotating] <= cfg.rotation_tolerance).mean()*100) if rotating.any() else None))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recordings', type=Path)
    parser.add_argument('--motions', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = dict(sensitivity=sensitivity(),
                   reference_bands=reference_bands(args.motions) if args.motions else [],
                   recordings=recorded_geometry(args.recordings) if args.recordings else [])
    (args.output/'reward_audit.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = torch.linspace(0., 20., 401, dtype=torch.float64)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(x, reward.huber(x), label='Implemented Huber cost')
    axes[0].plot(x, 1.-1./(1.+x*x), label='Former bounded cost proposal')
    axes[0].set_ylabel('Cost')
    axes[1].plot(x, x.clamp_max(1.), label='Huber slope')
    axes[1].plot(x, 2*x/(1+x*x)**2, label='Bounded-cost slope')
    axes[1].set_ylabel('Sensitivity to further error')
    for ax in axes:
        ax.set_xlabel('Error beyond tolerance / scale')
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('FORCE2: large errors retain linear reward sensitivity')
    fig.tight_layout()
    fig.savefig(args.output/'reward_sensitivity.png', dpi=160)
    print(json.dumps(dict(passed=True, sensitivity_cases=3, archived_recordings=len(results['recordings']),
                         output=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
