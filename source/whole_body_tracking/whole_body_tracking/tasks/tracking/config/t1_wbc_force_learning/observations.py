"""Physical feedback and explicit, unnormalized contact-pattern memory."""
import torch
from ..t1_wbc_force2.reward_terms import (_decode_caps, _reference_tracking_geometry,
                                        _actual_tracking_geometry)


def physical_contact_feedback(env):
    command = env.command_manager.get_term('motion')
    ids, weights, _, points, _ = _reference_tracking_geometry(env, command)
    com, relative = _actual_tracking_geometry(env, command, ids, weights, points)
    action = env.action_manager.get_term('wbc_force')
    clearance = (relative[..., 2]+com[:, None, None, 2]-action.cfg.controller.ground_height).amin(-1)
    weight = action.dynamics.mass.sum()*(-action.dynamics.gravity[2])
    load = torch.stack([env.scene.sensors[f'{side}_foot_ground_contact'].data.force_matrix_w_history[
        :, :, 0, 0, 2].abs().mean(1)/weight for side in ('left', 'right')], -1)
    # A newly reset episode has no measured policy interval. PhysX's force
    # cache can still contain impulses from the preceding state until a step.
    load = torch.where((env.episode_length_buf > 0)[:, None], load, 0.)
    return torch.cat((clearance, load), -1)


def previous_cap_memory(env):
    valid = (env.episode_length_buf > 0).float().unsqueeze(-1)
    return torch.cat((_decode_caps(env)*valid, valid), -1)


previous_cap_memory.export_metadata = {
    'actor_previous_cap_memory': 'LAST 9 inputs: previous decoded corner caps (8), valid (1); zero all on reset',
    'actor_contact_feedback': 'lowest sole clearance L/R (m), mean absolute ground normal load L/R (body weights)',
    'actor_contact_feedback_reset': 'measured clearance; zero load because no previous policy interval exists',
}
