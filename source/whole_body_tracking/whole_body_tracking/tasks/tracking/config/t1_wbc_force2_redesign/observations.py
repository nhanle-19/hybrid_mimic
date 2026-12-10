"""Explicit reference floor clearances, without simulator/contact-force inputs."""
from ..t1_wbc_force2.observations import _reference_indices
from .reward_terms import reference_geometry


def reference_clearance_window(env, offsets=(0, 1, 3, 5, 10)):
    return reference_geometry(env)['height'][_reference_indices(env, offsets)].flatten(1)


reference_clearance_window.export_metadata = {
    'actor_reference_clearance_layout': 'frame_major:left_corners_0_1_2_3,right_corners_0_1_2_3',
    'actor_reference_clearance_units': 'meters',
    'actor_reference_clearance_floor_padding_removed': True,
}
