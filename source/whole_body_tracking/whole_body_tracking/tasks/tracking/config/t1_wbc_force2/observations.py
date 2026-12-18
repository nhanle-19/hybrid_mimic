"""Selectable generalized/sole-point reference lookahead and momentum for FORCE2."""
import torch


def estimated_root_joint_state(env):
    """Use exactly the measurement consumed by the current policy step's QP."""
    return env.action_manager.get_term('wbc_force').state_readings()


def _reference_indices(env, offsets):
    if any(offset < 0 for offset in offsets):
        raise ValueError('FORCE2 reference offsets must be nonnegative')
    command = env.command_manager.get_term('motion')
    motion = command.motion
    if hasattr(motion, 'window_indices'):
        return motion.window_indices(command.time_steps, offsets)
    return (command.time_steps[:, None]+torch.tensor(offsets, device=env.device)[None]).clamp(
        0, motion.time_step_total-1)


def _cached_reference_frames(env, name, tensors, layout, ids, compute):
    """Cache immutable motion features, shared by policy and critic.

    Tensor versions invalidate the cache after reference edits/preparation or
    nominal-model changes. Inference tensors have no version counter; keep the
    original selected-frame calculation for those inputs. Build in chunks to
    bound temporary whole-body geometry memory for large motion libraries.
    """
    if any(tensor.is_inference() for tensor in tensors):
        return compute(ids)
    signature = (tuple((id(tensor), tensor._version) for tensor in tensors), layout)
    cache = getattr(env, name, None)
    if cache is None or cache[0] != signature:
        frames = len(tensors[0])
        with torch.no_grad():
            chunks = [compute(torch.arange(start, min(start+2048, frames), device=ids.device)[None])[0]
                      for start in range(0, frames, 2048)]
            values = torch.cat(chunks, dim=0)
        cache = (signature, values)
        setattr(env, name, cache)
    return cache[1][ids]


def reference_foot_height_difference_window(env, offsets=(0, 1, 3, 5, 10)):
    """Left minus right lowest sole-corner Z, one reference-only value per frame.

    Subtracting the two COM-relative corner minima cancels the shared COM.
    Compute that difference directly from reference foot poses and stored sole
    vertices, without floor height, measured state, or a mass/COM model. Positive
    values mean the left foot is higher. Use the lowest corner, so raising just
    a heel or toe does not imply whole-foot lift. Units are meters, before scale.
    """
    from whole_body_tracking.utils.wbc_acc_contact_policy import FEET, sole_vertices
    from whole_body_tracking.utils.wbc_acc_torch_model import rotation_xyzw

    command = env.command_manager.get_term('motion')
    ids = _reference_indices(env, offsets)
    feet = [command.robot.body_names.index(name) for name in FEET]

    def compute(frames):
        position = command.motion._body_pos_w[frames[..., None], feet]
        rotation = rotation_xyzw(command.motion._body_quat_w[frames[..., None], feet][..., [1, 2, 3, 0]])
        corner_offset = sole_vertices(position.device, position.dtype)@rotation.transpose(-1, -2)
        lowest_offset = corner_offset[..., 2].amin(-1)
        # Cancel the common translation before adding the smaller corner offsets.
        return (position[..., 0, 2]-position[..., 1, 2])+(lowest_offset[..., 0]-lowest_offset[..., 1])

    return _cached_reference_frames(env, '_force2_height_difference_cache',
        (command.motion._body_pos_w, command.motion._body_quat_w), tuple(feet), ids, compute)


def reference_momentum_window(env, offsets=(0, 1, 3, 5, 10)):
    """Reference whole-body linear/angular momentum, six values per frame.

    Both vectors use world axes; angular momentum is about the reference
    whole-body COM. Units are kg*m/s and kg*m^2/s, respectively. Reuse the QP's
    nominal-model reference cache, built once from reference q/v. This needs
    neither measured robot state nor randomized simulator masses/inertias.
    """
    ids = _reference_indices(env, offsets)
    action = env.action_manager.get_term('wbc_force')
    # Observations are evaluated before the first QP step during initialization.
    if action.references is None:
        action._reference_states()
    motion = env.command_manager.get_term('motion').motion
    return action.references['momentum'][ids].to(dtype=motion._body_pos_w.dtype).flatten(1)


def _contact_reference(env, command, ids):
    motion = command.motion
    model = env.action_manager.get_term('wbc_force').dynamics
    tensors = (motion._body_pos_w, motion._body_quat_w, motion._body_lin_vel_w, motion._body_ang_vel_w,
               model.mass, model.com_local)
    layout = (tuple(command.robot.body_names), tuple(model.body_names))
    return _cached_reference_frames(env, '_force2_contact_reference_cache', tensors, layout, ids,
                                    lambda frames: _compute_contact_reference(env, command, frames))


def _compute_contact_reference(env, command, ids):
    """COM-relative corner positions and world linear velocities, without terrain."""
    from whole_body_tracking.utils.wbc_acc_contact_policy import FEET, sole_vertices
    from whole_body_tracking.utils.wbc_acc_torch_model import rotation_xyzw

    motion = command.motion
    model = env.action_manager.get_term('wbc_force').dynamics
    body_names = command.robot.body_names
    order = [model.body_names.index(name) for name in body_names]
    feet = [body_names.index(name) for name in FEET]
    position = motion._body_pos_w[ids]
    rotation = rotation_xyzw(motion._body_quat_w[ids][..., [1, 2, 3, 0]])
    mass = model.mass[order].to(position)
    local_com = model.com_local[order].to(position)
    body_com = position+(rotation@local_com[..., None]).squeeze(-1)
    com = ((mass/mass.sum())[None, None, :, None]*body_com).sum(-2)
    points = sole_vertices(position.device, position.dtype)
    corner_offset = points@rotation[:, :, feet].transpose(-1, -2)
    corner_position = position[:, :, feet, None]+corner_offset
    linear = motion._body_lin_vel_w[ids][:, :, feet, None]
    angular = motion._body_ang_vel_w[ids][:, :, feet, None]
    corner_velocity = linear+torch.cross(angular.expand_as(corner_offset), corner_offset, dim=-1)
    return torch.cat((corner_position-com[:, :, None, None], corner_velocity), -1).flatten(2)


def _root_reference(command, frames):
    motion = command.motion
    values = [motion.joint_pos[frames], motion.joint_vel[frames]]
    for name in ('_body_pos_w', '_body_quat_w', '_body_lin_vel_w', '_body_ang_vel_w'):
        values.append(getattr(motion, name)[:, command.robot_anchor_body_index][frames])
    return torch.cat(values, dim=-1)


def full_reference_window(env, offsets=(0, 1, 3, 5, 10)):
    """Joint q/v and anchor pose/twist at every offset, 59 values per T1 frame.

    Restore the earlier full generalized reference layout: frame-major joint
    positions, joint velocities, root XYZ, WXYZ quaternion, world linear and
    angular velocities. Future indices clamp within the selected motion clip.
    """
    command = env.command_manager.get_term('motion')
    return _root_reference(command, _reference_indices(env, offsets)).flatten(1)


def configure_reference_mode(cfg, mode):
    """Switch both FORCE2 networks without changing offsets or other inputs."""
    functions = {'points': reference_window, 'full': full_reference_window}
    if mode not in functions:
        raise ValueError(f'Unknown reference mode: {mode!r}; choose points or full')
    groups = (cfg.observations.policy, cfg.observations.critic)
    if any(getattr(getattr(group, 'reference', None), 'func', None) not in functions.values()
           for group in groups):
        raise ValueError('--reference_mode requires the current FORCE/FORCE2 observation layout')
    for group in groups:
        group.reference.func = functions[mode]


def reference_window(env, offsets=(0, 1, 3, 5, 10)):
    """Keep current joints/root; expose only sole-point geometry at future offsets.

    Offset zero retains FORCE's joint positions/velocities and anchor-body pose
    and velocities (59 values for T1). Each positive offset contains eight sole
    corners, ordered left then right, C0 through C3. Each corner supplies XYZ
    position relative to the reference whole-body COM and XYZ linear velocity
    in world axes (48 values per future frame). There are no future joint,
    absolute-position, floor-clearance, or separate sole-normal fields.
    Clip endpoints clamp without changing the requested frame's layout.
    """
    command = env.command_manager.get_term('motion')
    ids = _reference_indices(env, offsets)
    future_columns = [column for column, offset in enumerate(offsets) if offset > 0]
    future = _contact_reference(env, command, ids[:, future_columns]) if future_columns else None
    future_index = 0
    values = []
    for column, offset in enumerate(offsets):
        frames = ids[:, column]
        if offset == 0:
            values.append(_root_reference(command, frames))
        else:
            values.append(future[:, future_index])
            future_index += 1
    return torch.cat(values, dim=-1)


full_reference_window.export_metadata = {
    'actor_reference_body_selection': 'anchor_only',
    'actor_reference_layout': (
        'frame_major:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w'),
    'actor_reference_future_frame_size': 59,
}

# The ONNX consumer must assemble the same mixed-width reference window.
reference_window.export_metadata = {
    'actor_reference_body_selection': 'offset_0:anchor_only;future_offsets:sole_corners',
    'actor_reference_layout': (
        'frame_major;offset_0:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w;'
        'future_offsets:corner_major:position_relative_to_reference_com_xyz,linear_velocity_world_xyz'),
    'actor_reference_contact_point_order': ','.join(
        f'{side}_corner_{corner}' for side in ('left', 'right') for corner in range(4)),
    'actor_reference_future_frame_size': 48,
    'actor_reference_future_floor_clearance': False,
}

reference_momentum_window.export_metadata = {
    'actor_reference_momentum_layout': 'frame_major:linear_momentum_xyz,angular_momentum_xyz',
    'actor_reference_momentum_frame_size': 6,
    'actor_reference_momentum_axes': 'world',
    'actor_reference_angular_momentum_origin': 'reference_whole_body_com',
    'actor_reference_momentum_units': 'linear:kg*m/s;angular:kg*m^2/s',
    'actor_reference_momentum_source': 'nominal_qp_model:Ag(q_ref)@v_ref',
}

reference_foot_height_difference_window.export_metadata = {
    'actor_reference_foot_height_difference_layout': 'frame_major:min_left_sole_corner_z_minus_min_right_sole_corner_z',
    'actor_reference_foot_height_difference_frame_size': 1,
    'actor_reference_foot_height_difference_units': 'meters',
    'actor_reference_foot_height_difference_axis': 'world_z',
    'actor_reference_foot_height_difference_source': 'reference_foot_poses_and_stored_sole_vertices',
    'actor_reference_foot_height_difference_floor_required': False,
}
