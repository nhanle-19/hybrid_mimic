# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import json
import torch

import onnx

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl.exporter import _OnnxPolicyExporter

from whole_body_tracking.tasks.tracking.mdp import MotionCommand

try:
    from .wbc_contact_mapping import CONTACT_DEAD_ZONE, FORCE_CAP_DENOMINATOR
except ImportError:
    from wbc_contact_mapping import CONTACT_DEAD_ZONE, FORCE_CAP_DENOMINATOR


def export_motion_policy_as_onnx(
    env: ManagerBasedRLEnv,
    actor_critic: object,
    path: str,
    normalizer: object | None = None,
    filename="policy.onnx",
    verbose=False,
):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    policy_exporter = _OnnxMotionPolicyExporter(env, actor_critic, normalizer, verbose)
    policy_exporter.export(path, filename)


class _OnnxMotionPolicyExporter(_OnnxPolicyExporter):
    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False):
        super().__init__(actor_critic, normalizer, verbose)
        cmd: MotionCommand = env.command_manager.get_term("motion")

        self.joint_pos = cmd.motion.joint_pos.to("cpu")
        self.joint_vel = cmd.motion.joint_vel.to("cpu")
        self.body_pos_w = cmd.motion.body_pos_w.to("cpu")
        self.body_quat_w = cmd.motion.body_quat_w.to("cpu")
        self.body_lin_vel_w = cmd.motion.body_lin_vel_w.to("cpu")
        self.body_ang_vel_w = cmd.motion.body_ang_vel_w.to("cpu")
        self.contact_state = cmd.motion.contact_state.to("cpu")
        self.time_step_total = self.joint_pos.shape[0]
        #self.time_step_total_tensor = torch.tensor(self.time_step_total, dtype=torch.float32).to("cpu")

    def forward(self, x, time_step):
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        return (
            self.actor(self.normalizer(x)),
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
            self.contact_state[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
        obs = torch.zeros(1, self.actor[0].in_features)
        time_step = torch.zeros(1, 1)
        torch.onnx.export(
            self,
            (obs, time_step),
            os.path.join(path, filename),
            export_params=True,
            opset_version=11,
            verbose=self.verbose,
            input_names=["obs", "time_step"],
            output_names=[
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
                "contact_state",
            ],
            dynamic_axes={},
        )


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
    fmt = f"{{:.{decimals}f}}"
    return delimiter.join(
        fmt.format(x) if isinstance(x, (int, float)) else str(x) for x in arr  # numbers → format, strings → as-is
    )


def attach_onnx_metadata(env: ManagerBasedRLEnv, run_path: str, path: str, filename="policy.onnx") -> None:
    onnx_path = os.path.join(path, filename)

    observation_names = env.observation_manager.active_terms["policy"]
    observation_history_lengths: list[int] = []

    if env.observation_manager.cfg.policy.history_length is not None:
        observation_history_lengths = [env.observation_manager.cfg.policy.history_length] * len(observation_names)
    else:
        for name in observation_names:
            term_cfg = env.observation_manager.cfg.policy.to_dict()[name]
            history_length = term_cfg["history_length"]
            observation_history_lengths.append(1 if history_length == 0 else history_length)

    robot_data = env.scene["robot"].data
    default_joint_pos = getattr(robot_data, "default_joint_pos_nominal", None)
    if default_joint_pos is None:
        default_joint_pos = robot_data.default_joint_pos[0]

    metadata = {
        "run_path": run_path,
        "joint_names": env.scene["robot"].data.joint_names,
        "joint_stiffness": env.scene["robot"].data.joint_stiffness[0].cpu().tolist(),
        "joint_damping": env.scene["robot"].data.joint_damping[0].cpu().tolist(),
        "default_joint_pos": default_joint_pos.cpu().tolist(),
        "command_names": env.command_manager.active_terms,
        "observation_names": observation_names,
        "observation_history_lengths": observation_history_lengths,
        "seq_len": int(env.command_manager.get_term("motion").seq_len),
        "anchor_body_name": env.command_manager.get_term("motion").cfg.anchor_body_name,
        "body_names": env.command_manager.get_term("motion").cfg.body_names,
    }
    motion = env.command_manager.get_term('motion').motion
    if getattr(motion, 'num_clips', 1) > 1:
        metadata['motion_clips_json'] = json.dumps([
            dict(name=name, start_frame=start, end_frame_exclusive=end)
            for name, (start, end) in zip(motion.clip_names, motion.clip_slices)])
        metadata['motion_time_step_convention'] = 'global frame index; select one clip and clamp at its endpoint'

    if "wbc_authority" in env.action_manager.active_terms:
        controller = env.action_manager.get_term("wbc_authority").cfg.controller
        metadata.update({
            "action_type": "wbc_translational_cost_authority_policy",
            "policy_action_dim": 6,
            "action_layout": "per_foot:x,y,z;left_foot,right_foot",
            "action_transform": "authority=clip((sigmoid(u)-epsilon)/(1-2*epsilon),0,1)",
            "action_dead_zone_epsilon": CONTACT_DEAD_ZONE,
            "fixed_normal_force_limits": list(controller.contact_force_max),
            "contact_authority_weights": list(controller.contact_authority_weights),
            "wrench_frame": "world_axes_at_foot_origin",
            "kinematic_target": "zero_linear_acceleration",
            "kinematic_weights": "xyz:contact_authority_weights*authority^2;angular:0;geometry_gated",
            "actor_inputs": "reference_only:frames_0_1_5_10",
        })
    elif "wbc_force" in env.action_manager.active_terms:
        force_action = env.action_manager.get_term("wbc_force")
        controller = force_action.cfg.controller
        reference_params = env.observation_manager.cfg.policy.reference.params
        actual_history_length = env.observation_manager.cfg.policy.actual_state.history_length
        reference_offsets = list(reference_params.get("offsets", (0, 1, 5, 10)))
        metadata.update({
            "action_type": "wbc_force_corner_force_limit_policy",
            "policy_action_dim": 8,
            "action_layout": ",".join(f'{side}_corner_{corner}' for side in ('left', 'right') for corner in range(4)),
            "action_transform": "normal_force_limit=contact_force_max*clip((sigmoid(u)-epsilon)/(1-epsilon),0,1)",
            "action_dead_zone_epsilon": CONTACT_DEAD_ZONE,
            "action_denominator": FORCE_CAP_DENOMINATOR,
            "contact_force_max": force_action.normal_force_max.detach().cpu().tolist(),
            "point_force_max_body_weights": controller.point_force_max_body_weights,
            "force_cap_scope": "per_sole_vertex",
            "qp_contact_points_local_json": json.dumps(force_action.solver.contact_points('cpu', torch.float64).tolist()),
            "normal_force_limit_units": "N",
            "normal_force_axis": "world_z",
            "foot_acceleration_objectives": False,
            "contact_gating": "learned_force_caps",
            "qp_contact_model": "sole_corners",
            "qp_contact_point_definition": "stored_sole_vertices_in_foot_link_frame",
            "contact_measurements_required": False,
            "actor_inputs": "reference_window,actual_state_history",
            "actor_reference_body_selection": "anchor_only" if reference_params.get("root_only", False) else "all_bodies",
            "actor_reference_frame_offsets": reference_offsets,
            "actor_reference_layout": "frame_major:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w",
            "actor_actual_state_frame_offsets": list(range(1-actual_history_length, 1)),
            "actor_actual_state_layout": "frame_major:joint_pos,joint_vel,root_pos_w_minus_env_origin,root_quat_w_wxyz,root_lin_vel_w,root_ang_vel_w",
            "actor_actual_state_history_reset": "repeat_first_state_of_new_episode",
            "actor_state_sample_dt": float(env.step_dt),
        })
        if getattr(controller, 'action_mapping', 'sigmoid') == 'beta':
            metadata.update({
                'action_transform': 'normal_force_limit=contact_force_max*clip((u-epsilon)/(1-epsilon),0,1)',
                'policy_distribution': 'Beta',
                'policy_inference': 'Beta_mean_alpha/(alpha+beta)',
                'policy_output_range': [0., 1.],
                'policy_action_transform_json': json.dumps(force_action.solver.action_transform),
            })
        learning_method = getattr(getattr(env, 'cfg', None), 'force_learning_method', None)
        if learning_method in ('hybrid_mpo', 'search_distill'):
            memory = env.observation_manager.cfg.policy.previous_cap_memory
            metadata.update(memory.func.export_metadata)
            metadata.update({
                'learning_method': learning_method,
                'policy_distribution': 'Categorical_256_patterns_plus_repeat_and_latent_Normal',
                'policy_inference': 'argmax_pattern_or_repeat_previous;active_caps=sigmoid(latent_mean);off_caps=0',
                'policy_output_encoding': 'u=0_when_off_else_0.1+0.9*cap',
                'policy_observation_normalization': 'embedded_except_last_9_previous_cap_memory_inputs',
                'contact_measurements_required': True,
            })
        if getattr(controller, 'learned_posture_gains', False):
            metadata.update({
                'action_type': 'wbc_force_corner_force_limit_and_posture_gain_policy',
                'policy_action_dim': 10,
                'action_layout': metadata['action_layout']+',posture_kp,posture_kd',
                'action_transform': metadata['action_transform']+';posture_gain=default*(1+relative_range*tanh(u))',
                'posture_gain_action_indices': [8, 9],
                'posture_gain_defaults': [controller.posture_position_gain, controller.posture_velocity_gain],
                'posture_gain_relative_range': controller.posture_gain_relative_range,
                'posture_gain_scope': 'shared_across_all_joints;QP_posture_acceleration_target',
                'policy_action_transform_json': json.dumps(force_action.solver.action_transform),
            })
        reference_func = getattr(env.observation_manager.cfg.policy.reference, 'func', None)
        reference_metadata = getattr(reference_func, 'export_metadata', None)
        if reference_metadata is not None:
            metadata.update(reference_metadata)
            metadata['actor_reference_body_names'] = list(robot_data.body_names)
        momentum_term = getattr(env.observation_manager.cfg.policy, 'reference_momentum', None)
        clearance_term = getattr(env.observation_manager.cfg.policy, 'reference_clearance', None)
        height_difference_term = getattr(env.observation_manager.cfg.policy, 'reference_foot_height_difference', None)
        if clearance_term is not None:
            metadata.update(clearance_term.func.export_metadata)
            metadata['actor_reference_clearance_frame_offsets'] = list(clearance_term.params['offsets'])
            metadata['actor_reference_clearance_scale'] = clearance_term.scale
        if height_difference_term is not None:
            metadata.update(height_difference_term.func.export_metadata)
            metadata['actor_reference_foot_height_difference_frame_offsets'] = list(height_difference_term.params['offsets'])
            metadata['actor_reference_foot_height_difference_scale'] = height_difference_term.scale
        if momentum_term is not None:
            metadata.update(momentum_term.func.export_metadata)
            metadata['actor_reference_momentum_frame_offsets'] = list(momentum_term.params['offsets'])
        # Use manager order: these blocks are concatenated independently.
        block_names = {'reference': 'reference_window', 'actual_state': 'actual_state_history',
                       'reference_momentum': 'reference_momentum_window',
                       'reference_foot_height_difference': 'reference_foot_height_difference_window'}
        metadata['actor_inputs'] = ','.join(block_names.get(name, name)
            for name in env.observation_manager.active_terms['policy'])
    elif "wbc_acc" in env.action_manager.active_terms:
        wbc_acc = env.action_manager.get_term("wbc_acc")
        controller = wbc_acc.cfg.controller
        metadata.update({
            "action_type": "wbc_acc_reference_contact_policy",
            "policy_action_dim": 14,
            "action_layout": "per_foot:activation,linear_weight_logits_xyz,angular_weight_logits_xyz;left_foot,right_foot",
            "action_transform": "activation=clip(u,0,1);weights=w_min+(w_max-w_min)*sigmoid(u)",
            "contact_weight_min": controller.contact_weight_min,
            "contact_weight_max": controller.contact_weight_max,
            "soft_contact_rows": "world_linear_xyz,world_angular_xyz",
            "actor_inputs": "reference_only:frames_0_1_5_10",
            "contact_force_max": list(controller.contact_force_max),
        })
    else:
        metadata["action_scale"] = env.action_manager.get_term("joint_pos")._scale[0].cpu().tolist()
        controller = getattr(env, "hybrid_controller", None)
        if controller is not None:
            # Preserve legacy joint action_scale while describing the complete
            # HybridMimic policy output for the centroidal-hybrid task.
            metadata.update({
                "action_type": "hybrid_mimic",
                "policy_action_dim": controller.action_dim,
                "action_joint_names": robot_data.joint_names,
                "action_layout": "joint_position,linear_velocity_body,wrench_logits,torque_reference,angular_velocity_body",
                "end_effector_names": controller.end_effector_names,
                "desired_linear_velocity_scale": controller.desired_linear_velocity_scale,
                "desired_angular_velocity_scale": controller.desired_angular_velocity_scale,
                "torque_action_scale": controller.torque_action_scale,
            })

    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)
