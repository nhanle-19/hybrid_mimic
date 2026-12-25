"""Exercise ONNX metadata serialization without starting Isaac Sim."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import onnx
import pytest
import torch


@pytest.fixture
def exporter(monkeypatch):
    stubs = {
        "isaaclab.envs": {"ManagerBasedRLEnv": object},
        "isaaclab_rl.rsl_rl.exporter": {"_OnnxPolicyExporter": object},
        "whole_body_tracking.tasks.tracking.mdp": {"MotionCommand": object},
    }
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/exporter.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("metadata_exporter_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("hybrid", [False, True, "wbc_acc", "wbc_force", "wbc_force2", "wbc_force2_pd",
                                   "wbc_force_beta", "hybrid_mpo", "search_distill", "wbc_force2_full", "wbc_force2_v1", "wbc_force2_v1_full", "wbc_authority"])
@pytest.mark.parametrize("nominal", [False, True])
def test_metadata_export(exporter, tmp_path, hybrid, nominal):
    learning_method = hybrid if hybrid in ('hybrid_mpo', 'search_distill') else None
    beta = hybrid == 'wbc_force_beta' or learning_method is not None
    learned_gains = hybrid == 'wbc_force2_pd'
    full_reference = hybrid in ('wbc_force2_full', 'wbc_force2_v1_full')
    height_difference = hybrid in ('wbc_force2_v1', 'wbc_force2_v1_full')
    force2 = hybrid in ('wbc_force2', 'wbc_force2_pd', 'wbc_force2_full') or height_difference or beta
    if force2:
        hybrid = 'wbc_force'
    joints = [f"joint_{i}" for i in range(23)]
    data = NS(joint_names=joints, body_names=[f'body_{i}' for i in range(24)], joint_stiffness=torch.zeros(2, 23),
              joint_damping=torch.zeros(2, 23), default_joint_pos=torch.ones(2, 23))
    if nominal:
        data.default_joint_pos_nominal = torch.full((23,), 2.)
    terms = {"joint_pos": NS(_scale=torch.full((2, 23), .25))}
    motion = NS(seq_len=1, cfg=NS(anchor_body_name="pelvis", body_names=["pelvis"]),
                motion=NS(num_clips=1))
    env = NS(scene={"robot": NS(data=data)},
             action_manager=NS(active_terms=list(terms), get_term=terms.__getitem__),
             command_manager=NS(active_terms=["motion"], get_term=lambda _: motion),
             observation_manager=NS(active_terms={"policy": ["joint_pos"]},
                                    cfg=NS(policy=NS(history_length=1))))
    if hybrid in ("wbc_acc", "wbc_force", "wbc_authority"):
        terms.clear()
        terms[hybrid] = NS(dynamics=NS(joint_names=list(reversed(joints))), cfg=NS(controller=NS(
            contact_weight_min=0., contact_weight_max=100., contact_force_max=(600.,600.),
            contact_authority_weights=(100.,)*3)))
        env.action_manager.active_terms = list(terms)
        if hybrid == "wbc_force":
            from wbc_acc_contact_policy import sole_vertices
            terms[hybrid].normal_force_max = torch.full((8,), 310.)
            terms[hybrid].cfg.controller.point_force_max_body_weights = 1.
            terms[hybrid].solver = NS(contact_points=sole_vertices)
            if beta:
                from wbc_contact_mapping import force_action_transform
                terms[hybrid].cfg.controller.action_mapping = 'beta'
                terms[hybrid].solver.action_transform = force_action_transform('beta')
            if learned_gains:
                from wbc_force_gpu_control import WBCCornerForcePDGPUQP
                controller = terms[hybrid].cfg.controller
                controller.learned_posture_gains = True
                controller.posture_position_gain, controller.posture_velocity_gain = 1600., 40.
                controller.posture_gain_relative_range, controller.swing_weight = .5, 0.
                terms[hybrid].solver = WBCCornerForcePDGPUQP(controller)
            env.step_dt = .02
            reference = NS(params={"root_only": True, "offsets": (0, 1, 3, 5, 10)}, history_length=0)
            if force2:
                source = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'
                spec = importlib.util.spec_from_file_location('force2_export_observations',
                    source/'tasks/tracking/config/t1_wbc_force2/observations.py')
                observations = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(observations)
                reference.func = observations.full_reference_window if full_reference else observations.reference_window
                reference.params = {'offsets': (0, 1, 3, 5, 10)}
            actual = NS(history_length=5)
            env.observation_manager.active_terms['policy'] = ['reference', 'actual_state']
            env.observation_manager.cfg.policy = NS(history_length=None, reference=reference,
                actual_state=actual, to_dict=lambda: {'reference': vars(reference), 'actual_state': vars(actual)})
            if force2:
                momentum = NS(func=observations.reference_momentum_window,
                              params={'offsets': (0, 1, 3, 5, 10)}, history_length=0)
                env.observation_manager.cfg.policy.reference_momentum = momentum
                env.observation_manager.active_terms['policy'].append('reference_momentum')
                env.observation_manager.cfg.policy.to_dict = lambda: {
                    'reference': vars(reference), 'actual_state': vars(actual), 'reference_momentum': vars(momentum)}
                if height_difference:
                    # Also exercise the existing clearance block and manager concatenation order.
                    clearance_func = NS(export_metadata={
                        'actor_reference_clearance_layout': 'frame_major:left_corners_0_1_2_3,right_corners_0_1_2_3',
                        'actor_reference_clearance_units': 'meters',
                        'actor_reference_clearance_floor_padding_removed': True})
                    clearance = NS(func=clearance_func, params={'offsets': (0, 1, 3, 5, 10)},
                                   history_length=0, scale=10.)
                    gap = NS(func=observations.reference_foot_height_difference_window,
                             params={'offsets': (0, 1, 3, 5, 10)}, history_length=0, scale=10.)
                    policy_cfg = env.observation_manager.cfg.policy
                    policy_cfg.reference_clearance = clearance
                    policy_cfg.reference_foot_height_difference = gap
                    env.observation_manager.active_terms['policy'].extend([
                        'reference_clearance', 'reference_foot_height_difference'])
                    policy_cfg.to_dict = lambda: {
                        'reference': vars(reference), 'actual_state': vars(actual), 'reference_momentum': vars(momentum),
                        'reference_clearance': vars(clearance), 'reference_foot_height_difference': vars(gap)}
    elif hybrid:
        env.hybrid_controller = NS(action_dim=57, end_effector_names=["left_foot", "right_foot", "left_hand", "right_hand"],
            desired_linear_velocity_scale=.25, desired_angular_velocity_scale=.5, torque_action_scale=.1)
    if learning_method:
        env.cfg = NS(force_learning_method=learning_method)
        memory = NS(func=NS(export_metadata={'actor_previous_cap_memory': 'last nine raw inputs'}))
        env.observation_manager.cfg.policy.previous_cap_memory = memory
    model = onnx.helper.make_model(onnx.helper.make_graph([], "metadata_test", [], []))
    onnx.save(model, tmp_path / "policy.onnx")
    exporter.attach_onnx_metadata(env, "test_run", str(tmp_path))
    saved = onnx.load(tmp_path / "policy.onnx")
    metadata = {entry.key: entry.value for entry in saved.metadata_props}
    assert metadata["run_path"] == "test_run"
    assert metadata["joint_names"].split(",") == joints
    assert [float(x) for x in metadata["default_joint_pos"].split(",")] == [2. if nominal else 1.] * 23
    if hybrid == "wbc_authority":
        assert metadata["policy_action_dim"] == "6"
        assert metadata["action_transform"] == "authority=clip((sigmoid(u)-epsilon)/(1-2*epsilon),0,1)"
        assert float(metadata["action_dead_zone_epsilon"]) == .10
        assert metadata["wrench_frame"] == "world_axes_at_foot_origin"
        assert metadata["kinematic_target"] == "zero_linear_acceleration"
        assert "contact_wrench_max" not in metadata
        assert [float(x) for x in metadata["fixed_normal_force_limits"].split(",")] == [600.,600.]
        assert metadata["action_layout"] == "per_foot:x,y,z;left_foot,right_foot"
        assert "action_scale" not in metadata
        return
    if hybrid == "wbc_force":
        assert metadata["action_type"] == ("wbc_force_corner_force_limit_and_posture_gain_policy" if learned_gains
                                           else "wbc_force_corner_force_limit_policy")
        assert metadata["policy_action_dim"] == ("10" if learned_gains else "8")
        assert metadata["action_layout"].split(',') == (
            [f'{side}_corner_{corner}' for side in ('left', 'right') for corner in range(4)]
            + (['posture_kp', 'posture_kd'] if learned_gains else []))
        assert metadata["action_transform"] == (
            ("normal_force_limit=contact_force_max*clip((u-epsilon)/(1-epsilon),0,1)" if beta else
             "normal_force_limit=contact_force_max*clip((sigmoid(u)-epsilon)/(1-epsilon),0,1)")
            + (';posture_gain=default*(1+relative_range*tanh(u))' if learned_gains else ''))
        if beta:
            import json
            if learning_method:
                assert metadata['learning_method'] == learning_method
                assert metadata['policy_distribution'] == 'Categorical_256_patterns_plus_repeat_and_latent_Normal'
                assert metadata['actor_previous_cap_memory'] == 'last nine raw inputs'
            else:
                assert metadata['policy_distribution'] == 'Beta'
                assert metadata['policy_inference'] == 'Beta_mean_alpha/(alpha+beta)'
            assert json.loads(metadata['policy_action_transform_json'])['type'] == 'beta_lower_dead_zone'
        if learned_gains:
            import json
            assert [float(v) for v in metadata['posture_gain_defaults'].split(',')] == [1600., 40.]
            assert float(metadata['posture_gain_relative_range']) == .5
            assert [float(v) for v in metadata['posture_gain_action_indices'].split(',')] == [8, 9]
            transform = json.loads(metadata['policy_action_transform_json'])
            assert transform['posture_gains']['indices'] == [8, 9]
            assert transform['force_caps']['indices'] == list(range(8))
        assert float(metadata["action_denominator"]) == .9
        assert float(metadata["action_dead_zone_epsilon"]) == .10
        assert metadata["normal_force_axis"] == "world_z"
        assert metadata["contact_gating"] == "learned_force_caps"
        assert metadata["qp_contact_model"] == "sole_corners"
        assert metadata["qp_contact_point_definition"] == "stored_sole_vertices_in_foot_link_frame"
        assert metadata["contact_measurements_required"] == str(bool(learning_method))
        if full_reference:
            assert metadata['actor_reference_body_selection'] == 'anchor_only'
            assert metadata['actor_reference_layout'] == (
                'frame_major:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w')
            assert metadata['actor_reference_future_frame_size'] == '59'
            assert 'actor_reference_contact_point_order' not in metadata
        elif force2:
            assert metadata['actor_reference_body_selection'] == 'offset_0:anchor_only;future_offsets:sole_corners'
            assert metadata['actor_reference_layout'] == (
                'frame_major;offset_0:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w;'
                'future_offsets:corner_major:position_relative_to_reference_com_xyz,linear_velocity_world_xyz')
            assert metadata['actor_reference_body_names'].split(',') == data.body_names
            assert metadata['actor_reference_contact_point_order'].split(',') == [
                f'{side}_corner_{corner}' for side in ('left', 'right') for corner in range(4)]
            assert metadata['actor_reference_future_frame_size'] == '48'
            assert metadata['actor_reference_future_floor_clearance'] == 'False'
        else:
            assert metadata["actor_reference_body_selection"] == "anchor_only"
            assert metadata["actor_reference_layout"] == "frame_major:joint_pos,joint_vel,body_pos_w,body_quat_w_wxyz,body_lin_vel_w,body_ang_vel_w"
        if force2:
            assert metadata['actor_reference_momentum_layout'] == 'frame_major:linear_momentum_xyz,angular_momentum_xyz'
            assert [float(x) for x in metadata['actor_reference_momentum_frame_offsets'].split(',')] == [0, 1, 3, 5, 10]
            assert metadata['actor_reference_momentum_frame_size'] == '6'
            assert metadata['actor_reference_momentum_axes'] == 'world'
            assert metadata['actor_reference_angular_momentum_origin'] == 'reference_whole_body_com'
            assert metadata['actor_reference_momentum_units'] == 'linear:kg*m/s;angular:kg*m^2/s'
            assert metadata['actor_reference_momentum_source'] == 'nominal_qp_model:Ag(q_ref)@v_ref'
        if height_difference:
            prefix = 'actor_reference_foot_height_difference_'
            assert metadata[prefix+'layout'] == 'frame_major:min_left_sole_corner_z_minus_min_right_sole_corner_z'
            assert metadata[prefix+'frame_size'] == '1'
            assert [float(x) for x in metadata[prefix+'frame_offsets'].split(',')] == [0, 1, 3, 5, 10]
            assert metadata[prefix+'units'] == 'meters'
            assert metadata[prefix+'axis'] == 'world_z'
            assert metadata[prefix+'source'] == 'reference_foot_poses_and_stored_sole_vertices'
            assert metadata[prefix+'floor_required'] == 'False'
            assert float(metadata[prefix+'scale']) == 10.
            assert float(metadata['actor_reference_clearance_scale']) == 10.
            assert metadata['observation_names'].split(',') == env.observation_manager.active_terms['policy']
        else:
            assert not any(key.startswith('actor_reference_foot_height_difference_') for key in metadata)
        assert metadata["actor_inputs"] == ("reference_window,actual_state_history"
            + (",reference_momentum_window" if force2 else "")
            + (",reference_clearance,reference_foot_height_difference_window" if height_difference else ""))
        assert [float(x) for x in metadata["actor_reference_frame_offsets"].split(",")] == [0, 1, 3, 5, 10]
        assert [float(x) for x in metadata["actor_actual_state_frame_offsets"].split(",")] == [-4, -3, -2, -1, 0]
        assert [float(x) for x in metadata["observation_history_lengths"].split(",")] == (
            ([1, 5, 1] if force2 else [1, 5])+([1, 1] if height_difference else []))
        assert metadata["actor_actual_state_history_reset"] == "repeat_first_state_of_new_episode"
        assert float(metadata["actor_state_sample_dt"]) == .02
        assert [float(x) for x in metadata["contact_force_max"].split(",")] == [310.]*8
        assert metadata['force_cap_scope'] == 'per_sole_vertex'
        assert float(metadata['point_force_max_body_weights']) == 1.
        assert "contact_weight_max" not in metadata
        assert "action_scale" not in metadata
        return
    if hybrid == "wbc_acc":
        assert metadata["action_type"] == "wbc_acc_reference_contact_policy"
        assert metadata["policy_action_dim"] == "14"
        assert metadata["action_layout"] == "per_foot:activation,linear_weight_logits_xyz,angular_weight_logits_xyz;left_foot,right_foot"
        assert metadata["contact_weight_min"] == "0.0"
        assert metadata["contact_weight_max"] == "100.0"
        assert metadata["action_transform"] == "activation=clip(u,0,1);weights=w_min+(w_max-w_min)*sigmoid(u)"
        assert "action_scale" not in metadata
        return
    scales = [float(x) for x in metadata["action_scale"].split(",")]
    assert scales == [.25] * 23
    if hybrid:
        assert metadata["action_type"] == "hybrid_mimic"
        assert metadata["policy_action_dim"] == "57"
        assert metadata["action_joint_names"].split(",") == joints
        assert metadata["action_layout"] == "joint_position,linear_velocity_body,wrench_logits,torque_reference,angular_velocity_body"
        assert metadata["desired_linear_velocity_scale"] == "0.25"
        assert metadata["desired_angular_velocity_scale"] == "0.5"
        assert metadata["torque_action_scale"] == "0.1"
    else:
        assert "action_type" not in metadata
