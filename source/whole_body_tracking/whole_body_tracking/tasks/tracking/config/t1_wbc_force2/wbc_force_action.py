"""Eight sole-corner caps with optional shared posture tracking gain outputs."""
import torch

from isaaclab.utils import configclass
from ..t1_wbc_acc.wbc_acc_action import WBCACCActionCfg
from ..t1_wbc_acc.wbc_acc_gpu_action import WBCACCGPUAction
from .controller_cfg import T1WBCForceControllerCfg
from whole_body_tracking.utils.wbc_force_gpu_control import WBCCornerForcePDGPUQP
from whole_body_tracking.utils.wbc_force_randomization import WrenchPulses, state_observation_noise
from whole_body_tracking.utils.wbc_acc_torch_model import rotation_xyzw, mv


class WBCForceAction(WBCACCGPUAction):
    solver_type = WBCCornerForcePDGPUQP
    action_name = 'wbc_force'
    log_prefix = 'WBCForce'
    contact_gating = 'learned_force_caps'

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.normal_force_max = self.solver.force_maximum(self.dynamics.mass.sum(), self.dynamics.gravity).expand(8)
        self._wrench_pulses = WrenchPulses(env.num_envs, env.device) if cfg.domain_randomization else None
        for name in ('joint_position', 'joint_velocity', 'root_position', 'orientation',
                     'linear_velocity', 'angular_velocity'):
            value = getattr(cfg.state_noise, name)
            if not torch.isfinite(torch.tensor(value)) or value < 0:
                raise ValueError(f'State noise {name} must be finite and nonnegative')
        self._sensor_readings = None
        self._sensor_step = -1
        self._sensor_valid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self._sensor_dirty = True

    def state_readings(self):
        """One shared joint/root measurement per policy step, in simulator order."""
        data = self._asset.data
        def clean():
            # Match the existing actor reader, including its refreshed link
            # buffers after resets. Isaac Lab's separate root-link velocity
            # cache can retain the pre-reset velocity at the same timestamp.
            root = self._asset.body_names.index('Trunk')
            return torch.cat((data.joint_pos, data.joint_vel,
                data.body_link_pos_w[:, root]-self._env.scene.env_origins,
                data.body_link_quat_w[:, root], data.body_link_lin_vel_w[:, root],
                data.body_link_ang_vel_w[:, root]), -1)
        if not self.cfg.state_noise.enabled:
            return clean()
        step = self._env.common_step_counter
        if step != self._sensor_step:
            self._sensor_valid.zero_()
            self._sensor_step, self._sensor_dirty = step, True
        if self._sensor_dirty:
            sampled = state_observation_noise(clean(), self.cfg.state_noise)
            self._sensor_readings = (sampled if self._sensor_readings is None else
                torch.where(self._sensor_valid[:, None], self._sensor_readings, sampled))
            self._sensor_valid.fill_(True)
            self._sensor_dirty = False
        return self._sensor_readings

    def _controller_state(self):
        if not self.cfg.state_noise.enabled:
            return super()._controller_state()
        reading = self.state_readings().double()
        nj = len(self.pin_to_sim)
        root = reading[:, 2*nj:]
        quat = root[:, [4, 5, 6, 3]]  # WXYZ observation to model XYZW.
        rotation = rotation_xyzw(quat)
        q = torch.cat((root[:, :3], quat, reading[:, :nj][:, self.pin_to_sim]), -1)
        v = torch.cat((mv(rotation.transpose(-1, -2), root[:, 7:10]),
                       mv(rotation.transpose(-1, -2), root[:, 10:13]),
                       reading[:, nj:2*nj][:, self.pin_to_sim]), -1)
        # Recompute every model quantity from the same estimate: M, Jacobians,
        # COM, momentum and task feedback must not mix noisy and true states.
        return self.dynamics.state(q, v)

    def _reference_states(self):
        super()._reference_states()
        if self.solver.foot_point_tracking_enabled:
            motion = self._env.command_manager.get_term('motion').motion
            floor_lift = getattr(motion, 'clip_floor_lift_m', None)
            if floor_lift is not None:
                self.references['foot_point_floor_lift_m'] = floor_lift[motion.frame_clip_ids].to(self.references['q'])

    def _states(self):
        state = super()._states()
        if self.cfg.domain_randomization and (self.cfg.record_diagnostics or not self.validated):
            data = self._asset.data
            ids = [self._asset.body_names.index(name) for name in self.dynamics.body_names]
            position = data.body_com_pos_w[:, ids].double()
            velocity = data.body_com_vel_w[:, ids].double()
            rotation = rotation_xyzw(data.body_link_quat_w[:, ids][..., [1, 2, 3, 0]].double())
            mass = self._physical_mass[..., None]
            inertia = rotation @ self._physical_inertia @ rotation.transpose(-1, -2)
            com = (mass * position).sum(1) / mass.sum(1)
            linear = mass * velocity[..., :3]
            angular = mv(inertia, velocity[..., 3:]) + torch.cross(position-com[:, None], linear, dim=-1)
            state['measured_momentum'] = torch.cat((linear.sum(1), angular.sum(1)), -1)
        return state

    def _validate_simulator_model(self, states):
        if not self.cfg.domain_randomization:
            return super()._validate_simulator_model(states)
        from .domain_randomization import validate_randomized_physics
        validate_randomized_physics(self, states)

    def apply_actions(self):
        if self._wrench_pulses is not None:
            force, torque = self._wrench_pulses.advance()
            self._asset.set_external_force_and_torque(
                force, torque, body_ids=[self._asset.body_names.index('Trunk')])
        super().apply_actions()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._sensor_valid[slice(None) if env_ids is None else env_ids] = False
        self._sensor_dirty = True
        if self._wrench_pulses is not None:
            self._wrench_pulses.reset(slice(None) if env_ids is None else env_ids)

    @property
    def action_dim(self):
        return 10 if self.cfg.controller.learned_posture_gains else 8

    def _contact_masks(self, state):
        # Fixed model corners supply force moment arms, not contact labels.
        # Only the learned caps disable support in the shared QP assembly.
        return torch.ones((len(state['q']), 2, 4), dtype=torch.bool, device=state['q'].device)

    def set_active_contacts(self, mask):
        if mask is not None:
            raise ValueError('FORCE support is controlled by force caps, not contact-mask overrides')
        super().set_active_contacts(None)

    def _contact_measurements(self):
        # Simulator contacts are optional diagnostics, never controller inputs.
        return super()._contact_measurements() if self.cfg.record_diagnostics else None


@configclass
class ForceStateNoiseCfg:
    """Bounded uniform sensor errors, sampled at policy rate (not raw IMU noise).

    Moderate initial estimates; calibrate against hardware estimator logs.
    Position and velocity are sampled separately, never differentiated noise.
    """
    enabled: bool = False
    joint_position: float = .005  # rad
    joint_velocity: float = .05  # rad/s
    root_position: float = .002  # m
    orientation: float = .005  # rad, axis-angle magnitude
    linear_velocity: float = .02  # m/s, world frame
    angular_velocity: float = .02  # rad/s, world frame


@configclass
class WBCForceActionCfg(WBCACCActionCfg):
    class_type: type = WBCForceAction
    controller: T1WBCForceControllerCfg = T1WBCForceControllerCfg()
    domain_randomization: bool = False
    state_noise: ForceStateNoiseCfg = ForceStateNoiseCfg()
