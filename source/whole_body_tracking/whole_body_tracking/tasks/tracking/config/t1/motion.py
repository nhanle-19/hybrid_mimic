"""Motion command variants for the flat BeyondMimic baseline."""

import torch

from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand


class FlatMotionCommand(MotionCommand):
    """Enable balanced multi-clip sampling for flat policy training."""

    supports_motion_library = True

    def _resample_command(self, env_ids):
        """Reset only the failed environments instead of materializing all 4096 references."""
        if len(env_ids) == 0:
            return
        self._adaptive_sampling(env_ids)
        frames = self.time_steps[env_ids]

        root_pos = self.motion.body_pos_w[frames, 0] + self._env.scene.env_origins[env_ids]
        root_ori = self.motion.body_quat_w[frames, 0].clone()
        root_lin_vel = self.motion.body_lin_vel_w[frames, 0].clone()
        root_ang_vel = self.motion.body_ang_vel_w[frames, 0].clone()

        pose_ranges = torch.tensor(
            [self.cfg.pose_range.get(key, (0., 0.)) for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')],
            device=self.device,
        )
        samples = sample_uniform(pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos += samples[:, :3]
        root_ori = quat_mul(quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]), root_ori)

        velocity_ranges = torch.tensor(
            [self.cfg.velocity_range.get(key, (0., 0.)) for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')],
            device=self.device,
        )
        samples = sample_uniform(
            velocity_ranges[:, 0], velocity_ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        root_lin_vel += samples[:, :3]
        root_ang_vel += samples[:, 3:]

        joint_pos = self.motion.joint_pos[frames].clone()
        joint_vel = self.motion.joint_vel[frames].clone()
        joint_offset = sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        joint_offset[:, self.ankle_joint_ids] *= 1.
        joint_pos += joint_offset
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])

        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )
