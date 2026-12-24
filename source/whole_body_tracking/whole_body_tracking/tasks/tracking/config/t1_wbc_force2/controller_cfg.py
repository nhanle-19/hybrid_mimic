"""Relative balance feedback, pelvis orientation, and bounded posture gains."""
from isaaclab.utils import configclass
from ..t1_wbc_acc.controller_cfg import T1WBCACCControllerCfg


@configclass
class T1WBCForceControllerCfg(T1WBCACCControllerCfg):
    action_mapping: str = 'sigmoid'
    # Global COM position is unavailable at deployment. Anchor COM feedback to
    # the foot with lower reference linear speed, using the same foot on both
    # sides. Pelvis orientation/angular velocity can come from the IMU.
    com_position_gain: float = 0.
    relative_com_position_gain: float = 40.
    pelvis_weight: float = 5.
    posture_position_gain: float = 225.
    posture_velocity_gain: float = 30.
    # Optional per-update change cost on the complete joint torque command.
    torque_smoothing_weight: float = 0.
    learned_posture_gains: bool = False
    posture_gain_relative_range: float = .5
    contact_force_max: tuple = (600., 600.)
    # Two-foot policy: each of eight corner caps can reach one robot body weight.
    # contact_force_max remains the region-total setting for legacy crawl replay.
    point_force_max_body_weights: float = 1.
    swing_weight: float = 0.
    # Restored December 9 QP: the optional Cartesian task is off.
    # Explicit nonzero weights enable ordinary XYZ tracking experiments.
    # Both phases follow reference velocity, including intentional sliding.
    foot_point_swing_weight: float = 0.
    foot_point_support_weight: float = 0.
    foot_point_position_gain: float = 80.
    foot_point_velocity_gain: float = 16.
    foot_point_swing_height_low: float = .005
    foot_point_swing_height_high: float = .02
