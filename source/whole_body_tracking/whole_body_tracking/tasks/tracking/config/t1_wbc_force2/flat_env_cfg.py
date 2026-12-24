"""Force-limit policy with sole-point/COM tracking and contact rewards."""
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from ..t1_wbc_acc.flat_env_cfg import T1WBCACCEnvCfg, T1WBCACCEnvEvalCfg, T1WBCACCStandingEnvCfg
from ..t1_wbc_acc.rewards import qp_failed
from ..t1_wbc_acc.observations import actual_root_joint_state
from .observations import reference_window, reference_momentum_window, estimated_root_joint_state
from .wbc_force_action import WBCForceActionCfg
from .motion import WBCForceTrainingMotion
from whole_body_tracking.utils.force_sampling import ForceSamplingCfg
from .reward_terms import (
    MotionCompletionReward, FailureTerminationPenalty, SwingForcePenalty, SwingContactForcePenalty,
    SwingClearancePenalty,
    ForceActionChangePenalty, FootCapConsistencyPenalty, FalseZeroPenalty, SupportDeficitPenalty,
    GroundedCornerVelocityPenalty,
    SolePointTrackingPenalty, COMTrackingPenalty, TrackingGainDeviationPenalty, reference_motion_complete,
)


@configclass
class WBCForceActionsCfg:
    wbc_force: WBCForceActionCfg = WBCForceActionCfg()


@configclass
class WBCForceRewardsCfg:
    # Running terms share force_reward_rate * step_dt scaling per policy step.
    # Clip length affects reporting percentages, not the reward for a step.
    # Success reporting requires completion, physical lift and positional tracking.
    # These criteria do not change the per-frame completion reward or termination.
    motion_completion = RewardTermCfg(func=MotionCompletionReward, weight=1., params={
        'success_fraction': .9, 'lift_clearance': .005, 'lift_force_max': 5.,
        'com_error_max': .05, 'sole_error_max': .05})
    # A failed attempt costs 5% of the full selected clip's alive budget,
    # including when adaptive sampling starts partway through the clip.
    failure_termination = RewardTermCfg(func=FailureTerminationPenalty, weight=-.05)
    # Complement measured unloading with a weaker direct swing-cap cost.
    # Per full-swing corner: 7.5% * cap plus 2.5% for any positive cap,
    # in frame-progress units.
    swing_force = RewardTermCfg(func=SwingForcePenalty, weight=-.1,
        params={'clearance_start': .001, 'clearance_full': .005, 'unload_lead_time': 0.,
                'capacity_exponent': 1., 'nonzero_fraction': .25})
    # Penalize physical load during clear whole-foot swing. Linear to zero and
    # unbounded above: neither small loads nor large impacts hit a flat region.
    swing_contact_force = RewardTermCfg(func=SwingContactForcePenalty, weight=-.5,
                                       params={'swing_clearance': .005})
    # Optional controlled FORCE experiment. Zero weight keeps ordinary FORCE
    # unchanged; enable explicitly to value shallow and large missed lifts
    # equally. Full sole-position tracking still requests the complete motion.
    swing_clearance = RewardTermCfg(func=SwingClearancePenalty, weight=0.,
                                   params={'swing_clearance': .005, 'lift_clearance': .005})
    # Strengthen temporal smoothing while retaining the full-swing unloading
    # preference against the combined change and corner-consistency penalties.
    action_change = RewardTermCfg(func=ForceActionChangePenalty, weight=-.15)
    # A maximum flat-foot split costs 2% of frame progress per foot. Reference
    # tilt permits stronger lower-edge caps in support, fading out at liftoff.
    # Disable per foot once both reference and actual lowest corners exceed 5 mm.
    # No action-dependent gate: the first zero must not switch on a new cost.
    foot_cap_consistency = RewardTermCfg(func=FootCapConsistencyPenalty, weight=-.02,
        params={'tilt_height_scale': .02, 'clearance_start': .001, 'clearance_full': .005,
                'lift_clearance': .005})
    # Restore support supervision: a fully grounded reference corner at zero
    # costs 10% of frame progress. Full reference swing has no false-zero cost.
    false_zero = RewardTermCfg(func=FalseZeroPenalty, weight=-.1,
                              params={'clearance_start': .001, 'clearance_full': .005})
    # Only reference corners within 1 mm of the floor count toward support.
    # A one-body-weight capacity shortfall costs 40% of frame progress; excess
    # capacity is free. The target is the QP's current vertical force request.
    support_deficit = RewardTermCfg(func=SupportDeficitPenalty, weight=-.4,
                                   params={'contact_clearance': .001})
    # Track reference-grounded corners' XY velocity, including intended slides.
    # Squared errors saturate at 0.2 m/s; swing and vertical motion are exempt.
    grounded_corner_velocity = RewardTermCfg(func=GroundedCornerVelocityPenalty, weight=-.1,
        params={'velocity_error_scale': .2, 'clearance_start': .001, 'clearance_full': .005})
    # Fixed posture PD is the default; no learned-gain regularization.
    tracking_gain_deviation = RewardTermCfg(func=TrackingGainDeviationPenalty, weight=0.)
    # Huber position costs retain sensitivity beyond the 5 cm transition.
    # A 5 cm error at every corner of one foot costs 10% of frame progress
    # when the other foot is on target. COM and velocity weights stay separate.
    sole_point_tracking = RewardTermCfg(func=SolePointTrackingPenalty, weight=-.4,
                                      params={'error_scale': .05})
    # Increase COM position weight moderately to strengthen balance;
    # keep the global weight and both velocity contributions unchanged.
    com_tracking = RewardTermCfg(func=COMTrackingPenalty, weight=-.25,
        params={'error_scale': .05, 'velocity_error_scale': .2, 'angular_velocity_error_scale': .5,
                'position_weight': .5})


def configure_wbc_force(cfg):
    # 0.05 points per policy step at 50 Hz, shared by all running terms.
    # Expressed per second so changing the timestep preserves the reward rate.
    # Saved in env.yaml and configurable as env.force_reward_rate.
    cfg.force_reward_rate = 2.5
    previous = cfg.actions.wbc_acc
    cfg.actions = WBCForceActionsCfg()
    cfg.actions.wbc_force.record_diagnostics = previous.record_diagnostics
    # MotionOnPolicyRunner discards extras['log']; useful FORCE statistics are
    # accumulated separately. Explicit diagnostic recording still enables it.
    cfg.actions.wbc_force.log_step_diagnostics = False
    cfg.actions.wbc_force.standing_only = previous.standing_only
    # Store exactly one policy interval of ground-filtered normal forces.
    # Nonzero history makes Isaac Lab update these sensors every physics step;
    # rewards run after all substeps and before reset clears the history.
    for side in ('left', 'right'):
        sensor = getattr(cfg.scene, f'{side}_foot_ground_contact')
        sensor.update_period = 0.
        sensor.history_length = cfg.decimation
    # Both networks keep current joints/root and five measured-state frames;
    # future frames contain COM-relative sole-corner positions and velocities.
    # A separate block adds whole-body momentum at the same reference offsets.
    for group in (cfg.observations.policy, cfg.observations.critic):
        # A group-level history would override the individual term lengths.
        group.history_length = None
        group.reference.func = reference_window
        group.reference.params = {'offsets': (0, 1, 3, 5, 10)}
        group.reference.history_length = 0
        group.actual_state = ObservationTermCfg(func=actual_root_joint_state,
                                                history_length=5, flatten_history_dim=True)
        group.reference_momentum = ObservationTermCfg(func=reference_momentum_window,
            params={'offsets': (0, 1, 3, 5, 10)}, history_length=0)
    cfg.observations.policy.actual_state.func = estimated_root_joint_state
    cfg.rewards = WBCForceRewardsCfg()
    # Contact-cap learning prioritizes balance and feasible motion. Limb-height
    # tracking error alone is not a failure; retain the coarse torso guards.
    cfg.terminations.ee_body_pos = None
    cfg.terminations.qp_infeasible = TerminationTermCfg(func=qp_failed, params={'action_name': 'wbc_force'})


@configclass
class T1WBCForceEnvCfg(T1WBCACCEnvCfg):
    # Keep equal clip selection throughout training, including resumed runs.
    force_sampling: ForceSamplingCfg = ForceSamplingCfg(enabled=False, length_weighted_after_iterations=5000)

    def __post_init__(self):
        super().__post_init__()
        configure_wbc_force(self)
        # Restore the December 9 reference-relative torso-height guard.
        self.terminations.anchor_pos.params['threshold'] = .25
        # Keep whole-motion attempts represented when the adaptive sampler
        # concentrates on short suffixes. Other tasks retain their sampler.
        self.commands.motion.start_from_beginning_probability = .2
        self.commands.motion.class_type = WBCForceTrainingMotion
        # End a training attempt before MotionCommand silently resamples the
        # robot at the clip boundary. Adaptive phase starts remain enabled.
        # Clip lengths vary: the inherited fixed-duration timeout can truncate
        # valid references before that boundary. Keep only clip/failure ends.
        self.terminations.time_out = None
        self.terminations.motion_complete = TerminationTermCfg(func=reference_motion_complete, time_out=True)


@configclass
class T1WBCForceRandomizedEnvCfg(T1WBCForceEnvCfg):
    """Baseline physical/reset DR, mild pushes and shared moderate sensor errors."""

    def __post_init__(self):
        super().__post_init__()
        from .domain_randomization import configure_randomization
        configure_randomization(self)


@configclass
class T1WBCForceEnvEvalCfg(T1WBCACCEnvEvalCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_wbc_force(self)


@configclass
class T1WBCForceStandingEnvCfg(T1WBCACCStandingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_wbc_force(self)


@configclass
class T1WBCForceToyStandingEnvCfg(T1WBCForceStandingEnvCfg):
    """Deterministic toes-up reference fixture with fall and QP failure checks."""

    def __post_init__(self):
        super().__post_init__()
        from whole_body_tracking.tasks.tracking.tracking_env_cfg import TerminationsCfg
        self.scene.num_envs = 1
        self.commands.motion.motion_file = 'eval_data/toy_standing/reference.npz'
        self.terminations = TerminationsCfg()
        self.terminations.ee_body_pos = None
        self.terminations.qp_infeasible = TerminationTermCfg(
            func=qp_failed, params={'action_name': 'wbc_force'})
