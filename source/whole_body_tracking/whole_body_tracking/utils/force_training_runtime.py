# Manager operations adapted from Isaac Lab, Copyright (c) 2022-2026,
# The Isaac Lab Project Developers. SPDX-License-Identifier: BSD-3-Clause
"""Skip legacy episode telemetry discarded by MotionOnPolicyRunner.

Only the headless FORCE training entry point installs these methods. Reward
terms keep their own ForceMetrics, and every stateful term still resets. GUI,
recorders, explicit diagnostics, evaluation and other task managers retain the
standard Isaac Lab methods and their diagnostic buffers.
"""
from types import MethodType


def _compute_rewards(self, dt):
    self._reward_buf[:] = 0.0
    for term_cfg in self._term_cfgs:
        if term_cfg.weight == 0.0:
            continue
        # Preserve Isaac Lab's term order and floating-point multiplication order.
        value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
        self._reward_buf += value
    return self._reward_buf


def _reset_terms(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    for term_cfg in self._class_term_cfgs:
        term_cfg.func.reset(env_ids=ids)
    return {}


def disable_unused_force_episode_logs(env):
    """Install only for standard managers whose legacy logs FORCE discards."""
    action_cfg = getattr(getattr(env.cfg, 'actions', None), 'wbc_force', None)
    if (action_cfg is None or action_cfg.record_diagnostics or getattr(action_cfg, 'log_step_diagnostics', True)
            or not hasattr(env, '_wbc_force_metrics') or env.sim.has_gui()
            or env.recorder_manager.active_terms):
        return False
    from isaaclab.managers import RewardManager, TerminationManager

    reward, termination = env.reward_manager, env.termination_manager
    # Custom manager implementations may have additional compute/reset duties.
    if type(reward) is not RewardManager or type(termination) is not TerminationManager:
        return False
    reward.compute = MethodType(_compute_rewards, reward)
    reward.reset = MethodType(_reset_terms, reward)
    termination.reset = MethodType(_reset_terms, termination)
    return True


def _compute_policy_observations(self, update_history=False):
    self._obs_buffer = {'policy': self.compute_group('policy', update_history=update_history)}
    return self._obs_buffer


def disable_unused_search_critic(env):
    """Search has no critic. Preserve its saved layout, but skip its runtime work.

    The native runner captures checkpoint dimensions before installing this.
    Evaluation, GUI/recorders and custom observation managers retain all groups.
    """
    if getattr(env.cfg, 'force_learning_method', None) != 'search_distill':
        return False
    action = env.cfg.actions.wbc_force
    if action.record_diagnostics or env.sim.has_gui() or env.recorder_manager.active_terms:
        return False
    from isaaclab.managers import ObservationManager
    manager = env.observation_manager
    if type(manager) is not ObservationManager or set(manager.active_terms) != {'policy', 'critic'}:
        return False
    manager.compute = MethodType(_compute_policy_observations, manager)
    return True
