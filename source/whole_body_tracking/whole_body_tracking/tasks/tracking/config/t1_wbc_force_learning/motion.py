"""Paired nominal resets for simulator-generated search supervision."""
import torch
from ..t1_wbc_force2.motion import WBCForceTrainingMotion


class WBCForceSearchMotion(WBCForceTrainingMotion):
    def set_search_frames(self, frames):
        frames = frames.to(device=self.device, dtype=torch.long)
        if frames.shape != self.time_steps.shape or bool(((frames < 0) | (frames >= self.motion.time_step_total)).any()):
            raise ValueError('Search reset frames must match the vector environment and motion library')
        self._search_frames = frames.clone()

    def _adaptive_sampling(self, env_ids):
        frames = getattr(self, '_search_frames', None)
        if frames is None:
            return super()._adaptive_sampling(env_ids)
        self.time_steps[env_ids] = frames[env_ids]
