"""Compact FORCE2 training curves and one W&B scalar batch per iteration."""
from torch.utils.tensorboard import SummaryWriter
from rsl_rl.utils.wandb_utils import WandbSummaryWriter
import wandb


FORCE2_METRICS = {
    'Physical/contact_reward_per_step': 'Rewards/contact_shape',
    'Physical/movement_reward_per_step': 'Rewards/ground_movement',
    'Physical/balance_reward_per_step': 'Rewards/balance',
    'Physical/load_reward_per_step': 'Rewards/unwanted_load',
    'Physical/failure_reward_per_step': 'Rewards/failure',
    'Physical/full_motion_completion_percent': 'Tracking/full_motion_completion_percent',
    'Physical/full_motion_attempts': 'Tracking/full_motion_attempts',
    'Physical/failures': 'Tracking/failures',
    'Physical/qp_failures': 'Policy/qp_failures',
    'Sampling/length_weighted': 'Train/length_weighted_sampling',
}
for side in ('left', 'right'):
    for metric in ('swing_lift_percent', 'swing_present_percent', 'swing_load_bw'):
        FORCE2_METRICS[f'Physical/{side}_{metric}'] = f'Tracking/{side}_{metric}'


def compact_force2_metrics(values):
    return {target: values['WBCForce/'+source] for source, target in FORCE2_METRICS.items()
            if 'WBCForce/'+source in values}


class BatchedWandbSummaryWriter(WandbSummaryWriter):
    """Keep TensorBoard scalars while batching W&B calls for the same step."""
    def __init__(self, *args, **kwargs):
        self._scalar_batch = {}
        self._scalar_step = None
        super().__init__(*args, **kwargs)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        if self._scalar_batch and global_step != self._scalar_step:
            self.flush_scalars()
        SummaryWriter.add_scalar(self, tag, scalar_value, global_step, walltime, new_style)
        self._scalar_step = global_step
        self._scalar_batch[self._map_path(tag)] = scalar_value

    def flush_scalars(self):
        if self._scalar_batch:
            wandb.log(self._scalar_batch, step=self._scalar_step, commit=True)
            self._scalar_batch = {}

    def flush(self):
        self.flush_scalars()
        super().flush()

    def close(self):
        self.flush_scalars()
        super().close()

    def stop(self):
        self.flush_scalars()
        super().stop()
