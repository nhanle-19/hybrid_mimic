"""Four physical rates and one failure cost; no cap or joint imitation terms."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg
from .reward_terms import (ContactShapeReward, GroundMovementReward, PhysicalBalanceReward,
                           UnwantedLoadPenalty, PhysicalFailurePenalty)


@configclass
class WBCForceRewardsCfg:
    contact_shape = RewardTermCfg(func=ContactShapeReward, weight=3.)
    ground_movement = RewardTermCfg(func=GroundMovementReward, weight=2.)
    balance = RewardTermCfg(func=PhysicalBalanceReward, weight=1.)
    unwanted_load = RewardTermCfg(func=UnwantedLoadPenalty, weight=-1.)
    failure = RewardTermCfg(func=PhysicalFailurePenalty, weight=-2.)
