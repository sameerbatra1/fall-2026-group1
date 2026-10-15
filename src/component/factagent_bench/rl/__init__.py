"""RL for T5: GRPO rewards (AGENTS.md §4.6). Training and KL monitoring arrive with the trainer.

Importing this package registers every reward it holds. A reward receives a metric its caller
built, so importing loads no models and downloads nothing.
"""

from .alignscore import AlignScoreReward
from .base import MetricReward, Reward, RewardError, as_trl_reward, completion_text

__all__ = [
    "AlignScoreReward",
    "MetricReward",
    "Reward",
    "RewardError",
    "as_trl_reward",
    "completion_text",
]
