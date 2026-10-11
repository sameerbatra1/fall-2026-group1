"""What a GRPO reward binds at construction."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .validation import ConfigError, _check_text


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """The reward T5 is trained on with GRPO.

    Attributes:
        name: Registered reward name. ``alignscore`` is the XSum reward (D-048).
        blank_reward: Reward for a blank completion. No metric scores blank text
            (``metrics/base.py``), so the reward assigns this value instead. 0.0 is the bottom of
            AlignScore's [0, 1] range, so GRPO never prefers a blank to a real summary (D-050).
            Safe range: the selected reward's output range, which the reward checks.
    """

    name: str = "alignscore"
    blank_reward: float = 0.0

    def __post_init__(self) -> None:
        _check_text("reward", self, ("name",))
        value = self.blank_reward
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"reward.blank_reward must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ConfigError(f"reward.blank_reward must be finite, got {value!r}")
