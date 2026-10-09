"""The GRPO memory measurement grid (Q-004): which backbones, prompt caps and group sizes."""

from __future__ import annotations

from dataclasses import dataclass

from .validation import ConfigError


@dataclass(frozen=True, slots=True)
class MeasurementConfig:
    """The cells of the GRPO memory measurement (D-055).

    Every cell is one short training run on the longest training articles whose T0 prompt fits
    the cap under every backbone's tokenizer: the worst case for memory at that cap. Each cell
    records peak VRAM and seconds per step in its own run directory.

    Attributes:
        backbones: ``model_registry.csv`` names, measured in this order. Required.
        prompt_caps: Prompt lengths in tokens, chat template included. Required; each >= 1.
        group_sizes: Group sizes G, measured in ascending order; a cell that runs out of memory
            skips the larger G for the same backbone and cap. Required; each >= 2.
    """

    backbones: tuple[str, ...]
    prompt_caps: tuple[int, ...]
    group_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        group = "measurement"
        if not self.backbones or any(not isinstance(b, str) or not b for b in self.backbones):
            raise ConfigError(f"{group}.backbones must be a non-empty list of registry names")
        for name, floor in (("prompt_caps", 1), ("group_sizes", 2)):
            values = getattr(self, name)
            if not values or any(type(v) is not int or v < floor for v in values):
                raise ConfigError(f"{group}.{name} must be a non-empty list of integers >= {floor}")
            if len(set(values)) != len(values):
                raise ConfigError(f"{group}.{name} must not repeat a value")
        if tuple(sorted(self.group_sizes)) != self.group_sizes:
            raise ConfigError(f"{group}.group_sizes must be ascending, so an OOM skips larger G")
