"""What agent roles and topologies bind at construction."""

from __future__ import annotations

from dataclasses import dataclass

from .validation import ConfigError


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """What one agent role binds at construction.

    Built by the benchmark runner from a resolved ``ExperimentConfig`` rather than read from YAML:
    each value is already decided elsewhere, and repeating it in a file would let the two drift.

    Attributes:
        dataset: Registered dataset name. Selects the role's prompt template (D-016).
        seed: Per-request sampling seed sent with every model call; the run's seed (D-003).
    """

    dataset: str
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ConfigError("agent dataset must be a non-empty string")
        if type(self.seed) is not int or self.seed < 0:
            raise ConfigError(f"agent seed must be a non-negative integer, got {self.seed!r}")


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    """What a topology binds at construction.

    Attributes:
        name: Registered topology name, as selected by ``--topology``. Round budgets and early
            stopping join this group with the first multi-round topology.
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("topology name must be a non-empty string")
