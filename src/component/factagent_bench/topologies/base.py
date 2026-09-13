"""The topology interface: every topology, T0 through T5, returns the same ``TopologyResult``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..config import TopologyConfig
from ..types import AgentSet, Example, TopologyResult

__all__ = ["Topology", "TopologyError"]


class TopologyError(ValueError):
    """Raised when a topology is given an agent set that lacks a role it needs."""


class Topology(ABC):
    """Base for every topology.

    Args:
        cfg: What the topology binds once.
    """

    #: Roles this topology calls; the runner builds exactly these.
    ROLES: ClassVar[tuple[str, ...]]

    def __init__(self, cfg: TopologyConfig) -> None:
        self._name = cfg.name

    @abstractmethod
    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Produce the final output for one example.

        Args:
            example: The item under work.
            agents: Role name mapped to the agent filling it.

        Returns:
            The output with total token cost, wall-clock time, rounds, convergence and trace.

        Raises:
            TopologyError: If a needed role is missing.
            ServingError: If a model call fails.
        """

    def _require_roles(self, agents: AgentSet) -> None:
        missing = [role for role in self.ROLES if role not in agents]
        if missing:
            raise TopologyError(f"topology {self._name!r} needs roles {missing}")
