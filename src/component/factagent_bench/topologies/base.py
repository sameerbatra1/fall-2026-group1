"""The topology interface: every topology, T0 through T5, returns the same ``TopologyResult``."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

from ..config import TopologyConfig
from ..types import AgentSet, Example, Message, SupportsAct, TokenCost, TopologyResult

__all__ = ["Stage", "StagedTopology", "SupportsStop", "Topology", "TopologyError"]


class TopologyError(ValueError):
    """Raised when a topology lacks a role or setting it needs, or builds an inconsistent result."""


@runtime_checkable
class SupportsStop(SupportsAct, Protocol):
    """An agent whose messages can end a loop: T2's Critic, T4's Verifier."""

    def is_stop(self, message: Message) -> bool:
        """Whether ``message`` is the stop signal."""
        ...


class Topology(ABC):
    """Base for every topology.

    Args:
        cfg: What the topology binds once.
    """

    #: Roles this topology calls; the runner builds exactly these.
    ROLES: ClassVar[tuple[str, ...]]
    #: For a topology whose roles run on different backbones (``topology.role_backbones``), the
    #: role whose backbone the run is named and selected by; None for every other topology.
    NAMING_ROLE: ClassVar[str | None] = None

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

    def _assemble(
        self,
        output_message: Message,
        trace: tuple[Message, ...],
        n_rounds: int,
        converged: bool,
        started: float,
    ) -> TopologyResult:
        """Build the result, so timing, cost and the output's finish reason are computed once.

        Args:
            output_message: The message whose text is the output.
            trace: Every message produced, oldest first.
            n_rounds: Rounds actually executed.
            converged: Whether the loop stopped on its own signal rather than its cap.
            started: ``time.perf_counter()`` read before the first model call.

        Returns:
            The result, with wall-clock time measured up to now and token cost summed over every
            message in ``trace``.

        Raises:
            TopologyError: If ``output_message`` is not in ``trace``.
        """
        if output_message not in trace:
            raise TopologyError(f"topology {self._name!r}: the output message is not in the trace")
        return TopologyResult(
            output=output_message.content,
            token_cost=sum((message.token_cost for message in trace), start=TokenCost.zero()),
            wall_clock_s=time.perf_counter() - started,
            n_rounds=n_rounds,
            converged=converged,
            trace=trace,
            finish_reason=output_message.finish_reason,
        )


@dataclass(frozen=True, slots=True)
class Stage:
    """One step of a staged topology: one role's calls in one round, for every example.

    Attributes:
        role: The role that acts in this stage.
        round_index: The round the stage belongs to.
    """

    role: str
    round_index: int


class StagedTopology(Topology):
    """A topology run as a fixed sequence of stages, each one role acting on every example.

    The runner can then serve one backbone at a time: it loads the backbone of a stage's role,
    runs that stage for every example, and moves on (T3, D-174). ``run`` runs every stage for
    one example, so the same topology also runs example by example. The output does not depend
    on which way it ran, since each step sees only that example's trace so far.

    Wall-clock time is the sum of the latencies of the model calls in the trace, the same
    quantity under both ways of running; time spent loading models is not counted.
    """

    @abstractmethod
    def stages(self) -> Sequence[Stage]:
        """Every stage, in the order it must run."""

    @abstractmethod
    def step(
        self, stage: Stage, example: Example, trace: Sequence[Message], agent: SupportsAct
    ) -> list[Message]:
        """Run one stage for one example.

        Args:
            stage: The stage to run.
            example: The item under work.
            trace: Every message produced for this example so far, oldest first.
            agent: The agent filling ``stage.role``.

        Returns:
            The new messages, possibly none, to append to the trace.
        """

    @abstractmethod
    def finish(self, example: Example, trace: Sequence[Message]) -> TopologyResult:
        """Build the result once every stage has run for ``example``."""

    def summary_fields(self, results: Sequence[TopologyResult]) -> dict[str, Any]:
        """Run-level counts this topology adds to ``summary.json``; none by default."""
        return {}

    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Run every stage for one example, in order.

        Raises:
            TopologyError: If a needed role is missing.
            ServingError: If a model call fails.
        """
        self._require_roles(agents)
        trace: list[Message] = []
        for stage in self.stages():
            trace += self.step(stage, example, tuple(trace), agents[stage.role])
        return self.finish(example, tuple(trace))

    def _assemble_from_latencies(
        self, output_message: Message, trace: tuple[Message, ...], n_rounds: int, converged: bool
    ) -> TopologyResult:
        """Like ``_assemble``, with wall-clock time summed over the trace's call latencies."""
        if output_message not in trace:
            raise TopologyError(f"topology {self._name!r}: the output message is not in the trace")
        return TopologyResult(
            output=output_message.content,
            token_cost=sum((message.token_cost for message in trace), start=TokenCost.zero()),
            wall_clock_s=sum(message.latency_s for message in trace),
            n_rounds=n_rounds,
            converged=converged,
            trace=trace,
            finish_reason=output_message.finish_reason,
        )
