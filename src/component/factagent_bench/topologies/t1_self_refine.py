"""T1: Self-Refine (Madaan et al. 2023). One model drafts, gives feedback on its own summary,
and rewrites it using that feedback, until the feedback finds nothing or the cap is hit (D-051)."""

from __future__ import annotations

import time

from ..agents.self_refine import FEEDBACK_ROLE, is_no_feedback
from ..config import TopologyConfig
from ..registry import TOPOLOGIES
from ..types import AgentSet, AgentState, Example, Message, TokenCost, TopologyResult
from .base import Topology, TopologyError

__all__ = ["SelfRefine"]


@TOPOLOGIES.register("t1_self_refine")
class SelfRefine(Topology):
    """Draft, then feedback and refine in rounds until the feedback is NONE or the cap is hit.

    The draft is the Generator's T0 call, unchanged (D-016), so it is the T0 baseline. One round
    is one feedback call plus, unless that feedback is NONE, one refine call; the loop stops
    after ``max_rounds`` refines without a final feedback call, so a cap of 4 means at most 9
    model calls. The three roles share one backbone: this is self-refinement, not critique.

    ``converged`` is True only when the loop stopped on NONE. ``n_rounds`` counts the feedback
    calls made, including the round that ended on NONE, so it lies in 1 to ``max_rounds``.

    Args:
        cfg: Must set ``max_rounds`` (``topology.max_rounds`` in ``base.yaml``).

    Raises:
        TopologyError: If ``max_rounds`` is unset.
    """

    ROLES = ("generator", FEEDBACK_ROLE, "refiner")

    def __init__(self, cfg: TopologyConfig) -> None:
        super().__init__(cfg)
        if cfg.max_rounds is None:
            raise TopologyError(f"topology {self._name!r} needs topology.max_rounds (D-051)")
        self._max_rounds = cfg.max_rounds

    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Draft, then alternate feedback and refine until NONE or ``max_rounds`` refines.

        Args:
            example: The item under work.
            agents: Must hold ``generator``, ``feedback`` and ``refiner``.

        Returns:
            The latest summary, total token cost and wall-clock time across every call, and the
            full trace: draft, then each round's feedback and rewrite.

        Raises:
            TopologyError: If a needed role is missing.
            ServingError: If a model call fails.
        """
        self._require_roles(agents)
        started = time.perf_counter()
        trace: list[Message] = [
            agents["generator"].act(AgentState(example=example, history=(), round_index=0))
        ]
        summary = trace[0]
        converged = False
        n_rounds = 0
        for round_index in range(1, self._max_rounds + 1):
            n_rounds = round_index
            feedback = agents[FEEDBACK_ROLE].act(
                AgentState(example=example, history=tuple(trace), round_index=round_index)
            )
            trace.append(feedback)
            if is_no_feedback(feedback.content):
                converged = True
                break
            summary = agents["refiner"].act(
                AgentState(example=example, history=tuple(trace), round_index=round_index)
            )
            trace.append(summary)
        elapsed = time.perf_counter() - started
        return TopologyResult(
            output=summary.content,
            token_cost=sum((message.token_cost for message in trace), start=TokenCost.zero()),
            wall_clock_s=elapsed,
            n_rounds=n_rounds,
            converged=converged,
            trace=tuple(trace),
        )
