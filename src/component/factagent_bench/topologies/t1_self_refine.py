"""T1: Self-Refine. The Generator writes once, then checks its own output against the article
and revises it for factual consistency in one fixed second call (D-042)."""

from __future__ import annotations

import time

from ..registry import TOPOLOGIES
from ..types import AgentSet, AgentState, Example, TopologyResult
from .base import Topology

__all__ = ["SelfRefine"]


@TOPOLOGIES.register("t1_self_refine")
class SelfRefine(Topology):
    """Generator drafts, then self-checks and revises once against the article.

    Fixed at two rounds; there is no convergence check (D-042). ``n_rounds`` is always 2 and
    ``converged`` is always True, since the loop is not iterated to a stopping condition.
    """

    ROLES = ("generator",)

    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Ask the Generator to draft, then to self-check and revise its own draft.

        Args:
            example: The item under work.
            agents: Must hold ``generator``.

        Returns:
            The revised text, total token cost and wall-clock time across both calls, and a
            trace of the draft followed by the revision.

        Raises:
            TopologyError: If there is no Generator.
            ServingError: If a model call fails.
        """
        self._require_roles(agents)
        generator = agents["generator"]
        started = time.perf_counter()
        draft = generator.act(AgentState(example=example, history=(), round_index=0))
        revised = generator.act(AgentState(example=example, history=(draft,), round_index=1))
        elapsed = time.perf_counter() - started
        return TopologyResult(
            output=revised.content,
            token_cost=draft.token_cost + revised.token_cost,
            wall_clock_s=elapsed,
            n_rounds=2,
            converged=True,
            trace=(draft, revised),
        )
