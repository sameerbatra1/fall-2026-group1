"""T2: Critique-Revise. Generator drafts; Critic scrutinizes it with the shared NLI tool;
Generator revises using the critique. Fixed at two summary iterations for now (D-043)."""

from __future__ import annotations

import time
from typing import ClassVar

from ..registry import TOPOLOGIES
from ..types import AgentSet, AgentState, Example, Message, TokenCost, TopologyResult
from .base import Topology

__all__ = ["CritiqueRevise"]


@TOPOLOGIES.register("t2_critique_revise")
class CritiqueRevise(Topology):
    """Generator drafts, Critic critiques it, Generator revises using the critique.

    ``MAX_ITERATIONS`` counts Generator summaries: the draft is iteration 1, and a
    critique-then-revise pair is inserted before every iteration after that. Fixed at 2 for now
    (D-043) -- a one-line change to raise later -- and there is no convergence check.
    """

    ROLES = ("generator", "critic")
    MAX_ITERATIONS: ClassVar[int] = 2

    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Draft, then alternate critique and revision until ``MAX_ITERATIONS`` is reached.

        Args:
            example: The item under work.
            agents: Must hold ``generator`` and ``critic``.

        Returns:
            The final revision's text, total token cost and wall-clock time across every call,
            and the full draft/critique/revision trace.

        Raises:
            TopologyError: If a needed role is missing.
            ServingError: If a model call fails.
        """
        self._require_roles(agents)
        generator, critic = agents["generator"], agents["critic"]
        started = time.perf_counter()
        trace: list[Message] = [
            generator.act(AgentState(example=example, history=(), round_index=0))
        ]
        round_index = 1
        for _ in range(self.MAX_ITERATIONS - 1):
            trace.append(
                critic.act(
                    AgentState(example=example, history=tuple(trace), round_index=round_index)
                )
            )
            round_index += 1
            trace.append(
                generator.act(
                    AgentState(example=example, history=tuple(trace), round_index=round_index)
                )
            )
            round_index += 1
        elapsed = time.perf_counter() - started
        return TopologyResult(
            output=trace[-1].content,
            token_cost=sum((message.token_cost for message in trace), start=TokenCost.zero()),
            wall_clock_s=elapsed,
            n_rounds=len(trace),
            converged=True,
            trace=tuple(trace),
        )
