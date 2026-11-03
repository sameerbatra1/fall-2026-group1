"""T2: Critique-Revise. Generator drafts; Critic scrutinizes the draft, with the shared NLI tool or
without it (D-049); Generator revises from the critique. The loop ends as soon as the Critic finds
no factual problems, or after ``topology.max_rounds`` revisions."""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

from ..config import TopologyConfig
from ..registry import TOPOLOGIES
from ..types import AgentSet, AgentState, Example, Message, SupportsAct, TopologyResult
from .base import Topology, TopologyError

__all__ = ["CritiqueRevise", "CritiqueReviseNoNLI"]


@runtime_checkable
class _SupportsStop(SupportsAct, Protocol):
    """An agent whose messages can end the loop: T2's Critic."""

    def is_stop(self, message: Message) -> bool:
        """Whether ``message`` is the stop signal."""
        ...


@TOPOLOGIES.register("t2_critique_revise")
class CritiqueRevise(Topology):
    """Generator drafts, then Critic and Generator alternate critique and revision.

    The Critic checks the latest summary against the article. If its reply opens with the
    no-problems phrase (``Critic.is_stop``), that summary is the output and the run has converged.
    Otherwise
    the Generator rewrites the summary from the article, that summary and the critique. After
    ``max_rounds`` revisions the last one is the output without a further critique, and the run
    has not converged. A run makes at most ``2 * max_rounds + 1`` model calls.

    A summary and the critique on it share one ``round_index``, starting at 0 for the draft.
    ``n_rounds`` is the number of summaries written, from 1 to ``max_rounds + 1``.

    ``ROLES`` names the two registry entries this topology builds, in (generator, critic)
    order; ``CritiqueReviseNoNLI`` overrides it to swap in the no-tool Critic and inherits this
    ``run`` unchanged (D-049).

    Args:
        cfg: Must set ``max_rounds`` (``src/configs/topology/<name>.yaml``).

    Raises:
        TopologyError: If ``max_rounds`` is unset.
    """

    ROLES = ("generator", "critic")

    def __init__(self, cfg: TopologyConfig) -> None:
        super().__init__(cfg)
        if cfg.max_rounds is None:
            raise TopologyError(f"topology {self._name!r} needs topology.max_rounds")
        self._max_rounds = cfg.max_rounds

    def run(self, example: Example, agents: AgentSet) -> TopologyResult:
        """Draft, then alternate critique and revision until the Critic stops or the budget ends.

        Args:
            example: The item under work.
            agents: Must hold every role in ``self.ROLES``; the critic must offer ``is_stop``.

        Returns:
            The final summary, total token cost and wall-clock time across every call, and the
            full draft/critique/revision trace.

        Raises:
            TopologyError: If a needed role is missing or the critic cannot signal a stop.
            ServingError: If a model call fails.
        """
        self._require_roles(agents)
        generator_role, critic_role = self.ROLES
        generator, critic = agents[generator_role], agents[critic_role]
        if not isinstance(critic, _SupportsStop):
            raise TopologyError(f"topology {self._name!r} needs a {critic_role} role with is_stop")
        started = time.perf_counter()
        summary = generator.act(AgentState(example=example, history=(), round_index=0))
        trace: list[Message] = [summary]
        converged = False
        for round_index in range(self._max_rounds):
            critique = critic.act(
                AgentState(example=example, history=tuple(trace), round_index=round_index)
            )
            trace.append(critique)
            if critic.is_stop(critique):
                converged = True
                break
            summary = generator.act(
                AgentState(example=example, history=tuple(trace), round_index=round_index + 1)
            )
            trace.append(summary)
        return self._assemble(summary, tuple(trace), summary.round_index + 1, converged, started)


@TOPOLOGIES.register("t2_critique_revise_no_nli")
class CritiqueReviseNoNLI(CritiqueRevise):
    """``CritiqueRevise`` with the Critic's NLI tool access removed (D-049).

    The Critic reads the article and the draft itself and critiques from context, with no
    deterministic checker's findings spliced into its prompt. The loop, its stop rule and its
    round budget are identical to ``CritiqueRevise``, whose ``run`` this inherits unchanged.
    """

    ROLES = ("generator", "critic_no_nli")
