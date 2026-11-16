"""T4: Planner-Executor-Verifier (proposal §5, Week 9). The Planner writes a plan for the source;
the Executor drafts from it; the Verifier checks the draft's claims against the source, and the
Executor revises from its findings until the Verifier passes a draft or the round budget ends.

T4 runs in stages, one role at a time over every example, as T3 does (D-174), so the runner can
serve the roles on different backbones one at a time. The loop's early stop is kept inside the fixed
stage list: once the Verifier passes an example's draft, every later stage is a no-op for it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from ..config import TopologyConfig
from ..registry import TOPOLOGIES
from ..types import AgentState, Example, Message, SupportsAct, TokenCost, TopologyResult
from .base import Stage, StagedTopology, SupportsStop, TopologyError

__all__ = ["PASS_ROLE", "HeterogeneousPlannerExecutorVerifier", "PlannerExecutorVerifier"]

#: Role of the zero-cost trace entry that records the Verifier passing a draft; no model call
#: produced it. Every later stage reads it to skip the example.
PASS_ROLE = "verifier_pass"
_PLANNER, _EXECUTOR, _VERIFIER = "planner", "executor", "verifier"


@TOPOLOGIES.register("t4_pev")
class PlannerExecutorVerifier(StagedTopology):
    """Plan once, draft from the plan, then alternate verification and revision.

    Round 0: the Planner writes the plan and the Executor the first draft. In round ``r`` the
    Verifier checks draft ``r``; if it passes (``Verifier.is_stop``), that draft is the output and
    the run has converged. Otherwise the Executor writes draft ``r + 1`` from the trace so far.
    After ``max_rounds`` revisions the last draft is the output without a further check, and the
    run has not converged -- the same budget rule as T2.

    Stages: ``planner`` and ``executor`` in round 0, then ``verifier`` in round ``r`` and
    ``executor`` in round ``r + 1`` for each ``r < max_rounds``. A run makes at most
    ``2 * max_rounds + 2`` model calls. ``n_rounds`` is the number of drafts written, from 1 to
    ``max_rounds + 1``.

    Args:
        cfg: Must set ``max_rounds`` (``src/configs/topology/t4_pev.yaml``).

    Raises:
        TopologyError: If ``max_rounds`` is unset.
    """

    ROLES = (_PLANNER, _EXECUTOR, _VERIFIER)
    #: The role whose backbone names the run when roles run on different backbones: the
    #: Executor writes the output.
    NAMING_ROLE: ClassVar[str | None] = _EXECUTOR

    def __init__(self, cfg: TopologyConfig) -> None:
        super().__init__(cfg)
        if cfg.max_rounds is None:
            raise TopologyError(f"topology {self._name!r} needs topology.max_rounds")
        self._max_rounds = cfg.max_rounds

    def stages(self) -> tuple[Stage, ...]:
        """Plan and first draft, then a check and a revision per round."""
        loop = tuple(
            stage
            for round_index in range(self._max_rounds)
            for stage in (Stage(_VERIFIER, round_index), Stage(_EXECUTOR, round_index + 1))
        )
        return (Stage(_PLANNER, 0), Stage(_EXECUTOR, 0), *loop)

    def step(
        self, stage: Stage, example: Example, trace: Sequence[Message], agent: SupportsAct
    ) -> list[Message]:
        """The plan, a draft, or the Verifier's report and, on a pass, the pass record.

        Raises:
            TopologyError: If the Verifier cannot signal a pass, or the stage is unknown.
            ServingError: If a model call fails.
        """
        if stage.role not in self.ROLES:
            raise TopologyError(f"topology {self._name!r} has no stage for role {stage.role!r}")
        if _passed(trace):
            return []
        # The roles send their papers' prompts as given, with no persona line (as T3, D-174).
        state = AgentState(
            example=example,
            history=tuple(trace),
            round_index=stage.round_index,
            include_role_preface=False,
        )
        if stage.role != _VERIFIER:
            return [agent.act(state)]
        if not isinstance(agent, SupportsStop):
            raise TopologyError(f"topology {self._name!r} needs a {_VERIFIER} role with is_stop")
        report = agent.act(state)
        if not agent.is_stop(report):
            return [report]
        record = Message(PASS_ROLE, "verified", stage.round_index, TokenCost.zero(), 0.0, None)
        return [report, record]

    def summary_fields(self, results: Sequence[TopologyResult]) -> dict[str, Any]:
        """How many outputs the Verifier passed, and in which round, for ``summary.json``.

        ``verified``: outputs whose draft passed. ``verified_by_round``: of those, how many passed
        in round 0, 1, ... ``max_rounds - 1``. The rest reached the budget unverified.
        """
        by_round = [0] * self._max_rounds
        for result in results:
            for message in result.trace:
                if message.role == PASS_ROLE:
                    by_round[message.round_index] += 1
        return {"verified": sum(by_round), "verified_by_round": by_round}

    def finish(self, example: Example, trace: Sequence[Message]) -> TopologyResult:
        """The last draft, with every call's cost and latency summed.

        Raises:
            TopologyError: If the trace has no plan or no draft, or ends before the Verifier
                passed a draft or the budget was used up.
        """
        drafts = [m for m in trace if m.role == _EXECUTOR]
        if not any(m.role == _PLANNER for m in trace) or not drafts:
            raise TopologyError(f"topology {self._name!r}: no plan or no draft in the trace")
        converged = _passed(trace)
        if not converged and drafts[-1].round_index != self._max_rounds:
            raise TopologyError(f"topology {self._name!r}: the loop has not finished")
        return self._assemble_from_latencies(drafts[-1], tuple(trace), len(drafts), converged)


@TOPOLOGIES.register("t4_pev_hetero")
class HeterogeneousPlannerExecutorVerifier(PlannerExecutorVerifier):
    """T4 with each role on its own backbone, as one fixed assignment (D-224, D-225).

    The loop, prompts and budget are T4's; only the backbones differ. The runner serves the
    roles one backbone at a time, stage by stage (D-174), and names the run by the Executor's
    backbone. Registered under its own name so heterogeneous runs are never mixed up with the
    homogeneous ``t4_pev`` runs.

    Args:
        cfg: Must set ``max_rounds`` and ``role_backbones``
            (``src/configs/topology/t4_pev_hetero.yaml``, D-224, D-225).

    Raises:
        TopologyError: If ``max_rounds`` or ``role_backbones`` is unset, or two roles share a
            backbone: the three roles always run on three different models (D-225).
    """

    def __init__(self, cfg: TopologyConfig) -> None:
        super().__init__(cfg)
        backbones = cfg.backbone_by_role()
        if not backbones:
            raise TopologyError(f"topology {self._name!r} needs topology.role_backbones (D-224)")
        if len(set(backbones.values())) != len(backbones):
            raise TopologyError(
                f"topology {self._name!r} needs every role on a different backbone (D-225), got "
                f"{backbones}; for one backbone use t4_pev"
            )


def _passed(trace: Sequence[Message]) -> bool:
    """Whether the Verifier has passed a draft in this trace."""
    return any(m.role == PASS_ROLE for m in trace)
