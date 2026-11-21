"""T3: Debate (Du et al. 2024). Two debaters, each on its own backbone, write summaries and update
them after reading each other's; a judge on a third backbone picks the final summary (D-174).

T3 runs in stages, one role at a time over every example, so the runner can serve one backbone
at a time exactly as T0-T2 are served (D-174)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Protocol, runtime_checkable

from ..config import TopologyConfig
from ..registry import TOPOLOGIES
from ..types import (
    AgentState,
    Example,
    Message,
    SupportsAct,
    TokenCost,
    TopologyResult,
)
from .base import Stage, StagedTopology, TopologyError

__all__ = ["DECISION_ROLE", "Debate", "HomogeneousDebate"]

#: Role of the zero-cost trace entry that records which summary was chosen, and why.
DECISION_ROLE = "judge_decision"
_DEBATERS = ("debater_a", "debater_b")
#: How a judged output can be chosen (D-178), as recorded in the decision message.
_DECIDED_BY = ("verdict", "comparison", "coin_flip")


@runtime_checkable
class _SupportsVerdict(SupportsAct, Protocol):
    """A judge whose replies can be read as verdicts and that can break ties."""

    def verdict(self, message: Message) -> bool | None:
        """Faithful (True), unfaithful (False) or unreadable (None)."""
        ...

    def compare(
        self, example: Example, first: Message, second: Message, round_index: int
    ) -> Message:
        """Which of two summaries is more faithful, with a reason; ``first`` is shown as A."""
        ...

    def choice(self, message: Message) -> int | None:
        """0 for the summary shown first, 1 for second, None if the reply names neither."""
        ...

    def tie_break(self, example: Example, n_options: int, purpose: str = "") -> int:
        """A seeded choice in ``range(n_options)``."""
        ...


@TOPOLOGIES.register("t3_debate")
class Debate(StagedTopology):
    """Simultaneous-talk debate between two agents, then a per-summary judge (D-174).

    Round 0: both debaters write a summary with T0's prompt. Rounds 1 to ``max_rounds``: both
    update their summary after reading the other's latest one. A debater sees only earlier rounds,
    never the other's summary from the same round, so speaking order cannot matter (Du et al.
    2024, §2.1; ChatEval §2). There is no early stop.

    After the last round, if the two summaries are identical up to whitespace the debate
    ``converged`` and the first is the output, with no judge call. Otherwise the judge rates each
    summary on its own; the one rated faithful is the output. When both or neither are (or a reply
    cannot be read), the judge compares the two directly, shown in a seeded order, and says which
    is more faithful and why (D-178); only if that reply names neither does a seeded coin flip
    decide. A zero-cost ``judge_decision`` message records the choice, the verdicts and how it
    was made.

    Stages: ``debater_a`` and ``debater_b`` for each round, then ``judge``. ``n_rounds`` is
    ``max_rounds + 1``. A run makes ``2 * (max_rounds + 1)`` debater calls plus two judge calls,
    and a third on a tie, unless the debate converged.

    Args:
        cfg: Must set ``max_rounds`` and ``role_backbones``
            (``src/configs/topology/t3_debate.yaml``, D-174).

    Raises:
        TopologyError: If ``max_rounds`` or ``role_backbones`` is unset.
    """

    ROLES = (*_DEBATERS, "judge")
    #: The role whose backbone names the run: a T3 run is selected by its judge's backbone.
    NAMING_ROLE: ClassVar[str | None] = "judge"

    def __init__(self, cfg: TopologyConfig) -> None:
        super().__init__(cfg)
        if cfg.max_rounds is None:
            raise TopologyError(f"topology {self._name!r} needs topology.max_rounds (D-174)")
        self._check_backbones(cfg)
        self._max_rounds = cfg.max_rounds

    def _check_backbones(self, cfg: TopologyConfig) -> None:
        """Heterogeneous T3 needs every role assigned a backbone (D-174)."""
        if not cfg.role_backbones:
            raise TopologyError(f"topology {self._name!r} needs topology.role_backbones (D-174)")

    def stages(self) -> tuple[Stage, ...]:
        """Both debaters in each round, then the judge."""
        debate = tuple(
            Stage(role, round_index)
            for round_index in range(self._max_rounds + 1)
            for role in _DEBATERS
        )
        return (*debate, Stage("judge", self._max_rounds))

    def step(
        self, stage: Stage, example: Example, trace: Sequence[Message], agent: SupportsAct
    ) -> list[Message]:
        """One debater's summary for this round, or the judge's replies and decision.

        Raises:
            TopologyError: If the judge cannot give verdicts, or the stage is unknown.
            ServingError: If a model call fails.
        """
        if stage.role in _DEBATERS:
            # Simultaneous talk: earlier rounds only.
            earlier = tuple(m for m in trace if m.round_index < stage.round_index)
            return [agent.act(self._state(example, earlier, stage.round_index))]
        if stage.role != "judge":
            raise TopologyError(f"topology {self._name!r} has no stage for role {stage.role!r}")
        if not isinstance(agent, _SupportsVerdict):
            raise TopologyError(f"topology {self._name!r} needs a judge with verdict and tie_break")
        finals = self._finals(trace)
        if _same(finals[0].content, finals[1].content):
            return []
        replies, verdicts = [], []
        for summary in finals:
            reply = agent.act(self._state(example, (summary,), stage.round_index))
            replies.append(reply)
            verdicts.append(agent.verdict(reply))
        faithful = [i for i, verdict in enumerate(verdicts) if verdict is True]
        if len(faithful) == 1:
            index, how = faithful[0], "verdict"
        else:
            # D-178: a tie goes to a direct comparison, in a seeded order against position bias.
            order = (1, 0) if agent.tie_break(example, 2, "order") else (0, 1)
            comparison = agent.compare(
                example, finals[order[0]], finals[order[1]], stage.round_index
            )
            replies.append(comparison)
            picked = agent.choice(comparison)
            if picked is None:
                index, how = agent.tie_break(example, 2, "coin_flip"), "coin_flip"
            else:
                index, how = order[picked], "comparison"
        return [*replies, _decision(finals[index].role, verdicts, how, stage.round_index)]

    def summary_fields(self, results: Sequence[TopologyResult]) -> dict[str, int]:
        """How each output was chosen, counted over the run, for ``summary.json`` (D-178).

        ``decided_by_verdict``: exactly one summary judged faithful. ``decided_by_comparison``:
        a tie settled by the judge's comparison. ``decided_by_coin_flip``: the comparison reply
        named neither summary. ``converged``: identical finals, no judge call.
        """
        counts = {f"decided_by_{how}": 0 for how in _DECIDED_BY}
        counts["converged"] = 0
        for result in results:
            decisions = [m for m in result.trace if m.role == DECISION_ROLE]
            if not decisions:
                counts["converged"] += 1
                continue
            how = decisions[-1].content.rsplit("decided_by=", 1)[1]
            counts[f"decided_by_{how}"] += 1
        return counts

    def finish(self, example: Example, trace: Sequence[Message]) -> TopologyResult:
        """The chosen final summary, with every call's cost and latency summed."""
        finals = self._finals(trace)
        decisions = [m for m in trace if m.role == DECISION_ROLE]
        if decisions:
            chosen_role = decisions[-1].content.split(";", 1)[0].removeprefix("chosen=")
            chosen = next(m for m in finals if m.role == chosen_role)
            converged = False
        else:
            chosen, converged = finals[0], True
        return self._assemble_from_latencies(chosen, tuple(trace), self._max_rounds + 1, converged)

    def _finals(self, trace: Sequence[Message]) -> tuple[Message, Message]:
        """Each debater's last-round summary, in role order."""
        last = {m.role: m for m in trace if m.role in _DEBATERS}
        if set(last) != set(_DEBATERS) or any(
            m.round_index != self._max_rounds for m in last.values()
        ):
            raise TopologyError(f"topology {self._name!r}: the debate has not finished")
        return last[_DEBATERS[0]], last[_DEBATERS[1]]

    @staticmethod
    def _state(example: Example, history: tuple[Message, ...], round_index: int) -> AgentState:
        return AgentState(
            example=example, history=history, round_index=round_index, include_role_preface=False
        )


def _same(first: str, second: str) -> bool:
    """Whether two summaries are identical once runs of whitespace are collapsed."""
    return first.split() == second.split()


def _decision(role: str, verdicts: list[bool | None], how: str, round_index: int) -> Message:
    """The trace entry recording the choice and how it was made; no model call produced it."""
    words = {True: "yes", False: "no", None: "unreadable"}
    content = f"chosen={role}; verdicts={','.join(words[v] for v in verdicts)}; decided_by={how}"
    return Message(DECISION_ROLE, content, round_index, TokenCost.zero(), 0.0, None)


@TOPOLOGIES.register("t3_debate_homo")
class HomogeneousDebate(Debate):
    """T3 with both debaters and the judge on the cell's backbone (D-242).

    The debate, prompts, rounds and judge are T3's (D-174, D-178); only the backbones differ. As
    in Du et al.'s main protocol, the debaters share one model and one prompt and differ only
    through sampling, so debater B's requests carry the run's seed plus an offset
    (``topology.role_seed_offsets``); with one seed they would write identical first summaries.
    Registered under its own name so homogeneous runs are never mixed up with ``t3_debate``.

    Args:
        cfg: Must set ``max_rounds`` and give the two debaters different seed offsets, and must
            not set ``role_backbones`` (``src/configs/topology/t3_debate_homo.yaml``, D-242).

    Raises:
        TopologyError: If ``max_rounds`` is unset, ``role_backbones`` is set, or the debaters'
            seed offsets are equal.
    """

    NAMING_ROLE: ClassVar[str | None] = None

    def _check_backbones(self, cfg: TopologyConfig) -> None:
        """One backbone for every role, and two different debater seeds (D-242)."""
        if cfg.role_backbones:
            raise TopologyError(
                f"topology {self._name!r} runs every role on the cell's backbone; "
                f"for one backbone per role use t3_debate, got {cfg.backbone_by_role()}"
            )
        offsets = cfg.seed_offset_by_role()
        if offsets.get(_DEBATERS[0], 0) == offsets.get(_DEBATERS[1], 0):
            raise TopologyError(
                f"topology {self._name!r} needs different seed offsets for {list(_DEBATERS)} "
                f"(D-242): on one backbone with one seed they would write the same summaries"
            )
