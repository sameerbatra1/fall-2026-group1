"""The Debater roles of T3 (Du et al. 2024): each writes a summary, then updates it after reading
the other debater's latest one (D-174)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Message
from .base import Agent, AgentError, VersionedTemplate
from .generator import TEMPLATES, Generator

__all__ = [
    "ASQA_DEBATE",
    "CNNDM_DEBATE",
    "DEBATE_TEMPLATES",
    "RAGTRUTH_QA_DEBATE",
    "RAGTRUTH_SUMMARY_DEBATE",
    "SAMSUM_DEBATE",
    "XSUM_DEBATE",
    "DebatePromptTemplate",
    "Debater",
    "DebaterA",
    "DebaterB",
]


@dataclass(frozen=True, slots=True)
class DebatePromptTemplate(VersionedTemplate):
    """A versioned debate-round instruction: the peer's latest summary inside a fixed request.

    Attributes:
        instruction: The full user message, with ``{peer}`` where the peer's summary goes.
    """

    instruction: str

    def render(self, peer_summary: str) -> str:
        """The user message for one debate round.

        Args:
            peer_summary: The other debater's latest summary, verbatim.

        Returns:
            ``instruction`` with the peer's summary in place of ``{peer}``.
        """
        return self.instruction.format(peer=peer_summary)


#: D-174: Du et al. 2024, Table 15, biographies debate prompt, with "bullet point biography"
#: made "one-sentence summary" (the T0 task, D-016) and one peer instead of several. "Reply with
#: only the summary" is added because the reply is scored as it stands.
XSUM_DEBATE = DebatePromptTemplate(
    name="xsum_debate",
    version="v1",
    instruction=(
        "Here is a one-sentence summary of the article given by another agent:\n\n{peer}\n\n"
        "Closely examine your summary and the summary of the other agent and provide an updated "
        "one-sentence summary of the article. Reply with only the summary."
    ),
)

#: D-T3a: XSUM_DEBATE with T0's three-sentence task (D-037).
CNNDM_DEBATE = DebatePromptTemplate(
    name="cnndm_debate",
    version="v1",
    instruction=(
        "Here is a three-sentence summary of the article given by another agent:\n\n{peer}\n\n"
        "Closely examine your summary and the summary of the other agent and provide an updated "
        "three-sentence summary of the article. Reply with only the summary."
    ),
)

#: D-T3a: XSUM_DEBATE about T0's dialogue snippet (D-043), which sets no length.
SAMSUM_DEBATE = DebatePromptTemplate(
    name="samsum_debate",
    version="v1",
    instruction=(
        "Here is a summary of the dialogue snippet given by another agent:\n\n{peer}\n\n"
        "Closely examine your summary and the summary of the other agent and provide an updated "
        "summary of the dialogue snippet. Reply with only the summary."
    ),
)

#: D-T3a: XSUM_DEBATE for an answer; "citing the search results as before" keeps T0's citation
#: rules (D-118), which the debater sees in its first turn.
ASQA_DEBATE = DebatePromptTemplate(
    name="asqa_debate",
    version="v1",
    instruction=(
        "Here is an answer to the question given by another agent:\n\n{peer}\n\n"
        "Closely examine your answer and the answer of the other agent and provide an updated "
        "answer to the question, citing the search results as before. Reply with only the "
        "answer."
    ),
)

#: D-T3b: XSUM_DEBATE for an answer to RAGTruth's released request (D-159), which the debater sees
#: in its first turn; "following the request as before" keeps its passages-only rule and its
#: fallback reply for unanswerable questions.
RAGTRUTH_QA_DEBATE = DebatePromptTemplate(
    name="ragtruth_qa_debate",
    version="v1",
    instruction=(
        "Here is an answer to the request given by another agent:\n\n{peer}\n\n"
        "Closely examine your answer and the answer of the other agent and provide an updated "
        "answer, following the request as before. Reply with only the answer."
    ),
)

#: D-T3b: XSUM_DEBATE for a summary of the news in RAGTruth's released request (D-159), restating
#: its word limit as T1's refine step does (D-191).
RAGTRUTH_SUMMARY_DEBATE = DebatePromptTemplate(
    name="ragtruth_summary_debate",
    version="v1",
    instruction=(
        "Here is a summary of the news given by another agent:\n\n{peer}\n\n"
        "Closely examine your summary and the summary of the other agent and provide an updated "
        "summary of the news, following the request as before, including its word limit. Reply "
        "with only the summary."
    ),
)

#: Dataset name -> the debate-round template. A dataset without an entry cannot be debated.
DEBATE_TEMPLATES: dict[str, DebatePromptTemplate] = {
    "tier1_xsum": XSUM_DEBATE,
    "tier1_cnndm": CNNDM_DEBATE,
    "tier1_samsum": SAMSUM_DEBATE,
    "tier2_asqa": ASQA_DEBATE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_DEBATE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_DEBATE,
}


class Debater(Agent):
    """One side of a two-agent debate, sent as one growing conversation (Du et al. 2024, §2.1).

    Round 0 sends T0's prompt unchanged (D-016), so each first summary is a T0 output. In round
    ``r`` the debater sees its own conversation so far as earlier chat turns -- the T0 prompt,
    its first summary, each earlier debate request and its answer -- and then a debate request
    holding the peer's latest summary. The article appears once, in the first turn. Which
    messages are its own and which the peer's is read from their roles, so the topology passes
    the whole trace.

    Args:
        cfg: Selects the templates by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If the dataset has no initial or no debate template.
    """

    #: The other debater's role name, whose summaries this one reads.
    PEER: ClassVar[str]

    #: Folded into the user prompt only when a topology asks for it; T3 does not (D-174).
    SYSTEM_PROMPT = Generator.SYSTEM_PROMPT

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._initial = TEMPLATES[cfg.dataset]
            self._debate = DEBATE_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no debate prompt templates for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(DEBATE_TEMPLATES))}"
            ) from None
        self._initial_turns = self._initial.turns(cfg.seed)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The initial template, shared with T0, and the debate template."""
        return {self._initial.name: self._initial.label, self._debate.name: self._debate.label}

    def act(self, state: AgentState) -> Message:
        """Write the first summary, or update it after the peer's latest one.

        Args:
            state: The example, the trace so far and the round. With an empty history this is
                round 0.

        Returns:
            The summary as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history does not hold as many of this debater's summaries as of
                its peer's.
            ServingError: If the model call fails.
        """
        first = self._initial.render(state.example)
        own = [m.content for m in state.history if m.role == self.ROLE]
        peer = [m.content for m in state.history if m.role == self.PEER]
        if len(own) != len(peer):
            raise AgentError(
                f"{self.ROLE} needs one peer summary per own summary, got {len(own)} own and "
                f"{len(peer)} from {self.PEER}"
            )
        if not own:
            prompt, turns = first, self._initial_turns
        else:
            requests = [first, *(self._debate.render(text) for text in peer[:-1])]
            turns = (*self._initial_turns, *zip(requests, own, strict=True))
            prompt = self._debate.render(peer[-1])
        if state.include_role_preface:
            prompt = f"{self.SYSTEM_PROMPT}\n\n{prompt}"
        if turns:
            completion = self._client.complete(prompt, seed=self._seed, turns=turns)
        else:
            completion = self._client.complete(prompt, seed=self._seed)
        return self._message(state, completion)


@AGENTS.register("debater_a")
class DebaterA(Debater):
    """The first debater; reads ``debater_b``."""

    ROLE = "debater_a"
    PEER = "debater_b"


@AGENTS.register("debater_b")
class DebaterB(Debater):
    """The second debater; reads ``debater_a``."""

    ROLE = "debater_b"
    PEER = "debater_a"
