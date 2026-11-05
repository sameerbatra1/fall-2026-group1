"""The Verifier role of T4: breaks the latest draft into atomic facts with FActScore's prompt (Min
et al. 2023) and checks every fact against the article with the shared NLI tool (D-043)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient, Completion
from ..types import AgentState, Message, TokenCost
from .base import Agent, AgentError, VersionedTemplate
from .tools import NLIFactCheckTool, WeakClaim

__all__ = [
    "ATOMIC_FACTS_TEMPLATES",
    "FACTSCORE_ATOMIC_FACTS",
    "FAILED_HEADER",
    "PASSED_HEADER",
    "AtomicFactsPromptTemplate",
    "Verifier",
]

#: First line of a report whose every fact the NLI tool found entailed; ``Verifier.is_stop``
#: reads it. The Verifier writes the report itself, so no model output is parsed for the stop.
PASSED_HEADER = "Every fact in the summary is supported by the article:"
#: First line of a report listing the facts that are not; the Executor reads the report verbatim
#: as CoVe's "From another source" verification context (Dhuliawala et al. 2023, App. A).
FAILED_HEADER = "From another source, these facts in the summary are not supported by the article:"
#: Marks a fact on its own line, in FActScore's demonstrations and in the report.
_FACT_MARK = "- "


@dataclass(frozen=True, slots=True)
class AtomicFactsPromptTemplate(VersionedTemplate):
    """A versioned few-shot request to break one sentence into independent facts.

    Attributes:
        instruction: The request, followed by a space and the sentence.
        demonstrations: Worked examples as (sentence, its facts) pairs, sent as earlier turns.
    """

    instruction: str
    demonstrations: tuple[tuple[str, tuple[str, ...]], ...]

    def render(self, sentence: str) -> str:
        """The user message for one sentence: the instruction, then the sentence."""
        return f"{self.instruction} {sentence}"

    def turns(self) -> tuple[tuple[str, str], ...]:
        """Each demonstration as a (user, assistant) chat turn, its facts one per line."""
        return tuple(
            (self.render(sentence), "\n".join(f"{_FACT_MARK}{fact}" for fact in facts))
            for sentence, facts in self.demonstrations
        )


#: Min et al. 2023 (arXiv 2305.14251), App. Table 13: the prompt FActScore gave InstructGPT to
#: generate atomic facts, its instruction and eight demonstrations verbatim (including "a
#: engineer"). FActScore sent them as one completion prompt; here each is an earlier chat turn,
#: the layout this project uses for worked examples (D-110, D-118).
FACTSCORE_ATOMIC_FACTS = AtomicFactsPromptTemplate(
    name="factscore_atomic_facts",
    version="v1",
    instruction="Please breakdown the following sentence into independent facts:",
    demonstrations=(
        (
            "He made his acting debut in the film The Moon is the Sun's Dream (1992), and "
            "continued to appear in small and supporting roles throughout the 1990s.",
            (
                "He made his acting debut in the film.",
                "He made his acting debut in The Moon is the Sun's Dream.",
                "The Moon is the Sun's Dream is a film.",
                "The Moon is the Sun's Dream was released in 1992.",
                "After his acting debut, he appeared in small and supporting roles.",
                "After his acting debut, he appeared in small and supporting roles throughout "
                "the 1990s.",
            ),
        ),
        (
            "He is also a successful producer and engineer, having worked with a wide variety "
            "of artists, including Willie Nelson, Tim McGraw, and Taylor Swift.",
            (
                "He is successful.",
                "He is a producer.",
                "He is a engineer.",
                "He has worked with a wide variety of artists.",
                "Willie Nelson is an artist.",
                "He has worked with Willie Nelson.",
                "Tim McGraw is an artist.",
                "He has worked with Tim McGraw.",
                "Taylor Swift is an artist.",
                "He has worked with Taylor Swift.",
            ),
        ),
        (
            "In 1963, Collins became one of the third group of astronauts selected by NASA and "
            "he served as the back-up Command Module Pilot for the Gemini 7 mission.",
            (
                "Collins became an astronaut.",
                "Collins became one of the third group of astronauts.",
                "Collins became one of the third group of astronauts selected.",
                "Collins became one of the third group of astronauts selected by NASA.",
                "Collins became one of the third group of astronauts selected by NASA in 1963.",
                "He served as the Command Module Pilot.",
                "He served as the back-up Command Module Pilot.",
                "He served as the Command Module Pilot for the Gemini 7 mission.",
            ),
        ),
        (
            "In addition to his acting roles, Bateman has written and directed two short films "
            "and is currently in development on his feature debut.",
            (
                "Bateman has acting roles.",
                "Bateman has written two short films.",
                "Bateman has directed two short films.",
                "Bateman has written and directed two short films.",
                "Bateman is currently in development on his feature debut.",
            ),
        ),
        (
            "Michael Collins (born October 31, 1930) is a retired American astronaut and test "
            "pilot who was the Command Module Pilot for the Apollo 11 mission in 1969.",
            (
                "Michael Collins was born on October 31, 1930.",
                "Michael Collins is retired.",
                "Michael Collins is an American.",
                "Michael Collins was an astronaut.",
                "Michael Collins was a test pilot.",
                "Michael Collins was the Command Module Pilot.",
                "Michael Collins was the Command Module Pilot for the Apollo 11 mission.",
                "Michael Collins was the Command Module Pilot for the Apollo 11 mission in 1969.",
            ),
        ),
        (
            "He was an American composer, conductor, and musical director.",
            (
                "He was an American.",
                "He was a composer.",
                "He was a conductor.",
                "He was a musical director.",
            ),
        ),
        (
            "She currently stars in the romantic comedy series, Love and Destiny, which "
            "premiered in 2019.",
            (
                "She currently stars in Love and Destiny.",
                "Love and Destiny is a romantic comedy series.",
                "Love and Destiny premiered in 2019.",
            ),
        ),
        (
            "During his professional career, McCoy played for the Broncos, the San Diego "
            "Chargers, the Minnesota Vikings, and the Jacksonville Jaguars.",
            (
                "McCoy played for the Broncos.",
                "McCoy played for the Broncos during his professional career.",
                "McCoy played for the San Diego Chargers.",
                "McCoy played for the San Diego Chargers during his professional career.",
                "McCoy played for the Minnesota Vikings.",
                "McCoy played for the Minnesota Vikings during his professional career.",
                "McCoy played for the Jacksonville Jaguars.",
                "McCoy played for the Jacksonville Jaguars during his professional career.",
            ),
        ),
    ),
)

#: Dataset name -> the Verifier's fact-splitting template. FActScore's prompt does not depend on
#: the task; a dataset without an entry cannot be verified for.
ATOMIC_FACTS_TEMPLATES: dict[str, AtomicFactsPromptTemplate] = {
    "tier1_xsum": FACTSCORE_ATOMIC_FACTS,
    "tier1_cnndm": FACTSCORE_ATOMIC_FACTS,
}


@AGENTS.register("verifier")
class Verifier(Agent):
    """Checks the latest draft fact by fact against the article.

    Each draft sentence is sent to the model with FActScore's prompt, as FActScore splits a
    generation sentence by sentence; the reply's ``- `` lines are the sentence's facts. A reply
    with no such line leaves the sentence itself as its one fact; a draft with no sentences
    fails. The NLI tool then checks every
    fact against every article sentence (D-043's rule), and the Verifier writes the report: under
    ``PASSED_HEADER`` when every fact is entailed, otherwise under ``FAILED_HEADER`` with the
    facts that are not and their NLI labels. No prompt carries a persona line;
    ``state.include_role_preface`` is not read.

    The message's cost is the sum over the sentence calls, and its latency adds the NLI check's
    time to theirs, so a staged run's wall-clock time counts the check (``StagedTopology``).

    Args:
        cfg: Selects the template by dataset and supplies the request seed.
        client: The serving client.
        tool: The NLI fact-check tool. Built on CPU when not given, as for the Critic (D-047);
            tests inject a fake.

    Raises:
        AgentError: If the dataset has no fact-splitting template.
    """

    ROLE = "verifier"

    def __init__(
        self, cfg: AgentConfig, client: ChatClient, tool: NLIFactCheckTool | None = None
    ) -> None:
        super().__init__(cfg, client)
        try:
            self._template = ATOMIC_FACTS_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Verifier prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(ATOMIC_FACTS_TEMPLATES))}"
            ) from None
        self._turns = self._template.turns()
        self._tool = tool if tool is not None else NLIFactCheckTool(device="cpu")

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def is_stop(self, message: Message) -> bool:
        """Whether a report passes its draft, ending T4's loop.

        Args:
            message: A report this role wrote.

        Returns:
            True if the report opens with ``PASSED_HEADER``.
        """
        return message.content.startswith(PASSED_HEADER)

    def act(self, state: AgentState) -> Message:
        """Split the latest Executor draft into facts and check each against the article.

        Args:
            state: The example and round; the last message in history must be the draft.

        Returns:
            The report as a message, with the summed cost, the calls' and the check's latency,
            and ``"length"`` as finish reason if any split was cut at the token cap.

        Raises:
            AgentError: If the history is empty or does not end with a draft.
            ServingError: If a model call fails.
        """
        import nltk

        if not state.history or state.history[-1].role != "executor":
            raise AgentError("the Verifier needs the Executor's draft as the last message")
        sentences = nltk.tokenize.sent_tokenize(state.history[-1].content)
        completions = [
            self._client.complete(self._template.render(s), seed=self._seed, turns=self._turns)
            for s in sentences
        ]
        facts = [
            fact
            for sentence, completion in zip(sentences, completions, strict=True)
            for fact in _facts(completion.text, sentence)
        ]
        started = time.perf_counter()
        weak = self._tool.check_claims(state.example.source, facts)
        check_s = time.perf_counter() - started
        return Message(
            role=self.ROLE,
            content=_report(facts, weak),
            round_index=state.round_index,
            token_cost=sum((c.token_cost for c in completions), start=TokenCost.zero()),
            latency_s=sum(c.latency_s for c in completions) + check_s,
            finish_reason=_finish_reason(completions),
        )


def _facts(reply: str, sentence: str) -> list[str]:
    """The ``- `` lines of one split reply, marks removed; the sentence itself if there are none."""
    lines = [line.strip() for line in reply.splitlines()]
    facts = [line.removeprefix(_FACT_MARK).strip() for line in lines if line.startswith(_FACT_MARK)]
    return [fact for fact in facts if fact] or [sentence]


def _report(facts: list[str], weak: list[WeakClaim]) -> str:
    """The Verifier's report: every fact under ``PASSED_HEADER``, or the weak ones and labels.

    A draft with no sentences has no facts to support, so it fails with no fact listed rather
    than passing vacuously.
    """
    if facts and not weak:
        return "\n".join([PASSED_HEADER, *(f"{_FACT_MARK}{fact}" for fact in facts)])
    lines = (f"{_FACT_MARK}{claim.sentence} ({claim.label.lower()})" for claim in weak)
    return "\n".join([FAILED_HEADER, *lines])


def _finish_reason(completions: list[Completion]) -> str | None:
    """``"length"`` if any split was cut at the cap, else the last call's reason."""
    if any(c.finish_reason == "length" for c in completions):
        return "length"
    return completions[-1].finish_reason if completions else None
