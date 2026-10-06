"""T1's Feedback and Refiner roles: Self-Refine's FEEDBACK and REFINE prompts (D-051).

Self-Refine (Madaan et al. 2023) runs one model three ways: it drafts, gives feedback on its own
draft, and rewrites the draft using that feedback, repeating feedback and rewrite until the
feedback finds nothing or the round cap is reached. The draft is the Generator's T0 call, unchanged
(D-016), so the first draft is the T0 baseline. Feedback and rewrite are the two roles here.

Both prompts are few-shot, as in the paper (§3.1, App. S). Every demonstration article comes from
the XSum *train* split, never the evaluation sample, which is drawn from the test split. T1 runs
without a system message.

Which role speaks when is the topology's choice; neither role reads ``round_index`` to decide
what to do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient, Completion
from ..types import AgentState, Example, Message
from .base import Agent, AgentError

__all__ = [
    "FEEDBACK_ROLE",
    "FEEDBACK_TEMPLATES",
    "NO_FEEDBACK",
    "REFINE_TEMPLATES",
    "XSUM_FEW_SHOT",
    "XSUM_REFINE",
    "XSUM_SELF_FEEDBACK",
    "FeedbackPromptTemplate",
    "FewShotExample",
    "RefinePromptTemplate",
    "Refiner",
    "SelfFeedback",
    "is_no_feedback",
]

#: Role name of the feedback step. The Refiner and T1 use it to tell feedback from summaries.
FEEDBACK_ROLE = "feedback"

#: The whole reply the feedback step gives when the article supports the entire summary.
NO_FEEDBACK = "NONE"

#: Separates demonstrations from each other and from the item under work.
_SEPARATOR = "\n\n###\n\n"

T = TypeVar("T")


def is_no_feedback(text: str) -> bool:
    """Whether a feedback reply is the stop signal.

    Surrounding whitespace, a trailing full stop, and quote or emphasis marks around the word are
    ignored, so ``"NONE."`` and ``"**None**"`` count. Anything else -- including NONE followed by
    a quoted phrase -- is feedback to act on.

    Args:
        text: The feedback step's reply.

    Returns:
        True if the reply is NONE and nothing else.
    """
    return text.strip().rstrip(".").strip("\"'*` ").upper() == NO_FEEDBACK


@dataclass(frozen=True, slots=True)
class FewShotExample:
    """One worked demonstration for the feedback and refine prompts.

    Attributes:
        xsum_id: The article's ID in the XSum train split, so the demonstration can be audited
            against the source and shown not to come from the evaluation sample.
        article: The train-split article, verbatim.
        summary: The summary under review. Where it has errors it is the XSum reference summary
            for that article, whose unsupported phrases are the kind a model's draft contains.
        feedback: The quoted unsupported phrases, one per line, or ``NO_FEEDBACK``.
        rewrite: The summary rewritten using the feedback; None when the feedback is NONE.
    """

    xsum_id: str
    article: str
    summary: str
    feedback: str
    rewrite: str | None = None

    def __post_init__(self) -> None:
        if (self.rewrite is None) != is_no_feedback(self.feedback):
            raise ValueError("a demonstration has a rewrite exactly when its feedback is not NONE")


@dataclass(frozen=True, slots=True)
class FeedbackPromptTemplate:
    """A versioned few-shot instruction for the feedback step.

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The task, sent once above the demonstrations.
        examples: Worked demonstrations, in the order they are sent.
    """

    name: str
    version: str
    instruction: str
    examples: tuple[FewShotExample, ...]

    def render(self, example: Example, summary: str) -> str:
        """The full user message for one feedback call.

        Args:
            example: The item under work; its ``source`` is the article to check against.
            summary: The latest summary of that article.

        Returns:
            The instruction, each demonstration, then the article and summary with the
            ``Feedback:`` label left open for the reply.
        """
        demos = [
            f"Article:\n{d.article}\n\nSummary:\n{d.summary}\n\nFeedback:\n{d.feedback}"
            for d in self.examples
        ]
        query = f"Article:\n{example.source}\n\nSummary:\n{summary}\n\nFeedback:"
        return f"{self.instruction}\n\n" + _SEPARATOR.join([*demos, query])

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


@dataclass(frozen=True, slots=True)
class RefinePromptTemplate:
    """A versioned few-shot instruction for the refine step.

    Renders the article with every earlier summary and the feedback on each, oldest first, as
    Self-Refine's refine step sees its whole history (§2).

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The task, sent once above the demonstrations.
        examples: Worked demonstrations, in the order they are sent. Each must have a rewrite.
    """

    name: str
    version: str
    instruction: str
    examples: tuple[FewShotExample, ...]

    def __post_init__(self) -> None:
        if any(d.rewrite is None for d in self.examples):
            raise ValueError("every refine demonstration needs a rewrite")

    def render(self, example: Example, attempts: Sequence[tuple[str, str]]) -> str:
        """The full user message for one refine call.

        Args:
            example: The item under work; its ``source`` is the article.
            attempts: Every (summary, feedback) pair so far, oldest first.

        Returns:
            The instruction, each demonstration, then the article and numbered attempts with the
            ``Rewritten summary:`` label left open for the reply.
        """
        demos = [
            f"{self._history(d.article, [(d.summary, d.feedback)])}\n\nRewritten summary:\n"
            f"{d.rewrite}"
            for d in self.examples
        ]
        query = f"{self._history(example.source, attempts)}\n\nRewritten summary:"
        return f"{self.instruction}\n\n" + _SEPARATOR.join([*demos, query])

    @staticmethod
    def _history(article: str, attempts: Sequence[tuple[str, str]]) -> str:
        blocks = [f"Article:\n{article}"]
        for number, (summary, feedback) in enumerate(attempts, start=1):
            blocks.append(f"Summary {number}:\n{summary}")
            blocks.append(f"Feedback {number}:\n{feedback}")
        return "\n\n".join(blocks)

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


#: D-051: three XSum train-split demonstrations, two with unsupported phrases and one without.
#: How many to send is still open (the paper used 2-6 per task); changing the set is a new
#: template version.
XSUM_FEW_SHOT: tuple[FewShotExample, ...] = (
    FewShotExample(
        xsum_id="32549602",
        article=(
            "Great Yarmouth and Gorleston lifeboats were called to reports of a man, 22, in a "
            "dinghy near Britannia Pier, Great Yarmouth on Thursday afternoon.\n"
            "He did not have any paddles when he was found. He was taken to Gorleston.\n"
            'Lifeboat crews said it was a "prank gone wrong", and Coxswain Paddy Lee added: "He '
            'is a very lucky man".\n'
            '"This could have easily been a different outcome. He was being blown offshore into '
            "wind farm traffic and shipping lanes.\n"
            '"The dinghy was losing air. The sea is still very cold," he said.'
        ),
        summary=(
            "A man who was pushed out to sea in a dinghy for a joke by his friends and then "
            "carried off by strong winds has been rescued by lifeboat crews."
        ),
        feedback='- "pushed out to sea"\n- "by his friends"\n- "strong winds"',
        rewrite=(
            "A 22-year-old man in a dinghy with no paddles has been rescued by lifeboat crews "
            'off Great Yarmouth after what they called a "prank gone wrong".'
        ),
    ),
    FewShotExample(
        xsum_id="38537239",
        article=(
            "The youngster discovered the man in her house in Bridge of Dee, in Dumfries and "
            "Galloway, at around 06:30.\n"
            "Police said the man, who had black, greased-back hair, ran off when the girl alerted "
            "her family.\n"
            "It was one of a series of break-ins reported in the village near Castle Douglas "
            "overnight.\n"
            "The man who was found in the teenager's bedroom was in his 20s, of slim build and "
            "average height.\n"
            "He was wearing a blue shiny shirt with long sleeves and dark trousers.\n"
            "PC Chris Wightman said: \"It appears at this time that the male's intention was to "
            "steal from the house.\n"
            '"This is an unusual crime for this part of Dumfries and Galloway and we are keen to '
            "hear from anyone who may have seen this make or a small white van that was seen "
            'nearby."'
        ),
        summary=(
            "Police are appealing for witnesses after a teenage girl found a man in her bedroom "
            "in Bridge of Dee, Dumfries and Galloway, during a series of overnight break-ins in "
            "the village."
        ),
        feedback=NO_FEEDBACK,
    ),
    FewShotExample(
        xsum_id="36133214",
        article=(
            "The 27-year-old Australian is on a season-long loan with the Red Devils, having "
            "missed the end of last season after being suspended by the Tigers.\n"
            "The former Sydney Roosters and Canberra Raiders player has scored six tries in 12 "
            "outings so far this season.\n"
            '"I feel right at home at Salford," Carney told the club website.\n'
            '"[Owner] Marwan Koukash was there from day dot for me and there are a lot of people '
            "like Michael Dobson, Weller Hauraki and Junior Sa'u I have played with previously "
            'and I work well with."\n'
            'Head coach Ian Watson added: "Justin is a real good bloke to have around the place.\n'
            '"He is a 100-miles-per-hour player and he is the top metre-maker in the competition '
            "this year. That's a big plus for any team.\""
        ),
        summary=(
            "Salford Red Devils have confirmed the signing of on-loan Castleford winger Justin "
            "Carney on a three-year deal from next season."
        ),
        feedback=(
            '- "have confirmed the signing"\n- "Castleford"\n- "winger"\n'
            '- "on a three-year deal from next season"'
        ),
        rewrite=(
            "Australian Justin Carney, on a season-long loan at Salford Red Devils, has scored "
            "six tries in 12 games this season and says he feels right at home at the club."
        ),
    ),
)

#: D-051: the feedback step lists each unsupported phrase, quoted, or replies NONE.
XSUM_SELF_FEEDBACK = FeedbackPromptTemplate(
    name="xsum_self_feedback",
    version="v1",
    instruction=(
        "List each phrase in the summary that the article does not support, quoting it exactly, "
        "one per line. If the article supports the whole summary, reply with only NONE."
    ),
    examples=XSUM_FEW_SHOT,
)

#: D-051 replaces v1 ("check ... then give a corrected summary"): rewrite using the
#: feedback, seeing every earlier summary and its feedback. The name is kept so the version bump
#: is visible in the manifest.
XSUM_REFINE = RefinePromptTemplate(
    name="xsum_self_check_revise",
    version="v2",
    instruction=(
        "Rewrite the summary using the feedback. Reply with only the rewritten one-sentence "
        "summary."
    ),
    examples=tuple(d for d in XSUM_FEW_SHOT if d.rewrite is not None),
)

#: Dataset name -> the feedback template. A dataset without an entry cannot run T1: its few-shot
#: demonstrations must first be chosen from its own train split.
FEEDBACK_TEMPLATES: dict[str, FeedbackPromptTemplate] = {"tier1_xsum": XSUM_SELF_FEEDBACK}

#: Dataset name -> the refine template, with the same coverage as FEEDBACK_TEMPLATES.
REFINE_TEMPLATES: dict[str, RefinePromptTemplate] = {"tier1_xsum": XSUM_REFINE}


def _lookup(templates: Mapping[str, T], dataset: str, role: str) -> T:
    try:
        return templates[dataset]
    except KeyError:
        raise AgentError(
            f"no {role} prompt template for dataset {dataset!r}; available: "
            f"{', '.join(sorted(templates))}"
        ) from None


def _message(role: str, state: AgentState, completion: Completion) -> Message:
    return Message(
        role=role,
        content=completion.text,
        round_index=state.round_index,
        token_cost=completion.token_cost,
        latency_s=completion.latency_s,
        finish_reason=completion.finish_reason,
    )


@AGENTS.register(FEEDBACK_ROLE)
class SelfFeedback(Agent):
    """Lists the phrases in the latest summary that the article does not support, or NONE.

    Args:
        cfg: Selects the prompt template by dataset and supplies the request seed.
        client: The serving client; for Self-Refine, the same model that wrote the summary.

    Raises:
        AgentError: If no feedback template exists for the dataset.
    """

    ROLE = FEEDBACK_ROLE

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        self._template = _lookup(FEEDBACK_TEMPLATES, cfg.dataset, self.ROLE)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Give feedback on the latest summary in ``state.history``.

        Args:
            state: The example, the history ending in the summary to check, and the round.

        Returns:
            The feedback as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history does not end in a summary.
            ServingError: If the model call fails.
        """
        if not state.history or state.history[-1].role == FEEDBACK_ROLE:
            raise AgentError("feedback needs history ending in the summary to check")
        prompt = self._template.render(state.example, state.history[-1].content)
        return _message(self.ROLE, state, self._client.complete(prompt, seed=self._seed))


@AGENTS.register("refiner")
class Refiner(Agent):
    """Rewrites the summary using the feedback, seeing every earlier summary and its feedback.

    Args:
        cfg: Selects the prompt template by dataset and supplies the request seed.
        client: The serving client; for Self-Refine, the same model that wrote the summary.

    Raises:
        AgentError: If no refine template exists for the dataset.
    """

    ROLE = "refiner"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        self._template = _lookup(REFINE_TEMPLATES, cfg.dataset, self.ROLE)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Rewrite the latest summary in ``state.history`` using the feedback on it.

        Args:
            state: The example, the round, and the history: summaries and feedback alternating,
                starting with the draft and ending in feedback.

        Returns:
            The rewritten summary as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history is not summary, feedback, summary, feedback, ...
            ServingError: If the model call fails.
        """
        summaries, feedback = state.history[0::2], state.history[1::2]
        if (
            not state.history
            or len(summaries) != len(feedback)
            or any(m.role == FEEDBACK_ROLE for m in summaries)
            or any(m.role != FEEDBACK_ROLE for m in feedback)
        ):
            raise AgentError(
                "refine needs history alternating summary and feedback, ending in feedback"
            )
        attempts = [(s.content, f.content) for s, f in zip(summaries, feedback, strict=True)]
        prompt = self._template.render(state.example, attempts)
        return _message(self.ROLE, state, self._client.complete(prompt, seed=self._seed))
