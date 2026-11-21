"""The Generator role: writes the output from the source text, with a versioned prompt (D-016),
and in T1 Self-Refine rewrites it from the feedback on it (D-101)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from ..config import AgentConfig
from ..datasets.asqa import format_passages
from ..registry import AGENTS
from ..seeding import make_sampling_rng
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .asqa_examples import ALCE_ASQA_EXAMPLES, QAExample
from .base import Agent, AgentError, VersionedTemplate

# T1's refine prompts live in their own module (D-190); re-exported here for existing imports.
from .self_refine_prompts import (
    ASQA_SELF_REFINE,
    REFINE_TEMPLATES,
    XSUM_SELF_REFINE,
    QASelfRefinePromptTemplate,
    QASourceMixin,
    SelfRefinePromptTemplate,
    released_request,
)

__all__ = [
    "ASQA_ALCE_VANILLA",
    "ASQA_ALCE_ZERO_SHOT",
    "ASQA_CRITIQUE_REVISE",
    "ASQA_SELF_REFINE",
    "CNNDM_CRITIQUE_REVISE",
    "CNNDM_THREE_SENTENCES",
    "CRITIQUE_REVISE_TEMPLATES",
    "REFINE_TEMPLATES",
    "SAMSUM_CRITIQUE_REVISE",
    "SAMSUM_DIALOGUE_SNIPPET",
    "TEMPLATES",
    "TEMPLATES_BY_NAME",
    "XSUM_CRITIQUE_REVISE",
    "XSUM_ONE_SENTENCE",
    "XSUM_SELF_REFINE",
    "XSUM_TOPIC_PHRASE",
    "CritiqueRevisePromptTemplate",
    "FewShotQAPromptTemplate",
    "Generator",
    "InitialPromptMixin",
    "PromptTemplate",
    "QACritiqueRevisePromptTemplate",
    "QASelfRefinePromptTemplate",
    "QASourceMixin",
    "RAGTRUTH_QA_CRITIQUE_REVISE",
    "RAGTRUTH_RELEASED_PROMPT",
    "RAGTRUTH_SUMMARY_CRITIQUE_REVISE",
    "ReleasedPromptCritiqueRevisePromptTemplate",
    "ReleasedPromptQACritiqueRevisePromptTemplate",
    "SelfRefinePromptTemplate",
    "VerbatimPromptTemplate",
    "ZeroShotMixin",
]

#: Role whose message the refine step answers (D-101).
_SELF_FEEDBACK_ROLE = "self_feedback"
#: Role whose message the critique-revise step answers (D-043); ``CriticNoNLI`` keeps it.
_CRITIC_ROLE = "critic"


class InitialPromptMixin:
    """The whole first-generation conversation, for templates with ``turns`` and ``render``.

    Training sends the conversation the Generator sends: the worked examples as earlier chat
    turns, then the item under work (D-053, D-118). The token meter counts the same messages.
    """

    __slots__ = ()

    def messages(self, example: Example, seed: int) -> list[dict[str, str]]:
        """The chat messages of the first generation call for one example.

        Args:
            example: The item under work.
            seed: Seed the worked examples are drawn from; ignored by a zero-shot template.

        Returns:
            One user and one assistant message per worked example, then one user message for
            ``example``.
        """
        chat: list[dict[str, str]] = []
        for user, assistant in self.turns(seed):  # type: ignore[attr-defined]
            chat += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        chat.append({"role": "user", "content": self.render(example)})  # type: ignore[attr-defined]
        return chat


class ZeroShotMixin:
    """No worked examples and no earlier turns, for templates that send one user message."""

    __slots__ = ()

    def drawn_examples(self, seed: int) -> tuple[()]:
        """A zero-shot template shows no worked examples."""
        return ()

    def turns(self, seed: int) -> tuple[()]:
        """A zero-shot template sends no earlier turns."""
        return ()


@dataclass(frozen=True, slots=True)
class PromptTemplate(ZeroShotMixin, InitialPromptMixin, VersionedTemplate):
    """A versioned instruction placed above the source text.

    Attributes:
        instruction: The line sent before a blank line and the source text.
    """

    instruction: str

    def render(self, example: Example) -> str:
        """The full user message for one example.

        Args:
            example: The item to generate for; its ``source`` is the text the model reads.

        Returns:
            The instruction, a blank line, then the source text, with nothing else added.
        """
        return f"{self.instruction}\n\n{example.source}"


@dataclass(frozen=True, slots=True)
class VerbatimPromptTemplate(ZeroShotMixin, InitialPromptMixin, VersionedTemplate):
    """The dataset's own released prompt, sent unchanged as the one user message (D-159).

    For datasets whose ``source`` already is the complete prompt, such as RAGTruth's ``prompt``
    field. Nothing is added, so the wording stays the dataset authors'.
    """

    def render(self, example: Example) -> str:
        """The full user message for one example.

        Args:
            example: The item to generate for; its ``source`` is the released prompt.

        Returns:
            ``example.source``, unchanged.
        """
        return example.source


@dataclass(frozen=True, slots=True)
class FewShotQAPromptTemplate(InitialPromptMixin, VersionedTemplate):
    """A versioned few-shot prompt for grounded QA: worked examples as chat turns (D-110, D-118).

    Every user message has the same form: the instruction, the question, then the passages, one
    per line in ALCE's format. Each drawn worked example is one such user message answered by one
    assistant message, its cited answer; the question under work is the final user message. A run
    draws ``n_examples`` of ``examples`` once, from its seed, and sends the same ones with every
    question (ALCE ``run.py``; Gao et al. 2023, App. C).

    Attributes:
        instruction: The task, at the top of every user message.
        examples: The pool the worked examples are drawn from.
        n_examples: How many are drawn per run.
    """

    instruction: str
    examples: tuple[QAExample, ...]
    n_examples: int

    def drawn_examples(self, seed: int) -> tuple[QAExample, ...]:
        """The run's worked examples: ``n_examples`` drawn without replacement, in draw order.

        Args:
            seed: The run seed.

        Returns:
            The same examples, in the same order, for the same seed.
        """
        return tuple(make_sampling_rng(seed).sample(self.examples, self.n_examples))

    def turns(self, seed: int) -> tuple[tuple[str, str], ...]:
        """The run's worked examples as (user, assistant) message pairs.

        Args:
            seed: The run seed.

        Returns:
            One pair per drawn example: its question and passages, then its cited answer.
        """
        return tuple(
            (self._body(e.question, format_passages(e.passage_records())), e.answer)
            for e in self.drawn_examples(seed)
        )

    def render(self, example: Example) -> str:
        """The final user message: the question under work and its passages.

        Args:
            example: The item under work; ``question`` is asked and ``source`` holds the passages.

        Returns:
            The instruction, ``Question: `` with the question, then the passages.

        Raises:
            AgentError: If the example has no question.
        """
        if example.question is None:
            raise AgentError(f"{self.label} needs a question; example {example.id!r} has none")
        return self._body(example.question, example.source)

    def _body(self, question: str, passages: str) -> str:
        return f"{self.instruction}\n\nQuestion: {question}\n\n{passages}"


#: D-016: one user message, no system message and no examples.
XSUM_ONE_SENTENCE = PromptTemplate(
    name="xsum_one_sentence",
    version="v1",
    instruction="Summarize the following article in one sentence:",
)

#: D-037: the same layout as D-016, with the three-sentence count of the cited CNN/DM prompts.
CNNDM_THREE_SENTENCES = PromptTemplate(
    name="cnndm_three_sentences",
    version="v1",
    instruction="Summarize the following article in three sentences:",
)

#: D-043: the zero-shot SAMSum wording of Ramprasad et al. 2024, in D-016's layout.
SAMSUM_DIALOGUE_SNIPPET = PromptTemplate(
    name="samsum_dialogue_snippet",
    version="v1",
    instruction="Generate a summary of the following dialogue snippet:",
)

#: D-118: ALCE's ASQA prompt (``prompts/asqa_default.json``, commit in ``ALCE_COMMIT``): its
#: instruction verbatim, and 2 of its 4 worked examples drawn per run from the run seed. Sent as
#: chat turns (D-110): ALCE's open ``Answer:`` label is dropped, and there is no system message
#: (D-016).
ASQA_ALCE_VANILLA = FewShotQAPromptTemplate(
    name="asqa_alce_vanilla",
    version="v1",
    instruction=(
        "Instruction: Write an accurate, engaging, and concise answer for the given question using "
        "only the provided search results (some of which might be irrelevant) and cite them "
        "properly. Use an unbiased and journalistic tone. Always cite for any factual claim. When "
        "citing several search results, use [1][2][3]. Cite at least one document and at most "
        "three documents in each sentence. If multiple documents support the sentence, only cite "
        "a minimum sufficient subset of the documents."
    ),
    examples=ALCE_ASQA_EXAMPLES,
    n_examples=2,
)

#: D-136: ALCE's ASQA instruction with no worked examples, the second setting of the ASQA GRPO
#: memory test. Not an evaluation prompt: T0-T4 use ``ASQA_ALCE_VANILLA`` (D-118).
ASQA_ALCE_ZERO_SHOT = FewShotQAPromptTemplate(
    name="asqa_alce_zero_shot",
    version="v1",
    instruction=ASQA_ALCE_VANILLA.instruction,
    examples=(),
    n_examples=0,
)

#: D-208: the T0 prompt control for the T6 p10 edit, which makes summaries name the article's
#: topic instead of stating what happened. D-016's layout with a different instruction. Not an
#: evaluation prompt: T0-T6 use ``XSUM_ONE_SENTENCE``.
XSUM_TOPIC_PHRASE = PromptTemplate(
    name="xsum_topic_phrase",
    version="v1",
    instruction="Describe in one phrase what the following article is about:",
)

#: D-159: RAGTruth's released prompt for each source, sent unchanged; one template for its three
#: task types.
RAGTRUTH_RELEASED_PROMPT = VerbatimPromptTemplate(name="ragtruth_released_prompt", version="v1")

#: Dataset name -> the Generator's template. A dataset without an entry cannot be generated for;
#: its wording is decided when its loader arrives (D-016). ASQA's training split has its
#: evaluation template, so T5 trains on T0's prompt (D-111, D-136). RAGTruth's datasets send the
#: released prompt unchanged (D-159).
TEMPLATES: dict[str, PromptTemplate | FewShotQAPromptTemplate | VerbatimPromptTemplate] = {
    "tier1_xsum": XSUM_ONE_SENTENCE,
    "tier1_cnndm": CNNDM_THREE_SENTENCES,
    "tier1_samsum": SAMSUM_DIALOGUE_SNIPPET,
    "tier2_asqa": ASQA_ALCE_VANILLA,
    "tier2_asqa_train": ASQA_ALCE_VANILLA,
    **{name: RAGTRUTH_RELEASED_PROMPT for name in ("tier3_ragtruth_qa", "tier3_ragtruth_summary")},
}

#: Template name -> every first-generation template, for ``training.prompt_template`` (D-136) and
#: ``topology.prompt_template`` (D-208).
TEMPLATES_BY_NAME: dict[str, PromptTemplate | FewShotQAPromptTemplate | VerbatimPromptTemplate] = {
    template.name: template
    for template in (*TEMPLATES.values(), ASQA_ALCE_ZERO_SHOT, XSUM_TOPIC_PHRASE)
}


@dataclass(frozen=True, slots=True)
class CritiqueRevisePromptTemplate:
    """A versioned instruction for T2's critique-informed revision turn (D-043).

    Unlike :class:`PromptTemplate`, this also renders the article, the Generator's own prior
    summary, and the Critic's critique text, so the Generator revises against external feedback.

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The line sent before the article, the prior summary, and the critique.
        source_noun: What the source text is called in the prompt, as its block label. Taken
            word for word from the dataset's T0 prompt (D-227).
    """

    name: str
    version: str
    instruction: str
    source_noun: str = "article"

    def render(self, example: Example, previous_output: str, critique: str) -> str:
        """The full user message for one critique-revise call.

        Args:
            example: The item under work; its ``source`` is the text to check against.
            previous_output: The Generator's own most recent summary, before this critique.
            critique: The Critic's message about ``previous_output``.

        Returns:
            The instruction, the article, the prior summary, and the critique.
        """
        return (
            f"{self.instruction}\n\n"
            f"{self.source_noun.capitalize()}:\n{example.source}\n\n"
            f"Summary:\n{previous_output}\n\n"
            f"Critique:\n{critique}"
        )

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


@dataclass(frozen=True, slots=True)
class QACritiqueRevisePromptTemplate(CritiqueRevisePromptTemplate):
    """T2's revision turn for grounded QA (D-238), in T1's ASQA layout (D-150).

    ``Question:`` and the passages in ALCE's format take the place of the article block, and the
    prior output is labelled ``Answer``.
    """

    def render(self, example: Example, previous_output: str, critique: str) -> str:
        """The full user message for one critique-revise call.

        Args:
            example: The item under work: its ``question``, and its passages as ``source``.
            previous_output: The Generator's own most recent answer, before this critique.
            critique: The Critic's message about ``previous_output``.

        Returns:
            The instruction, the question and passages, the prior answer, and the critique.

        Raises:
            AgentError: If the example has no question.
        """
        if example.question is None:
            raise AgentError(f"{self.label} needs a question; example {example.id!r} has none")
        return (
            f"{self.instruction}\n\n"
            f"Question: {example.question}\n\n{example.source}\n\n"
            f"Answer:\n{previous_output}\n\n"
            f"Critique:\n{critique}"
        )


@dataclass(frozen=True, slots=True)
class ReleasedPromptCritiqueRevisePromptTemplate(CritiqueRevisePromptTemplate):
    """T2's revision turn on RAGTruth Summary (D-239), around the item's released request.

    The request, without its closing ``output:`` cue, takes the place of the article block under
    a ``Request:`` label, as the Critic shows it, so the word limit reaches every revision in
    RAGTruth's own words (D-191). The instruction names the evidence; ``source_noun`` is unused.
    """

    #: The prior output's block label.
    DRAFT_LABEL: ClassVar[str] = "Summary"

    def render(self, example: Example, previous_output: str, critique: str) -> str:
        """The full user message for one critique-revise call.

        Args:
            example: The item under work; its ``source`` is the released prompt.
            previous_output: The Generator's own most recent output, before this critique.
            critique: The Critic's message about ``previous_output``.

        Returns:
            The instruction, the request, the prior output, and the critique.
        """
        return (
            f"{self.instruction}\n\n"
            f"Request:\n{released_request(example.source)}\n\n"
            f"{self.DRAFT_LABEL}:\n{previous_output}\n\n"
            f"Critique:\n{critique}"
        )


@dataclass(frozen=True, slots=True)
class ReleasedPromptQACritiqueRevisePromptTemplate(ReleasedPromptCritiqueRevisePromptTemplate):
    """T2's revision turn on RAGTruth QA (D-239): the prior output is an ``Answer``. The request
    keeps the question, the passages and the fallback sentence for unanswerable questions."""

    DRAFT_LABEL: ClassVar[str] = "Answer"


#: D-043: same one-sentence length as D-016/D-042, zero-shot, task-only wording.
XSUM_CRITIQUE_REVISE = CritiqueRevisePromptTemplate(
    name="xsum_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "article as evidence. If the critique found no problems, repeat the summary unchanged. "
        "Reply with only the corrected one-sentence summary."
    ),
)

#: D-043: same layout as XSUM_CRITIQUE_REVISE, with D-037's three-sentence count.
CNNDM_CRITIQUE_REVISE = CritiqueRevisePromptTemplate(
    name="cnndm_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "article as evidence. If the critique found no problems, repeat the summary unchanged. "
        "Reply with only the corrected three-sentence summary."
    ),
)

#: D-227: same layout as XSUM_CRITIQUE_REVISE, with D-043's source noun and, as D-043 sets no
#: length, no sentence count.
SAMSUM_CRITIQUE_REVISE = CritiqueRevisePromptTemplate(
    name="samsum_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "dialogue snippet as evidence. If the critique found no problems, repeat the summary "
        "unchanged. Reply with only the corrected summary."
    ),
    source_noun="dialogue snippet",
)

#: D-238: XSUM_CRITIQUE_REVISE's frame with T0's ALCE nouns; in place of T0's sentence count it
#: restates T0's ALCE style and citation sentences (D-118), as T1's ASQA refine does (D-150).
ASQA_CRITIQUE_REVISE = QACritiqueRevisePromptTemplate(
    name="asqa_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the answer below to fix the problems raised in the critique, using only the "
        "search results as evidence. Write an accurate, engaging, and concise answer in an "
        "unbiased and journalistic tone. Always cite for any factual claim. When citing several "
        "search results, use [1][2][3]. Cite at least one document and at most three documents "
        "in each sentence. If multiple documents support the sentence, only cite a minimum "
        "sufficient subset of the documents. If the critique found no problems, repeat the "
        "answer unchanged. Reply with only the corrected answer."
    ),
    source_noun="search results",
)

#: D-239: XSUM_CRITIQUE_REVISE's frame with "answer" and T0's "passages"; in place of a sentence
#: count, "following the request below", as T1's RAGTruth QA refine (D-191).
RAGTRUTH_QA_CRITIQUE_REVISE = ReleasedPromptQACritiqueRevisePromptTemplate(
    name="ragtruth_qa_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the answer below to fix the problems raised in the critique, following the "
        "request below and using only the passages as evidence. If the critique found no "
        "problems, repeat the answer unchanged. Reply with only the corrected answer."
    ),
)

#: D-239: XSUM_CRITIQUE_REVISE's frame with T0's "news"; in place of a sentence count, the
#: request with its word limit, as T1's RAGTruth Summary refine (D-191).
RAGTRUTH_SUMMARY_CRITIQUE_REVISE = ReleasedPromptCritiqueRevisePromptTemplate(
    name="ragtruth_summary_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, following the "
        "request below, including its word limit, and using only the news as evidence. If the "
        "critique found no problems, repeat the summary unchanged. Reply with only the "
        "corrected summary."
    ),
)

#: Dataset name -> the Generator's T2 critique-revise template. Mirrors TEMPLATES' per-dataset
#: sentence counts; a dataset without an entry cannot be critique-revised for.
CRITIQUE_REVISE_TEMPLATES: dict[str, CritiqueRevisePromptTemplate] = {
    "tier1_xsum": XSUM_CRITIQUE_REVISE,
    "tier1_cnndm": CNNDM_CRITIQUE_REVISE,
    "tier1_samsum": SAMSUM_CRITIQUE_REVISE,
    "tier2_asqa": ASQA_CRITIQUE_REVISE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_CRITIQUE_REVISE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_CRITIQUE_REVISE,
}


@AGENTS.register("generator")
class Generator(Agent):
    """Writes the output for an example with one model call, or rewrites it from feedback.

    Which prompt is sent is decided by the history alone, never by ``round_index``: an empty
    history gets the initial template, unchanged from T0 (D-016); a history ending in
    self-feedback gets T1's refine template (D-101); a history ending in the Critic's message
    gets T2's critique-revise template (D-043), reading the Generator's own prior summary from the
    message before it. The Generator never branches on which topology is running it.

    Args:
        cfg: Selects the prompt templates by dataset, or the initial one by name when
            ``cfg.prompt_template`` is set (D-208), and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If no initial-generation template exists for the dataset, or the named one
            is unknown or of a different kind from the dataset's.
    """

    ROLE = "generator"

    #: D-044/D-048: persona line folded into the user prompt for every call that asks for it
    #: (T2; T0 sets ``state.include_role_preface=False`` and keeps D-016's original zero-shot
    #: baseline). No call ever sends this as a separate system message -- that's D-048,
    #: superseding D-045's system-message delivery. Short and task-only, sized for small 7-8B
    #: models; task-specific instructions still come from the per-call templates above.
    SYSTEM_PROMPT = (
        "You are a summarization assistant. Follow the instruction exactly and reply with only "
        "the requested summary."
    )

    #: D-238: ``SYSTEM_PROMPT`` with "answer" for "summary", for an example with a question
    #: (ASQA). Only T2 sends a persona line, so no other topology's prompt changes.
    QA_SYSTEM_PROMPT = (
        "You are a question-answering assistant. Follow the instruction exactly and reply with "
        "only the requested answer."
    )

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        self._dataset = cfg.dataset
        try:
            self._template = TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Generator prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(TEMPLATES))}"
            ) from None
        if cfg.prompt_template is not None:
            self._template = _named_template(cfg.prompt_template, self._template)
        self._refine_template = REFINE_TEMPLATES.get(cfg.dataset)
        self._critique_revise_template = CRITIQUE_REVISE_TEMPLATES.get(cfg.dataset)
        # Drawn once per run, so every question in the run sees the same worked examples (D-118).
        self._drawn = self._template.drawn_examples(cfg.seed)
        self._initial_turns = self._template.turns(cfg.seed)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """Every template this role may send, and the run's drawn worked examples, if any.

        A few-shot initial template adds ``<name>_examples``: the drawn examples' source IDs, in
        the order they are sent (D-118).
        """
        templates = {self._template.name: self._template.label}
        if self._drawn:
            templates[f"{self._template.name}_examples"] = ",".join(
                example.source_id for example in self._drawn
            )
        if self._refine_template is not None:
            templates[self._refine_template.name] = self._refine_template.label
        if self._critique_revise_template is not None:
            templates[self._critique_revise_template.name] = self._critique_revise_template.label
        return templates

    def act(self, state: AgentState) -> Message:
        """Write the first summary, rewrite it from self-feedback (T1), or revise it (T2).

        Args:
            state: The example, the history so far and the round. ``state.include_role_preface``
                decides whether ``SYSTEM_PROMPT`` is prepended to this call's user prompt
                (D-048); T0 and T1 set it False.

        Returns:
            The generated text as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history ends in a message this role does not answer, or a needed
                template is missing for the dataset.
            ServingError: If the model call fails.
        """
        turns: tuple[tuple[str, str], ...] = ()
        if not state.history:
            prompt = self._template.render(state.example)
            turns = self._initial_turns
        elif state.history[-1].role == _SELF_FEEDBACK_ROLE:
            prompt, turns = self._refine_prompt(state)
        elif state.history[-1].role == _CRITIC_ROLE:
            prompt = self._critique_revise_prompt(state)
        else:
            raise AgentError(
                f"the Generator does not answer a history ending in {state.history[-1].role!r}"
            )
        if state.include_role_preface:
            preface = (
                self.SYSTEM_PROMPT if state.example.question is None else self.QA_SYSTEM_PROMPT
            )
            prompt = f"{preface}\n\n{prompt}"
        if turns:
            completion = self._client.complete(prompt, seed=self._seed, turns=turns)
        else:
            completion = self._client.complete(prompt, seed=self._seed)
        return self._message(state, completion)

    def _refine_prompt(self, state: AgentState) -> tuple[str, tuple[tuple[str, str], ...]]:
        if self._refine_template is None:
            raise AgentError(
                f"no refine prompt template for dataset {self._dataset!r}; available: "
                f"{', '.join(sorted(REFINE_TEMPLATES))}"
            )
        roles = [message.role for message in state.history]
        expected = [_SELF_FEEDBACK_ROLE if i % 2 else self.ROLE for i in range(len(roles))]
        if roles != expected:
            raise AgentError(
                "refine needs summaries and self-feedback alternating from the first summary, "
                f"got roles {roles}"
            )
        return (
            self._refine_template.render(state.example, state.history),
            self._refine_template.turns(),
        )

    def _critique_revise_prompt(self, state: AgentState) -> str:
        if self._critique_revise_template is None:
            raise AgentError(f"no Generator critique-revise template for dataset {self._dataset!r}")
        if len(state.history) < 2:
            raise AgentError(
                "a critique-revise round needs the Generator's prior summary followed by "
                "the Critic's critique in history"
            )
        return self._critique_revise_template.render(
            state.example, state.history[-2].content, state.history[-1].content
        )


def _named_template(
    name: str, default: PromptTemplate | FewShotQAPromptTemplate | VerbatimPromptTemplate
) -> PromptTemplate | FewShotQAPromptTemplate | VerbatimPromptTemplate:
    """The first-generation template called ``name``, if it is the same kind as ``default``.

    A summarisation dataset can take another plain instruction, but never a few-shot QA or
    verbatim template, whose rendering expects different examples (D-208).
    """
    try:
        template = TEMPLATES_BY_NAME[name]
    except KeyError:
        raise AgentError(
            f"no Generator prompt template named {name!r}; available: "
            f"{', '.join(sorted(TEMPLATES_BY_NAME))}"
        ) from None
    if type(template) is not type(default):
        raise AgentError(
            f"prompt template {name!r} is a {type(template).__name__}, but the dataset's "
            f"template {default.name!r} is a {type(default).__name__}"
        )
    return template
