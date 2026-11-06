"""The Generator role: writes the output from the source text, with a versioned prompt (D-016),
and in T1 Self-Refine rewrites it from the feedback on it (D-101)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .self_refine_examples import XSUM_SELF_REFINE_EXAMPLES, FewShotExample

__all__ = [
    "CNNDM_CRITIQUE_REVISE",
    "CNNDM_THREE_SENTENCES",
    "CRITIQUE_REVISE_TEMPLATES",
    "REFINE_TEMPLATES",
    "SAMSUM_CRITIQUE_REVISE",
    "SAMSUM_DIALOGUE_SNIPPET",
    "TEMPLATES",
    "XSUM_CRITIQUE_REVISE",
    "XSUM_ONE_SENTENCE",
    "XSUM_SELF_REFINE",
    "CritiqueRevisePromptTemplate",
    "Generator",
    "PromptTemplate",
    "SelfRefinePromptTemplate",
]

#: Role whose message the refine step answers (D-101).
_SELF_FEEDBACK_ROLE = "self_feedback"
#: Role whose message the critique-revise step answers (D-043); ``CriticNoNLI`` keeps it.
_CRITIC_ROLE = "critic"


@dataclass(frozen=True, slots=True)
class PromptTemplate(VersionedTemplate):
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
class SelfRefinePromptTemplate(VersionedTemplate):
    """A versioned few-shot instruction for Self-Refine's refine step, sent as chat turns (D-110).

    The item under work is shown with every earlier summary and the feedback on each, oldest
    first: the refine step sees its whole history (Madaan et al. 2023, §2, Eq. 4). Each worked
    example is one earlier user message (the instruction, its article, its draft as summary 1 and
    that draft's feedback) answered by one assistant message (its revision). The item under work
    is the final user message, opened by ``target_label`` so that it is not mistaken for another
    example.

    Attributes:
        instruction: The task, repeated at the top of every user message.
        target_label: The line that opens the final user message, naming it as the item to
            rewrite.
        examples: Worked examples, all sent, in this order.
    """

    instruction: str
    target_label: str
    examples: tuple[FewShotExample, ...]

    def turns(self) -> tuple[tuple[str, str], ...]:
        """The worked examples as (user, assistant) message pairs, oldest first.

        Returns:
            One pair per example: the instruction with its article, draft and feedback, then its
            revised summary.
        """
        return tuple(
            (self._body(e.article, [(e.draft, e.feedback)]), e.revised) for e in self.examples
        )

    def render(self, example: Example, history: Sequence[Message]) -> str:
        """The final user message for one refine call.

        Args:
            example: The item under work; its ``source`` is the article.
            history: Summaries and feedback alternating, oldest first, ending in feedback.

        Returns:
            The instruction, ``target_label``, then the article and the numbered summaries and
            feedback.
        """
        pairs = [(s.content, f.content) for s, f in zip(history[0::2], history[1::2], strict=True)]
        return self._body(example.source, pairs, self.target_label)

    def _body(
        self, article: str, pairs: Sequence[tuple[str, str]], label: str | None = None
    ) -> str:
        blocks = [self.instruction, *([label] if label else []), f"Article:\n{article}"]
        for number, (summary, feedback) in enumerate(pairs, start=1):
            blocks += [f"Summary {number}:\n{summary}", f"Feedback {number}:\n{feedback}"]
        return "\n\n".join(blocks)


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

#: D-104 wording: rewrite the latest summary from its feedback, using only the article. "One
#: sentence" restates D-016's task format; it is not length feedback. D-110 layout: chat turns,
#: and the item under work labelled explicitly.
XSUM_SELF_REFINE = SelfRefinePromptTemplate(
    name="xsum_self_refine",
    version="v2",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback. Use "
        "only information stated in the article. Keep it to one sentence. Reply with only the "
        "rewritten summary."
    ),
    target_label="Now rewrite the latest summary of the article below.",
    examples=XSUM_SELF_REFINE_EXAMPLES,
)

#: Dataset name -> the Generator's template. A dataset without an entry cannot be generated for;
#: its wording is decided when its loader arrives (D-016).
TEMPLATES: dict[str, PromptTemplate] = {
    "tier1_xsum": XSUM_ONE_SENTENCE,
    "tier1_cnndm": CNNDM_THREE_SENTENCES,
    "tier1_samsum": SAMSUM_DIALOGUE_SNIPPET,
}

#: Dataset name -> the refine template. XSum only (D-105): another dataset gets one with worked
#: examples from its own train split.
REFINE_TEMPLATES: dict[str, SelfRefinePromptTemplate] = {"tier1_xsum": XSUM_SELF_REFINE}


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
            word for word from the dataset's T0 prompt (D-179).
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

#: D-179: same layout as XSUM_CRITIQUE_REVISE, with D-043's source noun and, as D-043 sets no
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

#: Dataset name -> the Generator's T2 critique-revise template. Mirrors TEMPLATES' per-dataset
#: sentence counts; a dataset without an entry cannot be critique-revised for.
CRITIQUE_REVISE_TEMPLATES: dict[str, CritiqueRevisePromptTemplate] = {
    "tier1_xsum": XSUM_CRITIQUE_REVISE,
    "tier1_cnndm": CNNDM_CRITIQUE_REVISE,
    "tier1_samsum": SAMSUM_CRITIQUE_REVISE,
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
        cfg: Selects the prompt templates by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If no initial-generation template exists for the dataset.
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
        self._refine_template = REFINE_TEMPLATES.get(cfg.dataset)
        self._critique_revise_template = CRITIQUE_REVISE_TEMPLATES.get(cfg.dataset)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """Every template this role may send: the initial one, and T1's and T2's when present."""
        templates = {self._template.name: self._template.label}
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
        elif state.history[-1].role == _SELF_FEEDBACK_ROLE:
            prompt, turns = self._refine_prompt(state)
        elif state.history[-1].role == _CRITIC_ROLE:
            prompt = self._critique_revise_prompt(state)
        else:
            raise AgentError(
                f"the Generator does not answer a history ending in {state.history[-1].role!r}"
            )
        if state.include_role_preface:
            prompt = f"{self.SYSTEM_PROMPT}\n\n{prompt}"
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
