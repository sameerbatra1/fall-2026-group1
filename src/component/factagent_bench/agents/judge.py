"""The Judge role of T3: says whether one summary is faithful to its article, one summary per
call, and breaks ties with a seeded coin flip (D-174)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..seeding import make_sampling_rng
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate

__all__ = ["JUDGE_TEMPLATES", "XSUM_JUDGE", "Judge", "JudgePromptTemplate"]

#: Bytes of the SHA-256 digest that seed one example's coin flip: 4 bytes fit any seed range.
_TIE_SEED_BYTES = 4
#: Characters stripped from the reply's first word before it is read, e.g. "**Yes.**".
_REPLY_PUNCTUATION = "*_.,:;!\"'`"


@dataclass(frozen=True, slots=True)
class JudgePromptTemplate(VersionedTemplate):
    """A versioned yes/no faithfulness question about one summary.

    Attributes:
        instruction: The question, sent before the article and the summary.
        yes: The reply word that means faithful, compared in lower case.
        no: The reply word that means unfaithful, compared in lower case.
    """

    instruction: str
    yes: str
    no: str

    def render(self, example: Example, summary: str) -> str:
        """The full user message for one judgement.

        Args:
            example: The item under work; its ``source`` is the article.
            summary: The summary being judged.

        Returns:
            The instruction, the article, then the summary.
        """
        return f"{self.instruction}\n\nArticle:\n{example.source}\n\nSummary:\n{summary}"


#: D-174: one summary per call, so the judge has no position to prefer, and the same question can
#: be checked on AggreFact-XSum's human labels before the judge backbone is chosen.
XSUM_JUDGE = JudgePromptTemplate(
    name="xsum_judge",
    version="v1",
    instruction=(
        "Is every fact in the summary below supported by the article? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
)

#: Dataset name -> the Judge's template. A dataset without an entry cannot be judged.
JUDGE_TEMPLATES: dict[str, JudgePromptTemplate] = {
    "tier1_xsum": XSUM_JUDGE,
}


@AGENTS.register("judge")
class Judge(Agent):
    """Judges the summary in the last message of ``state.history`` against the article.

    Args:
        cfg: Selects the template by dataset and supplies the request seed, which also seeds the
            coin flip.
        client: The serving client.

    Raises:
        AgentError: If no judge template exists for the dataset.
    """

    ROLE = "judge"

    #: Folded into the user prompt only when a topology asks for it; T3 does not (D-174).
    SYSTEM_PROMPT = (
        "You are a fact-checking assistant. Follow the instruction exactly and reply with only "
        "the requested answer."
    )

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = JUDGE_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Judge prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(JUDGE_TEMPLATES))}"
            ) from None

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Judge the summary in the last message of ``state.history``.

        Args:
            state: The example and round; the last message in history holds the summary.

        Returns:
            The judge's reply as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If history is empty.
            ServingError: If the model call fails.
        """
        if not state.history:
            raise AgentError("the Judge needs a summary to judge")
        prompt = self._template.render(state.example, state.history[-1].content)
        if state.include_role_preface:
            prompt = f"{self.SYSTEM_PROMPT}\n\n{prompt}"
        return self._message(state, self._client.complete(prompt, seed=self._seed))

    def verdict(self, message: Message) -> bool | None:
        """Read a reply as faithful (True), unfaithful (False) or unreadable (None).

        Only the first word counts, ignoring case and surrounding punctuation, so "Yes." and
        "**No**" are read and "The summary is..." is not.
        """
        words = message.content.split()
        if not words:
            return None
        first = words[0].strip(_REPLY_PUNCTUATION).lower()
        if first == self._template.yes:
            return True
        if first == self._template.no:
            return False
        return None

    def tie_break(self, example: Example, n_options: int) -> int:
        """A seeded coin flip among ``n_options``, the same for the same run seed and example.

        Args:
            example: The item under work; its ID and the run seed seed the flip.
            n_options: How many options to choose among. At least 1.

        Returns:
            An index in ``range(n_options)``.
        """
        digest = hashlib.sha256(f"{self._seed}:{example.id}".encode()).digest()
        seed = int.from_bytes(digest[:_TIE_SEED_BYTES], "big")
        return make_sampling_rng(seed).randrange(n_options)
