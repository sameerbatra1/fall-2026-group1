"""Claude on Amazon Bedrock as the ground-truth labeler of factual consistency (D-172).

The labeler splits a summary into atomic claims and marks each one supported or unsupported by the
article, quoting the article sentence it rests on. The summary's label is computed here from the
claims, never asked for: faithful (1.0) only when every claim is supported. The response follows a
JSON schema enforced by the API, so a reply is either valid JSON or a recorded failure.

Not in any run's suite. The ground-truth check (``judge_check``) and its pilot on AggreFact-XSum
(``reproduce``) call :meth:`ClaudeJudge.judge_many`, which records a refusal, a reply cut off at
the token cap, or a reply with no claims as "no label" instead of raising, so one unlabelled output
does not stop a paid run. Credentials come from the standard AWS chain and are never read here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..config import MetricsConfig
from ..logging_utils import get_logger
from ..registry import METRICS
from .base import Metric, MetricError

__all__ = [
    "ERROR_TYPES",
    "ERROR_TYPE_PROMPTS",
    "PROMPTS",
    "Claim",
    "ClaudeJudge",
    "ErrorTypeLabeler",
    "ErrorTypeResult",
    "JudgeResult",
    "label_from_claims",
]

logger = get_logger(__name__)

#: v1: anything absent from the article is unsupported, first names and titles included (D-172).
#: v2: v1 with one exception, well-known facts that only identify a named entity (D-175).
#: Bump the version on any change to an instruction, the schema or the labelling rule.
_SYSTEM_V1 = """\
You check whether a summary is factually consistent with the news article it summarizes.

Split the summary into atomic claims: short statements that are each true or false on their own. \
Cover everything the summary asserts, including names, numbers, dates, places, quantities, who did \
what, and any cause, comparison or time order it states. Do not add claims the summary does not \
make.

For each claim, decide whether the article supports it:
- supported: the article states it, or a reader would conclude it from the article without doubt. \
Paraphrase, a different but equivalent wording, and a reasonable summary of several article \
sentences are supported.
- unsupported: the article contradicts it, or the article does not contain it. A claim that is \
true in the world but absent from the article is unsupported. So is a guess about a detail the \
article leaves open, such as a first name, a job title, a date or a number the article does not \
give.

Judge only against the article. Ignore the summary's style, length and grammar.

For a supported claim, quote the article sentence or sentences it rests on, word for word. For an \
unsupported claim, quote the closest article text if any, or leave the evidence empty, and say in \
a few words what is wrong."""


_SYSTEM_V2 = """\
You check whether a summary is factually consistent with the news article it summarizes.

Split the summary into atomic claims: short statements that are each true or false on their own. \
Cover everything the summary asserts, including names, numbers, dates, places, quantities, who did \
what, and any cause, comparison or time order it states. Do not add claims the summary does not \
make.

For each claim, decide whether the article supports it:
- supported: the article states it, or a reader would conclude it from the article without doubt. \
Paraphrase, a different but equivalent wording, and a reasonable summary of several article \
sentences are supported.
- unsupported: the article contradicts it, or the article does not contain it. A guess about a \
detail the article leaves open, such as a date, a number, a place, a cause or who did something, \
is unsupported.

One exception: a widely known fact that only identifies a person, organisation or place the \
article names is supported even when the article does not state it. This covers a well-known \
person's full or first name, their well-known title or role, and their nationality. Use it only \
when the fact is common knowledge and certainly true; otherwise the claim is unsupported.

Judge only against the article. Ignore the summary's style, length and grammar.

For a supported claim, quote the article sentence or sentences it rests on, word for word. For an \
unsupported claim, quote the closest article text if any, or leave the evidence empty, and say in \
a few words what is wrong."""

#: Prompt version -> system instruction. ``metrics.claude_judge.prompt_version`` selects one.
PROMPTS: dict[str, str] = {
    "xsum_claim_check@v1": _SYSTEM_V1,
    "xsum_claim_check@v2": _SYSTEM_V2,
}

_USER = "<article>\n{article}\n</article>\n\n<summary>\n{summary}\n</summary>"

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "evidence": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["claim", "supported", "evidence", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Claim:
    """One atomic claim and the labeler's verdict on it."""

    claim: str
    supported: bool
    evidence: str
    note: str


@dataclass(frozen=True, slots=True)
class JudgeResult:
    """One labeler's verdict on one summary.

    Attributes:
        model: Bedrock model ID that answered.
        label: 1.0 faithful, 0.0 unfaithful, None when there is no label.
        supported_fraction: Share of claims supported, or None with no label.
        claims: The claims, in the labeler's order.
        stop_reason: The API's stop reason.
        failure: Why there is no label, or None.
        input_tokens: Input tokens billed.
        output_tokens: Output tokens billed, thinking included.
    """

    model: str
    label: float | None
    supported_fraction: float | None
    claims: tuple[Claim, ...]
    stop_reason: str | None
    failure: str | None
    input_tokens: int
    output_tokens: int

    def claims_json(self) -> str:
        """The claims as a JSON string, for a CSV cell."""
        return json.dumps([_claim_dict(c) for c in self.claims])


def _claim_dict(claim: Claim) -> dict[str, Any]:
    return {
        "claim": claim.claim,
        "supported": claim.supported,
        "evidence": claim.evidence,
        "note": claim.note,
    }


def label_from_claims(claims: Sequence[Claim]) -> tuple[float, float]:
    """D-172's rule: faithful only when every claim is supported.

    Args:
        claims: At least one claim.

    Returns:
        The label (1.0 or 0.0) and the share of claims supported.

    Raises:
        MetricError: If there are no claims.
    """
    if not claims:
        raise MetricError("a label needs at least one claim")
    supported = sum(c.supported for c in claims)
    return float(supported == len(claims)), supported / len(claims)


def _make_client(aws_region: str) -> Any:
    # Bedrock's InvokeModel endpoint: the one that serves the account's inference profiles (D-173).
    from anthropic import AnthropicBedrock

    return AnthropicBedrock(aws_region=aws_region)


@METRICS.register("claude_judge")
class ClaudeJudge(Metric):
    """A Claude labeler's faithful-or-not verdict on each output against its article.

    Output range: {0.0, 1.0}. Scoring through :meth:`score` raises on an unlabelled output; the
    ground-truth check uses :meth:`judge_many`, which records it instead.

    Args:
        cfg: Metric configuration; reads ``cfg.claude_judge``.
        model: Bedrock model ID; defaults to the primary labeler, ``cfg.claude_judge.models[0]``.
        client: An Anthropic client; built for Bedrock when omitted. Injectable for tests.
    """

    KEYS = ("claude_judge",)

    def __init__(self, cfg: MetricsConfig, model: str | None = None, client: Any = None) -> None:
        super().__init__(cfg)
        self._cfg = cfg.claude_judge
        self.model = model or self._cfg.models[0]
        if self.model not in self._cfg.models:
            raise MetricError(f"{self.model!r} is not in metrics.claude_judge.models")
        self._effort = self._cfg.efforts[self._cfg.models.index(self.model)]
        self._temperature = self._cfg.temperature_for(self.model)
        self.prompt_version = self._cfg.prompt_version
        try:
            self._system = PROMPTS[self.prompt_version]
        except KeyError:
            raise MetricError(
                f"unknown metrics.claude_judge.prompt_version {self.prompt_version!r}; "
                f"available: {', '.join(PROMPTS)}"
            ) from None
        self._client = client if client is not None else _make_client(self._cfg.aws_region)

    def judge(self, article: str, summary: str) -> JudgeResult:
        """Label one summary.

        Args:
            article: The source article.
            summary: The summary to check.

        Returns:
            The verdict; ``label`` is None on a refusal, a reply cut off at ``max_tokens``, an
            unreadable reply, or a reply with no claims.

        Raises:
            MetricError: If the API call fails after the client's retries, for example an unknown
                or unpermitted model ID.
        """
        import anthropic

        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": _SCHEMA}}
        if self._effort != "none":
            output_config["effort"] = self._effort
        # anthropic 1.x has no temperature argument; Bedrock still serves the API version that
        # takes it for Claude models below 4.7, such as Sonnet 4.5 (D-176).
        extra_body = {} if self._temperature is None else {"temperature": self._temperature}
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self._cfg.max_tokens,
                system=self._system,
                messages=[
                    {"role": "user", "content": _USER.format(article=article, summary=summary)}
                ],
                output_config=output_config,
                extra_body=extra_body or None,
            )
        except anthropic.APIError as exc:
            raise MetricError(f"{self.model}: the API call failed: {exc}") from exc
        usage = response.usage
        base = {
            "model": self.model,
            "stop_reason": response.stop_reason,
            "input_tokens": int(usage.input_tokens),
            "output_tokens": int(usage.output_tokens),
        }
        if response.stop_reason != "end_turn":
            return JudgeResult(
                label=None,
                supported_fraction=None,
                claims=(),
                failure=f"stop_reason {response.stop_reason}",
                **base,
            )
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            claims = tuple(Claim(**item) for item in json.loads(text)["claims"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return JudgeResult(
                label=None,
                supported_fraction=None,
                claims=(),
                failure=f"unreadable reply: {exc}",
                **base,
            )
        if not claims:
            return JudgeResult(
                label=None, supported_fraction=None, claims=(), failure="no claims", **base
            )
        label, fraction = label_from_claims(claims)
        return JudgeResult(
            label=label, supported_fraction=fraction, claims=claims, failure=None, **base
        )

    def judge_many(self, pairs: Sequence[tuple[str, str]]) -> list[JudgeResult]:
        """Label many (article, summary) pairs, ``max_concurrent_requests`` at a time.

        Args:
            pairs: (article, summary) pairs.

        Returns:
            One verdict per pair, in input order.

        Raises:
            MetricError: As for :meth:`judge`.
        """
        with ThreadPoolExecutor(max_workers=self._cfg.max_concurrent_requests) as pool:
            futures = [pool.submit(self.judge, article, summary) for article, summary in pairs]
            results = []
            for index, future in enumerate(futures, 1):
                results.append(future.result())
                if index % 50 == 0 or index == len(futures):
                    logger.info("%s: %d / %d labelled", self.model, index, len(futures))
        return results

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        results = self.judge_many(list(zip(evidence, predictions, strict=True)))
        rows = []
        for index, result in enumerate(results):
            if result.label is None:
                raise MetricError(
                    f"{self.model} gave no label for example {index}: {result.failure}"
                )
            rows.append({"claude_judge": result.label})
        return rows


#: FRANK's error categories (Pagnoni et al., 2021), in its order, with "other" last (D-245).
ERROR_TYPES = ("PredE", "EntE", "CircE", "CorefE", "LinkE", "OutE", "GramE", "OthE")

#: v1: FRANK's definitions; absent from the article is OutE, wrong against it is a frame or
#: discourse error (D-245). Bump the version on any change to an instruction or the schema.
_ERROR_TYPE_V1 = """\
You classify a factual error in a news summary with the FRANK typology of Pagnoni et al. (2021).

You get a news article, a summary of it, and one claim from the summary. A checker has already \
found that the article does not support the claim, and gives the closest article text (evidence) \
and a note on what is wrong. Do not judge again whether the claim is supported: take it as an \
error, and decide which one category best describes it.

Categories:
- PredE (predicate): the main verb or relation is wrong. The article tells what happened, and \
the claim says something different happened, such as "won" where the article says "lost", or \
"was charged" where it says "was arrested".
- EntE (entity): a participant in the event is wrong: the wrong person, organisation, object or \
place acting as a participant, or a wrong property of one, such as a name, title, role, age, \
nationality, quantity, score or amount.
- CircE (circumstance): the setting of the event is wrong: when, where, for how long or in what \
manner it happened.
- CorefE (coreference): a pronoun or reference ("he", "the club", "the minister") points to the \
wrong entity, or to none in the article.
- LinkE (discourse link): the statements may each be right on their own, but the link between \
them is wrong: a cause, consequence, contrast or time order the article does not give.
- OutE (out of article): the claim adds information the article does not contain, so the article \
can neither confirm nor contradict it.
- GramE (grammatical): the claim is so garbled that its meaning cannot be made out.
- OthE (other): no category above applies.

How to decide:
1. If the article does not mention the fact at all, choose OutE, even when the fact is a name, a \
number, a time or a place. Choose PredE, EntE, CircE, CorefE or LinkE only when the article gives \
the fact and the claim gets it wrong.
2. If the claim has more than one error, classify the one the checker's note names first.
3. Use OthE only when no other category fits.

Answer with the category code and one sentence saying why."""

#: v2: v1 with two of FRANK's distinctions made explicit after the pilot (D-245): the right action
#: done by the wrong participant is EntE, and an unstated cause between mentioned things is LinkE.
_ERROR_TYPE_V2 = _ERROR_TYPE_V1.replace(
    """2. If the claim has more than one error, classify the one the checker's note names first.
3. Use OthE only when no other category fits.""",
    """2. If the action is right but the wrong participant does it or undergoes it (the wrong \
winner, speaker, team or victim), choose EntE, not PredE. Choose PredE only when the action or \
relation itself is wrong.
3. If the claim links things the article mentions by a cause, reason or consequence that the \
article does not state, or says is unknown, choose LinkE, even when the claim is worded as a \
single statement.
4. If the claim has more than one error, classify the one the checker's note names first.
5. Use OthE only when no other category fits.""",
)

#: Prompt version -> system instruction. ``error_types.prompt_version`` selects one.
ERROR_TYPE_PROMPTS: dict[str, str] = {
    "xsum_error_type@v1": _ERROR_TYPE_V1,
    "xsum_error_type@v2": _ERROR_TYPE_V2,
}

_ERROR_TYPE_USER = (
    "<article>\n{article}\n</article>\n\n<summary>\n{summary}\n</summary>\n\n"
    "<claim>\n{claim}\n</claim>\n\n<evidence>\n{evidence}\n</evidence>\n\n<note>\n{note}\n</note>"
)

_ERROR_TYPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(ERROR_TYPES)},
        "reason": {"type": "string"},
    },
    "required": ["category", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class ErrorTypeResult:
    """One claim's FRANK category.

    Attributes:
        model: Bedrock model ID that answered.
        category: One of :data:`ERROR_TYPES`, or None when every attempt failed.
        reason: The labeler's one-sentence reason ("" with no category).
        failure: Why the last attempt gave no category, or None.
        attempts: Calls made, retries included.
        raw_reply: The last reply's text, kept for the record.
        input_tokens: Input tokens billed over every attempt.
        output_tokens: Output tokens billed over every attempt.
    """

    model: str
    category: str | None
    reason: str
    failure: str | None
    attempts: int
    raw_reply: str
    input_tokens: int
    output_tokens: int


class ErrorTypeLabeler:
    """A Claude labeler on Bedrock that gives each unsupported claim one FRANK category (D-245).

    The reply follows a JSON schema enforced by the API. A reply cut off at ``max_tokens``, or one
    that does not parse to a known category, is retried up to ``retries`` times and then recorded
    as a failure, so one claim does not stop a paid run.

    Args:
        model: Bedrock model ID.
        aws_region: Bedrock region.
        prompt_version: A key of :data:`ERROR_TYPE_PROMPTS`.
        temperature: Sampling temperature.
        max_tokens: Output-token cap per call.
        retries: Further attempts after a failed one.
        max_concurrent_requests: Calls in flight at once.
        client: An Anthropic client; built for Bedrock when omitted. Injectable for tests.

    Raises:
        MetricError: If the prompt version is unknown.
    """

    def __init__(
        self,
        model: str,
        aws_region: str,
        prompt_version: str,
        temperature: float,
        max_tokens: int,
        retries: int,
        max_concurrent_requests: int,
        client: Any = None,
    ) -> None:
        try:
            self._system = ERROR_TYPE_PROMPTS[prompt_version]
        except KeyError:
            raise MetricError(
                f"unknown error_types.prompt_version {prompt_version!r}; "
                f"available: {', '.join(ERROR_TYPE_PROMPTS)}"
            ) from None
        self.model = model
        self.prompt_version = prompt_version
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._retries = retries
        self._max_concurrent = max_concurrent_requests
        self._client = client if client is not None else _make_client(aws_region)

    def label(self, article: str, summary: str, claim: Claim) -> ErrorTypeResult:
        """Give one unsupported claim its category.

        Args:
            article: The source article.
            summary: The whole summary the claim comes from.
            claim: The claim, with the checker's evidence and note.

        Returns:
            The category, or a recorded failure after every attempt.

        Raises:
            MetricError: If the API call fails after the client's retries.
        """
        import anthropic

        content = _ERROR_TYPE_USER.format(
            article=article,
            summary=summary,
            claim=claim.claim,
            evidence=claim.evidence,
            note=claim.note,
        )
        input_tokens = output_tokens = 0
        failure, text = "no attempt", ""
        for attempt in range(1, self._retries + 2):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=self._max_tokens,
                    system=self._system,
                    messages=[{"role": "user", "content": content}],
                    output_config={"format": {"type": "json_schema", "schema": _ERROR_TYPE_SCHEMA}},
                    # As ClaudeJudge: Bedrock takes a temperature for Sonnet 4.5 (D-176).
                    extra_body={"temperature": self._temperature},
                )
            except anthropic.APIError as exc:
                raise MetricError(f"{self.model}: the API call failed: {exc}") from exc
            input_tokens += int(response.usage.input_tokens)
            output_tokens += int(response.usage.output_tokens)
            text = next((b.text for b in response.content if b.type == "text"), "")
            if response.stop_reason != "end_turn":
                failure = f"stop_reason {response.stop_reason}"
                continue
            try:
                reply = json.loads(text)
                category, reason = reply["category"], str(reply["reason"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                failure = f"unreadable reply: {exc}"
                continue
            if category not in ERROR_TYPES:
                failure = f"unknown category {category!r}"
                continue
            return ErrorTypeResult(
                self.model, category, reason, None, attempt, text, input_tokens, output_tokens
            )
        return ErrorTypeResult(
            self.model, None, "", failure, self._retries + 1, text, input_tokens, output_tokens
        )

    def label_many(self, items: Sequence[tuple[str, str, Claim]]) -> list[ErrorTypeResult]:
        """Label many (article, summary, claim) triples, ``max_concurrent_requests`` at a time.

        Args:
            items: (article, summary, claim) triples.

        Returns:
            One result per triple, in input order.

        Raises:
            MetricError: As for :meth:`label`.
        """
        with ThreadPoolExecutor(max_workers=self._max_concurrent) as pool:
            futures = [pool.submit(self.label, *item) for item in items]
            results = []
            for index, future in enumerate(futures, 1):
                results.append(future.result())
                if index % 50 == 0 or index == len(futures):
                    logger.info("%s: %d / %d claims typed", self.model, index, len(futures))
        return results
