"""T1 Self-Refine on CNN/DM, SAMSum and RAGTruth (D-191): templates, worked examples, the leak
check and the metric suites. CPU, offline."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from factagent_bench.agents import AgentError
from factagent_bench.agents.self_feedback import FEEDBACK_TEMPLATES, STOP_WORD
from factagent_bench.agents.self_refine_examples import (
    CNNDM_SELF_REFINE_EXAMPLES,
    RAGTRUTH_QA_SELF_REFINE_EXAMPLES,
    RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES,
    SAMSUM_SELF_REFINE_EXAMPLES,
)
from factagent_bench.agents.self_refine_prompts import REFINE_TEMPLATES, released_request
from factagent_bench.config import MetricsConfig, WorkedExampleOverlapConfig, load_config
from factagent_bench.registry import METRICS
from factagent_bench.types import Example, Message, TokenCost

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

EXAMPLES = {
    "tier1_cnndm": CNNDM_SELF_REFINE_EXAMPLES,
    "tier1_samsum": SAMSUM_SELF_REFINE_EXAMPLES,
    "tier3_ragtruth_qa": RAGTRUTH_QA_SELF_REFINE_EXAMPLES,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES,
}
LABELS = {
    "tier1_cnndm": ("cnndm_self_feedback@v1", "cnndm_self_refine@v1"),
    "tier1_samsum": ("samsum_self_feedback@v1", "samsum_self_refine@v1"),
    "tier3_ragtruth_qa": ("ragtruth_qa_self_feedback@v1", "ragtruth_qa_self_refine@v1"),
    "tier3_ragtruth_summary": (
        "ragtruth_summary_self_feedback@v1",
        "ragtruth_summary_self_refine@v1",
    ),
}
#: Whitespace word counts of each example's source: the train items closest to the evaluation
#: median (D-191: CNN/DM 604, SAMSum 78.5, RAGTruth QA 272, RAGTruth Summary 431.5).
WORDS = {
    "tier1_cnndm": [604, 604, 604],
    "tier1_samsum": [79, 79, 78],
    "tier3_ragtruth_qa": [271, 271, 273],
    "tier3_ragtruth_summary": [432, 430, 433],
}
RAGTRUTH_PROMPT = (
    "Briefly answer the following question:\nwhy is the sky blue\nBear in mind that your "
    "response should be strictly based on the following three passages:\npassage 1:Air "
    "scatters blue light.\n\npassage 2:x\n\npassage 3:y\n\nIn case the passages do not contain "
    'the necessary information to answer the question, please reply with: "Unable to answer '
    'based on given passages."\noutput:'
)


def _example(dataset: str, source: str) -> Example:
    return Example(
        id="FAKE_1",
        tier=3 if dataset.startswith("tier3") else 1,
        task="t",
        source=source,
        evidence="e",
        reference="r",
    )


def _history() -> list[Message]:
    cost = TokenCost(1, 1)
    return [
        Message("generator", "DRAFT", 0, cost, 0.0, "stop"),
        Message("self_feedback", "- FEEDBACK", 0, cost, 0.0, "stop"),
    ]


@pytest.mark.parametrize("dataset", sorted(EXAMPLES))
class TestTemplates:
    def test_registered_with_their_labels_and_examples(self, dataset):
        feedback, refine = FEEDBACK_TEMPLATES[dataset], REFINE_TEMPLATES[dataset]
        assert (feedback.label, refine.label) == LABELS[dataset]
        assert feedback.examples is EXAMPLES[dataset] is refine.examples
        assert STOP_WORD in feedback.instruction

    def test_feedback_turns_follow_d103s_pattern(self, dataset):
        first, second, third = EXAMPLES[dataset]
        turns = FEEDBACK_TEMPLATES[dataset].turns()
        assert [answer for _, answer in turns] == [first.feedback, STOP_WORD, third.feedback]
        assert turns[1][0].endswith(second.revised)

    def test_refine_turns_answer_with_each_revision(self, dataset):
        turns = REFINE_TEMPLATES[dataset].turns()
        assert [answer for _, answer in turns] == [e.revised for e in EXAMPLES[dataset]]


class TestSources:
    def test_cnndm_and_samsum_show_the_source_under_its_label(self):
        history = _history()
        cnndm = REFINE_TEMPLATES["tier1_cnndm"].render(_example("tier1_cnndm", "ART"), history)
        samsum = FEEDBACK_TEMPLATES["tier1_samsum"].render(_example("tier1_samsum", "DIA"), "S")
        assert "\n\nArticle:\nART\n\nSummary 1:\nDRAFT\n\nFeedback 1:\n- FEEDBACK" in cnndm
        assert samsum.endswith(
            "Now check the summary of the dialogue below.\n\nDialogue:\nDIA\n\nSummary:\nS"
        )

    def test_ragtruth_shows_the_released_request_without_its_cue(self):
        example = _example("tier3_ragtruth_qa", RAGTRUTH_PROMPT)
        message = REFINE_TEMPLATES["tier3_ragtruth_qa"].render(example, _history())
        request = RAGTRUTH_PROMPT.removesuffix("\noutput:")
        assert message.endswith(f"{request}\n\nAnswer 1:\nDRAFT\n\nFeedback 1:\n- FEEDBACK")
        assert "output:" not in message
        assert "Article:" not in message

    def test_a_prompt_without_the_cue_is_refused(self):
        with pytest.raises(AgentError, match="output:"):
            released_request("Briefly answer the following question:\nwhy")
        example = _example("tier3_ragtruth_summary", "no cue")
        with pytest.raises(AgentError, match="output:"):
            FEEDBACK_TEMPLATES["tier3_ragtruth_summary"].render(example, "S")

    def test_every_ragtruth_example_source_is_a_released_prompt(self):
        for dataset in ("tier3_ragtruth_qa", "tier3_ragtruth_summary"):
            for example in EXAMPLES[dataset]:
                assert example.article.endswith("\noutput:")


@pytest.mark.parametrize("dataset", sorted(EXAMPLES))
class TestExamples:
    def test_three_at_the_d191_lengths(self, dataset):
        assert [len(e.article.split()) for e in EXAMPLES[dataset]] == WORDS[dataset]

    def test_none_is_in_the_frozen_evaluation_sample(self, dataset):
        sample = yaml.safe_load((CONFIGS / "data" / f"{dataset}_sample.yaml").read_text())
        ids = {str(i) for i in sample["data"]["sample_ids"]}
        assert not {e.source_id for e in EXAMPLES[dataset]} & ids

    def test_two_feedback_lines_each_quoting_the_draft_and_not_the_revision(self, dataset):
        for example in EXAMPLES[dataset]:
            lines = example.feedback.split("\n")
            assert len(lines) == 2
            quotes = [re.match(r'- "([^"]+)": ', line).group(1) for line in lines]
            assert all(q in example.draft and q not in example.revised for q in quotes)


OVERLAP = {
    "tier1_cnndm": "cnndm_self_refine_example_overlap",
    "tier1_samsum": "samsum_self_refine_example_overlap",
    "tier3_ragtruth_qa": "ragtruth_qa_self_refine_example_overlap",
    "tier3_ragtruth_summary": "ragtruth_summary_self_refine_example_overlap",
}


def _flags(dataset, outputs, evidence="Unrelated text about something else entirely."):
    cfg = MetricsConfig(device="cpu", worked_example_overlap=WorkedExampleOverlapConfig(8))
    metric = METRICS.build(OVERLAP[dataset], cfg)
    rows = metric.score(outputs, ["ref"] * len(outputs), [evidence] * len(outputs))
    return [row["self_refine_example_overlap"] for row in rows]


@pytest.mark.parametrize("dataset", sorted(EXAMPLES))
class TestOverlap:
    def test_every_part_of_every_example_is_checked(self, dataset):
        for e in EXAMPLES[dataset]:
            assert _flags(dataset, [e.draft, e.revised, e.feedback]) == [1.0, 1.0, 1.0]

    def test_an_unrelated_output_and_a_run_in_the_own_source_are_not_flagged(self, dataset):
        revised = EXAMPLES[dataset][0].revised
        assert _flags(dataset, ["A short summary of some other text."]) == [0.0]
        assert _flags(dataset, [revised], evidence=f"Intro. {revised} More.") == [0.0]

    def test_in_the_datasets_suite_under_d151s_key(self, dataset):
        cfg = load_config(CONFIGS / "data" / f"{dataset}.yaml", ["run.owner=sameer"])
        assert OVERLAP[dataset] in cfg.metrics.suite
        assert METRICS.get(OVERLAP[dataset]).KEYS == ("self_refine_example_overlap",)


def test_ragtruths_shared_prompt_wording_is_not_counted_as_copying():
    instruction = "Bear in mind that your response should be strictly based on the following"
    assert _flags("tier3_ragtruth_qa", [instruction]) == [0.0]


def test_cnndm_and_samsum_suites_keep_the_base_suite():
    base = MetricsConfig().suite
    for dataset in ("tier1_cnndm", "tier1_samsum"):
        suite = load_config(
            CONFIGS / "data" / f"{dataset}.yaml", ["run.owner=sameer"]
        ).metrics.suite
        assert suite[: len(base)] == base
