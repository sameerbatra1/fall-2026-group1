"""T3 Debate on CNN/DM, SAMSum and ASQA (D-196) and RAGTruth (D-197): each dataset's debate, Yes/No
and tie-break prompts, and the debaters and judge built from them. CPU, offline."""

from __future__ import annotations

import pytest
from factagent_bench.agents import AgentError, DebaterA, Judge
from factagent_bench.agents.debater import DEBATE_TEMPLATES
from factagent_bench.agents.generator import TEMPLATES
from factagent_bench.agents.judge import (
    JUDGE_TEMPLATES,
    PAIRWISE_TEMPLATES,
    XSUM_JUDGE,
    XSUM_JUDGE_PAIRWISE,
)
from factagent_bench.config import AgentConfig, SamplingConfig, ServingConfig
from factagent_bench.serving import BackboneSpec, ChatClient, Completion
from factagent_bench.types import AgentState, Example, Message, TokenCost

LABELS = {
    "tier1_cnndm": ("cnndm_debate@v1", "cnndm_judge@v1", "cnndm_judge_pairwise@v1"),
    "tier1_samsum": ("samsum_debate@v1", "samsum_judge@v1", "samsum_judge_pairwise@v1"),
    "tier2_asqa": ("asqa_debate@v1", "asqa_judge@v1", "asqa_judge_pairwise@v1"),
    "tier3_ragtruth_qa": (
        "ragtruth_qa_debate@v1",
        "ragtruth_qa_judge@v1",
        "ragtruth_qa_judge_pairwise@v1",
    ),
    "tier3_ragtruth_summary": (
        "ragtruth_summary_debate@v1",
        "ragtruth_summary_judge@v1",
        "ragtruth_summary_judge_pairwise@v1",
    ),
}
#: A RAGTruth released prompt ends with this cue (D-159); the judge shows the request without it.
RELEASED = "Briefly answer the following question:\nWho won?\npassage 1: text\noutput:"
BACKBONE = BackboneSpec(
    name="fake-backbone",
    hf_path="org/fake",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)


class ScriptedClient(ChatClient):
    """Returns the scripted replies in order and records every prompt."""

    def __init__(self, replies):
        super().__init__(ServingConfig(), SamplingConfig(), BACKBONE)
        self.replies = list(replies)
        self.calls: list[str] = []

    def complete(self, prompt, seed=None, system=None, turns=()):
        self.calls.append(prompt)
        return Completion(self.replies[len(self.calls) - 1], TokenCost(10, 1), 0.1, "stop")


def _example(source="SRC", question=None):
    return Example(
        id="x1", tier=1, task="t", source=source, evidence=source, reference="r", question=question
    )


def _msg(role, text, round_index=0):
    return Message(role, text, round_index, TokenCost(1, 1), 0.0, "stop")


@pytest.mark.parametrize("dataset", sorted(LABELS))
class TestRegistered:
    def test_every_role_has_its_template(self, dataset):
        labels = (
            DEBATE_TEMPLATES[dataset].label,
            JUDGE_TEMPLATES[dataset].label,
            PAIRWISE_TEMPLATES[dataset].label,
        )
        assert labels == LABELS[dataset]

    def test_the_debaters_first_turn_is_t0s_prompt(self, dataset):
        question = "Who won?" if dataset == "tier2_asqa" else None
        example = _example(RELEASED, question=question)
        client = ScriptedClient(["a0"])
        debater = DebaterA(AgentConfig(dataset=dataset, seed=0), client)
        debater.act(AgentState(example, (), 0, include_role_preface=False))
        assert client.calls == [TEMPLATES[dataset].render(example)]
        assert set(debater.prompt_templates.values()) == {
            TEMPLATES[dataset].label,
            LABELS[dataset][0],
        }

    def test_a_debate_round_holds_the_peers_reply_and_asks_for_only_the_output(self, dataset):
        message = DEBATE_TEMPLATES[dataset].render("PEER {braces}")
        assert "\n\nPEER {braces}\n\n" in message
        assert message.endswith(("Reply with only the summary.", "Reply with only the answer."))

    def test_the_judge_reads_yes_or_no_and_a_or_b(self, dataset):
        judge = JUDGE_TEMPLATES[dataset]
        pairwise = PAIRWISE_TEMPLATES[dataset]
        assert (judge.yes, judge.no, pairwise.first, pairwise.second) == ("yes", "no", "A", "B")
        assert judge.instruction.endswith("Reply with exactly one word: Yes or No.")
        assert pairwise.instruction.endswith(
            "Reply with A or B on the first line, then one sentence saying why."
        )


class TestWording:
    def test_cnndm_debate_keeps_the_three_sentence_task(self):
        assert DEBATE_TEMPLATES["tier1_cnndm"].instruction.count("three-sentence summary") == 2

    def test_cnndm_judge_asks_xsums_questions(self):
        assert JUDGE_TEMPLATES["tier1_cnndm"].instruction == XSUM_JUDGE.instruction
        assert PAIRWISE_TEMPLATES["tier1_cnndm"].instruction == XSUM_JUDGE_PAIRWISE.instruction

    def test_asqa_debate_asks_for_citations(self):
        assert "citing the search results as before" in DEBATE_TEMPLATES["tier2_asqa"].instruction

    def test_ragtruth_debate_follows_the_request(self):
        assert (
            "following the request as before" in DEBATE_TEMPLATES["tier3_ragtruth_qa"].instruction
        )
        summary = DEBATE_TEMPLATES["tier3_ragtruth_summary"].instruction
        assert "following the request as before, including its word limit" in summary


class TestSources:
    def test_xsum_messages_are_unchanged(self):
        example = _example("ART")
        assert XSUM_JUDGE.render(example, "S") == (
            f"{XSUM_JUDGE.instruction}\n\nArticle:\nART\n\nSummary:\nS"
        )
        assert XSUM_JUDGE_PAIRWISE.render(example, "S1", "S2") == (
            f"{XSUM_JUDGE_PAIRWISE.instruction}\n\nArticle:\nART\n\n"
            "Summary A:\nS1\n\nSummary B:\nS2"
        )

    def test_samsum_shows_the_dialogue(self):
        example = _example("Amy: hi\nBen: hello")
        yes_no = JUDGE_TEMPLATES["tier1_samsum"].render(example, "S")
        pairwise = PAIRWISE_TEMPLATES["tier1_samsum"].render(example, "S1", "S2")
        assert yes_no.endswith("\n\nDialogue:\nAmy: hi\nBen: hello\n\nSummary:\nS")
        assert "\n\nDialogue:\nAmy: hi\nBen: hello\n\nSummary A:\nS1\n\nSummary B:\nS2" in pairwise

    def test_asqa_shows_the_question_and_passages_and_names_answers(self):
        example = _example("Document [1](Title: T): text", question="Who won?")
        yes_no = JUDGE_TEMPLATES["tier2_asqa"].render(example, "X won [1].")
        pairwise = PAIRWISE_TEMPLATES["tier2_asqa"].render(example, "A1", "A2")
        source = "Question: Who won?\n\nDocument [1](Title: T): text"
        assert yes_no.endswith(f"\n\n{source}\n\nAnswer:\nX won [1].")
        assert pairwise.endswith(f"\n\n{source}\n\nAnswer A:\nA1\n\nAnswer B:\nA2")
        assert "Article:" not in yes_no + pairwise

    def test_asqa_without_a_question_is_refused(self):
        with pytest.raises(AgentError, match="needs a question"):
            JUDGE_TEMPLATES["tier2_asqa"].render(_example(), "S")
        with pytest.raises(AgentError, match="needs a question"):
            PAIRWISE_TEMPLATES["tier2_asqa"].render(_example(), "S1", "S2")

    @pytest.mark.parametrize(
        ("dataset", "output"),
        [("tier3_ragtruth_qa", "Answer"), ("tier3_ragtruth_summary", "Summary")],
    )
    def test_ragtruth_shows_the_request_without_its_cue(self, dataset, output):
        example = _example(RELEASED)
        yes_no = JUDGE_TEMPLATES[dataset].render(example, "X")
        pairwise = PAIRWISE_TEMPLATES[dataset].render(example, "S1", "S2")
        source = "Request:\nBriefly answer the following question:\nWho won?\npassage 1: text"
        assert yes_no.endswith(f"\n\n{source}\n\n{output}:\nX")
        assert pairwise.endswith(f"\n\n{source}\n\n{output} A:\nS1\n\n{output} B:\nS2")
        assert "output:" not in yes_no + pairwise

    def test_ragtruth_without_the_cue_is_refused(self):
        with pytest.raises(AgentError, match="must end with"):
            JUDGE_TEMPLATES["tier3_ragtruth_qa"].render(_example("no cue"), "S")

    def test_the_judge_agent_sends_its_datasets_template(self):
        client = ScriptedClient(["No"])
        judge = Judge(AgentConfig(dataset="tier1_samsum", seed=0), client)
        state = AgentState(_example("D"), (_msg("debater_a", "S"),), 2, include_role_preface=False)
        assert judge.verdict(judge.act(state)) is False
        assert client.calls == [JUDGE_TEMPLATES["tier1_samsum"].render(_example("D"), "S")]
