"""T4 on RAGTruth QA and Summary (D-230): the roles' prompts around the released request, the
Verifier's check against the news or each passage, and the refusal pass. Scripted clients and a
fake NLI tool; CPU, offline."""

from __future__ import annotations

from pathlib import Path

import pytest
from factagent_bench.agents import Executor, Planner, Verifier
from factagent_bench.agents.base import AgentError
from factagent_bench.agents.planner import XSUM_SUMCOT_PLAN
from factagent_bench.agents.tools import WeakClaim
from factagent_bench.agents.verifier import (
    FACTSCORE_ATOMIC_FACTS,
    PASSAGES_REPORT,
    RAGTRUTH_QA_FALLBACK,
    REFUSED_HEADER,
    ragtruth_passages,
)
from factagent_bench.config import (
    AgentConfig,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
    load_config,
)
from factagent_bench.serving import BackboneSpec, ChatClient, Completion
from factagent_bench.topologies import PlannerExecutorVerifier
from factagent_bench.types import AgentState, Example, Message, TokenCost

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
QA_CFG = AgentConfig(dataset="tier3_ragtruth_qa", seed=0)
SUMMARY_CFG = AgentConfig(dataset="tier3_ragtruth_summary", seed=0)
T4 = TopologyConfig(name="t4_pev", max_rounds=2)

NEWS = "The council voted to close the library. It will shut in May."
SUMMARY_REQUEST = f"Summarize the following news within 20 words:\n{NEWS}"
PASSAGES = (
    "passage 1:The shop opens at 9am.\n\n"
    "passage 2:It closes at 5pm. It is shut on Sundays.\n\n"
    "passage 3:Parking is free."
)
QA_REQUEST = (
    "Briefly answer the following question:\nwhen does the shop open\n"
    "Bear in mind that your response should be strictly based on the following three passages:\n"
    f"{PASSAGES}\n"
    "In case the passages do not contain the necessary information to answer the question, "
    f'please reply with: "{RAGTRUTH_QA_FALLBACK}"'
)
CUE = "\noutput:"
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


class FakeTool:
    """Flags the claims named in ``weak`` as neutral and records every check."""

    def __init__(self, weak=()):
        self.weak = set(weak)
        self.calls: list[tuple[object, list[str]]] = []

    def _flag(self, claims):
        return [WeakClaim(claim, "NEUTRAL", 0.1) for claim in claims if claim in self.weak]

    def check_claims(self, article, claims):
        self.calls.append((article, list(claims)))
        return self._flag(claims)

    def check_claims_in(self, documents, claims):
        self.calls.append((tuple(documents), list(claims)))
        return self._flag(claims)


def _state(dataset, history=(), round_index=0):
    if dataset == "qa":
        example = Example(
            id="q1",
            tier=3,
            task="grounded_qa",
            source=QA_REQUEST + CUE,
            evidence=PASSAGES,
            reference="",
            question="when does the shop open",
        )
    else:
        example = Example(
            id="s1",
            tier=3,
            task="summarization",
            source=SUMMARY_REQUEST + CUE,
            evidence=NEWS,
            reference="",
        )
    return AgentState(example, tuple(history), round_index, include_role_preface=False)


def _msg(role, text, round_index=0):
    return Message(role, text, round_index, TokenCost(1, 1), 0.0, "stop")


class TestPlanner:
    def test_summary_asks_sumcots_questions_of_the_released_request_without_its_cue(self):
        client = ScriptedClient(["1. The council."])
        planner = Planner(SUMMARY_CFG, client)
        planner.act(_state("summary"))
        assert client.calls == [
            f"{SUMMARY_REQUEST}\n\n{XSUM_SUMCOT_PLAN.questions}\n{XSUM_SUMCOT_PLAN.answer_cue}"
        ]
        assert planner.prompt_templates == {
            "ragtruth_summary_sumcot_plan": "ragtruth_summary_sumcot_plan@v1"
        }

    def test_qa_asks_which_passages_answer_the_question(self):
        client = ScriptedClient(["Passage 1: 9am."])
        Planner(QA_CFG, client).act(_state("qa"))
        assert client.calls == [
            f"{QA_REQUEST}\n\nWhich passages answer this question, and what answer does each "
            f"give?\n{XSUM_SUMCOT_PLAN.answer_cue}"
        ]

    def test_a_source_without_the_cue_is_refused(self):
        example = Example(
            id="x",
            tier=3,
            task="summarization",
            source=SUMMARY_REQUEST,
            evidence=NEWS,
            reference="",
        )
        state = AgentState(example, (), 0, include_role_preface=False)
        with pytest.raises(AgentError, match="output:"):
            Planner(SUMMARY_CFG, ScriptedClient(["p"])).act(state)


class TestExecutor:
    def test_summary_follows_the_request_and_its_word_limit_then_revises_against_the_news(self):
        client = ScriptedClient(["d0", "d1"])
        executor = Executor(SUMMARY_CFG, client)
        history = [_msg("planner", "the plan")]
        executor.act(_state("summary", history))
        history += [_msg("executor", "d0"), _msg("verifier", "report 0")]
        executor.act(_state("summary", history, 1))
        planned = f"{SUMMARY_REQUEST}\n\n{XSUM_SUMCOT_PLAN.questions}\nthe plan\n\n"
        request = (
            "Let's integrate the above information and summarize the news, following the "
            "request above, including its word limit: Reply with only the summary."
        )
        assert client.calls == [
            f"{planned}{request}",
            f"{planned}Context: d0\nreport 0\n\n"
            f"Correct the summary so that every fact in it is supported by the news. {request}",
        ]
        assert executor.prompt_templates == {
            "ragtruth_summary_sumcot_plan": "ragtruth_summary_sumcot_plan@v1",
            "ragtruth_summary_sumcot_execute": "ragtruth_summary_sumcot_execute@v1",
        }

    def test_qa_answers_following_the_request(self):
        client = ScriptedClient(["9am."])
        Executor(QA_CFG, client).act(_state("qa", [_msg("planner", "the plan")]))
        assert client.calls[0].startswith(f"{QA_REQUEST}\n\nWhich passages answer")
        assert client.calls[0].endswith(
            "the plan\n\nLet's integrate the above information and answer the question, "
            "following the request above: Reply with only the answer."
        )
        assert CUE not in client.calls[0]


class TestVerifier:
    def test_summary_facts_are_checked_against_the_news_not_the_request(self):
        client = ScriptedClient(["- The library will close.\n- It closes in June."])
        tool = FakeTool({"It closes in June."})
        verifier = Verifier(SUMMARY_CFG, client, tool=tool)
        history = [_msg("planner", "p"), _msg("executor", "The library closes in June.")]
        report = verifier.act(_state("summary", history))
        assert client.calls == [f"{FACTSCORE_ATOMIC_FACTS.instruction} The library closes in June."]
        assert tool.calls == [(NEWS, ["The library will close.", "It closes in June."])]
        assert report.content == (
            "From another source, these facts in the summary are not supported by the news:\n"
            "- It closes in June. (neutral)"
        )
        assert verifier.is_stop(report) is False

    def test_qa_facts_are_checked_passage_by_passage_and_pass_under_the_passages_header(self):
        client = ScriptedClient(["- The shop opens at 9am."])
        tool = FakeTool()
        verifier = Verifier(QA_CFG, client, tool=tool)
        history = [_msg("planner", "p"), _msg("executor", "The shop opens at 9am.")]
        report = verifier.act(_state("qa", history))
        assert tool.calls == [
            (
                (
                    "The shop opens at 9am.",
                    "It closes at 5pm. It is shut on Sundays.",
                    "Parking is free.",
                ),
                ["The shop opens at 9am."],
            )
        ]
        assert report.content == f"{PASSAGES_REPORT.passed_header}\n- The shop opens at 9am."
        assert verifier.is_stop(report) is True

    @pytest.mark.parametrize(
        "draft",
        [
            RAGTRUTH_QA_FALLBACK,
            f" {RAGTRUTH_QA_FALLBACK}",
            f'"{RAGTRUTH_QA_FALLBACK}"',
            f"{RAGTRUTH_QA_FALLBACK} The passages do not say when it opens.",
        ],
    )
    def test_a_refusal_passes_unchecked_and_ends_the_loop(self, draft):
        client = ScriptedClient([])
        tool = FakeTool()
        verifier = Verifier(QA_CFG, client, tool=tool)
        report = verifier.act(_state("qa", [_msg("planner", "p"), _msg("executor", draft)]))
        assert client.calls == [] and tool.calls == []
        assert report.content == f"{REFUSED_HEADER}\n{draft.strip()}"
        assert report.token_cost == TokenCost.zero()
        assert verifier.is_stop(report) is True

    def test_a_mention_of_the_fallback_after_an_answer_is_checked(self):
        draft = f"It opens at 9am. Otherwise: {RAGTRUTH_QA_FALLBACK}"
        client = ScriptedClient(["- It opens at 9am.", "- Otherwise unable."])
        tool = FakeTool({"Otherwise unable."})
        verifier = Verifier(QA_CFG, client, tool=tool)
        report = verifier.act(_state("qa", [_msg("planner", "p"), _msg("executor", draft)]))
        assert len(client.calls) == 2
        assert verifier.is_stop(report) is False

    def test_summary_has_no_refusal_pass(self):
        client = ScriptedClient(["- Unable to answer."])
        tool = FakeTool({"Unable to answer."})
        verifier = Verifier(SUMMARY_CFG, client, tool=tool)
        history = [_msg("planner", "p"), _msg("executor", RAGTRUTH_QA_FALLBACK)]
        report = verifier.act(_state("summary", history))
        assert verifier.is_stop(report) is False

    def test_passages_split_on_their_markers_only(self):
        assert ragtruth_passages(PASSAGES) == [
            "The shop opens at 9am.",
            "It closes at 5pm. It is shut on Sundays.",
            "Parking is free.",
        ]
        with pytest.raises(ValueError, match="passage 1:"):
            ragtruth_passages("The shop opens at 9am.")


class TestLoop:
    def test_a_refused_draft_ends_the_loop_in_round_zero(self):
        agents = {
            "planner": Planner(QA_CFG, ScriptedClient(["None of the passages."])),
            "executor": Executor(QA_CFG, ScriptedClient([RAGTRUTH_QA_FALLBACK])),
            "verifier": Verifier(QA_CFG, ScriptedClient([]), tool=FakeTool()),
        }
        result = PlannerExecutorVerifier(T4).run(_state("qa").example, agents)
        assert result.output == RAGTRUTH_QA_FALLBACK
        assert result.converged is True
        assert result.n_rounds == 1


class TestConfigs:
    @pytest.mark.parametrize("data", ["tier3_ragtruth_qa", "tier3_ragtruth_summary"])
    @pytest.mark.parametrize("topology", ["t4_pev", "t4_pev_hetero"])
    def test_shipped_yamls_compose(self, data, topology):
        cfg = load_config(
            CONFIGS / "data" / f"{data}.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / f"{topology}.yaml"],
        )
        assert (cfg.topology.name, cfg.topology.max_rounds) == (topology, 4)
        assert cfg.data.name == data
        assert cfg.data.n_samples == 150
        assert cfg.serving.gpu_memory_utilization == 0.75

    def test_the_fallback_matches_the_qa_config(self):
        cfg = load_config(CONFIGS / "data" / "tier3_ragtruth_qa.yaml", ["run.owner=sameer"])
        assert cfg.metrics.refusal.fallback == RAGTRUTH_QA_FALLBACK
