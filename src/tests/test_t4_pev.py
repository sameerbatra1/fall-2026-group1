"""T4 Planner-Executor-Verifier: the staged loop, its early stop inside a fixed stage list, the
result contract, the three roles and their prompts, and the NLI tool's claim check. Scripted
clients and a fake NLI tool; CPU, offline."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from factagent_bench.agents import AgentError, Executor, Planner, Verifier
from factagent_bench.agents import verifier as verifier_module
from factagent_bench.agents.executor import (
    ASQA_EXECUTE,
    CNNDM_SUMCOT_EXECUTE,
    SAMSUM_SUMCOT_EXECUTE,
)
from factagent_bench.agents.generator import ASQA_ALCE_VANILLA
from factagent_bench.agents.planner import ASQA_PLAN, XSUM_SUMCOT_PLAN
from factagent_bench.agents.tools import NLIFactCheckTool, WeakClaim
from factagent_bench.agents.verifier import (
    ANSWER_REPORT,
    DIALOGUE_REPORT,
    FACTSCORE_ATOMIC_FACTS,
    FAILED_HEADER,
    PASSED_HEADER,
    WINDOW_MIN_ENTAILMENT,
    WINDOW_SIZES,
    BatchedNLIFactCheckTool,
)
from factagent_bench.config import (
    AgentConfig,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
    load_config,
)
from factagent_bench.datasets.asqa import format_passages
from factagent_bench.registry import AGENTS, TOPOLOGIES
from factagent_bench.serving import BackboneSpec, ChatClient, Completion
from factagent_bench.topologies import PlannerExecutorVerifier, TopologyError
from factagent_bench.topologies.t4_pev import PASS_ROLE
from factagent_bench.types import AgentState, Example, Message, TokenCost

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
T4 = TopologyConfig(name="t4_pev", max_rounds=2)
#: The scripted Verifier's reply that passes a draft.
PASS = "PASS"


class ScriptedAgent:
    """Replies with the scripted texts in order and records every state it was given."""

    def __init__(self, role, replies, latency_s=0.1):
        self.role = role
        self.replies = list(replies)
        self.latency_s = latency_s
        self.states: list[AgentState] = []

    def act(self, state):
        self.states.append(state)
        text = self.replies[len(self.states) - 1]
        return Message(self.role, text, state.round_index, TokenCost(10, 1), self.latency_s, "stop")


class ScriptedVerifier(ScriptedAgent):
    def is_stop(self, message):
        return message.content == PASS


def _example(example_id="x1"):
    return Example(
        id=example_id,
        tier=1,
        task="summarization",
        source="article",
        evidence="article",
        reference="r",
    )


def _agents(drafts, reports, plan="plan"):
    return {
        "planner": ScriptedAgent("planner", [plan]),
        "executor": ScriptedAgent("executor", drafts),
        "verifier": ScriptedVerifier("verifier", reports),
    }


def _staged(topology, examples, agents_by_example):
    """Run every stage over every example in turn, as the runner's staged mode does."""
    traces = {example.id: [] for example in examples}
    for stage in topology.stages():
        for example in examples:
            agent = agents_by_example[example.id][stage.role]
            traces[example.id] += topology.step(stage, example, tuple(traces[example.id]), agent)
    return [topology.finish(example, tuple(traces[example.id])) for example in examples]


class TestPlannerExecutorVerifier:
    def test_stages_are_plan_and_draft_then_a_check_and_a_revision_per_round(self):
        stages = [(s.role, s.round_index) for s in PlannerExecutorVerifier(T4).stages()]
        assert stages == [
            ("planner", 0),
            ("executor", 0),
            ("verifier", 0),
            ("executor", 1),
            ("verifier", 1),
            ("executor", 2),
        ]

    def test_a_first_draft_that_passes_is_the_output_and_later_stages_are_skipped(self):
        agents = _agents(["d0"], [PASS])
        result = PlannerExecutorVerifier(T4).run(_example(), agents)
        assert result.output == "d0"
        assert result.converged is True
        assert result.n_rounds == 1
        assert [m.role for m in result.trace] == ["planner", "executor", "verifier", PASS_ROLE]
        assert len(agents["executor"].states) == 1
        assert len(agents["verifier"].states) == 1

    def test_a_revision_that_passes_ends_the_loop_in_its_round(self):
        agents = _agents(["d0", "d1"], ["unsupported: x", PASS])
        result = PlannerExecutorVerifier(T4).run(_example(), agents)
        assert result.output == "d1"
        assert result.converged is True
        assert result.n_rounds == 2
        assert [(m.role, m.round_index) for m in result.trace] == [
            ("planner", 0),
            ("executor", 0),
            ("verifier", 0),
            ("executor", 1),
            ("verifier", 1),
            (PASS_ROLE, 1),
        ]

    def test_the_last_revision_is_the_output_unchecked_when_the_budget_ends(self):
        agents = _agents(["d0", "d1", "d2"], ["bad 0", "bad 1"])
        result = PlannerExecutorVerifier(T4).run(_example(), agents)
        assert result.output == "d2"
        assert result.converged is False
        assert result.n_rounds == 3
        assert len(agents["verifier"].states) == 2
        assert all(m.role != PASS_ROLE for m in result.trace)

    def test_each_role_sees_the_whole_trace_so_far(self):
        agents = _agents(["d0", "d1"], ["bad 0", PASS])
        PlannerExecutorVerifier(T4).run(_example(), agents)
        assert agents["planner"].states[0].history == ()
        assert [m.content for m in agents["executor"].states[0].history] == ["plan"]
        assert [m.content for m in agents["executor"].states[1].history] == ["plan", "d0", "bad 0"]
        assert [m.content for m in agents["verifier"].states[1].history] == [
            "plan",
            "d0",
            "bad 0",
            "d1",
        ]
        assert [s.round_index for s in agents["executor"].states] == [0, 1]

    def test_running_stage_by_stage_gives_the_same_results_as_run(self):
        scripts = {
            "early": (["d0"], [PASS]),
            "late": (["d0", "d1"], ["bad", PASS]),
            "never": (["d0", "d1", "d2"], ["bad", "bad"]),
        }
        examples = [_example(name) for name in scripts]
        topology = PlannerExecutorVerifier(T4)
        whole = [topology.run(e, _agents(*scripts[e.id])) for e in examples]
        staged = _staged(topology, examples, {e.id: _agents(*scripts[e.id]) for e in examples})
        for one, other in zip(whole, staged, strict=True):
            assert one.output == other.output
            assert one.converged == other.converged
            assert one.n_rounds == other.n_rounds
            assert one.trace == other.trace

    def test_cost_and_wall_clock_sum_every_call_and_the_pass_record_costs_nothing(self):
        agents = _agents(["d0", "d1"], ["bad", PASS])
        result = PlannerExecutorVerifier(T4).run(_example(), agents)
        assert result.token_cost == TokenCost(50, 5)
        assert result.wall_clock_s == pytest.approx(0.1 * 5)
        record = result.trace[-1]
        assert (record.token_cost, record.latency_s) == (TokenCost.zero(), 0.0)
        assert result.finish_reason == "stop"

    def test_summary_counts_verified_outputs_by_round(self):
        topology = PlannerExecutorVerifier(T4)
        results = [
            topology.run(_example(), _agents(["d0"], [PASS])),
            topology.run(_example(), _agents(["d0", "d1"], ["bad", PASS])),
            topology.run(_example(), _agents(["d0", "d1"], ["bad", PASS])),
            topology.run(_example(), _agents(["d0", "d1", "d2"], ["bad", "bad"])),
        ]
        assert topology.summary_fields(results) == {"verified": 3, "verified_by_round": [1, 2]}

    def test_an_unfinished_trace_is_refused(self):
        agents = _agents(["d0", "d1"], ["bad"])
        topology, trace = PlannerExecutorVerifier(T4), []
        for stage in topology.stages()[:4]:
            trace += topology.step(stage, _example(), tuple(trace), agents[stage.role])
        with pytest.raises(TopologyError, match="not finished"):
            topology.finish(_example(), tuple(trace))
        with pytest.raises(TopologyError, match="no plan"):
            topology.finish(_example(), ())

    def test_a_verifier_that_cannot_signal_a_pass_is_refused(self):
        agents = _agents(["d0"], [])
        agents["verifier"] = ScriptedAgent("verifier", ["ok"])
        with pytest.raises(TopologyError, match="is_stop"):
            PlannerExecutorVerifier(T4).run(_example(), agents)

    def test_max_rounds_is_required(self):
        with pytest.raises(TopologyError, match="max_rounds"):
            PlannerExecutorVerifier(TopologyConfig(name="t4_pev"))

    def test_is_registered_with_three_roles_named_by_the_executor(self):
        assert TOPOLOGIES.get("t4_pev") is PlannerExecutorVerifier
        assert PlannerExecutorVerifier.ROLES == ("planner", "executor", "verifier")
        assert PlannerExecutorVerifier.NAMING_ROLE == "executor"


# --- roles --------------------------------------------------------------------------------------

ARTICLE = "The council voted to close the library in March. Repairs were costed at two million."
AGENT_CFG = AgentConfig(dataset="tier1_xsum", seed=0)
CNNDM_CFG = AgentConfig(dataset="tier1_cnndm", seed=0)
BACKBONE = BackboneSpec(
    name="fake-backbone",
    hf_path="org/fake",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)


class ScriptedClient(ChatClient):
    """Returns the scripted replies in order and records every prompt and set of turns."""

    def __init__(self, replies, finish_reason="stop"):
        super().__init__(ServingConfig(), SamplingConfig(), BACKBONE)
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.calls: list[str] = []
        self.turns: list[tuple[tuple[str, str], ...]] = []

    def complete(self, prompt, seed=None, system=None, turns=()):
        self.calls.append(prompt)
        self.turns.append(tuple(turns))
        text = self.replies[len(self.calls) - 1]
        return Completion(text, TokenCost(10, 1), 0.1, self.finish_reason)


class FakeTool:
    """Flags the claims named in ``weak`` as neutral and records every check."""

    def __init__(self, weak=()):
        self.weak = set(weak)
        self.calls: list[tuple[str, list[str]]] = []

    def check_claims(self, article, claims):
        self.calls.append((article, list(claims)))
        return [WeakClaim(claim, "NEUTRAL", 0.1) for claim in claims if claim in self.weak]

    def check_claims_in(self, documents, claims):
        self.calls.append((tuple(documents), list(claims)))
        return [WeakClaim(claim, "NEUTRAL", 0.1) for claim in claims if claim in self.weak]

    def check_claims_on(self, units, claims):
        self.calls.append((tuple(tuple(u) for u in units), list(claims)))
        return [WeakClaim(claim, "NEUTRAL", 0.1) for claim in claims if claim in self.weak]


def _article_example():
    return Example(
        id="a1", tier=1, task="summarization", source=ARTICLE, evidence=ARTICLE, reference="r"
    )


def _role_state(history=(), round_index=0):
    return AgentState(_article_example(), tuple(history), round_index, include_role_preface=False)


def _msg(role, text, round_index=0):
    return Message(role, text, round_index, TokenCost(1, 1), 0.0, "stop")


class TestPlanner:
    def test_sends_the_article_then_sumcots_questions_and_answer_cue(self):
        client = ScriptedClient(["1. The council."])
        message = Planner(AGENT_CFG, client).act(_role_state())
        assert client.calls == [
            f"{ARTICLE}\n\nWhat are the important entities in this document? What are the "
            "important dates in this document? What events are happening in this document? "
            "What is the result of these events?\nPlease answer the above questions:"
        ]
        assert client.turns == [()]
        assert (message.role, message.content) == ("planner", "1. The council.")

    def test_cnndm_asks_the_same_questions_under_its_own_template(self):
        client = ScriptedClient(["1. The council."])
        planner = Planner(CNNDM_CFG, client)
        planner.act(_role_state())
        assert client.calls == [XSUM_SUMCOT_PLAN.render(_article_example())]
        assert planner.prompt_templates == {"cnndm_sumcot_plan": "cnndm_sumcot_plan@v1"}

    def test_a_dataset_without_a_plan_template_is_refused(self):
        with pytest.raises(AgentError, match="Planner"):
            Planner(AgentConfig(dataset="tier2_asqa_train", seed=0), ScriptedClient([]))


class TestExecutor:
    def test_first_draft_is_sumcots_stage_two_input(self):
        client = ScriptedClient(["d0"])
        Executor(AGENT_CFG, client).act(_role_state([_msg("planner", "the plan")]))
        assert client.calls == [
            f"{ARTICLE}\n\n{XSUM_SUMCOT_PLAN.questions}\nthe plan\n\n"
            "Let's integrate the above information and summarize the article in one sentence: "
            "Reply with only the summary."
        ]

    def test_revision_gives_the_latest_draft_and_its_report_in_coves_layout(self):
        client = ScriptedClient(["d2"])
        history = [
            _msg("planner", "the plan"),
            _msg("executor", "d0"),
            _msg("verifier", "report 0"),
            _msg("executor", "d1", 1),
            _msg("verifier", "report 1", 1),
        ]
        Executor(AGENT_CFG, client).act(_role_state(history, 2))
        assert client.calls == [
            f"{ARTICLE}\n\n{XSUM_SUMCOT_PLAN.questions}\nthe plan\n\n"
            "Context: d1\nreport 1\n\n"
            "Correct the summary so that every fact in it is supported by the article. "
            "Let's integrate the above information and summarize the article in one sentence: "
            "Reply with only the summary."
        ]

    def test_cnndm_drafts_and_revises_in_three_sentences(self):
        client = ScriptedClient(["d0", "d1"])
        executor = Executor(CNNDM_CFG, client)
        history = [_msg("planner", "the plan")]
        executor.act(_role_state(history))
        history += [_msg("executor", "d0"), _msg("verifier", "report 0")]
        executor.act(_role_state(history, 1))
        planned = f"{ARTICLE}\n\n{XSUM_SUMCOT_PLAN.questions}\nthe plan\n\n"
        three = f"{CNNDM_SUMCOT_EXECUTE.integrate} {CNNDM_SUMCOT_EXECUTE.reply}"
        assert three.endswith(
            "summarize the article in three sentences: Reply with only the summary."
        )
        assert client.calls == [
            f"{planned}{three}",
            f"{planned}Context: d0\nreport 0\n\n"
            f"Correct the summary so that every fact in it is supported by the article. {three}",
        ]
        assert executor.prompt_templates == {
            "cnndm_sumcot_plan": "cnndm_sumcot_plan@v1",
            "cnndm_sumcot_execute": "cnndm_sumcot_execute@v2",
        }

    def test_a_history_without_a_plan_is_refused(self):
        with pytest.raises(AgentError, match="plan"):
            Executor(AGENT_CFG, ScriptedClient(["d0"])).act(_role_state())

    def test_a_revision_without_a_report_last_is_refused(self):
        history = [_msg("planner", "the plan"), _msg("executor", "d0")]
        with pytest.raises(AgentError, match="report"):
            Executor(AGENT_CFG, ScriptedClient(["d1"])).act(_role_state(history, 1))

    def test_names_the_plan_and_execute_templates_for_the_manifest(self):
        assert Executor(AGENT_CFG, ScriptedClient([])).prompt_templates == {
            "xsum_sumcot_plan": "xsum_sumcot_plan@v1",
            "xsum_sumcot_execute": "xsum_sumcot_execute@v2",
        }


def _verifier(replies, weak=(), finish_reason="stop"):
    client, tool = ScriptedClient(replies, finish_reason), FakeTool(weak)
    return Verifier(AGENT_CFG, client, tool=tool), client, tool


def _draft_history(draft):
    return [_msg("planner", "the plan"), _msg("executor", draft)]


class TestVerifier:
    def test_each_draft_sentence_is_split_with_factscores_prompt_and_demonstrations(self):
        verifier, client, _ = _verifier(["- A.", "- B."])
        verifier.act(_role_state(_draft_history("The council voted. Repairs were costed.")))
        assert client.calls == [
            "Please breakdown the following sentence into independent facts: The council voted.",
            "Please breakdown the following sentence into independent facts: Repairs were costed.",
        ]
        turns = client.turns[0]
        assert len(turns) == 8
        assert turns[5] == (
            "Please breakdown the following sentence into independent facts: He was an "
            "American composer, conductor, and musical director.",
            "- He was an American.\n- He was a composer.\n- He was a conductor.\n"
            "- He was a musical director.",
        )
        assert all(t == turns for t in client.turns)

    def test_every_fact_entailed_passes_with_the_facts_listed(self):
        verifier, _, tool = _verifier(["- The council voted.\n- It voted in March."])
        report = verifier.act(_role_state(_draft_history("The council voted in March.")))
        assert tool.calls == [(ARTICLE, ["The council voted.", "It voted in March."])]
        assert report.content == f"{PASSED_HEADER}\n- The council voted.\n- It voted in March."
        assert verifier.is_stop(report) is True

    def test_a_weak_fact_fails_with_only_the_weak_facts_and_their_labels(self):
        verifier, _, _ = _verifier(
            ["- The council voted.\n- It voted in May."], {"It voted in May."}
        )
        report = verifier.act(_role_state(_draft_history("The council voted in May.")))
        assert report.content == f"{FAILED_HEADER}\n- It voted in May. (neutral)"
        assert verifier.is_stop(report) is False

    def test_a_reply_with_no_fact_lines_checks_the_sentence_itself(self):
        verifier, _, tool = _verifier(["The council voted."])
        verifier.act(_role_state(_draft_history("The council voted.")))
        assert tool.calls == [(ARTICLE, ["The council voted."])]

    def test_an_empty_draft_fails_rather_than_passing_with_no_facts(self):
        verifier, client, _ = _verifier([])
        report = verifier.act(_role_state(_draft_history("   ")))
        assert client.calls == []
        assert report.content == FAILED_HEADER
        assert verifier.is_stop(report) is False

    def test_cost_sums_the_splits_and_latency_adds_the_nli_check(self, monkeypatch):
        clock = iter([10.0, 12.5])
        monkeypatch.setattr(verifier_module.time, "perf_counter", lambda: next(clock))
        verifier, _, _ = _verifier(["- A.", "- B."], finish_reason="length")
        report = verifier.act(_role_state(_draft_history("One. Two.")))
        assert report.token_cost == TokenCost(20, 2)
        assert report.latency_s == pytest.approx(0.2 + 2.5)
        assert report.finish_reason == "length"

    def test_a_fact_repeated_in_the_draft_is_checked_and_listed_once(self):
        verifier, _, tool = _verifier(["- The council voted.\n- It voted.", "- The council voted."])
        report = verifier.act(_role_state(_draft_history("The council voted. It did vote.")))
        assert tool.calls == [(ARTICLE, ["The council voted.", "It voted."])]
        assert report.content == f"{PASSED_HEADER}\n- The council voted.\n- It voted."

    def test_a_revision_checks_only_facts_not_seen_for_the_example(self):
        verifier, _, tool = _verifier(
            [
                "- The council voted.\n- It voted in May.",
                "- The council voted.\n- It voted in March.",
            ],
            {"It voted in May."},
        )
        first = verifier.act(_role_state(_draft_history("The council voted in May.")))
        history = [*_draft_history("v1"), first, _msg("executor", "The council voted in March.")]
        second = verifier.act(_role_state(history, round_index=1))
        assert tool.calls == [
            (ARTICLE, ["The council voted.", "It voted in May."]),
            (ARTICLE, ["It voted in March."]),
        ]
        assert second.content == f"{PASSED_HEADER}\n- The council voted.\n- It voted in March."

    def test_a_cached_weak_fact_still_fails_the_draft(self):
        verifier, _, tool = _verifier(
            ["- It voted in May.", "- It voted in May."], {"It voted in May."}
        )
        verifier.act(_role_state(_draft_history("It voted in May.")))
        report = verifier.act(_role_state(_draft_history("It voted in May, again.")))
        assert len(tool.calls) == 1
        assert report.content == f"{FAILED_HEADER}\n- It voted in May. (neutral)"

    def test_a_check_answered_from_the_cache_adds_no_time(self, monkeypatch):
        clock = iter([10.0, 12.5])
        monkeypatch.setattr(verifier_module.time, "perf_counter", lambda: next(clock))
        verifier, _, _ = _verifier(["- A.", "- A."])
        verifier.act(_role_state(_draft_history("One.")))
        report = verifier.act(_role_state(_draft_history("One again.")))
        assert report.latency_s == pytest.approx(0.1)

    def test_the_cache_is_kept_per_example(self):
        verifier, _, tool = _verifier(["- The council voted.", "- The council voted."])
        verifier.act(_role_state(_draft_history("The council voted.")))
        other = Example(
            id="a2", tier=1, task="summarization", source=ARTICLE, evidence=ARTICLE, reference="r"
        )
        history = (_msg("planner", "p"), _msg("executor", "The council voted."))
        verifier.act(AgentState(other, history, 0, include_role_preface=False))
        assert len(tool.calls) == 2

    def test_the_draft_must_be_the_last_message(self):
        verifier, _, _ = _verifier([])
        with pytest.raises(AgentError, match="draft"):
            verifier.act(_role_state([_msg("planner", "the plan")]))

    def test_names_factscores_template_for_the_manifest(self):
        verifier, _, _ = _verifier([])
        assert verifier.prompt_templates == {"factscore_atomic_facts": FACTSCORE_ATOMIC_FACTS.label}

    def test_cnndm_splits_with_the_same_factscore_prompt(self):
        verifier = Verifier(CNNDM_CFG, ScriptedClient([]), tool=FakeTool())
        assert verifier.prompt_templates == {"factscore_atomic_facts": FACTSCORE_ATOMIC_FACTS.label}


class _FakeEncoding(dict):
    """Tokenizer output: one flag per (article sentence, claim) pair, 1 if the claim is in it."""


class _FakeNLI:
    """Entailment for a claim found verbatim in an article sentence, neutral otherwise.

    A match's entailment probability is 0.79 at ``scale`` 1, below ``WINDOW_MIN_ENTAILMENT``,
    and 0.995 at ``scale`` 3.
    """

    def __init__(self, scale=1):
        self.scale = scale

    def __call__(self, input_ids):
        entail = input_ids.float()
        logits = torch.stack(
            [torch.zeros_like(entail), 1 - entail, 2 * self.scale * entail], dim=-1
        )
        return type("Out", (), {"logits": logits})()


def _fake_tool():
    tool = NLIFactCheckTool.__new__(NLIFactCheckTool)
    tool._device = "cpu"
    tool._tokenizer = lambda premises, hypotheses, **kw: _FakeEncoding(
        input_ids=torch.tensor(
            [int(h.rstrip(".") in p) for p, h in zip(premises, hypotheses, strict=True)]
        )
    )
    tool._model = _FakeNLI()
    tool._entailment, tool._contradiction = 2, 0
    # One forward pass over the whole article: the reference the batched checks are held to.
    tool._batch_size = 10**6
    return tool


class TestNLIToolClaimCheck:
    def test_flags_only_claims_no_article_sentence_entails(self):
        weak = _fake_tool().check_claims(ARTICLE, ["The council voted", "The mayor resigned"])
        assert [(c.sentence, c.label) for c in weak] == [("The mayor resigned", "NEUTRAL")]

    def test_draft_check_is_the_claim_check_on_the_drafts_sentences(self):
        tool = _fake_tool()
        draft = "The council voted. The mayor resigned."
        assert tool.find_weak_claims(ARTICLE, draft) == tool.check_claims(
            ARTICLE, ["The council voted.", "The mayor resigned."]
        )

    def test_no_claims_or_no_article_flags_nothing(self):
        assert _fake_tool().check_claims(ARTICLE, []) == []
        assert _fake_tool().check_claims("", ["The council voted"]) == []


def _fake_batched_tool(batch_size, window_sizes=WINDOW_SIZES, scale=1):
    tool = BatchedNLIFactCheckTool.__new__(BatchedNLIFactCheckTool)
    base = _fake_tool()
    for name in ("_device", "_entailment", "_contradiction"):
        setattr(tool, name, getattr(base, name))
    tool._model = _FakeNLI(scale)
    tool._batch_size = batch_size
    tool._window_sizes = window_sizes
    tool._window_min_entailment = WINDOW_MIN_ENTAILMENT
    tool.batches = []

    def tokenizer(premises, hypotheses, **kw):
        tool.batches.append(len(premises))
        return base._tokenizer(premises, hypotheses, **kw)

    tool._tokenizer = tokenizer
    return tool


LONG_ARTICLE = " ".join(f"Item {i} was sold." for i in range(7)) + " The council voted."


class TestBatchedNLITool:
    @pytest.mark.parametrize("batch_size", [1, 3, 8, 100])
    def test_gives_the_same_flags_as_the_whole_article_pass(self, batch_size):
        claims = ["The council voted", "Item 6 was sold", "The mayor resigned", "Item 9 was sold"]
        batched = _fake_batched_tool(batch_size).check_claims(LONG_ARTICLE, claims)
        assert batched == _fake_tool().check_claims(LONG_ARTICLE, claims)
        assert [c.sentence for c in batched] == ["The mayor resigned", "Item 9 was sold"]

    def test_scores_each_claim_a_batch_of_article_sentences_at_a_time(self):
        tool = _fake_batched_tool(3)
        tool.check_claims(LONG_ARTICLE, ["The council voted", "Item 1 was sold"])
        assert tool.batches == [3, 3, 2, 3, 3, 2]

    def test_no_claims_or_no_article_flags_nothing(self):
        assert _fake_batched_tool(3).check_claims(LONG_ARTICLE, []) == []
        assert _fake_batched_tool(3).check_claims("", ["The council voted"]) == []

    def test_a_batch_size_below_one_is_refused(self):
        with pytest.raises(ValueError, match="batch size"):
            BatchedNLIFactCheckTool(batch_size=0)

    @pytest.mark.parametrize("sizes", [(1,), (2, 0)])
    def test_a_window_size_below_two_is_refused(self, sizes):
        with pytest.raises(ValueError, match="window sizes"):
            BatchedNLIFactCheckTool(window_sizes=sizes)

    @pytest.mark.parametrize("cutoff", [0.0, 1.5])
    def test_a_window_cutoff_outside_zero_to_one_is_refused(self, cutoff):
        with pytest.raises(ValueError, match="cutoff"):
            BatchedNLIFactCheckTool(window_min_entailment=cutoff)


class TestWindowCheck:
    def test_a_fact_joining_two_adjacent_sentences_is_cleared(self):
        claim = "Item 2 was sold. Item 3 was sold"
        assert _fake_batched_tool(3, scale=3).check_claims(LONG_ARTICLE, [claim]) == []
        weak = _fake_batched_tool(3, window_sizes=(), scale=3).check_claims(LONG_ARTICLE, [claim])
        assert [(c.sentence, c.label) for c in weak] == [(claim, "NEUTRAL")]

    def test_a_fact_joining_three_sentences_needs_the_three_sentence_window(self):
        claim = "Item 4 was sold. Item 5 was sold. Item 6 was sold"
        assert _fake_batched_tool(3, (2,), scale=3).check_claims(LONG_ARTICLE, [claim]) != []
        assert _fake_batched_tool(3, (2, 3), scale=3).check_claims(LONG_ARTICLE, [claim]) == []

    def test_sentences_that_are_not_adjacent_do_not_clear_a_fact(self):
        claim = "Item 1 was sold. Item 3 was sold"
        weak = _fake_batched_tool(3, scale=3).check_claims(LONG_ARTICLE, [claim])
        assert [c.sentence for c in weak] == [claim]

    def test_a_window_below_the_cutoff_leaves_the_single_sentence_flag(self):
        claim = "Item 2 was sold. Item 3 was sold"
        weak = _fake_batched_tool(3).check_claims(LONG_ARTICLE, [claim])
        assert weak == _fake_batched_tool(3, window_sizes=()).check_claims(LONG_ARTICLE, [claim])
        assert [(c.sentence, c.label) for c in weak] == [(claim, "NEUTRAL")]

    def test_only_facts_no_single_sentence_entails_are_scored_on_windows(self):
        tool = _fake_batched_tool(3, scale=3)
        tool.check_claims(LONG_ARTICLE, ["The council voted"])
        assert tool.batches == [3, 3, 2]
        tool.batches.clear()
        tool.check_claims(LONG_ARTICLE, ["The mayor resigned"])
        # 8 sentences, then 7 two-sentence and 6 three-sentence windows, 3 at a time
        assert tool.batches == [3, 3, 2, 3, 3, 3, 3, 1]

    def test_an_article_shorter_than_every_window_keeps_the_single_sentence_rule(self):
        tool = _fake_batched_tool(3, scale=3)
        weak = tool.check_claims("The council voted.", ["The council voted", "The mayor resigned"])
        assert [c.sentence for c in weak] == ["The mayor resigned"]
        assert tool.batches == [1, 1]

    def test_the_verifier_builds_it_when_no_tool_is_given(self, monkeypatch):
        built = []
        monkeypatch.setattr(
            verifier_module.BatchedNLIFactCheckTool,
            "__init__",
            lambda self, device=None, batch_size=8: built.append((device, batch_size)),
        )
        verifier = Verifier(AGENT_CFG, ScriptedClient([]))
        assert isinstance(verifier._tool, BatchedNLIFactCheckTool)
        assert built == [(None, verifier_module.NLI_BATCH_SIZE)]


class TestEndToEnd:
    def test_real_roles_revise_until_every_fact_is_entailed(self):
        planner_client = ScriptedClient(["1. The council."])
        executor_client = ScriptedClient(["It closed in May.", "It closed in March."])
        verifier_client = ScriptedClient(["- It closed in May.", "- It closed in March."])
        agents = {
            "planner": Planner(AGENT_CFG, planner_client),
            "executor": Executor(AGENT_CFG, executor_client),
            "verifier": Verifier(AGENT_CFG, verifier_client, tool=FakeTool({"It closed in May."})),
        }
        result = PlannerExecutorVerifier(T4).run(_article_example(), agents)
        assert result.output == "It closed in March."
        assert result.converged is True
        assert result.n_rounds == 2
        assert "Context: It closed in May.\n" + FAILED_HEADER in executor_client.calls[1]
        assert result.token_cost == TokenCost(50, 5)

    def test_roles_are_registered_under_the_topologys_names(self):
        assert [AGENTS.get(role) for role in PlannerExecutorVerifier.ROLES] == [
            Planner,
            Executor,
            Verifier,
        ]

    def test_shipped_yaml_sets_four_rounds_no_role_backbones_and_vllms_share(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=kartik"],
            extra_paths=[CONFIGS / "topology" / "t4_pev.yaml"],
        )
        assert cfg.topology.name == "t4_pev"
        assert cfg.topology.max_rounds == 4
        assert cfg.topology.backbone_by_role() == {}
        assert cfg.serving.gpu_memory_utilization == 0.75


ASQA_CFG = AgentConfig(dataset="tier2_asqa", seed=0)
QUESTION = "Who played Galen in Planet of the Apes?"
PASSAGES = format_passages(
    [
        {"title": "Galen", "text": "Galen was played by Roddy McDowall. He starred in 1974."},
        {"title": "Planet of the Apes", "text": "Wright King played Galen in the 1968 film."},
    ]
)
#: The premises the Verifier builds from ``PASSAGES``: one per passage, as the citation metric.
PREMISES = (
    "Title: Galen\nGalen was played by Roddy McDowall. He starred in 1974.",
    "Title: Planet of the Apes\nWright King played Galen in the 1968 film.",
)


def _qa_state(history=(), round_index=0, question=QUESTION):
    example = Example(
        id="q1",
        tier=2,
        task="grounded_qa",
        source=PASSAGES,
        evidence=PASSAGES,
        reference="r",
        question=question,
    )
    return AgentState(example, tuple(history), round_index, include_role_preface=False)


class TestASQA:
    def test_planner_sends_the_question_and_passages_then_the_asqa_questions(self):
        client = ScriptedClient(["1. The 1968 film."])
        planner = Planner(ASQA_CFG, client)
        planner.act(_qa_state())
        assert client.calls == [
            f"Question: {QUESTION}\n\n{PASSAGES}\n\nWhat are the different interpretations of "
            "this question? Which search results answer each interpretation, and what answer "
            "does each give?\nPlease answer the above questions:"
        ]
        assert planner.prompt_templates == {"asqa_plan": "asqa_plan@v1"}

    def test_planner_and_executor_refuse_an_example_with_no_question(self):
        with pytest.raises(AgentError, match="question"):
            Planner(ASQA_CFG, ScriptedClient(["p"])).act(_qa_state(question=None))
        history = [_msg("planner", "the plan")]
        with pytest.raises(AgentError, match="question"):
            Executor(ASQA_CFG, ScriptedClient(["d"])).act(_qa_state(history, question=None))

    def test_executor_drafts_and_revises_under_alces_citation_rules(self):
        client = ScriptedClient(["d0", "d1"])
        executor = Executor(ASQA_CFG, client)
        history = [_msg("planner", "the plan")]
        executor.act(_qa_state(history))
        history += [_msg("executor", "d0"), _msg("verifier", "report 0")]
        executor.act(_qa_state(history, 1))
        planned = f"Question: {QUESTION}\n\n{PASSAGES}\n\n{ASQA_PLAN.questions}\nthe plan\n\n"
        request = f"{ASQA_EXECUTE.integrate} Reply with only the answer."
        assert client.calls == [
            f"{planned}{request}",
            f"{planned}Context: d0\nreport 0\n\n"
            f"Correct the answer so that every fact in it is supported by the search results. "
            f"{request}",
        ]
        assert executor.prompt_templates == {
            "asqa_plan": "asqa_plan@v1",
            "asqa_execute": "asqa_execute@v1",
        }

    def test_the_answer_request_keeps_alces_four_citation_sentences_word_for_word(self):
        rules = ASQA_ALCE_VANILLA.instruction[ASQA_ALCE_VANILLA.instruction.index("Always cite") :]
        assert ASQA_EXECUTE.integrate.startswith("Let's integrate the above information and ")
        assert ASQA_EXECUTE.integrate.endswith(rules)

    def test_verifier_splits_sentences_without_their_citation_markers(self):
        client, tool = ScriptedClient(["- A.", "- B."]), FakeTool()
        verifier = Verifier(ASQA_CFG, client, tool=tool)
        draft = "Galen was played by Roddy McDowall [1]. Wright King played Galen [2][1]."
        verifier.act(_qa_state([_msg("planner", "p"), _msg("executor", draft)]))
        assert client.calls == [
            f"{FACTSCORE_ATOMIC_FACTS.instruction} Galen was played by Roddy McDowall.",
            f"{FACTSCORE_ATOMIC_FACTS.instruction} Wright King played Galen.",
        ]
        assert verifier.prompt_templates == {"factscore_atomic_facts": FACTSCORE_ATOMIC_FACTS.label}

    def test_a_sentence_of_citation_markers_alone_is_not_split(self):
        client = ScriptedClient(["- Galen was played by Roddy McDowall."])
        verifier = Verifier(ASQA_CFG, client, tool=FakeTool())
        draft = "Galen was played by Roddy McDowall. [1][2]"
        verifier.act(_qa_state([_msg("planner", "p"), _msg("executor", draft)]))
        assert client.calls == [
            f"{FACTSCORE_ATOMIC_FACTS.instruction} Galen was played by Roddy McDowall."
        ]

    def test_verifier_checks_facts_passage_by_passage_and_reports_in_answer_wording(self):
        client = ScriptedClient(["- Galen was played by Roddy McDowall.\n- It was in 1975."])
        tool = FakeTool({"It was in 1975."})
        verifier = Verifier(ASQA_CFG, client, tool=tool)
        history = [_msg("planner", "p"), _msg("executor", "Galen was played in 1975 [1].")]
        report = verifier.act(_qa_state(history))
        assert tool.calls == [
            (PREMISES, ["Galen was played by Roddy McDowall.", "It was in 1975."])
        ]
        assert report.content == (
            "From another source, these facts in the answer are not supported by the search "
            "results:\n- It was in 1975. (neutral)"
        )
        assert verifier.is_stop(report) is False

    def test_a_supported_answer_passes_under_the_answer_header_only(self):
        client = ScriptedClient(["- Galen was played by Roddy McDowall."])
        verifier = Verifier(ASQA_CFG, client, tool=FakeTool())
        history = [_msg("planner", "p"), _msg("executor", "Galen was played by McDowall [1].")]
        report = verifier.act(_qa_state(history))
        assert report.content == (
            f"{ANSWER_REPORT.passed_header}\n- Galen was played by Roddy McDowall."
        )
        assert verifier.is_stop(report) is True
        summary_verifier = Verifier(AGENT_CFG, ScriptedClient([]), tool=FakeTool())
        assert summary_verifier.is_stop(report) is False
        assert verifier.is_stop(_msg("verifier", f"{PASSED_HEADER}\n- A.")) is False

    def test_windows_do_not_join_one_passage_to_the_next(self):
        documents = ["Item 1 was sold. Item 2 was sold.", "Item 3 was sold."]
        claim = "Item 2 was sold. Item 3 was sold"
        tool = _fake_batched_tool(3, scale=3)
        assert tool.check_claims(" ".join(documents), [claim]) == []
        weak = tool.check_claims_in(documents, [claim])
        assert [c.sentence for c in weak] == [claim]
        assert tool.check_claims_in(documents, ["Item 3 was sold", "Item 1 was sold"]) == []

    def test_one_document_gives_the_same_flags_as_check_claims(self):
        claims = ["The council voted", "Item 6 was sold", "The mayor resigned"]
        tool = _fake_batched_tool(3, scale=3)
        assert tool.check_claims_in([LONG_ARTICLE], claims) == tool.check_claims(
            LONG_ARTICLE, claims
        )

    def test_real_roles_revise_an_answer_until_every_fact_is_supported(self):
        agents = {
            "planner": Planner(ASQA_CFG, ScriptedClient(["1. The 1968 film."])),
            "executor": Executor(
                ASQA_CFG,
                ScriptedClient(["King played Galen in 1975 [2].", "King played Galen [2]."]),
            ),
            "verifier": Verifier(
                ASQA_CFG,
                ScriptedClient(["- King played Galen in 1975.", "- King played Galen."]),
                tool=FakeTool({"King played Galen in 1975."}),
            ),
        }
        result = PlannerExecutorVerifier(T4).run(_qa_state().example, agents)
        assert result.output == "King played Galen [2]."
        assert result.converged is True
        assert result.n_rounds == 2

    def test_shipped_yaml_composes_with_asqa(self):
        cfg = load_config(
            CONFIGS / "data" / "tier2_asqa.yaml",
            ["run.owner=kartik"],
            extra_paths=[CONFIGS / "topology" / "t4_pev.yaml"],
        )
        assert (cfg.topology.name, cfg.topology.max_rounds) == ("t4_pev", 4)
        assert cfg.data.name == "tier2_asqa"
        assert cfg.sampling.max_tokens == 300
        assert cfg.serving.gpu_memory_utilization == 0.75


SAMSUM_CFG = AgentConfig(dataset="tier1_samsum", seed=0)
#: A SAMSum-style dialogue: one turn per line, CRLF as in the dataset, the first turn with no
#: closing stop, so NLTK's sentence split would run it into the second.
DIALOGUE = (
    "Maya: Bring home the clothes that are hanging outside\r\n"
    "Boris: I'm not home right now. I'll tell Brian to do it\r\n"
    "\r\n"
    "Maya: Fine, thanks"
)
TURNS = (
    "Maya: Bring home the clothes that are hanging outside",
    "Boris: I'm not home right now. I'll tell Brian to do it",
    "Maya: Fine, thanks",
)


def _dialogue_state(history=(), round_index=0):
    example = Example(
        id="s1", tier=1, task="summarization", source=DIALOGUE, evidence=DIALOGUE, reference="r"
    )
    return AgentState(example, tuple(history), round_index, include_role_preface=False)


class TestSAMSum:
    def test_planner_asks_sumcots_questions_of_the_dialogue(self):
        client = ScriptedClient(["1. Maya, Boris."])
        planner = Planner(SAMSUM_CFG, client)
        planner.act(_dialogue_state())
        assert client.calls == [XSUM_SUMCOT_PLAN.render(_dialogue_state().example)]
        assert client.calls[0].startswith(DIALOGUE)
        assert planner.prompt_templates == {"samsum_sumcot_plan": "samsum_sumcot_plan@v1"}

    def test_executor_summarizes_the_dialogue_snippet_with_no_length(self):
        client = ScriptedClient(["d0", "d1"])
        executor = Executor(SAMSUM_CFG, client)
        history = [_msg("planner", "the plan")]
        executor.act(_dialogue_state(history))
        history += [_msg("executor", "d0"), _msg("verifier", "report 0")]
        executor.act(_dialogue_state(history, 1))
        planned = f"{DIALOGUE}\n\n{XSUM_SUMCOT_PLAN.questions}\nthe plan\n\n"
        request = (
            "Let's integrate the above information and summarize the dialogue snippet: "
            "Reply with only the summary."
        )
        assert client.calls == [
            f"{planned}{request}",
            f"{planned}Context: d0\nreport 0\n\n"
            f"Correct the summary so that every fact in it is supported by the dialogue. {request}",
        ]
        assert "sentence" not in SAMSUM_SUMCOT_EXECUTE.integrate
        assert executor.prompt_templates == {
            "samsum_sumcot_plan": "samsum_sumcot_plan@v1",
            "samsum_sumcot_execute": "samsum_sumcot_execute@v1",
        }

    def test_verifier_checks_facts_turn_by_turn_and_reports_in_dialogue_wording(self):
        client = ScriptedClient(["- Maya asks Boris to bring the clothes in.\n- It is raining."])
        tool = FakeTool({"It is raining."})
        verifier = Verifier(SAMSUM_CFG, client, tool=tool)
        history = [_msg("planner", "p"), _msg("executor", "Maya asks Boris to get the clothes.")]
        report = verifier.act(_dialogue_state(history))
        assert client.calls == [
            f"{FACTSCORE_ATOMIC_FACTS.instruction} Maya asks Boris to get the clothes."
        ]
        assert tool.calls == [
            ((TURNS,), ["Maya asks Boris to bring the clothes in.", "It is raining."])
        ]
        assert report.content == (
            "From another source, these facts in the summary are not supported by the "
            "dialogue:\n- It is raining. (neutral)"
        )
        assert verifier.is_stop(report) is False
        assert verifier.prompt_templates == {"factscore_atomic_facts": FACTSCORE_ATOMIC_FACTS.label}

    def test_a_supported_summary_passes_under_the_dialogue_header_only(self):
        client = ScriptedClient(["- Boris will ask Brian."])
        verifier = Verifier(SAMSUM_CFG, client, tool=FakeTool())
        history = [_msg("planner", "p"), _msg("executor", "Boris will ask Brian.")]
        report = verifier.act(_dialogue_state(history))
        assert report.content == f"{DIALOGUE_REPORT.passed_header}\n- Boris will ask Brian."
        assert verifier.is_stop(report) is True
        assert verifier.is_stop(_msg("verifier", f"{PASSED_HEADER}\n- A.")) is False

    def test_turns_keep_their_speaker_and_windows_join_consecutive_turns(self):
        tool = _fake_batched_tool(3, scale=3)
        units = [list(TURNS)]
        assert tool.check_claims_on(units, ["Boris: I'm not home right now"]) == []
        joined = f"{TURNS[0]} {TURNS[1]}"
        assert tool.check_claims_on(units, [joined]) == []
        weak = tool.check_claims_on(units, [f"{TURNS[0]} {TURNS[2]}"])
        assert len(weak) == 1

    def test_check_claims_in_is_check_claims_on_the_nltk_sentences(self):
        import nltk

        claims = ["The council voted", "Item 6 was sold", "The mayor resigned"]
        tool = _fake_batched_tool(3, scale=3)
        units = [nltk.tokenize.sent_tokenize(LONG_ARTICLE)]
        assert tool.check_claims_on(units, claims) == tool.check_claims_in([LONG_ARTICLE], claims)

    def test_real_roles_revise_a_summary_until_every_fact_is_supported(self):
        agents = {
            "planner": Planner(SAMSUM_CFG, ScriptedClient(["1. Maya, Boris."])),
            "executor": Executor(
                SAMSUM_CFG,
                ScriptedClient(["Brian will help as it rains.", "Brian will help."]),
            ),
            "verifier": Verifier(
                SAMSUM_CFG,
                ScriptedClient(["- Brian will help.\n- It rains.", "- Brian will help."]),
                tool=FakeTool({"It rains."}),
            ),
        }
        result = PlannerExecutorVerifier(T4).run(_dialogue_state().example, agents)
        assert result.output == "Brian will help."
        assert result.converged is True
        assert result.n_rounds == 2

    def test_shipped_yaml_composes_with_samsum(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_samsum.yaml",
            ["run.owner=kartik"],
            extra_paths=[CONFIGS / "topology" / "t4_pev.yaml"],
        )
        assert (cfg.topology.name, cfg.topology.max_rounds) == ("t4_pev", 4)
        assert cfg.data.name == "tier1_samsum"
        assert cfg.sampling.max_tokens == 256
        assert cfg.serving.gpu_memory_utilization == 0.75
