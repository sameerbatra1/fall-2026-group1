"""T3 Debate: the debater and judge roles, the debate loop, its config, and the runner serving one
backbone per role. CPU, offline."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from datasets import Dataset
from factagent_bench.agents import AgentError, DebaterA, DebaterB, Judge
from factagent_bench.agents import debater as debater_module
from factagent_bench.agents import generator as generator_module
from factagent_bench.agents import judge as judge_module
from factagent_bench.agents.debater import XSUM_DEBATE
from factagent_bench.agents.generator import XSUM_ONE_SENTENCE
from factagent_bench.agents.judge import XSUM_JUDGE, XSUM_JUDGE_PAIRWISE
from factagent_bench.benchmarks import BenchmarkCell, BenchmarkError, BenchmarkRunner
from factagent_bench.benchmarks.debate_rounds import DebateRounds, read_debates, round_summary
from factagent_bench.benchmarks.judge_selection import JudgeSelection, selection_scores
from factagent_bench.config import (
    AgentConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    MetricsConfig,
    RunConfig,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
    load_config,
)
from factagent_bench.datasets import DatasetAdapter
from factagent_bench.metrics import Metric
from factagent_bench.registry import DATASETS, METRICS, SERVING, TOPOLOGIES
from factagent_bench.serving import BackboneSpec, ChatClient, Completion, VLLMServer
from factagent_bench.topologies import Debate, TopologyError
from factagent_bench.topologies.t3_debate import HomogeneousDebate
from factagent_bench.types import AgentState, Example, Message, TokenCost

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARTICLE = "The council voted to close the library in March after repairs were costed."
BACKBONE = BackboneSpec(
    name="fake-backbone",
    hf_path="org/fake",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)
ROLES = ("debater_a=llama", "debater_b=qwen", "judge=mistral")
T3 = TopologyConfig(name="t3_debate", max_rounds=2, role_backbones=ROLES)


class ScriptedClient(ChatClient):
    """Returns the scripted replies in order and records every prompt and set of turns."""

    def __init__(self, replies):
        super().__init__(ServingConfig(), SamplingConfig(), BACKBONE)
        self.replies = list(replies)
        self.calls: list[str] = []
        self.turns: list[tuple[tuple[str, str], ...]] = []

    def complete(self, prompt, seed=None, system=None, turns=()):
        self.calls.append(prompt)
        self.turns.append(tuple(turns))
        return Completion(self.replies[len(self.calls) - 1], TokenCost(10, 1), 0.1, "stop")


def _example(example_id="x1"):
    return Example(
        id=example_id, tier=1, task="summarization", source=ARTICLE, evidence=ARTICLE, reference="r"
    )


def _msg(role, text, round_index=0):
    return Message(role, text, round_index, TokenCost(1, 1), 0.0, "stop")


def _state(history=(), round_index=0):
    return AgentState(_example(), tuple(history), round_index, include_role_preface=False)


AGENT_CFG = AgentConfig(dataset="tier1_xsum", seed=0)


class TestDebater:
    def test_round_zero_sends_the_t0_prompt_unchanged(self):
        client = ScriptedClient(["s0"])
        message = DebaterA(AGENT_CFG, client).act(_state())
        assert client.calls == [XSUM_ONE_SENTENCE.render(_example())]
        assert client.turns == [()]
        assert (message.role, message.content) == ("debater_a", "s0")

    def test_round_one_sends_own_conversation_and_the_peer_summary(self):
        client = ScriptedClient(["a1"])
        history = [_msg("debater_a", "a0"), _msg("debater_b", "b0")]
        DebaterA(AGENT_CFG, client).act(_state(history, 1))
        assert client.turns == [((XSUM_ONE_SENTENCE.render(_example()), "a0"),)]
        assert client.calls == [XSUM_DEBATE.render("b0")]
        assert "b0" in client.calls[0] and "a0" not in client.calls[0]

    def test_round_two_keeps_the_whole_conversation_and_reads_its_own_peer(self):
        client = ScriptedClient(["b2"])
        history = [
            _msg("debater_a", "a0"),
            _msg("debater_b", "b0"),
            _msg("debater_a", "a1", 1),
            _msg("debater_b", "b1", 1),
        ]
        DebaterB(AGENT_CFG, client).act(_state(history, 2))
        assert client.turns == [
            ((XSUM_ONE_SENTENCE.render(_example()), "b0"), (XSUM_DEBATE.render("a0"), "b1"))
        ]
        assert client.calls == [XSUM_DEBATE.render("a1")]

    def test_unequal_summary_counts_are_refused(self):
        with pytest.raises(AgentError, match="one peer summary per own summary"):
            DebaterA(AGENT_CFG, ScriptedClient(["x"])).act(_state([_msg("debater_a", "a0")], 1))

    def test_a_dataset_without_a_debate_template_is_refused(self):
        with pytest.raises(AgentError, match="no debate prompt templates"):
            DebaterA(AgentConfig(dataset="no_such_dataset", seed=0), ScriptedClient([]))

    def test_peer_text_with_braces_is_inserted_verbatim(self):
        assert "{weird} text" in XSUM_DEBATE.render("{weird} text")


class TestJudge:
    def test_judges_the_last_message_against_the_article(self):
        client = ScriptedClient(["Yes"])
        Judge(AGENT_CFG, client).act(_state([_msg("debater_a", "the summary")]))
        assert client.calls == [XSUM_JUDGE.render(_example(), "the summary")]
        assert client.calls[0].startswith(XSUM_JUDGE.instruction)

    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("Yes", True),
            ("yes.", True),
            ("**No**", False),
            ("No, the date is wrong.", False),
            ("The summary is supported.", None),
            ("   ", None),
        ],
    )
    def test_verdict_reads_only_the_first_word(self, reply, expected):
        judge = Judge(AGENT_CFG, ScriptedClient([]))
        assert judge.verdict(_msg("judge", reply)) is expected

    def test_tie_break_is_fixed_by_seed_and_example(self):
        first = Judge(AGENT_CFG, ScriptedClient([]))
        again = Judge(AGENT_CFG, ScriptedClient([]))
        picks = [first.tie_break(_example(f"id{i}"), 2, "order") for i in range(40)]
        assert picks == [again.tie_break(_example(f"id{i}"), 2, "order") for i in range(40)]
        assert set(picks) == {0, 1}

    @pytest.mark.parametrize(
        ("reply", "expected"), [("A", 0), ("b.\nBecause.", 1), ("**B**", 1), ("Neither", None)]
    )
    def test_choice_reads_only_the_first_word(self, reply, expected):
        assert Judge(AGENT_CFG, ScriptedClient([])).choice(_msg("judge", reply)) == expected

    def test_empty_history_is_refused(self):
        with pytest.raises(AgentError, match="needs a summary"):
            Judge(AGENT_CFG, ScriptedClient([])).act(_state())


def _agents(a_replies, b_replies, judge_replies):
    clients = [ScriptedClient(r) for r in (a_replies, b_replies, judge_replies)]
    agents = {
        "debater_a": DebaterA(AGENT_CFG, clients[0]),
        "debater_b": DebaterB(AGENT_CFG, clients[1]),
        "judge": Judge(AGENT_CFG, clients[2]),
    }
    return agents, clients


class TestDebateTopology:
    def test_identical_finals_converge_without_a_judge_call(self):
        agents, clients = _agents(["a0", "a1", "same"], ["b0", "b1", " same "], [])
        result = Debate(T3).run(_example(), agents)
        assert result.output == "same"
        assert result.converged is True
        assert result.n_rounds == 3
        assert clients[2].calls == []
        assert [m.role for m in result.trace] == ["debater_a", "debater_b"] * 3
        assert [m.round_index for m in result.trace] == [0, 0, 1, 1, 2, 2]

    def test_simultaneous_talk_each_round_sees_only_earlier_rounds(self):
        agents, clients = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])
        Debate(T3).run(_example(), agents)
        assert clients[1].calls[1] == XSUM_DEBATE.render("a0")
        assert clients[0].calls[2] == XSUM_DEBATE.render("b1")

    def test_the_one_summary_judged_faithful_is_the_output(self):
        agents, clients = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])
        result = Debate(T3).run(_example(), agents)
        assert result.output == "b2"
        assert result.converged is False
        assert clients[2].calls == [
            XSUM_JUDGE.render(_example(), "a2"),
            XSUM_JUDGE.render(_example(), "b2"),
        ]
        decision = result.trace[-1]
        assert decision.role == "judge_decision"
        assert decision.content == "chosen=debater_b; verdicts=no,yes; decided_by=verdict"
        assert decision.token_cost == TokenCost.zero()

    def test_an_unreadable_verdict_beside_a_yes_is_decided_by_the_yes(self):
        agents, _ = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["Maybe", "Yes."])
        result = Debate(T3).run(_example(), agents)
        assert result.output == "b2"
        assert result.trace[-1].content.endswith("verdicts=unreadable,yes; decided_by=verdict")

    @pytest.mark.parametrize("verdicts", [["Yes", "Yes"], ["No", "No"]])
    def test_a_tie_goes_to_a_comparison_with_its_reason_kept(self, verdicts):
        agents, clients = _agents(
            ["a0", "a1", "a2"], ["b0", "b1", "b2"], [*verdicts, "B\nIt keeps the date right."]
        )
        result = Debate(T3).run(_example(), agents)
        shown_first = agents["judge"].tie_break(_example(), 2, "order")
        order = ("b2", "a2") if shown_first else ("a2", "b2")
        assert clients[2].calls[2] == XSUM_JUDGE_PAIRWISE.render(_example(), *order)
        assert result.output == order[1]
        comparison = result.trace[-2]
        assert (comparison.role, comparison.content) == ("judge", "B\nIt keeps the date right.")
        assert result.trace[-1].content.endswith("decided_by=comparison")

    def test_an_unreadable_comparison_falls_back_to_the_coin_flip(self):
        agents, _ = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "No", "Both."])
        result = Debate(T3).run(_example(), agents)
        pick = agents["judge"].tie_break(_example(), 2, "coin_flip")
        assert result.output == ("a2", "b2")[pick]
        assert result.trace[-1].content.endswith("decided_by=coin_flip")

    def test_summary_counts_how_each_output_was_chosen(self):
        results = [
            Debate(T3).run(_example(), _agents(["a0", "a1", "x"], ["b0", "b1", "x"], [])[0]),
            Debate(T3).run(
                _example(), _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])[0]
            ),
            Debate(T3).run(
                _example(), _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "No", "A"])[0]
            ),
        ]
        assert Debate(T3).summary_fields(results) == {
            "decided_by_verdict": 1,
            "decided_by_comparison": 1,
            "decided_by_coin_flip": 0,
            "converged": 1,
        }

    def test_cost_counts_every_debater_and_judge_call(self):
        agents, _ = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])
        result = Debate(T3).run(_example(), agents)
        assert result.token_cost == TokenCost(80, 8)
        assert result.finish_reason == "stop"

    def test_stages_are_both_debaters_per_round_then_the_judge(self):
        roles = [(st.role, st.round_index) for st in Debate(T3).stages()]
        assert roles == [
            ("debater_a", 0),
            ("debater_b", 0),
            ("debater_a", 1),
            ("debater_b", 1),
            ("debater_a", 2),
            ("debater_b", 2),
            ("judge", 2),
        ]

    def test_running_stage_by_stage_gives_the_same_result_as_run(self):
        replies = (["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])
        whole = Debate(T3).run(_example(), _agents(*replies)[0])
        agents, _ = _agents(*replies)
        topology, trace = Debate(T3), []
        for stage in topology.stages():
            trace += topology.step(stage, _example(), tuple(trace), agents[stage.role])
        staged = topology.finish(_example(), tuple(trace))
        assert staged.output == whole.output == "b2"
        assert [m.content for m in staged.trace] == [m.content for m in whole.trace]
        assert staged.token_cost == whole.token_cost

    def test_wall_clock_is_the_sum_of_call_latencies(self):
        agents, _ = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], ["No", "Yes"])
        result = Debate(T3).run(_example(), agents)
        assert result.wall_clock_s == pytest.approx(0.1 * 8)

    def test_max_rounds_and_role_backbones_are_required(self):
        with pytest.raises(TopologyError, match="max_rounds"):
            Debate(TopologyConfig(name="t3_debate", role_backbones=ROLES))
        with pytest.raises(TopologyError, match="role_backbones"):
            Debate(TopologyConfig(name="t3_debate", max_rounds=2))

    def test_a_judge_without_verdicts_is_refused(self):
        agents, _ = _agents(["a0", "a1", "a2"], ["b0", "b1", "b2"], [])
        agents["judge"] = agents["debater_a"]
        with pytest.raises(TopologyError, match="verdict"):
            Debate(T3).run(_example(), agents)

    def test_is_registered_with_three_roles_named_by_the_judge(self):
        assert TOPOLOGIES.get("t3_debate") is Debate
        assert Debate.ROLES == ("debater_a", "debater_b", "judge")
        assert Debate.NAMING_ROLE == "judge"


class TestConfig:
    def test_role_backbones_parse_to_a_mapping(self):
        assert T3.backbone_by_role() == {
            "debater_a": "llama",
            "debater_b": "qwen",
            "judge": "mistral",
        }

    @pytest.mark.parametrize("entries", [("judge",), ("judge=",), ("judge=a", "judge=b")])
    def test_malformed_or_repeated_roles_are_refused(self, entries):
        with pytest.raises(ConfigError):
            TopologyConfig(name="t3_debate", role_backbones=entries)

    def test_shipped_yaml_sets_two_rounds_and_leaves_serving_as_t0(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / "t3_debate.yaml"],
        )
        assert cfg.topology.name == "t3_debate"
        assert cfg.topology.max_rounds == 2
        assert cfg.topology.backbone_by_role() == {
            "debater_a": "qwen2.5-7b-instruct",
            "debater_b": "mistral-7b-instruct-v0.3",
            "judge": "llama-3.1-8b-instruct",
        }
        assert cfg.serving.gpu_memory_utilization is None


# --- runner -------------------------------------------------------------------------------------


class StubAdapter(DatasetAdapter):
    TIER = 1
    TASK = "summarization"

    def _load_raw(self):
        return Dataset.from_list([{"id": "a", "document": ARTICLE, "summary": "Reference."}])

    def _map_row(self, row):
        return {
            "id": row["id"],
            "source": row["document"],
            "evidence": row["document"],
            "reference": row["summary"],
            "question": None,
        }


class EchoClient(ChatClient):
    """Replies with its backbone's name, so each role's backbone shows in the trace."""

    def complete(self, prompt, seed=None, system=None, turns=()):
        assert RecordingServer.running == {self.backbone.name}, "called a model not served"
        text = "Yes" if prompt.startswith(XSUM_JUDGE.instruction) else f"by {self.backbone.name}"
        return Completion(text, TokenCost(10, 1), 0.1, "stop")


class RecordingServer(VLLMServer):
    """Records each start and stop, and fails a call made while its backbone is not served."""

    events: list[str] = []
    running: set[str] = set()

    def __enter__(self):
        assert not RecordingServer.running, "two servers at once"
        RecordingServer.events.append(f"start {self._backbone.name}")
        RecordingServer.running.add(self._backbone.name)
        return self

    def __exit__(self, *exc):
        RecordingServer.events.append(f"stop {self._backbone.name}")
        RecordingServer.running.discard(self._backbone.name)
        return False


class CharCount(Metric):
    KEYS = ("stub_chars",)

    def _score_examples(self, predictions, references, evidence, gold):
        return [{"stub_chars": float(len(p))} for p in predictions]


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    RecordingServer.events = []
    RecordingServer.running = set()
    monkeypatch.setattr(BenchmarkRunner, "server_class", RecordingServer)
    monkeypatch.setitem(generator_module.TEMPLATES, "stub_task", XSUM_ONE_SENTENCE)
    monkeypatch.setitem(debater_module.DEBATE_TEMPLATES, "stub_task", XSUM_DEBATE)
    monkeypatch.setitem(judge_module.JUDGE_TEMPLATES, "stub_task", XSUM_JUDGE)
    monkeypatch.setitem(judge_module.PAIRWISE_TEMPLATES, "stub_task", XSUM_JUDGE_PAIRWISE)
    rows = "".join(
        f"{n},org/{n},{'a' * 40},false,bitsandbytes,2809\n" for n in ("llama", "qwen", "mistral")
    )
    (tmp_path / "model_registry.csv").write_text(
        "name,hf_path,hf_revision,gated,quantization,max_model_len\n" + rows, encoding="utf-8"
    )
    with (
        DATASETS.temporary("stub_task", StubAdapter),
        SERVING.temporary("stub_client", EchoClient),
        METRICS.temporary("stub_metric", CharCount),
    ):
        yield tmp_path


def _cfg(roles=ROLES):
    return ExperimentConfig(
        topology=TopologyConfig(name="t3_debate", max_rounds=2, role_backbones=roles),
        name="unittest",
        run=RunConfig(owner="sameer", seed=0),
        data=DataConfig(
            name="stub_task", n_samples=1, n_strata=1, min_source_words=0, sample_ids=("a",)
        ),
        metrics=MetricsConfig(device="cpu", suite=("stub_metric",)),
        serving=ServingConfig(client="stub_client", model_registry="model_registry.csv"),
    )


CELL = BenchmarkCell(topology="t3_debate", backbone="mistral", task="stub_task")


class TestRunner:
    def test_one_backbone_at_a_time_in_stage_order(self, stubs):
        BenchmarkRunner(_cfg(), stubs).run(CELL)
        rounds = ["start llama", "stop llama", "start qwen", "stop qwen"] * 3
        assert RecordingServer.events == [*rounds, "start mistral", "stop mistral"]

    def test_progress_is_logged_in_t0_form_and_ends_complete(self, stubs):
        path = BenchmarkRunner(_cfg(), stubs).run(CELL)
        progress = [
            line.split("| ")[-1]
            for line in (path / "run.log").read_text().splitlines()
            if "runner | generated" in line
        ]
        assert progress[-1] == "generated 1 / 1"

    def test_neighbouring_stages_on_one_backbone_share_a_server(self, stubs):
        roles = ("debater_a=mistral", "debater_b=mistral", "judge=mistral")
        BenchmarkRunner(_cfg(roles=roles), stubs).run(CELL)
        assert RecordingServer.events == ["start mistral", "stop mistral"]

    def test_each_role_runs_on_its_backbone_and_the_manifest_says_which(self, stubs):
        path = BenchmarkRunner(_cfg(), stubs).run(CELL)
        trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
        by_role = {row["role"]: row["content"] for row in trace}
        assert by_role["debater_a"] == "by llama"
        assert by_role["debater_b"] == "by qwen"
        manifest = json.loads((path / "manifest.json").read_text())
        assert {r: s["name"] for r, s in manifest["role_backbones"].items()} == {
            "debater_a": "llama",
            "debater_b": "qwen",
            "judge": "mistral",
        }
        assert path.name.endswith("_t3_debate_stub_task_mistral_seed0")

    def test_a_cell_not_named_by_the_judge_backbone_is_refused(self, stubs):
        cell = BenchmarkCell(topology="t3_debate", backbone="llama", task="stub_task")
        with pytest.raises(BenchmarkError, match="--backbone mistral"):
            BenchmarkRunner(_cfg(), stubs).run(cell)

    def test_roles_must_match_the_topology(self, stubs):
        with pytest.raises(BenchmarkError, match="exactly the roles"):
            BenchmarkRunner(_cfg(roles=("debater_a=llama", "judge=mistral")), stubs).run(CELL)


# --- homogeneous T3 (D-242) ---------------------------------------------------------------------

HOMO = TopologyConfig(name="t3_debate_homo", max_rounds=2, role_seed_offsets=("debater_b=100",))
HOMO_CELL = BenchmarkCell(topology="t3_debate_homo", backbone="mistral", task="stub_task")


class SeedClient(EchoClient):
    """Echoes its backbone and the request's seed, and records every seed it was sent."""

    seeds: list[int | None] = []

    def complete(self, prompt, seed=None, system=None, turns=()):
        SeedClient.seeds.append(seed)
        assert RecordingServer.running == {self.backbone.name}, "called a model not served"
        if prompt.startswith(XSUM_JUDGE.instruction):
            return Completion("Yes", TokenCost(10, 1), 0.1, "stop")
        return Completion(f"by {self.backbone.name} seed {seed}", TokenCost(10, 1), 0.1, "stop")


def _homo_cfg(topology=HOMO):
    return dataclasses.replace(
        _cfg(),
        topology=topology,
        serving=ServingConfig(client="seed_client", model_registry="model_registry.csv"),
    )


class TestHomogeneousDebate:
    def test_is_registered_under_its_own_name_and_named_by_the_cell(self):
        assert TOPOLOGIES.get("t3_debate_homo") is HomogeneousDebate
        assert HomogeneousDebate.ROLES == Debate.ROLES
        assert HomogeneousDebate.NAMING_ROLE is None

    def test_needs_max_rounds_and_refuses_role_backbones(self):
        with pytest.raises(TopologyError, match="max_rounds"):
            HomogeneousDebate(dataclasses.replace(HOMO, max_rounds=None))
        with pytest.raises(TopologyError, match="t3_debate"):
            HomogeneousDebate(dataclasses.replace(HOMO, role_backbones=ROLES))

    @pytest.mark.parametrize("offsets", [(), ("debater_a=5", "debater_b=5"), ("judge=100",)])
    def test_debaters_with_the_same_seed_are_refused(self, offsets):
        with pytest.raises(TopologyError, match="different seed offsets"):
            HomogeneousDebate(dataclasses.replace(HOMO, role_seed_offsets=offsets))

    def test_runs_on_one_server_with_debater_b_seeded_apart(self, stubs):
        SeedClient.seeds = []
        with SERVING.temporary("seed_client", SeedClient):
            path = BenchmarkRunner(_homo_cfg(), stubs).run(HOMO_CELL)
        assert RecordingServer.events == ["start mistral", "stop mistral"]
        trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
        first = {row["role"]: row["content"] for row in trace if row["round_index"] == 0}
        assert first["debater_a"] == "by mistral seed 0"
        assert first["debater_b"] == "by mistral seed 100"
        assert set(SeedClient.seeds) == {0, 100}
        assert path.name.endswith("_t3_debate_homo_stub_task_mistral_seed0")
        assert "role_backbones" not in json.loads((path / "manifest.json").read_text())

    def test_offsets_follow_the_run_seed(self, stubs):
        SeedClient.seeds = []
        cfg = dataclasses.replace(_homo_cfg(), run=RunConfig(owner="sameer", seed=2))
        with SERVING.temporary("seed_client", SeedClient):
            BenchmarkRunner(cfg, stubs).run(HOMO_CELL)
        assert set(SeedClient.seeds) == {2, 102}

    def test_an_offset_for_a_role_the_topology_lacks_is_refused(self, stubs):
        topology = dataclasses.replace(HOMO, role_seed_offsets=("debater_b=100", "critic=1"))
        with (
            SERVING.temporary("seed_client", SeedClient),
            pytest.raises(BenchmarkError, match="critic"),
        ):
            BenchmarkRunner(_homo_cfg(topology), stubs).run(HOMO_CELL)

    def test_heterogeneous_t3_keeps_one_seed_for_every_role(self, stubs):
        SeedClient.seeds = []
        cfg = dataclasses.replace(
            _cfg(), serving=ServingConfig(client="seed_client", model_registry="model_registry.csv")
        )
        with SERVING.temporary("seed_client", SeedClient):
            BenchmarkRunner(cfg, stubs).run(CELL)
        assert set(SeedClient.seeds) == {0}


class TestSeedOffsetConfig:
    def test_offsets_parse_to_a_mapping_and_default_to_empty(self):
        assert HOMO.seed_offset_by_role() == {"debater_b": 100}
        assert T3.seed_offset_by_role() == {}

    @pytest.mark.parametrize(
        "entries",
        [("debater_b",), ("debater_b=x",), ("debater_b=-1",), ("=3",), ("a=1", "a=2")],
    )
    def test_malformed_negative_or_repeated_offsets_are_refused(self, entries):
        with pytest.raises(ConfigError):
            TopologyConfig(name="t3_debate_homo", role_seed_offsets=entries)

    def test_shipped_yaml_sets_two_rounds_and_offsets_debater_b(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / "t3_debate_homo.yaml"],
        )
        assert cfg.topology.name == "t3_debate_homo"
        assert cfg.topology.max_rounds == 2
        assert cfg.topology.role_backbones == ()
        assert cfg.topology.seed_offset_by_role() == {"debater_b": 100}
        HomogeneousDebate(cfg.topology)


# --- judge selection ----------------------------------------------------------------------------


class TestJudgeSelection:
    def test_scores_count_unreadable_replies_as_wrong(self):
        labels = [1, 1, 0, 0]
        scores = selection_scores(
            labels, {"good": [True, True, False, False], "vague": [True, None, False, None]}
        )
        assert scores["judges"]["good"]["selection_score"] == 100.0
        assert scores["judges"]["vague"]["selection_score"] == 50.0
        assert scores["judges"]["vague"]["balanced_accuracy_readable"] == 100.0
        assert scores["judges"]["vague"]["unreadable_rate"] == 0.5
        assert scores["recommended_judge"] == "good"

    def test_each_backbone_judges_every_item_alone(self, stubs, monkeypatch):
        monkeypatch.setattr(JudgeSelection, "server_class", RecordingServer)
        items = [
            {"document": ARTICLE, "claim": "fine", "label": 1},
            {"document": ARTICLE, "claim": "also fine", "label": 0},
        ]
        cfg = dataclasses.replace(
            _cfg(),
            data=DataConfig(
                name="tier1_xsum", n_samples=1, n_strata=1, min_source_words=0, sample_ids=("a",)
            ),
        )
        path = JudgeSelection(cfg, stubs).run(["llama", "qwen"], items)
        assert RecordingServer.events == ["start llama", "stop llama", "start qwen", "stop qwen"]
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        assert set(summary["judges"]) == {"llama", "qwen"}
        assert summary["judges"]["llama"]["rated_faithful_rate"] == 1.0
        rows = (path / "metrics.csv").read_text().splitlines()
        assert len(rows) == 1 + 2 * 2


# --- debate rounds ------------------------------------------------------------------------------


def _item(run, example, role, round_index, score, chosen=False, how="comparison"):
    return {
        "source_run_id": run,
        "example_id": example,
        "role": role,
        "round_index": round_index,
        "chosen": chosen,
        "decided_by": how,
        "scores": {"m": score},
        "recorded": {"m": score},
    }


class TestDebateRounds:
    def test_summary_compares_rounds_and_the_judge_pick_with_the_better_final(self):
        items = [
            _item("r", "x", "debater_a", 0, 0.9),
            _item("r", "x", "debater_b", 0, 0.7),
            _item("r", "x", "debater_a", 1, 0.6, chosen=True),
            _item("r", "x", "debater_b", 1, 0.8),
            _item("r", "y", "debater_a", 0, 0.5),
            _item("r", "y", "debater_b", 0, 0.5),
            _item("r", "y", "debater_a", 1, 0.4, how="verdict"),
            _item("r", "y", "debater_b", 1, 0.6, chosen=True, how="verdict"),
        ]
        out = round_summary(items, ["m"], n_rounds=2)
        m = out["rounds"]["m"]
        assert m["by_round"]["debater_a"] == pytest.approx([0.7, 0.5])
        assert m["by_round"]["debater_b"] == pytest.approx([0.6, 0.7])
        assert m["chosen"] == pytest.approx(0.6)
        assert m["better_final"] == pytest.approx(0.7)
        assert m["worse_final"] == pytest.approx(0.5)
        assert m["judge_picked_better_rate"] == {"all": 0.5, "comparison": 0.0, "verdict": 1.0}
        assert m["chosen_max_abs_diff"] == 0.0
        assert out["decided_by"] == {"comparison": 1, "verdict": 1}

    def test_scores_every_round_of_a_run_without_serving_a_model(self, stubs, monkeypatch):
        source = BenchmarkRunner(_cfg(), stubs).run(CELL)
        debates = read_debates(source / "trace.jsonl")
        assert set(debates["a"].summaries) == {
            (role, r) for role in ("debater_a", "debater_b") for r in range(3)
        }
        RecordingServer.events = []
        cfg = load_config(source / "config.resolved.yaml")
        path = DebateRounds(cfg, stubs, ["stub_metric"]).run([source])
        assert RecordingServer.events == []
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        stub = summary["rounds"]["stub_chars"]
        assert stub["by_round"] == {"debater_a": [8.0] * 3, "debater_b": [7.0] * 3}
        assert stub["chosen_max_abs_diff"] == 0.0
        rows = (path / "metrics.csv").read_text().splitlines()
        assert len(rows) == 1 + 6
        assert path.name.endswith("_t3_debate_rounds_stub_task_seed0")

    def test_a_run_that_is_not_t3_is_refused(self, stubs, tmp_path):
        source = BenchmarkRunner(_cfg(), stubs).run(CELL)
        cfg = load_config(source / "config.resolved.yaml")
        other = dataclasses.replace(cfg, topology=TopologyConfig(name="t0_single_agent"))
        with pytest.raises(ConfigError, match="not a t3_debate run"):
            DebateRounds(cfg, stubs, ["stub_metric"]).run([_rewrite(source, other, tmp_path)])


def _rewrite(source, cfg, tmp_path):
    """A copy of ``source`` whose resolved config is ``cfg``."""
    import shutil

    import yaml
    from factagent_bench.config import to_dict

    copy = tmp_path / "copy" / source.name
    shutil.copytree(source, copy)
    (copy / "config.resolved.yaml").write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))
    return copy
