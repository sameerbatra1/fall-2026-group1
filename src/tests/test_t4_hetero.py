"""Heterogeneous T4 (D-224): the topology, its configs, the runner serving one backbone per role,
and the selection of the Verifier and the Planner and Executor pair. CPU, offline."""

from __future__ import annotations

import csv
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from datasets import Dataset
from factagent_bench.agents import executor as executor_module
from factagent_bench.agents import planner as planner_module
from factagent_bench.agents import verifier as verifier_module
from factagent_bench.agents.executor import XSUM_SUMCOT_EXECUTE
from factagent_bench.agents.planner import XSUM_SUMCOT_PLAN
from factagent_bench.agents.tools import WeakClaim
from factagent_bench.agents.verifier import FACTSCORE_ATOMIC_FACTS, SUMMARY_REPORT
from factagent_bench.analysis.bootstrap import Interval, PairedBootstrap
from factagent_bench.benchmarks import BenchmarkCell, BenchmarkRunner
from factagent_bench.benchmarks import t4_role_selection as selection
from factagent_bench.benchmarks.t4_role_selection import (
    VerifierSelection,
    choose,
    drop_evaluation_articles,
    rank_pairs,
    run_pair,
    verifier_scores,
)
from factagent_bench.config import (
    BootstrapConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    MetricsConfig,
    RunConfig,
    ServingConfig,
    TopologyConfig,
    load_config,
)
from factagent_bench.datasets import DatasetAdapter
from factagent_bench.metrics import Metric
from factagent_bench.registry import DATASETS, METRICS, SERVING, TOPOLOGIES
from factagent_bench.serving import ChatClient, Completion, VLLMServer
from factagent_bench.topologies import (
    HeterogeneousPlannerExecutorVerifier,
    PlannerExecutorVerifier,
    TopologyError,
)
from factagent_bench.types import TokenCost

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARTICLE = "The council voted to close the library in March after repairs were costed."
ROLES = ("planner=llama", "executor=qwen", "verifier=mistral")
BOOTSTRAP = PairedBootstrap(BootstrapConfig(n_resamples=2_000))


# --- topology and configs -----------------------------------------------------------------------


class TestTopology:
    def test_is_registered_apart_from_t4_with_t4s_roles_and_stages(self):
        cfg = TopologyConfig(name="t4_pev_hetero", max_rounds=2, role_backbones=ROLES)
        hetero = TOPOLOGIES.build("t4_pev_hetero", cfg)
        assert isinstance(hetero, HeterogeneousPlannerExecutorVerifier)
        assert hetero.ROLES == PlannerExecutorVerifier.ROLES
        assert hetero.NAMING_ROLE == "executor"
        homogeneous = PlannerExecutorVerifier(dataclasses.replace(cfg, name="t4_pev"))
        assert hetero.stages() == homogeneous.stages()

    def test_role_backbones_are_required(self):
        with pytest.raises(TopologyError, match="role_backbones"):
            HeterogeneousPlannerExecutorVerifier(TopologyConfig(name="t4_pev_hetero", max_rounds=2))

    @pytest.mark.parametrize(
        "roles",
        [
            ("planner=qwen", "executor=qwen", "verifier=mistral"),
            ("planner=mistral", "executor=qwen", "verifier=qwen"),
            ("planner=qwen", "executor=mistral", "verifier=qwen"),
        ],
    )
    def test_two_roles_on_one_backbone_are_refused(self, roles):
        cfg = TopologyConfig(name="t4_pev_hetero", max_rounds=2, role_backbones=roles)
        with pytest.raises(TopologyError, match="different backbone"):
            HeterogeneousPlannerExecutorVerifier(cfg)


class TestConfigs:
    def test_topology_yaml_is_t4s_loop_and_serving_with_three_different_models(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / "t4_pev_hetero.yaml"],
        )
        t4 = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / "t4_pev.yaml"],
        )
        assert cfg.topology.name == "t4_pev_hetero"
        assert cfg.topology.max_rounds == t4.topology.max_rounds
        assert cfg.topology.backbone_by_role() == {
            "planner": "mistral-7b-instruct-v0.3",
            "executor": "qwen2.5-7b-instruct",
            "verifier": "llama-3.1-8b-instruct",
        }
        assert cfg.serving == t4.serving

    def test_roles_can_be_set_on_the_command_line(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer", "topology.role_backbones=planner=a,executor=b,verifier=c"],
            extra_paths=[CONFIGS / "topology" / "t4_pev_hetero.yaml"],
        )
        assert cfg.topology.backbone_by_role() == {"planner": "a", "executor": "b", "verifier": "c"}

    def test_dev_data_is_xsums_policy_on_the_validation_split(self):
        dev = yaml.safe_load((CONFIGS / "data" / "tier1_xsum_dev.yaml").read_text())
        test = yaml.safe_load((CONFIGS / "data" / "tier1_xsum.yaml").read_text())
        assert dev["defaults"] == ["../base", "tier1_xsum_dev_sample"]
        assert "sample_ids" not in dev["data"]
        assert dev["data"]["name"] == "tier1_xsum"
        assert dev["data"]["split"] == "validation"
        assert dev["data"]["n_samples"] == 100
        same = ("hf_path", "hf_revision", "n_strata", "stratify_by", "sample_seed")
        assert {k: dev["data"][k] for k in same} == {k: test["data"][k] for k in same}
        assert dev["data"]["min_source_words"] == test["data"]["min_source_words"]
        assert dev["metrics"]["suite"] == ["minicheck"]

    def test_frozen_dev_sample_shares_no_id_with_the_evaluation_sample(self):
        path = CONFIGS / "data" / "tier1_xsum_dev_sample.yaml"
        if not path.is_file():
            pytest.skip("the validation sample is not frozen yet")
        dev = yaml.safe_load(path.read_text())["data"]["sample_ids"]
        test = yaml.safe_load((CONFIGS / "data" / "tier1_xsum_sample.yaml").read_text())
        assert len(dev) == 100
        assert not set(dev) & set(test["data"]["sample_ids"])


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
        return Completion(f"by {self.backbone.name}.", TokenCost(10, 1), 0.1, "stop")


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


class FakeTool:
    """Flags the claims named in ``weak`` as neutral."""

    def __init__(self, weak=()):
        self.weak = set(weak)

    def check_claims(self, article, claims):
        return [WeakClaim(claim, "NEUTRAL", 0.1) for claim in claims if claim in self.weak]


class CharCount(Metric):
    KEYS = ("stub_chars",)

    def _score_examples(self, predictions, references, evidence, gold):
        return [{"stub_chars": float(len(p))} for p in predictions]


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    RecordingServer.events = []
    RecordingServer.running = set()
    monkeypatch.setattr(BenchmarkRunner, "server_class", RecordingServer)
    monkeypatch.setattr(VerifierSelection, "server_class", RecordingServer)
    monkeypatch.setitem(planner_module.PLAN_TEMPLATES, "stub_task", XSUM_SUMCOT_PLAN)
    monkeypatch.setitem(executor_module.EXECUTE_TEMPLATES, "stub_task", XSUM_SUMCOT_EXECUTE)
    monkeypatch.setitem(verifier_module.ATOMIC_FACTS_TEMPLATES, "stub_task", FACTSCORE_ATOMIC_FACTS)
    monkeypatch.setitem(verifier_module.REPORT_WORDING, "stub_task", SUMMARY_REPORT)
    monkeypatch.setattr(verifier_module, "BatchedNLIFactCheckTool", FakeTool)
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


def _cfg(data_name="stub_task"):
    return ExperimentConfig(
        topology=TopologyConfig(name="t4_pev_hetero", max_rounds=1, role_backbones=ROLES),
        name="unittest",
        run=RunConfig(owner="sameer", seed=0),
        data=DataConfig(
            name=data_name, n_samples=1, n_strata=1, min_source_words=0, sample_ids=("a",)
        ),
        metrics=MetricsConfig(device="cpu", suite=("stub_metric",)),
        serving=ServingConfig(client="stub_client", model_registry="model_registry.csv"),
    )


CELL = BenchmarkCell(topology="t4_pev_hetero", backbone="qwen", task="stub_task")


class TestRunner:
    def test_one_backbone_at_a_time_in_stage_order(self, stubs):
        BenchmarkRunner(_cfg(), stubs).run(CELL)
        blocks = ["llama", "qwen", "mistral", "qwen"]
        assert RecordingServer.events == [e for n in blocks for e in (f"start {n}", f"stop {n}")]

    def test_each_role_runs_on_its_backbone_and_the_manifest_says_which(self, stubs):
        path = BenchmarkRunner(_cfg(), stubs).run(CELL)
        trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
        by_role = {row["role"]: row["content"] for row in trace}
        assert by_role["planner"] == "by llama."
        assert by_role["executor"] == "by qwen."
        manifest = json.loads((path / "manifest.json").read_text())
        assert {r: s["name"] for r, s in manifest["role_backbones"].items()} == {
            "planner": "llama",
            "executor": "qwen",
            "verifier": "mistral",
        }
        assert path.name.endswith("_t4_pev_hetero_stub_task_qwen_seed0")

    def test_a_data_label_names_the_run_in_place_of_the_task(self, stubs):
        path = BenchmarkRunner(_cfg(), stubs, data_label="stub_dev").run(CELL)
        assert path.name.endswith("_t4_pev_hetero_stub_dev_qwen_seed0")


# --- the selection rule -------------------------------------------------------------------------


class TestChoose:
    def test_a_clear_lead_wins_on_score(self):
        out = choose(
            {"a": 2.0, "b": 1.0, "c": 0.5}, {"a": 9, "b": 1, "c": 1}, Interval(1, 0.5, 1.5)
        )
        assert out["ranking"] == ["a", "b", "c"]
        assert (out["chosen"], out["chosen_by"], out["tied"]) == ("a", "score", False)

    def test_a_tie_of_the_top_two_goes_to_fewer_tokens(self):
        out = choose({"a": 2.0, "b": 1.9, "c": 0.5}, {"a": 9, "b": 5, "c": 1}, Interval(0.1, -1, 1))
        assert (out["chosen"], out["chosen_by"], out["tied"]) == ("b", "fewer_tokens", True)

    def test_one_candidate_is_chosen(self):
        assert choose({"a": 1.0}, {"a": 1}, None)["chosen"] == "a"


class TestBootstrapStatistic:
    def test_a_mean_statistic_matches_the_mean_interval(self):
        diffs = np.array([0.1, -0.2, 0.4, 0.0, 0.3])
        by_mean = BOOTSTRAP.mean(diffs)
        by_statistic = BOOTSTRAP.statistic(len(diffs), lambda idx: diffs[idx].mean(axis=1))
        assert by_statistic == by_mean


# --- step 1: Verifier -----------------------------------------------------------------------------


class TestVerifierScores:
    def test_balanced_accuracy_per_backbone_and_a_clear_winner(self):
        labels = [1, 0] * 50
        good = [bool(y) for y in labels]
        always = [True] * 100
        out = verifier_scores(
            labels, {"good": good, "always": always}, {"good": 9, "always": 1}, BOOTSTRAP
        )
        assert out["verifiers"]["good"]["selection_score"] == 100.0
        assert out["verifiers"]["always"]["selection_score"] == 50.0
        assert out["verifiers"]["always"]["rated_faithful_rate"] == 1.0
        assert (out["chosen"], out["tied"]) == ("good", False)

    def test_identical_predictions_tie_and_fewer_tokens_win(self):
        labels = [1, 0, 1, 0]
        same = [True, False, False, False]
        out = verifier_scores(labels, {"a": same, "b": same}, {"a": 9, "b": 1}, BOOTSTRAP)
        assert out["top_two_difference"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}
        assert (out["chosen"], out["chosen_by"]) == ("b", "fewer_tokens")


class TestDropEvaluationArticles:
    def test_articles_matching_after_whitespace_normalisation_are_left_out(self):
        items = [{"document": "One  two\nthree."}, {"document": "Other."}]
        kept, dropped = drop_evaluation_articles(items, ["One two three."])
        assert kept == [(1, items[1])]
        assert dropped == 1


class TestVerifierSelection:
    def test_each_backbone_verifies_every_kept_item_alone(self, stubs):
        items = [
            {"document": ARTICLE, "claim": "Fine.", "label": 1},
            {"document": "An evaluation  article.", "claim": "Fine.", "label": 1},
            {"document": ARTICLE, "claim": "Wrong.", "label": 0},
        ]
        cfg = _cfg(data_name="tier1_xsum")
        # EchoClient's split reply has no "- " line, so each claim is its own one fact.
        path = VerifierSelection(cfg, stubs).run(
            ["llama", "qwen"], items, ["An evaluation article."], tool=FakeTool({"Wrong."})
        )
        assert RecordingServer.events == ["start llama", "stop llama", "start qwen", "stop qwen"]
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        assert (summary["n_items"], summary["n_items_on_evaluation_articles"]) == (2, 1)
        assert summary["verifiers"]["llama"]["selection_score"] == 100.0
        assert summary["verifiers"]["llama"]["total_tokens"] == 2 * 11
        with (path / "metrics.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert [r["example_id"] for r in rows] == ["aggrefact_xsum_0", "aggrefact_xsum_2"] * 2
        assert [r["faithful"] for r in rows] == ["1", "0"] * 2


# --- step 2: pairs ------------------------------------------------------------------------------


def _pair_run(root, planner, executor, scores, tokens, verifier="mistral", **changes):
    """A finished pair run's files, as the runner writes them."""
    path = root / f"run_{planner}_{executor}"
    path.mkdir()
    roles = {"planner": planner, "executor": executor, "verifier": verifier}
    manifest = {
        "cell": {"topology": changes.get("topology", "t4_pev_hetero")},
        "git": {"dirty": changes.get("dirty", False)},
        "role_backbones": {role: {"name": name} for role, name in roles.items()},
    }
    summary = {
        "run_id": path.name,
        "status": changes.get("status", "success"),
        "seed": changes.get("seed", 0),
        "total_tokens": tokens,
    }
    resolved = {
        "name": f"t4_pev_hetero_tier1_xsum_dev_{executor}",
        "data": {"split": changes.get("split", "validation")},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "summary.json").write_text(json.dumps(summary))
    (path / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    with (path / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["example_id", "minicheck"])
        writer.writerows([(f"e{i}", s) for i, s in enumerate(scores)])
    return path


class TestRankPairs:
    def test_the_pair_with_the_clearly_higher_minicheck_is_chosen(self, tmp_path):
        runs = [
            _pair_run(tmp_path, "qwen", "llama", [0.9] * 30, 100),
            _pair_run(tmp_path, "llama", "qwen", [0.5] * 30, 50),
        ]
        out = rank_pairs(runs, BOOTSTRAP)
        assert out["ranking"] == ["qwen+llama", "llama+qwen"]
        assert (out["chosen"], out["chosen_by"], out["verifier"]) == (
            "qwen+llama",
            "score",
            "mistral",
        )
        assert out["pairs"]["qwen+llama"]["mean_minicheck"] == pytest.approx(0.9)
        assert out["n_articles"] == 30

    def test_a_tie_goes_to_the_pair_with_fewer_tokens(self, tmp_path):
        runs = [
            _pair_run(tmp_path, "qwen", "llama", [0.9, 0.1, 0.6, 0.4], 100),
            _pair_run(tmp_path, "llama", "qwen", [0.1, 0.9, 0.4, 0.5], 50),
        ]
        out = rank_pairs(runs, BOOTSTRAP)
        assert out["tied"] is True
        assert out["chosen"] == "llama+qwen"

    @pytest.mark.parametrize(
        ("changes", "match"),
        [
            ({"dirty": True}, "dirty"),
            ({"verifier": "llama"}, "one Verifier"),
            ({"seed": 1}, "one seed"),
            ({"split": "test"}, "validation sample"),
            ({"status": "failed"}, "did not finish"),
            ({"topology": "t4_pev"}, "is not a t4_pev_hetero run"),
        ],
    )
    def test_unfit_runs_are_refused(self, tmp_path, changes, match):
        runs = [
            _pair_run(tmp_path, "qwen", "llama", [0.9], 1),
            _pair_run(tmp_path, "llama", "qwen", [0.5], 1, **changes),
        ]
        with pytest.raises(ConfigError, match=match):
            rank_pairs(runs, BOOTSTRAP)

    def test_a_pair_on_the_verifiers_backbone_is_refused(self, tmp_path):
        runs = [
            _pair_run(tmp_path, "qwen", "llama", [0.9], 1),
            _pair_run(tmp_path, "qwen", "mistral", [0.5], 1),
        ]
        with pytest.raises(ConfigError, match="leave out the Verifier's backbone"):
            rank_pairs(runs, BOOTSTRAP)

    def test_runs_on_different_articles_are_refused(self, tmp_path):
        runs = [
            _pair_run(tmp_path, "qwen", "llama", [0.9, 0.8], 1),
            _pair_run(tmp_path, "llama", "qwen", [0.5], 1),
        ]
        with pytest.raises(ConfigError, match="same articles"):
            rank_pairs(runs, BOOTSTRAP)


class TestRunPair:
    def test_runs_the_pair_on_the_validation_sample_named_as_dev(self, tmp_path, monkeypatch):
        configs = tmp_path / "configs"
        shutil.copytree(CONFIGS, configs)
        (configs / "data" / "tier1_xsum_dev_sample.yaml").write_text(
            "data:\n  sample_ids:\n" + "".join(f'    - "{i}"\n' for i in range(100)),
            encoding="utf-8",
        )
        seen = {}

        def fake_run(self, cell):
            seen.update(cfg=self._cfg, label=self._data_label, cell=cell)
            return tmp_path

        monkeypatch.setattr(BenchmarkRunner, "run", fake_run)
        run_pair("qwen", "llama", "mistral", ["run.owner=sameer"], tmp_path, configs)
        cfg = seen["cfg"]
        assert seen["cell"] == BenchmarkCell("t4_pev_hetero", "llama", "tier1_xsum")
        assert seen["label"] == "tier1_xsum_dev"
        assert cfg.data.split == "validation"
        assert cfg.topology.backbone_by_role() == {
            "planner": "qwen",
            "executor": "llama",
            "verifier": "mistral",
        }
        assert cfg.serving.gpu_memory_utilization == 0.75
        assert cfg.topology.name == selection._TOPOLOGY
