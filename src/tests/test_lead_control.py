"""The Lead-1 control (D-208): first sentences, arm averaging, comparisons, and a full run."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
import yaml
from datasets import Dataset
from factagent_bench.analysis.bootstrap import AnalysisError
from factagent_bench.benchmarks.lead_control import LeadControl, lead_sentence
from factagent_bench.config import (
    LEAD1,
    ArmConfig,
    BootstrapConfig,
    ComparisonConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    InteractionConfig,
    LeadControlConfig,
    RunConfig,
    load_config,
    to_dict,
)
from factagent_bench.datasets import DatasetAdapter
from factagent_bench.metrics import Metric
from factagent_bench.registry import DATASETS, METRICS


def _split(text):
    return re.split(r"(?<=\.)\s+", text)


class TestLeadSentence:
    def test_the_first_non_blank_sentence_is_taken(self):
        assert lead_sentence("A fire. Leeds won.", _split) == "A fire."
        assert lead_sentence("  A fire.  ", lambda t: ["", " ", t]) == "A fire."

    def test_an_article_without_a_sentence_has_no_lead(self):
        assert lead_sentence("   ", lambda t: [t]) is None


def _lead(**overrides):
    values = {
        "arms": (ArmConfig("t0", ("t0_s0", "t0_s1")), ArmConfig("t6", ("t6_s0", "t6_s1"))),
        "comparisons": (ComparisonConfig(LEAD1, "t0"), ComparisonConfig("t6", LEAD1)),
        "metrics": ("copy_lover",),
        "bootstrap": BootstrapConfig(n_resamples=200),
    }
    return LeadControlConfig(**(values | overrides))


class TestConfig:
    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"arms": ()}, "at least one arm"),
            ({"arms": (ArmConfig("t0", ("a",)), ArmConfig("t0", ("b",)))}, "unique"),
            ({"arms": (ArmConfig(LEAD1, ("a",)),)}, "unique and not 'lead1'"),
            ({"arms": (ArmConfig("t0", ("a",)), ArmConfig("t6", ("a",)))}, "more than one arm"),
            ({"comparisons": ()}, "at least one comparison"),
            ({"comparisons": (ComparisonConfig("t5", "t0"),)}, "unknown arms: \\['t5'\\]"),
            ({"metrics": ()}, "metrics"),
            (
                {"interactions": (InteractionConfig("t6", "t0", "t5", "t4"),)},
                "unknown arms: \\['t4', 't5'\\]",
            ),
        ],
    )
    def test_bad_values_are_refused(self, overrides, match):
        with pytest.raises(ConfigError, match=match):
            _lead(**overrides)

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: ArmConfig("T6 p10", ("a",)), "a-z, 0-9 and underscores"),
            (lambda: ArmConfig("t6", ()), "non-empty list of runs"),
            (lambda: ArmConfig("t6", ("a", "a")), "repeats a run"),
            (lambda: ComparisonConfig("t6", "t6"), "with itself"),
            (lambda: InteractionConfig("t6", "t0", "t0", "t5"), "four different arms"),
        ],
    )
    def test_bad_arms_and_comparisons_are_refused(self, make, match):
        with pytest.raises(ConfigError, match=match):
            make()

    def test_lead1_is_scored_only_when_a_comparison_names_it(self):
        assert _lead().scores_lead1
        assert not _lead(comparisons=(ComparisonConfig("t6", "t0"),)).scores_lead1

    def test_shipped_yaml_names_t0_and_the_five_t6_edits_with_three_seeds_each(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(root / "src/configs/analysis/lead1_t6_xsum.yaml", ["run.owner=sameer"])
        lead = cfg.lead_control
        assert [a.name for a in lead.arms] == [
            "t0",
            "t6_p10",
            "t6_p25",
            "t6_p50_s0",
            "t6_p50_s1",
            "t6_p50_s2",
        ]
        assert all(len(a.runs) == 3 for a in lead.arms)
        assert all((root / "results" / r).is_dir() for a in lead.arms for r in a.runs)
        assert lead.comparisons[0] == ComparisonConfig(LEAD1, "t0")
        assert {c.arm for c in lead.comparisons if c.against == LEAD1} == {
            a.name for a in lead.arms[1:]
        }
        assert lead.metrics[0] == "minicheck"
        assert lead.bootstrap.n_resamples == 10000

    def test_shipped_prompt_control_yaml_compares_the_topic_phrase_runs_without_lead1(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(
            root / "src/configs/analysis/prompt_control_t6_xsum.yaml", ["run.owner=sameer"]
        )
        lead = cfg.lead_control
        assert [a.name for a in lead.arms] == ["t0", "t0_topic_phrase", "t6_p10"]
        assert all(len(a.runs) == 3 for a in lead.arms)
        assert all((root / "results" / r).is_dir() for a in lead.arms for r in a.runs)
        assert lead.comparisons == (
            ComparisonConfig("t0_topic_phrase", "t0"),
            ComparisonConfig("t6_p10", "t0_topic_phrase"),
        )
        assert not lead.scores_lead1
        assert lead.metrics[0] == "minicheck"

    def test_shipped_parts_yaml_is_the_d209_two_by_two(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(
            root / "src/configs/analysis/parts_p10_t6_xsum.yaml", ["run.owner=sameer"]
        )
        lead = cfg.lead_control
        names = ["t0", "only_opening_neurons", "only_punctuation", "t6_p10"]
        assert [a.name for a in lead.arms] == names
        assert all(len(a.runs) == 3 for a in lead.arms)
        assert all((root / "results" / r).is_dir() for a in lead.arms for r in a.runs)
        assert lead.comparisons == (
            ComparisonConfig("only_opening_neurons", "t0"),
            ComparisonConfig("only_punctuation", "t0"),
            ComparisonConfig("t6_p10", "only_punctuation"),
            ComparisonConfig("t6_p10", "only_opening_neurons"),
        )
        assert lead.interactions == (
            InteractionConfig("t6_p10", "only_opening_neurons", "only_punctuation", "t0"),
        )
        assert not lead.scores_lead1


# --- a full run over stub source runs -----------------------------------------------------------

ARTICLES = {
    "a": "A fire closed the library. Leeds was shocked.",
    "b": "Leeds won the cup. Fans sang.",
}


class StubAdapter(DatasetAdapter):
    TIER = 1
    TASK = "summarization"

    def _load_raw(self):
        return Dataset.from_list(
            [{"id": k, "document": v, "summary": "Reference."} for k, v in ARTICLES.items()]
        )

    def _map_row(self, row):
        return {
            "id": row["id"],
            "source": row["document"],
            "evidence": row["document"],
            "reference": row["summary"],
            "question": None,
        }


class CopyLover(Metric):
    """A checker that rewards copying: 0.9 for text found in the article, 0.3 otherwise."""

    KEYS = ("copy",)

    def _score_examples(self, predictions, references, evidence, gold):
        return [
            {"copy": 0.9 if p in e else 0.3} for p, e in zip(predictions, evidence, strict=True)
        ]


class NeverBuilt(CopyLover):
    def __init__(self, cfg):
        raise AssertionError("no metric loads when no comparison names lead1")


def _source_cfg(seed):
    return ExperimentConfig(
        name="unittest",
        run=RunConfig(owner="sameer", seed=seed),
        data=DataConfig(
            name="stub_task", n_samples=2, n_strata=1, min_source_words=0, sample_ids=("a", "b")
        ),
    )


def _write_source(root, run_id, seed, scores, dirty=False):
    path = root / "results" / run_id
    path.mkdir(parents=True)
    (path / "config.resolved.yaml").write_text(yaml.safe_dump(to_dict(_source_cfg(seed))))
    (path / "manifest.json").write_text(json.dumps({"git": {"sha": "abc", "dirty": dirty}}))
    (path / "summary.json").write_text(
        json.dumps({"status": "success", "run_id": run_id, "seed": seed})
    )
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["example_id", "output", "copy"])
        writer.writeheader()
        for example_id, score in scores.items():
            writer.writerow({"example_id": example_id, "output": "x", "copy": score})
    with (path / "trace.jsonl").open("w", encoding="utf-8") as handle:
        for example_id in scores:
            record = {
                "example_id": example_id,
                "message_index": 0,
                "role": "generator",
                "round_index": 0,
                "content": "x",
                "completion_tokens": 1,
                "finish_reason": "stop",
            }
            handle.write(json.dumps(record) + "\n")


@pytest.fixture
def sources(tmp_path):
    _write_source(tmp_path, "t0_s0", 0, {"a": 0.2, "b": 0.4})
    _write_source(tmp_path, "t0_s1", 1, {"a": 0.4, "b": 0.6})
    _write_source(tmp_path, "t6_s0", 0, {"a": 0.8, "b": 0.9})
    _write_source(tmp_path, "t6_s1", 1, {"a": 1.0, "b": 0.9})
    with (
        DATASETS.temporary("stub_task", StubAdapter),
        METRICS.temporary("copy_lover", CopyLover),
        METRICS.temporary("never_built", NeverBuilt),
    ):
        yield tmp_path


def _control_cfg(**lead):
    return ExperimentConfig(
        name="lead_unittest", run=RunConfig(owner="sameer"), lead_control=_lead(**lead)
    )


class TestLeadControl:
    def test_lead1_is_scored_and_compared_with_seed_averaged_arms(self, sources):
        path = LeadControl(_control_cfg(), sources, split_sentences=_split).run()
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        # Lead-1 copies the article, so CopyLover gives it 0.9 on both articles.
        assert summary["means"] == {
            "t0": {"copy": pytest.approx(0.4)},
            "t6": {"copy": pytest.approx(0.9)},
            LEAD1: {"copy": pytest.approx(0.9)},
        }
        lead_vs_t0 = summary["comparisons"]["lead1_minus_t0"]["copy"]
        # a: 0.9 - mean(0.2, 0.4) = 0.6; b: 0.9 - mean(0.4, 0.6) = 0.4.
        assert lead_vs_t0["estimate"] == pytest.approx(0.5)
        assert lead_vs_t0["articles"] == 2
        # a: mean(0.8, 1.0) - 0.9 = 0; b: 0.9 - 0.9 = 0.
        assert summary["comparisons"]["t6_minus_lead1"]["copy"]["estimate"] == pytest.approx(0.0)
        assert summary["counts"]["t0"] == {"runs": 2, "articles": 2}
        assert summary["counts"]["lead1_without_sentence"] == 0
        manifest = json.loads((path / "manifest.json").read_text())
        assert [(s["run_id"], s["arm"], s["seed"]) for s in manifest["source_runs"]] == [
            ("t0_s0", "t0", 0),
            ("t0_s1", "t0", 1),
            ("t6_s0", "t6", 0),
            ("t6_s1", "t6", 1),
        ]
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        leads = {r["example_id"]: r["output"] for r in rows if r["arm"] == LEAD1}
        assert leads == {"a": "A fire closed the library.", "b": "Leeds won the cup."}
        assert len(rows) == 3 * 2
        assert path.name.endswith("_lead_unittest_seed0")

    def test_no_metric_loads_when_no_comparison_names_lead1(self, sources):
        cfg = _control_cfg(comparisons=(ComparisonConfig("t6", "t0"),), metrics=("never_built",))
        # never_built emits the key "copy" too, so the arms' recorded scores are read with it.
        path = LeadControl(cfg, sources, split_sentences=_split).run()
        summary = json.loads((path / "summary.json").read_text())
        assert LEAD1 not in summary["means"]
        assert summary["comparisons"]["t6_minus_t0"]["copy"]["estimate"] == pytest.approx(0.5)

    def test_a_dirty_run_is_refused(self, sources):
        _write_source(sources, "t6_dirty", 0, {"a": 0.8, "b": 0.9}, dirty=True)
        arms = (ArmConfig("t0", ("t0_s0",)), ArmConfig("t6", ("t6_dirty",)))
        with pytest.raises(AnalysisError, match="clean tree"):
            LeadControl(_control_cfg(arms=arms), sources, split_sentences=_split).run()

    def test_an_arm_with_two_runs_of_one_seed_is_refused(self, sources):
        _write_source(sources, "t6_s0b", 0, {"a": 0.8, "b": 0.9})
        arms = (ArmConfig("t0", ("t0_s0",)), ArmConfig("t6", ("t6_s0", "t6_s0b")))
        with pytest.raises(ConfigError, match="two runs with one seed"):
            LeadControl(_control_cfg(arms=arms), sources, split_sentences=_split).run()

    def test_a_run_on_other_articles_is_refused(self, sources):
        other = _source_cfg(1)
        other = ExperimentConfig(
            name="unittest",
            run=other.run,
            data=DataConfig(
                name="stub_task", n_samples=1, n_strata=1, min_source_words=0, sample_ids=("a",)
            ),
        )
        (sources / "results" / "t6_s1" / "config.resolved.yaml").write_text(
            yaml.safe_dump(to_dict(other))
        )
        with pytest.raises(ConfigError, match="articles or metrics"):
            LeadControl(_control_cfg(), sources, split_sentences=_split).run()

    def test_an_interaction_is_both_minus_each_part_plus_neither(self, sources):
        _write_source(sources, "pa_s0", 0, {"a": 0.5, "b": 0.5})
        _write_source(sources, "pb_s0", 0, {"a": 0.3, "b": 0.7})
        arms = (
            ArmConfig("t0", ("t0_s0",)),
            ArmConfig("t6", ("t6_s0",)),
            ArmConfig("pa", ("pa_s0",)),
            ArmConfig("pb", ("pb_s0",)),
        )
        cfg = _control_cfg(
            arms=arms,
            comparisons=(ComparisonConfig("pa", "t0"),),
            interactions=(InteractionConfig("t6", "pa", "pb", "t0"),),
        )
        path = LeadControl(cfg, sources, split_sentences=_split).run()
        summary = json.loads((path / "summary.json").read_text())
        # a: 0.8 - 0.5 - 0.3 + 0.2 = 0.2; b: 0.9 - 0.5 - 0.7 + 0.4 = 0.1.
        interaction = summary["interactions"]["interaction_pa_pb"]["copy"]
        assert interaction["estimate"] == pytest.approx(0.15)
        assert interaction["articles"] == 2
