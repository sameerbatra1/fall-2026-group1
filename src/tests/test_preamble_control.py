"""The preamble check (D-248): stripping the line, the comparisons, and a full run."""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import shutil
from pathlib import Path

import pytest
import yaml
from datasets import Dataset
from factagent_bench.benchmarks.preamble_control import PreambleControl, strip_preamble
from factagent_bench.config import (
    BootstrapConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    PreambleConfig,
    PreambleTopologyConfig,
    RunConfig,
    load_config,
    to_dict,
)
from factagent_bench.datasets import DatasetAdapter
from factagent_bench.metrics import Metric
from factagent_bench.registry import DATASETS, METRICS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "analysis" / "preamble_llama_cnndm.yaml"
STARTS = ("Here is", "Here's")
PREAMBLE = "Here is a three-sentence summary of the article:\n\n"
ARTICLES = {"a": "A fire closed the library.", "b": "Leeds won the cup."}
OUTPUTS = {
    "t0": {"a": PREAMBLE + "A fire closed the library.", "b": PREAMBLE + "Leeds won the cup."},
    "t1": {"a": "A fire closed the library.", "b": "Leeds won the cup."},
}


class TestStripPreamble:
    def test_the_line_and_the_blank_after_it_are_removed(self):
        assert strip_preamble(PREAMBLE + "A fire.\nMore.", STARTS) == "A fire.\nMore."

    def test_case_is_ignored_and_the_curly_apostrophe_is_a_start_of_its_own(self):
        assert strip_preamble("here's a summary:\nA fire.", STARTS) == "A fire."
        assert strip_preamble("Here’s a summary:\nA fire.", ("Here’s",)) == "A fire."

    @pytest.mark.parametrize(
        "text",
        [
            "A fire closed the library.",
            "Here is what happened: a fire closed the library.",
            "Here is a summary of the article:",
            "Here is a summary of the article:\n\n   ",
            "Here is a summary of the article\nA fire.",
            "The article says:\nA fire.",
        ],
    )
    def test_anything_else_is_left_alone(self, text):
        assert strip_preamble(text, STARTS) is None


class TestConfig:
    def test_shipped_yaml_names_three_seeds_of_six_topologies(self):
        pre = load_config(CONFIG, ["run.owner=sameer"]).preamble
        assert [t.topology for t in pre.topologies] == [
            "t0_single_agent",
            "t1_self_refine",
            "t2_critique_revise",
            "t3_debate",
            "t4_pev",
            "t5_rl_agent",
        ]
        assert all(len(t.runs) == 3 for t in pre.topologies)
        assert all("cnndm_llama-3.1-8b-instruct" in r for t in pre.topologies for r in t.runs)
        assert (pre.baseline, pre.metric, pre.recorded_tolerance) == (
            "t0_single_agent",
            "minicheck",
            0.02,
        )

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"baseline": "t9"}, "baseline"),
            ({"starts": ()}, "starts"),
            ({"recorded_tolerance": 0}, "recorded_tolerance"),
            ({"progress_every": 0}, "progress_every"),
        ],
    )
    def test_bad_values_are_refused(self, overrides, match):
        with pytest.raises(ConfigError, match=match):
            _preamble(**overrides)

    def test_a_topology_needs_unique_runs(self):
        with pytest.raises(ConfigError, match="unique"):
            PreambleTopologyConfig(topology="t0", runs=("r", "r"))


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


class PreambleHater(Metric):
    """A checker that marks the preamble line down: 0.5 with it, 0.9 without."""

    KEYS = ("hater",)

    def _score_examples(self, predictions, references, evidence, gold):
        return [{"hater": 0.5 if p.startswith("Here is") else 0.9} for p in predictions]


def _preamble(**overrides):
    values = {
        "topologies": (
            PreambleTopologyConfig(topology="t0", runs=("t0_seed0", "t0_seed1")),
            PreambleTopologyConfig(topology="t1", runs=("t1_seed0", "t1_seed1")),
        ),
        "baseline": "t0",
        "metric": "hater",
        "starts": STARTS,
        "bootstrap": BootstrapConfig(n_resamples=200),
    }
    return PreambleConfig(**(values | overrides))


def _source_cfg(seed, suite=None):
    cfg = ExperimentConfig(
        name="unittest",
        run=RunConfig(owner="sameer", seed=seed),
        data=DataConfig(
            name="stub_task", n_samples=2, n_strata=1, min_source_words=0, sample_ids=("a", "b")
        ),
    )
    if suite is not None:
        cfg = dataclasses.replace(cfg, metrics=dataclasses.replace(cfg.metrics, suite=suite))
    return cfg


def _write_source(root, run_id, arm, seed, recorded_offset=0.0, cfg=None):
    path = root / "results" / run_id
    path.mkdir(parents=True)
    source = cfg if cfg is not None else _source_cfg(seed)
    (path / "config.resolved.yaml").write_text(yaml.safe_dump(to_dict(source)))
    (path / "manifest.json").write_text(json.dumps({"git": {"sha": "abc", "dirty": False}}))
    (path / "summary.json").write_text(json.dumps({"status": "success"}))
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["example_id", "output", "hater"])
        writer.writeheader()
        for example_id, text in OUTPUTS[arm].items():
            score = (0.5 if text.startswith("Here is") else 0.9) + recorded_offset
            writer.writerow({"example_id": example_id, "output": text, "hater": score})


@pytest.fixture
def sources(tmp_path):
    for seed in (0, 1):
        _write_source(tmp_path, f"t0_seed{seed}", "t0", seed)
        _write_source(tmp_path, f"t1_seed{seed}", "t1", seed)
    with DATASETS.temporary("stub_task", StubAdapter), METRICS.temporary("hater", PreambleHater):
        yield tmp_path


def _control_cfg(**overrides):
    return ExperimentConfig(
        name="preamble_unittest", run=RunConfig(owner="sameer"), preamble=_preamble(**overrides)
    )


class TestPreambleControl:
    def test_a_gain_that_comes_only_from_dropping_the_preamble_vanishes(self, sources):
        path = PreambleControl(_control_cfg(), sources).run()
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        assert summary["counts"] == {
            "t0": {"outputs": 4, "with_preamble": 4},
            "t1": {"outputs": 4, "with_preamble": 0},
        }
        assert summary["means"]["t0"] == {"as_written": 0.5, "without_preamble": 0.9}
        assert summary["means"]["t1"] == {"as_written": 0.9, "without_preamble": 0.9}
        gain = summary["gains"]["t1"]
        assert gain["as_written"]["estimate"] == pytest.approx(0.4)
        assert gain["without_preamble"]["estimate"] == pytest.approx(0.0)
        assert gain["change"]["estimate"] == pytest.approx(-0.4)
        assert gain["as_written"]["articles"] == 2
        assert summary["recorded_max_abs_diff"] == pytest.approx(0.0)
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 8
        stripped = {r["output_without_preamble"] for r in rows if r["has_preamble"] == "True"}
        assert stripped == set(ARTICLES.values())
        assert path.name.endswith("_preamble_unittest_seed0")

    def test_scores_that_do_not_match_the_record_fail_the_run(self, sources):
        shutil.rmtree(sources / "results" / "t0_seed1")
        _write_source(sources, "t0_seed1", "t0", 1, recorded_offset=0.1)
        with pytest.raises(ConfigError, match="differ from the recorded"):
            PreambleControl(_control_cfg(), sources).run()

    def test_a_different_metric_suite_is_allowed(self, sources):
        shutil.rmtree(sources / "results" / "t1_seed1")
        cfg = _source_cfg(1, suite=("minicheck", "worked_example_overlap"))
        _write_source(sources, "t1_seed1", "t1", 1, cfg=cfg)
        path = PreambleControl(_control_cfg(), sources).run()
        assert json.loads((path / "summary.json").read_text())["status"] == "success"

    def test_runs_on_other_articles_are_refused(self, sources):
        shutil.rmtree(sources / "results" / "t1_seed1")
        other = _source_cfg(1)
        other = dataclasses.replace(
            other, data=dataclasses.replace(other.data, sample_ids=("b", "a"))
        )
        _write_source(sources, "t1_seed1", "t1", 1, cfg=other)
        with pytest.raises(ConfigError, match="differs from the first run"):
            PreambleControl(_control_cfg(), sources).run()

    def test_a_topology_may_not_repeat_a_seed(self, sources):
        _write_source(sources, "t1_seed0b", "t1", 0)
        topologies = (
            PreambleTopologyConfig(topology="t0", runs=("t0_seed0", "t0_seed1")),
            PreambleTopologyConfig(topology="t1", runs=("t1_seed0", "t1_seed0b")),
        )
        with pytest.raises(ConfigError, match="repeats a seed"):
            PreambleControl(_control_cfg(topologies=topologies), sources).run()

    def test_scoring_in_small_chunks_gives_the_same_scores(self, sources, caplog):
        module_logger = logging.getLogger("factagent_bench.benchmarks.preamble_control")
        module_logger.addHandler(caplog.handler)
        caplog.handler.setLevel(logging.INFO)
        try:
            path = PreambleControl(_control_cfg(progress_every=3), sources).run()
        finally:
            module_logger.removeHandler(caplog.handler)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["gains"]["t1"]["change"]["estimate"] == pytest.approx(-0.4)
        progress = [r.getMessage() for r in caplog.records if "texts (" in r.getMessage()]
        assert progress[0].startswith("scored 3 / 8 texts") and progress[-1].startswith(
            "scored 8 / 8"
        )
