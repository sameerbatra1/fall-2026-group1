"""The T6 cost comparison (D-205): config checks, the shipped config, and a full run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from factagent_bench.analysis.bootstrap import AnalysisError
from factagent_bench.benchmarks.edit_cost import EditCost
from factagent_bench.config import (
    ConfigError,
    CostRunConfig,
    EditCostConfig,
    ExperimentConfig,
    RunConfig,
    load_config,
)

# Made-up cost records; the expected values below are worked out by hand from them.
FAKE_EXAMPLE_RATE = 2.0
FAKE_EXAMPLE_EDIT = {"wall_clock_s": 7200.0, "credential_wait_s": 1800.0, "editor_usd": 10.0}
FAKE_EXAMPLE_TUNE_HOURS = 5.0


def _cost(**overrides):
    values = {
        "instance_usd_per_hour": FAKE_EXAMPLE_RATE,
        "edits": (CostRunConfig("p10", "edit_run"),),
        "fine_tunes": (CostRunConfig("t5_seed0", "tune_run"),),
    }
    return EditCostConfig(**(values | overrides))


class TestConfig:
    @pytest.mark.parametrize("rate", [0, -1.0, True, "1.2"])
    def test_a_rate_that_is_not_positive_is_refused(self, rate):
        with pytest.raises(ConfigError, match="instance_usd_per_hour"):
            _cost(instance_usd_per_hour=rate)

    def test_both_kinds_are_required(self):
        with pytest.raises(ConfigError, match="at least one"):
            _cost(fine_tunes=())

    def test_a_repeated_name_or_run_is_refused(self):
        with pytest.raises(ConfigError, match="repeats"):
            _cost(fine_tunes=(CostRunConfig("p10", "other_run"),))
        with pytest.raises(ConfigError, match="repeats"):
            _cost(fine_tunes=(CostRunConfig("t5_seed0", "edit_run"),))

    def test_a_bad_name_is_refused(self):
        with pytest.raises(ConfigError, match="a-z"):
            CostRunConfig("P10", "edit_run")

    def test_shipped_yaml_names_the_five_edits_and_three_fine_tunes(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(
            root / "src/configs/analysis/edit_cost_t6_xsum.yaml", ["run.owner=sameer"]
        )
        cost = cfg.edit_cost
        assert [e.name for e in cost.edits] == ["p10", "p25", "p50_s0", "p50_s1", "p50_s2"]
        assert [f.name for f in cost.fine_tunes] == ["t5_seed0", "t5_seed1", "t5_seed2"]
        assert all("_weightedit_" in e.run for e in cost.edits)
        assert all("_grpo_xsum_llama-3.2-1b" in f.run for f in cost.fine_tunes)
        assert all(
            (root / "results" / e.run / "summary.json").is_file()
            for e in (*cost.edits, *cost.fine_tunes)
        )


def _write_run(root, run_id, summary, dirty=False):
    path = root / "results" / run_id
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({"git": {"sha": "abc", "dirty": dirty}}))
    (path / "summary.json").write_text(json.dumps({"status": "success"} | summary))


def _edit_summary(**cost):
    values = {
        "wall_clock_s": FAKE_EXAMPLE_EDIT["wall_clock_s"],
        "editor_usd": FAKE_EXAMPLE_EDIT["editor_usd"],
        "instance_usd": 4.0,
        "total_usd": 14.0,
        "complete": True,
        "instance_usd_per_hour": FAKE_EXAMPLE_RATE,
    }
    return {"credential_wait_s": FAKE_EXAMPLE_EDIT["credential_wait_s"], "cost": values | cost}


@pytest.fixture
def runs(tmp_path):
    _write_run(tmp_path, "edit_run", _edit_summary())
    _write_run(tmp_path, "tune_run", {"training_gpu_hours": FAKE_EXAMPLE_TUNE_HOURS})
    return tmp_path


def _cfg(**overrides):
    return ExperimentConfig(
        name="edit_cost_unittest", run=RunConfig(owner="sameer"), edit_cost=_cost(**overrides)
    )


class TestEditCost:
    def test_the_wait_is_left_out_and_the_fine_tune_is_priced_at_the_same_rate(self, runs):
        path = EditCost(_cfg(), runs).run()
        summary = json.loads((path / "summary.json").read_text())
        (edit,) = summary["edits"]
        # 7,200 s less 1,800 s of waiting is 1.5 h; at $2/h that is $3, plus $10 of editor calls.
        assert edit["credential_wait_hours"] == pytest.approx(0.5)
        assert edit["instance_hours"] == pytest.approx(1.5)
        assert edit["instance_usd"] == pytest.approx(3.0)
        assert edit["total_usd"] == pytest.approx(13.0)
        assert edit["recorded_total_usd"] == pytest.approx(14.0)
        (tune,) = summary["fine_tunes"]
        assert tune["instance_usd"] == pytest.approx(10.0)
        assert tune["total_usd"] == pytest.approx(10.0)
        assert summary["range"]["edit_total_usd"] == {"min": 13.0, "max": 13.0}
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert [(r["kind"], r["name"]) for r in rows] == [
            ("edit", "p10"),
            ("fine_tune", "t5_seed0"),
        ]
        manifest = json.loads((path / "manifest.json").read_text())
        assert [s["run_id"] for s in manifest["source_runs"]] == ["edit_run", "tune_run"]

    def test_a_dirty_source_run_is_refused(self, tmp_path):
        _write_run(tmp_path, "edit_run", _edit_summary(), dirty=True)
        _write_run(tmp_path, "tune_run", {"training_gpu_hours": FAKE_EXAMPLE_TUNE_HOURS})
        with pytest.raises(AnalysisError, match="dirty"):
            EditCost(_cfg(), tmp_path).run()

    def test_an_edit_priced_at_another_rate_is_refused(self, tmp_path):
        _write_run(tmp_path, "edit_run", _edit_summary(instance_usd_per_hour=3.0))
        _write_run(tmp_path, "tune_run", {"training_gpu_hours": FAKE_EXAMPLE_TUNE_HOURS})
        with pytest.raises(ConfigError, match="priced at"):
            EditCost(_cfg(), tmp_path).run()

    def test_an_incomplete_cost_record_is_refused(self, tmp_path):
        _write_run(tmp_path, "edit_run", _edit_summary(complete=False))
        _write_run(tmp_path, "tune_run", {"training_gpu_hours": FAKE_EXAMPLE_TUNE_HOURS})
        with pytest.raises(AnalysisError, match="complete cost record"):
            EditCost(_cfg(), tmp_path).run()

    def test_a_fine_tune_without_gpu_hours_is_refused(self, tmp_path):
        _write_run(tmp_path, "edit_run", _edit_summary())
        _write_run(tmp_path, "tune_run", {})
        with pytest.raises(AnalysisError, match="training_gpu_hours"):
            EditCost(_cfg(), tmp_path).run()

    def test_a_failed_source_run_is_refused(self, tmp_path):
        _write_run(tmp_path, "edit_run", _edit_summary() | {"status": "failed"})
        _write_run(tmp_path, "tune_run", {"training_gpu_hours": FAKE_EXAMPLE_TUNE_HOURS})
        with pytest.raises(AnalysisError, match="status success"):
            EditCost(_cfg(), tmp_path).run()
