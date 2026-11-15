"""The claim-by-claim check's comparison (D-211): config checks, the reading, and a full run."""

from __future__ import annotations

import csv
import json

import pytest
from factagent_bench.analysis.bootstrap import AnalysisError
from factagent_bench.benchmarks.claim_check import ClaimCheck, reading
from factagent_bench.config import (
    BootstrapConfig,
    ClaimCheckConfig,
    ClaimSystemConfig,
    ConfigError,
    ExperimentConfig,
    RunConfig,
)

KEYS = ("claude_opus_5", "claude_sonnet_4_5")
T0 = ClaimSystemConfig("t0", "t0_single_agent", "run_t0")
T6 = ClaimSystemConfig("t6_p10", "t6_weight_edit", "run_t6")
T5 = ClaimSystemConfig("t5", "t5_rl_agent", "run_t5")


def _check(check_dir="check", systems=(T0, T6, T5), baseline="t0", labelers=KEYS):
    return ClaimCheckConfig(
        check_dir, tuple(systems), baseline, tuple(labelers), BootstrapConfig(n_resamples=200)
    )


class TestConfig:
    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: ClaimSystemConfig("T 0", "t0_single_agent", "r"), "a-z, 0-9"),
            (lambda: ClaimSystemConfig("t0", " ", "r"), "needs a system"),
            (lambda: _check(check_dir=" "), "check_dir"),
            (lambda: _check(systems=(T0,)), "at least two"),
            (lambda: _check(systems=(T0, T0)), "repeat a name"),
            (lambda: _check(systems=(T0, ClaimSystemConfig("x", "y", "run_t0"))), "repeat a run"),
            (lambda: _check(baseline="t9"), "not one of the systems"),
            (lambda: _check(labelers=()), "non-empty"),
            (lambda: _check(labelers=("a", "a")), "repeat a key"),
        ],
    )
    def test_bad_values_are_refused(self, make, match):
        with pytest.raises(ConfigError, match=match):
            make()


class TestReading:
    @staticmethod
    def _block(claims_high, share_high):
        return {"claims": {"high": claims_high}, "unsupported_share": {"high": share_high}}

    @pytest.mark.parametrize(
        "claims_high, share_high, expected",
        [
            (-0.5, 0.1, "says_less"),
            (0.2, -0.01, "more_accurate"),
            (-0.5, -0.01, "both"),
            (0.2, 0.1, "neither"),
        ],
    )
    def test_d211_reading(self, claims_high, share_high, expected):
        assert reading(self._block(claims_high, share_high)) == expected


# --- a full run over a stub labelling run -----------------------------------------------------

#: Per system, the (claims, unsupported) every labeler gives each of 20 articles.
COUNTS = {"run_t0": (4, 1), "run_t6": (2, 1), "run_t5": (4, 0)}
SYSTEMS = {"run_t0": "t0_single_agent", "run_t6": "t6_weight_edit", "run_t5": "t5_rl_agent"}


def _write_labelling_run(path, dirty=False, keys=KEYS, unlabelled=()):
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps({"status": "success"}))
    (path / "manifest.json").write_text(json.dumps({"git": {"sha": "abc", "dirty": dirty}}))
    columns = ["source_run_id", "system", "example_id", "opening_removed"]
    columns += [f"{c}_{k}" for k in keys for c in ("label", "n_claims", "n_unsupported")]
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for run, (n, u) in COUNTS.items():
            for a in range(20):
                opening = "The article discusses" if run == "run_t6" else ""
                row = [run, SYSTEMS[run], f"a{a:02d}", opening]
                for _ in keys:
                    if (run, a) in unlabelled:
                        row += ["", "", ""]
                    else:
                        row += [1.0 if u == 0 else 0.0, n, u]
                writer.writerow(row)


def _run(tmp_path, check=None):
    cfg = ExperimentConfig(
        name="claim_check_unittest",
        run=RunConfig(owner="sameer", output_root=str(tmp_path / "results")),
        claim_check=check or _check(check_dir=str(tmp_path / "check")),
    )
    return ClaimCheck(cfg, tmp_path).run()


class TestRun:
    def test_counts_are_compared_with_the_baseline_and_read(self, tmp_path):
        _write_labelling_run(tmp_path / "check", unlabelled={("run_t5", 3)})
        path = _run(tmp_path)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        t6 = summary["means"]["t6_p10"]["claude_opus_5"]
        assert (t6["claims"], t6["unsupported_claims"], t6["unsupported_share"]) == (2, 1, 0.5)
        assert t6["pooled_unsupported_share"] == 0.5 and t6["faithful"] == 0.0
        diff = summary["comparisons"]["t6_p10_minus_t0"]["claude_opus_5"]
        assert diff["claims"]["estimate"] == -2 and diff["unsupported_share"]["estimate"] == 0.25
        assert summary["readings"]["t6_p10_minus_t0"] == {k: "says_less" for k in KEYS}
        assert summary["readings"]["t5_minus_t0"]["claude_opus_5"] == "more_accurate"
        assert summary["comparisons"]["t5_minus_t0"]["claude_opus_5"]["faithful"]["articles"] == 19
        assert summary["counts"]["t5"]["unlabelled_claude_opus_5"] == 1
        assert summary["counts"]["t6_p10"]["openings_removed"] == 20
        assert summary["primary_labeler"] == "claude_opus_5"
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["claim_check_run"] == "check"
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 60 and rows[0]["system"] == "t0"

    def test_a_dirty_labelling_run_is_refused(self, tmp_path):
        _write_labelling_run(tmp_path / "check", dirty=True)
        with pytest.raises(AnalysisError, match="clean tree"):
            _run(tmp_path)

    def test_a_missing_labeler_is_refused(self, tmp_path):
        _write_labelling_run(tmp_path / "check", keys=KEYS[:1])
        with pytest.raises(AnalysisError, match="no claim counts"):
            _run(tmp_path)

    def test_a_system_with_another_name_or_no_outputs_is_refused(self, tmp_path):
        _write_labelling_run(tmp_path / "check")
        wrong = ClaimSystemConfig("t6_p10", "t0_single_agent+xsum_topic_phrase", "run_t6")
        check = str(tmp_path / "check")
        with pytest.raises(AnalysisError, match="not t0_single_agent"):
            _run(tmp_path, _check(check_dir=check, systems=(T0, wrong)))
        absent = ClaimSystemConfig("t2", "t2_debate", "run_t2")
        with pytest.raises(AnalysisError, match="no outputs of run_t2"):
            _run(tmp_path, _check(check_dir=check, systems=(T0, absent)))


def test_shipped_yaml_compares_the_four_d211_systems_with_t0():
    from pathlib import Path

    from factagent_bench.config import load_config

    root = Path(__file__).resolve().parents[2]
    check = load_config(
        root / "src/configs/analysis/claim_check_t6_xsum.yaml", ["run.owner=sameer"]
    ).claim_check
    assert [s.name for s in check.systems] == ["t0", "t6_p10", "t0_topic_phrase", "t5"]
    assert all((root / "results" / s.run).is_dir() for s in check.systems)
    assert check.systems[2].system == "t0_single_agent+xsum_topic_phrase"
    assert check.baseline == "t0" and check.labelers == KEYS
    assert check.check_dir.endswith("_xsum_claim_check_t6_seed0")
    assert check.bootstrap.n_resamples == 10000
