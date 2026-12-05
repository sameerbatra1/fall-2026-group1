"""The hypothesis tests (D-234, D-244): corrections, p-values, and the pooled statistics.

CPU only, no network: source runs are small directories written here, and each dataset's
"cost analysis" config is a minimal YAML file holding only its ``analysis`` group.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from factagent_bench.analysis import AnalysisError
from factagent_bench.analysis.hypotheses import (
    HypothesisTests,
    benjamini_hochberg,
    bootstrap_p,
    chi2_sf,
    holm,
    spearman_rows,
)
from factagent_bench.config import (
    BootstrapConfig,
    ConfigError,
    ExperimentConfig,
    HeterogeneousPairConfig,
    HypothesisConfig,
    HypothesisDatasetConfig,
    RunConfig,
    load_config,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "analysis" / "hypotheses.yaml"
LEVELS = ("t0", "t1", "t2")
BACKBONES = ("bb_a", "bb_b")
N_ITEMS = 40


class TestCorrections:
    def test_holm_matches_a_worked_example(self):
        result = holm({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
        assert result["a"]["p_adjusted"] == pytest.approx(0.03)
        assert result["c"]["p_adjusted"] == pytest.approx(0.06)
        assert result["b"]["p_adjusted"] == pytest.approx(0.06)
        assert [result[k]["reject"] for k in "abc"] == [True, False, False]

    def test_holm_adjusted_p_values_never_exceed_one(self):
        result = holm({"a": 0.6, "b": 0.7}, alpha=0.05)
        assert result["a"]["p_adjusted"] == 1.0 and result["b"]["p_adjusted"] == 1.0

    def test_benjamini_hochberg_matches_a_worked_example(self):
        result = benjamini_hochberg([0.01, 0.04, 0.03, 0.5], q=0.05)
        assert [r["q_value"] for r in result] == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.5])
        assert [r["significant"] for r in result] == [True, False, False, False]

    def test_benjamini_hochberg_keeps_input_order(self):
        result = benjamini_hochberg([0.5, 0.0], q=0.05)
        assert result[0]["significant"] is False and result[1]["significant"] is True


class TestPValues:
    def test_bootstrap_p_is_twice_the_smaller_tail(self):
        draws = np.array([-1.0, 1.0, 2.0, 3.0])
        assert bootstrap_p(draws) == pytest.approx(0.5)

    def test_bootstrap_p_is_zero_when_every_draw_has_one_sign(self):
        assert bootstrap_p(np.array([0.1, 0.2])) == 0.0

    def test_bootstrap_p_leaves_out_undefined_draws_and_needs_one(self):
        assert bootstrap_p(np.array([np.nan, 1.0, -1.0])) == pytest.approx(1.0)
        with pytest.raises(AnalysisError):
            bootstrap_p(np.array([np.nan]))

    @pytest.mark.parametrize(
        ("x", "df", "expected"),
        [(3.841459, 1, 0.05), (5.991465, 2, 0.05), (7.814728, 3, 0.05), (9.487729, 4, 0.05)],
    )
    def test_chi2_sf_matches_tabulated_critical_values(self, x, df, expected):
        assert chi2_sf(x, df) == pytest.approx(expected, abs=1e-6)

    def test_chi2_sf_with_two_degrees_of_freedom_is_exponential(self):
        assert chi2_sf(4.0, 2) == pytest.approx(math.exp(-2.0))
        assert chi2_sf(0.0, 3) == pytest.approx(1.0)

    def test_chi2_sf_refuses_bad_arguments(self):
        with pytest.raises(AnalysisError):
            chi2_sf(1.0, 0)

    def test_spearman_rows(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        y = np.array([[10.0, 20.0, 25.0, 100.0], [4.0, 3.0, 2.0, 1.0]])
        assert spearman_rows(x, y) == pytest.approx([1.0, -1.0])


def _hypotheses(**fields):
    values = {
        "datasets": (HypothesisDatasetConfig(name="d1", configs=("d1.yaml",)),),
        "levels": LEVELS,
        "pairs": (HeterogeneousPairConfig(heterogeneous="t2_hetero", homogeneous="t2"),),
        "trained_topology": "t5",
        "metric": "minicheck",
        "bootstrap": BootstrapConfig(n_resamples=500, seed=123),
    }
    values.update(fields)
    return HypothesisConfig(**values)


class TestConfig:
    def test_the_repository_config_loads(self):
        cfg = load_config(CONFIG, ["run.owner=sameer"])
        hyp = cfg.hypotheses
        assert hyp.baseline == "t0_single_agent" and hyp.levels[3] == "t3_debate_homo"
        assert [d.name for d in hyp.datasets][-2:] == ["ragtruth_qa", "ragtruth_summary"]
        assert len(hyp.datasets[-1].configs) == 2
        assert (hyp.holm_alpha, hyp.fdr_q, hyp.bootstrap.n_resamples) == (0.05, 0.05, 10_000)

    def test_unknown_key_raises(self):
        with pytest.raises(ConfigError):
            load_config(CONFIG, ["run.owner=sameer", "hypotheses.alpha=0.1"])

    @pytest.mark.parametrize(
        ("fields", "match"),
        [
            ({"levels": ("t0", "t1")}, "at least three"),
            ({"levels": ("t0", "t1", "t1")}, "at least three"),
            ({"trained_topology": "t1"}, "trained_topology"),
            ({"pairs": ()}, "at least one pair"),
            ({"pairs": (HeterogeneousPairConfig("t2_hetero", "t9"),)}, "not a level"),
            ({"pairs": (HeterogeneousPairConfig("t1", "t2"),)}, "already tested"),
            ({"holm_alpha": 1.5}, "holm_alpha"),
            ({"fdr_q": 0.0}, "fdr_q"),
            ({"datasets": ()}, "unique names"),
        ],
    )
    def test_invalid_config_raises(self, fields, match):
        with pytest.raises(ConfigError, match=match):
            _hypotheses(**fields)

    @pytest.mark.parametrize(
        ("name", "configs"), [("Bad-Name", ("a.yaml",)), ("ok", ()), ("ok", ("a", "a"))]
    )
    def test_invalid_dataset_raises(self, name, configs):
        with pytest.raises(ConfigError):
            HypothesisDatasetConfig(name=name, configs=configs)

    def test_a_pair_needs_two_different_topologies(self):
        with pytest.raises(ConfigError):
            HeterogeneousPairConfig("t2", "t2")


def _write_run(results, run_id, topology, backbone, seed, scores, *, flags=None, tokens=100.0):
    path = results / run_id
    path.mkdir(parents=True)
    summary = {"run_id": run_id, "status": "success", "seed": seed}
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    cell = {"topology": topology, "backbone": backbone, "task": "task"}
    manifest = {"cell": cell, "git": {"dirty": False}}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "example_id", "minicheck", "total_tokens", "refusal"])
        for i, score in enumerate(scores):
            flag = 0 if flags is None else int(flags[i])
            writer.writerow([run_id, f"q{i:03d}", score, tokens, flag])
    return run_id


class _World:
    """Two datasets, two backbones, levels t0-t2, trained t5, and heterogeneous t2.

    Each topology's per-item score is the baseline's plus a fixed gain plus small noise, so the
    pooled statistics have known centres.
    """

    GAIN = {"t1": 0.10, "t2": 0.20, "t5": 0.30, "t2_hetero": 0.25}
    TOKENS = {"t0": 100.0, "t1": 200.0, "t2": 400.0, "t5": 100.0, "t2_hetero": 400.0}
    BACKBONE_SHIFT = {"bb_a": 0.0, "bb_b": 0.05}

    def __init__(self, root, *, pair_exclude="", two_t5_configs=False, skip=()):
        self.root = root
        self.results = root / "results"
        self.rng = np.random.default_rng(7)
        self.base = {d: self.rng.uniform(0.2, 0.6, N_ITEMS) for d in ("d1", "d2")}
        self.datasets = []
        for dataset in ("d1", "d2"):
            runs, t5_runs = self._dataset_runs(dataset, skip), {}
            configs = ["cfg_a"] + (["cfg_b"] if two_t5_configs else [])
            for config in configs:
                t5_runs[config] = self._t5_runs(dataset, config)
            names = []
            for config in configs:
                name = f"{dataset}_{config}.yaml"
                analysis = {
                    "task": "task",
                    "runs": runs + t5_runs[config],
                    "metrics": ["minicheck"],
                }
                analysis |= {"baseline": "t0", "pair_exclude": pair_exclude}
                (root / name).write_text(yaml.safe_dump({"analysis": analysis}), encoding="utf-8")
                names.append(name)
            self.datasets.append(HypothesisDatasetConfig(name=dataset, configs=tuple(names)))

    def _scores(self, dataset, topology, backbone):
        gain = self.GAIN.get(topology, 0.0)
        if topology != "t0":
            gain += self.BACKBONE_SHIFT[backbone]
        return self.base[dataset] + gain + self.rng.normal(0.0, 0.01, N_ITEMS)

    def _dataset_runs(self, dataset, skip):
        runs = []
        for topology in ("t0", "t1", "t2"):
            for backbone in BACKBONES:
                if (dataset, topology, backbone) in skip:
                    continue
                runs.append(self._run(dataset, topology, backbone))
        runs.append(self._run(dataset, "t2_hetero", "bb_a"))
        return runs

    def _t5_runs(self, dataset, config):
        return [self._run(dataset, "t5", b, suffix=config) for b in BACKBONES]

    def _run(self, dataset, topology, backbone, suffix=""):
        run_id = f"{dataset}_{topology}_{backbone}{suffix}_seed0"
        scores = self._scores(dataset, topology, backbone)
        flags = np.arange(N_ITEMS) < 4 if topology == "t1" else None
        tokens = self.TOKENS[topology]
        return _write_run(
            self.results, run_id, topology, backbone, 0, scores, flags=flags, tokens=tokens
        )

    def run(self, **fields):
        cfg = ExperimentConfig(
            run=RunConfig(owner="sameer"),
            name="test_hypotheses",
            hypotheses=_hypotheses(datasets=tuple(self.datasets), **fields),
        )
        path = HypothesisTests(cfg, self.root).run()
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return path, summary, rows


class TestHypothesisTests:
    def test_writes_every_run_file_and_one_row_per_cell(self, tmp_path):
        path, summary, rows = _World(tmp_path).run()
        for name in ("config.resolved.yaml", "manifest.json", "run.log", "metrics.csv"):
            assert (path / name).exists()
        assert summary["status"] == "success"
        # Per dataset: t1, t2, t5 on two backbones, and t2_hetero on one.
        assert len(rows) == 2 * (3 * 2 + 1) == summary["cells"]["n"]
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["source_runs"]) == 2 * (3 * 2 + 1 + 2)

    def test_pooled_statistics_have_their_known_centres(self, tmp_path):
        _, summary, _ = _World(tmp_path).run()
        hyp = summary["hypotheses"]
        # Gains 0, 0.10, 0.20 (+0.05 on bb_b for t1 and t2) over ranks 0-2: slope 0.10 on bb_a
        # and 0.125 on bb_b.
        assert hyp["H1"]["estimate"] == pytest.approx(0.1125, abs=0.005)
        # t2_hetero 0.25 against t2's mean over backbones, 0.225.
        assert hyp["H3"]["estimate"] == pytest.approx(0.025, abs=0.005)
        # t5 0.30 (0.35 on bb_b) against the mean of t1 and t2, 0.15 (0.20 on bb_b).
        assert hyp["H5a"]["estimate"] == pytest.approx(0.15, abs=0.005)
        # More tokens go with more gain in every cell.
        assert hyp["H4"]["estimate"] > 0.5
        for key in ("H1", "H3", "H5a"):
            assert hyp[key]["low"] <= hyp[key]["estimate"] <= hyp[key]["high"]
            assert hyp[key]["p"] == 0.0 and hyp[key]["reject"] is True

    def test_h2_detects_a_backbone_difference(self, tmp_path):
        _, summary, _ = _World(tmp_path).run()
        h2 = summary["hypotheses"]["H2"]
        assert h2["df"] == 1 and h2["p"] < 0.001
        backbones = summary["backbones"]
        assert backbones["bb_b"]["estimate"] - backbones["bb_a"]["estimate"] == pytest.approx(
            0.05, abs=0.005
        )

    def test_level_profile_reports_each_orchestrated_level(self, tmp_path):
        _, summary, _ = _World(tmp_path).run()
        assert set(summary["levels"]) == {"t1", "t2"}
        assert summary["levels"]["t2"]["estimate"] == pytest.approx(0.225, abs=0.005)

    def test_holm_is_applied_over_the_five(self, tmp_path):
        _, summary, _ = _World(tmp_path).run()
        assert set(summary["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5a"}
        for result in summary["hypotheses"].values():
            assert result["p_adjusted"] >= result["p"]

    def test_flagged_pairs_are_left_out_when_the_configs_say_so(self, tmp_path):
        _, _, rows = _World(tmp_path, pair_exclude="refusal").run()
        t1 = [r for r in rows if r["topology"] == "t1"]
        assert {int(r["n_items"]) for r in t1} == {N_ITEMS - 4}
        others = [r for r in rows if r["topology"] != "t1"]
        assert {int(r["n_items"]) for r in others} == {N_ITEMS}

    def test_trained_gain_is_averaged_over_its_configs(self, tmp_path):
        _, summary, rows = _World(tmp_path, two_t5_configs=True).run()
        t5 = [r for r in rows if r["topology"] == "t5"]
        assert len(t5) == 2 * 2 * 2
        expected = {f"{d}_{c}.yaml" for d in ("d1", "d2") for c in ("cfg_a", "cfg_b")}
        assert {r["config"] for r in t5} == expected
        assert {r["config"] for r in rows if r["topology"] != "t5"} == {""}
        assert summary["hypotheses"]["H5a"]["estimate"] == pytest.approx(0.15, abs=0.005)

    def test_refuses_configs_that_list_different_untrained_runs(self, tmp_path):
        world = _World(tmp_path, two_t5_configs=True)
        name = world.datasets[0].configs[1]
        data = yaml.safe_load((tmp_path / name).read_text(encoding="utf-8"))
        data["analysis"]["runs"] = [r for r in data["analysis"]["runs"] if "_t1_bb_a" not in r]
        (tmp_path / name).write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ConfigError, match="not in every config"):
            world.run()

    def test_refuses_a_dataset_without_a_level_on_a_backbone(self, tmp_path):
        world = _World(tmp_path, skip={("d2", "t2", "bb_b")})
        with pytest.raises(AnalysisError, match="no t2 on bb_b"):
            world.run()

    def test_refuses_configs_of_one_dataset_that_disagree(self, tmp_path):
        world = _World(tmp_path, two_t5_configs=True)
        name = world.datasets[0].configs[1]
        data = yaml.safe_load((tmp_path / name).read_text(encoding="utf-8"))
        data["analysis"]["pair_exclude"] = "refusal"
        (tmp_path / name).write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ConfigError, match="differ"):
            world.run()

    def test_needs_the_hypotheses_group(self, tmp_path):
        with pytest.raises(ConfigError):
            HypothesisTests(ExperimentConfig(run=RunConfig(owner="sameer")), tmp_path)
