"""The T6 framing control (D-206): frame removal and addition, comparisons, and a full run."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import pytest
import yaml
from datasets import Dataset
from factagent_bench.analysis.bootstrap import PairedBootstrap
from factagent_bench.benchmarks.framing_control import (
    AS_WRITTEN,
    BASELINE,
    EDITED,
    SWAPPED,
    FramingControl,
    _Summary,
    add_frame,
    compare,
    remove_frame,
)
from factagent_bench.config import (
    BootstrapConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    FramingConfig,
    RunConfig,
    load_config,
    to_dict,
)
from factagent_bench.datasets import DatasetAdapter
from factagent_bench.metrics import Metric
from factagent_bench.registry import DATASETS, METRICS

FRAME = "The article discusses"
BASE_RUNS = ("t0_seed0", "t0_seed1")
EDIT_RUNS = ("t6_seed0", "t6_seed1")


def _framing(**overrides):
    values = {
        "baseline_runs": BASE_RUNS,
        "edited_runs": EDIT_RUNS,
        "metrics": ("frame_lover",),
        "frame": FRAME,
        "joiner": "how",
        "lowercase_first_words": ("A", "The"),
        "already_framed_prefixes": ("The article", "Here is"),
        "bootstrap": BootstrapConfig(n_resamples=200),
    }
    return FramingConfig(**(values | overrides))


class TestFrameText:
    def test_the_frame_is_removed_and_the_rest_capitalised(self):
        assert remove_frame("The article discusses a fire in Leeds.", FRAME, "how") == (
            "A fire in Leeds."
        )

    def test_the_joiner_goes_with_the_frame(self):
        assert remove_frame(" The article discusses how a man was hurt.", FRAME, "how") == (
            "A man was hurt."
        )

    def test_a_summary_without_the_frame_has_nothing_to_remove(self):
        assert remove_frame("A fire in Leeds.", FRAME, "how") is None
        assert remove_frame("The article discusses", FRAME, "how") is None

    def test_the_frame_is_added_with_the_joiner_and_a_lowered_first_word(self):
        cfg = _framing()
        assert add_frame("A man was hurt.", cfg) == "The article discusses how a man was hurt."
        assert add_frame("Leeds won.\n", cfg) == "The article discusses how Leeds won."

    def test_framed_or_blank_summaries_are_left_alone(self):
        cfg = _framing()
        assert add_frame("The article reports that Leeds won.", cfg) is None
        assert add_frame("Here is a summary: Leeds won.", cfg) is None
        assert add_frame("   ", cfg) is None

    def test_no_joiner_puts_the_summary_straight_after_the_frame(self):
        assert add_frame("A man.", _framing(joiner="")) == "The article discusses a man."


class TestConfig:
    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"edited_runs": ("t6_seed0",)}, "pair one to one"),
            ({"edited_runs": ("t0_seed0", "t6_seed1")}, "both a baseline"),
            ({"metrics": ()}, "metrics"),
            ({"frame": " "}, "frame"),
            ({"joiner": "how that"}, "joiner"),
            ({"recorded_tolerance": 0}, "recorded_tolerance"),
            ({"already_framed_prefixes": ("",)}, "already_framed_prefixes"),
            ({"other_frames": ("",)}, "other_frames"),
            ({"other_frames": (FRAME,)}, "must not repeat"),
        ],
    )
    def test_bad_values_are_refused(self, overrides, match):
        with pytest.raises(ConfigError, match=match):
            _framing(**overrides)

    def test_shipped_yaml_names_three_seeds_of_each_arm_and_the_edits_frame(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(root / "src/configs/analysis/framing_t6_xsum.yaml", ["run.owner=sameer"])
        assert cfg.framing.frame == FRAME and cfg.framing.joiner == "how"
        assert len(cfg.framing.baseline_runs) == len(cfg.framing.edited_runs) == 3
        assert cfg.framing.metrics[0] == "minicheck"
        assert cfg.framing.bootstrap.n_resamples == 10000
        assert cfg.framing.other_frames == ()

    def test_other_frames_are_tried_longest_first(self):
        cfg = _framing(other_frames=("The article", "The article is about"))
        longest_first = ("The article discusses", "The article is about", "The article")
        assert cfg.removed_frames == longest_first

    def test_shipped_topic_phrase_yaml_removes_the_topic_phrase_openings(self):
        root = Path(__file__).resolve().parents[2]
        path = root / "src/configs/analysis/framing_topic_phrase_xsum.yaml"
        framing = load_config(path, ["run.owner=sameer"]).framing
        original = load_config(
            root / "src/configs/analysis/framing_t6_xsum.yaml", ["run.owner=sameer"]
        ).framing
        assert framing.baseline_runs == original.baseline_runs
        assert all("_xsum_topic_phrase_" in run for run in framing.edited_runs)
        assert all((root / "results" / run).is_dir() for run in framing.edited_runs)
        assert "The article is about" in framing.other_frames
        # Everything but the edited runs and the extra openings is D-207's.
        for field in (
            "metrics",
            "frame",
            "joiner",
            "lowercase_first_words",
            "already_framed_prefixes",
            "recorded_tolerance",
            "bootstrap",
        ):
            assert getattr(framing, field) == getattr(original, field)


def _summary(arm, seed, example_id, as_written, swapped=None):
    texts = {AS_WRITTEN: "x"} | ({SWAPPED: "y"} if swapped is not None else {})
    s = _Summary(arm, f"{arm}{seed}", seed, example_id, texts, {})
    s.scores = {AS_WRITTEN: {"m": as_written}} | (
        {SWAPPED: {"m": swapped}} if swapped is not None else {}
    )
    return s


class TestCompare:
    def test_each_comparison_pairs_by_seed_and_article(self):
        summaries = [
            _summary(BASELINE, 0, "a", 0.4, swapped=0.6),
            _summary(BASELINE, 1, "a", 0.2, swapped=0.6),
            _summary(BASELINE, 0, "b", 0.5),  # already framed: no swap
            _summary(EDITED, 0, "a", 0.9, swapped=0.7),
            _summary(EDITED, 1, "a", 0.8, swapped=0.6),
            _summary(EDITED, 0, "b", 0.7),  # no frame to remove
        ]
        out = compare(summaries, ["m"], PairedBootstrap(BootstrapConfig(n_resamples=100)))
        c = out["comparisons"]["m"]
        # Article a: seeds averaged first.
        assert c["frame_on_edited"]["estimate"] == pytest.approx(0.2)
        assert c["frame_on_edited"]["articles"] == 1
        assert c["frame_on_baseline"]["estimate"] == pytest.approx(0.3)
        # Content: a = mean(0.7-0.4, 0.6-0.2) = 0.35; b uses the edited summary as written.
        assert c["content"]["estimate"] == pytest.approx((0.35 + 0.2) / 2)
        assert c["total"]["estimate"] == pytest.approx((0.55 + 0.2) / 2)
        assert c["total"]["articles"] == 2
        assert out["means"]["m"][BASELINE] == {
            AS_WRITTEN: pytest.approx(1.1 / 3),
            SWAPPED: pytest.approx(0.6),
        }
        assert out["counts"][EDITED] == {"summaries": 3, "frame_swapped": 2}


# --- a full run over stub source runs -----------------------------------------------------------

ARTICLES = {"a": "A fire closed the library in Leeds.", "b": "Leeds won the cup final."}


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


class FrameLover(Metric):
    """A checker that rewards the frame alone: 0.9 with it, 0.5 without."""

    KEYS = ("frame_lover",)

    def _score_examples(self, predictions, references, evidence, gold):
        return [{"frame_lover": 0.9 if p.startswith(FRAME) else 0.5} for p in predictions]


SOURCE_OUTPUTS = {
    "t0": {"a": "A fire closed the library.", "b": "The article reports a cup win."},
    "t6": {"a": "The article discusses a fire at a library.", "b": "Leeds won the cup."},
}


def _source_cfg(seed):
    return ExperimentConfig(
        name="unittest",
        run=RunConfig(owner="sameer", seed=seed),
        data=DataConfig(
            name="stub_task", n_samples=2, n_strata=1, min_source_words=0, sample_ids=("a", "b")
        ),
    )


def _write_source(root, run_id, arm, seed, recorded_offset=0.0, outputs=None):
    path = root / "results" / run_id
    path.mkdir(parents=True)
    (path / "config.resolved.yaml").write_text(yaml.safe_dump(to_dict(_source_cfg(seed))))
    (path / "manifest.json").write_text(json.dumps({"git": {"sha": "abc", "dirty": False}}))
    (path / "summary.json").write_text(json.dumps({"status": "success"}))
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["example_id", "output", "frame_lover"])
        writer.writeheader()
        for example_id, text in (outputs or SOURCE_OUTPUTS[arm]).items():
            score = (0.9 if text.startswith(FRAME) else 0.5) + recorded_offset
            writer.writerow({"example_id": example_id, "output": text, "frame_lover": score})


@pytest.fixture
def sources(tmp_path):
    for seed in (0, 1):
        _write_source(tmp_path, f"t0_seed{seed}", "t0", seed)
        _write_source(tmp_path, f"t6_seed{seed}", "t6", seed)
    with (
        DATASETS.temporary("stub_task", StubAdapter),
        METRICS.temporary("frame_lover", FrameLover),
    ):
        yield tmp_path


def _control_cfg(**framing):
    return ExperimentConfig(
        name="framing_unittest", run=RunConfig(owner="sameer"), framing=_framing(**framing)
    )


class TestFramingControl:
    def test_a_checker_that_rewards_the_frame_shows_frame_effects_and_no_content_effect(
        self, sources
    ):
        path = FramingControl(_control_cfg(), sources).run()
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        c = summary["comparisons"]["frame_lover"]
        assert c["frame_on_edited"]["estimate"] == pytest.approx(0.4)
        assert c["frame_on_baseline"]["estimate"] == pytest.approx(0.4)
        assert c["content"]["estimate"] == pytest.approx(0.0)
        # a: 0.9 - 0.5; b: both unframed (T0's "The article reports" is already framed).
        assert c["total"]["estimate"] == pytest.approx(0.2)
        assert summary["recorded_max_abs_diff"] == {"frame_lover": 0.0}
        assert summary["counts"][BASELINE] == {"summaries": 4, "frame_swapped": 2}
        manifest = json.loads((path / "manifest.json").read_text())
        assert [s["run_id"] for s in manifest["source_runs"]] == [*BASE_RUNS, *EDIT_RUNS]
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 8 + 4
        swapped = {r["output"] for r in rows if r["variant"] == SWAPPED}
        assert swapped == {
            "The article discusses how a fire closed the library.",
            "A fire at a library.",
        }
        assert path.name.endswith("_framing_unittest_seed0")

    def test_scores_that_do_not_match_the_record_fail_the_run(self, sources):
        import shutil

        shutil.rmtree(sources / "results" / "t0_seed1")
        _write_source(sources, "t0_seed1", "t0", 1, recorded_offset=0.1)
        with pytest.raises(ConfigError, match="differ from the recorded"):
            FramingControl(_control_cfg(), sources).run()

    def test_runs_must_pair_by_seed(self, sources):
        _write_source(sources, "t6_seed1b", "t6", 0)
        with pytest.raises(ConfigError, match="one baseline and one edited run per seed"):
            FramingControl(_control_cfg(edited_runs=("t6_seed0", "t6_seed1b")), sources).run()

    def test_runs_on_other_articles_are_refused(self, sources):
        other = dataclasses.replace(
            _source_cfg(1),
            data=dataclasses.replace(_source_cfg(1).data, n_samples=1, sample_ids=("a",)),
        )
        (sources / "results" / "t6_seed1" / "config.resolved.yaml").write_text(
            yaml.safe_dump(to_dict(other))
        )
        with pytest.raises(ConfigError, match="articles or metrics"):
            FramingControl(_control_cfg(), sources).run()

    def test_other_frames_are_removed_from_edited_summaries_too(self, sources):
        import shutil

        outputs = SOURCE_OUTPUTS["t6"] | {"b": "The article is about a cup win."}
        for seed in (0, 1):
            shutil.rmtree(sources / "results" / f"t6_seed{seed}")
            _write_source(sources, f"t6_seed{seed}", "t6", seed, outputs=outputs)
        path = FramingControl(_control_cfg(other_frames=("The article is about",)), sources).run()
        summary = json.loads((path / "summary.json").read_text())
        assert summary["counts"][EDITED] == {"summaries": 4, "frame_swapped": 4}
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        swapped = {r["output"] for r in rows if r["variant"] == SWAPPED and r["arm"] == EDITED}
        assert swapped == {"A fire at a library.", "A cup win."}
