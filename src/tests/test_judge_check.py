"""The Claude labeler and the ground-truth check (D-172).

CPU only, no network: every Claude call goes to a fake client that answers from the summary's
text, and the dataset adapter is replaced by one that returns fixed examples.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from factagent_bench.config import ConfigError, MetricsConfig, load_config
from factagent_bench.config.metrics import ClaudeJudgeConfig
from factagent_bench.metrics import claude_judge as claude_judge_module
from factagent_bench.metrics import judge_check as check_module
from factagent_bench.metrics import reproduce as reproduce_module
from factagent_bench.metrics.base import MetricError
from factagent_bench.metrics.claude_judge import (
    PROMPTS,
    Claim,
    ClaudeJudge,
    label_from_claims,
)
from factagent_bench.metrics.judge_check import (
    GroundTruth,
    JudgeCheck,
    JudgeCheckError,
    cohen_kappa,
    draw_articles,
    label_key,
    read_source_run,
    remove_opening,
)
from factagent_bench.metrics.reproduce import PAID, REPRODUCERS
from factagent_bench.types import Example

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "metrics" / "xsum_ground_truth.yaml"
T6_CONFIG = CONFIG.with_name("xsum_claim_check_t6.yaml")
MODELS = ("us.anthropic.claude-opus-5", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
COLUMNS = ("run_id", "output", "example_id", "blank_output", "minicheck", "alignscore")


class FakeClient:
    """Answers like the Bedrock client: a claim per sentence, unsupported when it says 'bad'.

    ``stop_reason`` replaces the answer with that stop reason; ``strict`` makes 'odd' unsupported
    too, so two fakes can disagree.
    """

    def __init__(self, stop_reason="end_turn", strict=False, claims=None):
        self.calls = []
        self._stop_reason = stop_reason
        self._strict = strict
        self._claims = claims
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.calls.append(request)
        content = request["messages"][0]["content"]
        summary = content.split("<summary>\n", 1)[1].split("\n</summary>", 1)[0]
        claims = self._claims
        if claims is None:
            claims = [
                {
                    "claim": s,
                    "supported": "bad" not in s and not (self._strict and "odd" in s),
                    "evidence": "",
                    "note": "",
                }
                for s in summary.split(". ")
            ]
        return SimpleNamespace(
            stop_reason=self._stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=40),
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=json.dumps({"claims": claims})),
            ],
        )


def _metrics_cfg(**judge):
    return MetricsConfig(claude_judge=ClaudeJudgeConfig(models=MODELS, **judge))


class TestClaudeJudge:
    def test_every_claim_supported_is_faithful(self):
        assert label_from_claims([Claim("a", True, "", ""), Claim("b", True, "", "")]) == (1.0, 1.0)

    def test_one_unsupported_claim_is_unfaithful(self):
        claims = [Claim("a", True, "", ""), Claim("b", False, "", "")]
        assert label_from_claims(claims) == (0.0, 0.5)

    def test_no_claims_has_no_label(self):
        with pytest.raises(MetricError):
            label_from_claims([])

    def test_labels_from_the_claims_and_sends_a_blind_request(self):
        client = FakeClient()
        judge = ClaudeJudge(_metrics_cfg(), client=client)
        result = judge.judge("The article.", "Fine claim. bad claim")
        assert (result.label, result.supported_fraction, result.failure) == (0.0, 0.5, None)
        request = client.calls[0]
        assert request["model"] == MODELS[0]
        assert request["output_config"]["effort"] == "high"
        sonnet = FakeClient()
        ClaudeJudge(_metrics_cfg(), model=MODELS[1], client=sonnet).judge("A.", "B.")
        assert (
            "effort" not in sonnet.calls[0]["output_config"] and "thinking" not in sonnet.calls[0]
        )
        assert request["output_config"]["format"]["type"] == "json_schema"
        assert request["max_tokens"] == 16000
        assert "The article." in request["messages"][0]["content"]
        assert json.loads(result.claims_json())[1]["supported"] is False

    @pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
    def test_a_refusal_or_cut_off_reply_has_no_label(self, stop_reason):
        judge = ClaudeJudge(_metrics_cfg(), client=FakeClient(stop_reason=stop_reason))
        result = judge.judge("A.", "B.")
        assert result.label is None and result.failure == f"stop_reason {stop_reason}"

    def test_a_reply_with_no_claims_has_no_label(self):
        judge = ClaudeJudge(_metrics_cfg(), client=FakeClient(claims=[]))
        assert judge.judge("A.", "B.").failure == "no claims"

    def test_score_raises_on_an_unlabelled_output(self):
        judge = ClaudeJudge(_metrics_cfg(), client=FakeClient(stop_reason="refusal"))
        with pytest.raises(MetricError, match="no label"):
            judge.score(["B."], ["r"], ["A."])

    def test_judge_many_keeps_the_input_order(self):
        judge = ClaudeJudge(_metrics_cfg(max_concurrent_requests=4), client=FakeClient())
        labels = [r.label for r in judge.judge_many([("A.", "ok"), ("A.", "bad"), ("A.", "ok")])]
        assert labels == [1.0, 0.0, 1.0]

    def test_refuses_a_model_not_in_the_config(self):
        with pytest.raises(MetricError):
            ClaudeJudge(_metrics_cfg(), model="anthropic.other", client=FakeClient())

    def test_the_pilot_never_runs_by_default(self):
        assert "claude_judge" in REPRODUCERS and "claude_judge" in PAID

    def test_the_prompt_version_selects_the_instruction(self):
        for version in ("xsum_claim_check@v1", "xsum_claim_check@v2"):
            client = FakeClient()
            judge = ClaudeJudge(_metrics_cfg(prompt_version=version), client=client)
            judge.judge("A.", "B.")
            assert client.calls[0]["system"] == PROMPTS[version]
            assert judge.prompt_version == version

    def test_v2_differs_from_v1_only_by_the_well_known_fact_exception(self):
        v1, v2 = PROMPTS["xsum_claim_check@v1"], PROMPTS["xsum_claim_check@v2"]
        assert "true in the world but absent from the article is unsupported" in v1
        assert "One exception: a widely known fact" in v2 and "One exception" not in v1
        assert v1.split("For each claim")[0] == v2.split("For each claim")[0]
        assert v1.split("Judge only against")[1] == v2.split("Judge only against")[1]

    def test_sonnet_is_sent_temperature_zero_and_opus_none(self):
        opus, sonnet = FakeClient(), FakeClient()
        ClaudeJudge(_metrics_cfg(), model=MODELS[0], client=opus).judge("A.", "B.")
        ClaudeJudge(_metrics_cfg(), model=MODELS[1], client=sonnet).judge("A.", "B.")
        assert opus.calls[0]["extra_body"] is None
        assert sonnet.calls[0]["extra_body"] == {"temperature": 0.0}

    def test_refuses_an_unknown_prompt_version(self):
        with pytest.raises(MetricError, match="prompt_version"):
            ClaudeJudge(_metrics_cfg(prompt_version="xsum_claim_check@v9"), client=FakeClient())


class TestPilotItems:
    def test_all_is_every_item(self):
        assert reproduce_module._pilot_indices(7, ClaudeJudgeConfig()) == list(range(7))

    def test_heldout_is_a_fixed_half_that_skips_read_items(self):
        cfg = ClaudeJudgeConfig(pilot_items="heldout", pilot_read_items=(0, 3, 5))
        first = reproduce_module._pilot_indices(558, cfg)
        assert first == reproduce_module._pilot_indices(558, cfg)
        assert len(first) == 279 and first == sorted(set(first))
        assert not {0, 3, 5} & set(first)

    def test_a_read_item_past_the_end_is_refused(self):
        cfg = ClaudeJudgeConfig(pilot_items="heldout", pilot_read_items=(10,))
        with pytest.raises(MetricError):
            reproduce_module._pilot_indices(5, cfg)

    def test_the_pilot_labels_only_the_heldout_items_and_records_them(self, monkeypatch):
        docs = [f"Article {i}." for i in range(10)]
        claims = [("bad claim" if i % 2 else "fine claim") for i in range(10)]
        labels = [0 if i % 2 else 1 for i in range(10)]
        monkeypatch.setattr(reproduce_module, "load_aggrefact", lambda validation: None)
        monkeypatch.setattr(reproduce_module, "_columns", lambda items, key: (docs, claims, labels))
        clients = []

        def make_client(cfg):
            clients.append(FakeClient())
            return clients[-1]

        monkeypatch.setattr(claude_judge_module, "_make_client", make_client)
        cfg = _metrics_cfg(
            pilot_items="heldout", pilot_read_items=(1, 2), prompt_version="xsum_claim_check@v2"
        )
        results, details = reproduce_module._reproduce_claude_judge(cfg, {})
        indices = details["item_indices"]
        assert len(indices) == 5 and not {1, 2} & set(indices)
        assert details["labels"] == [labels[i] for i in indices]
        assert details["prompt_version"] == "xsum_claim_check@v2"
        assert all(len(c.calls) == 5 for c in clients)
        assert [r.achieved for r in results] == [100.0, 100.0]
        assert "heldout items" in results[0].dataset


class TestConfig:
    def test_defaults_match_d172(self):
        cfg = load_config(CONFIG, ["run.owner=sameer"]).metrics
        judge = cfg.claude_judge
        assert judge.models == MODELS
        assert (judge.aws_region, judge.efforts, judge.max_tokens) == (
            "us-east-1",
            ("high", "none"),
            16000,
        )
        assert (judge.sample_size, judge.sample_seed) == (100, 123)
        assert judge.temperatures == ("none", "0")
        assert (judge.remove_openings, judge.opening_joiner) == ((), "")
        assert "claude_judge" not in cfg.suite

    def test_the_t6_config_removes_d209s_openings_and_keeps_d172s_labelers(self):
        judge = load_config(T6_CONFIG, ["run.owner=sameer"]).metrics.claude_judge
        default = load_config(CONFIG, ["run.owner=sameer"]).metrics.claude_judge
        assert set(judge.remove_openings) == {
            "The article discusses",
            "The article is about",
            "This article is about",
            "The article describes",
            "The article reports on",
            "This article discusses",
            "This article reports on",
        }
        assert judge.opening_joiner == "how"
        for name in ("models", "efforts", "temperatures", "prompt_version", "sample_size"):
            assert getattr(judge, name) == getattr(default, name)
        assert judge.sample_seed == 123

    def test_the_models_are_overridable(self):
        cfg = load_config(
            CONFIG,
            [
                "run.owner=sameer",
                "metrics.claude_judge.models=us.anthropic.claude-opus-5",
                "metrics.claude_judge.efforts=high",
                "metrics.claude_judge.temperatures=none",
            ],
        )
        assert cfg.metrics.claude_judge.models == ("us.anthropic.claude-opus-5",)

    @pytest.mark.parametrize(
        "bad",
        [
            {"models": ()},
            {"models": ("a", "a"), "efforts": ("high", "high")},
            {"efforts": ("huge", "none")},
            {"efforts": ("high",)},
            {"max_tokens": 10},
            {"pilot_items": "some"},
            {"pilot_read_items": (-1,)},
            {"prompt_version": " "},
            {"temperatures": ("none",)},
            {"temperatures": ("none", "hot")},
            {"temperatures": ("none", "1.5")},
            {"remove_openings": ("",)},
            {"remove_openings": ("The article", "The article")},
            {"opening_joiner": "how that"},
        ],
    )
    def test_rejects_bad_values(self, bad):
        with pytest.raises(ConfigError):
            ClaudeJudgeConfig(**bad)


class TestDraw:
    def test_draws_by_stratum_without_repeats(self):
        ids = [f"id{i}" for i in range(500)]
        drawn = draw_articles(ids, 3, 100, 123)
        assert len({i for i, _ in drawn}) == 100
        assert Counter(s for _, s in drawn) == {1: 34, 2: 33, 3: 33}
        positions = {i: int(i[2:]) for i, _ in drawn}
        for example_id, stratum in drawn:
            assert {1: range(0, 167), 2: range(167, 334), 3: range(334, 500)}[stratum].count(
                positions[example_id]
            )

    def test_the_draw_is_deterministic(self):
        ids = [f"id{i}" for i in range(500)]
        assert draw_articles(ids, 3, 100, 123) == draw_articles(ids, 3, 100, 123)
        assert draw_articles(ids, 3, 100, 123) != draw_articles(ids, 3, 100, 124)

    def test_refuses_an_impossible_size(self):
        with pytest.raises(JudgeCheckError):
            draw_articles(["a", "b"], 3, 2, 123)


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohen_kappa([1, 1], [1, 1]) is None


def test_label_key():
    assert label_key("us.anthropic.claude-opus-5") == "claude_opus_5"
    assert label_key("us.anthropic.claude-sonnet-4-5-20250929-v1:0") == "claude_sonnet_4_5"
    assert label_key("anthropic.claude-opus-5-5") == "claude_opus_5_5"


class TestRemoveOpening:
    OPENINGS = ("The article discusses", "The article is about", "The article")

    @pytest.mark.parametrize(
        ("text", "judged", "removed"),
        [
            ("The article discusses a fire in Leeds.", "A fire in Leeds.", "The article discusses"),
            ("The article discusses how a man won.", "A man won.", "The article discusses"),
            (
                " The article is about the death of Tiote.",
                "The death of Tiote.",
                "The article is about",
            ),
            ("A fire closed the library.", "A fire closed the library.", ""),
            ("The article discusses", "The article discusses", ""),
        ],
    )
    def test_the_longest_opening_is_removed_as_d207_removes_the_frame(self, text, judged, removed):
        assert remove_opening(text, self.OPENINGS, "how") == (judged, removed)

    def test_no_openings_leaves_every_summary_as_written(self):
        assert remove_opening("The article discusses a fire.", (), "how") == (
            "The article discusses a fire.",
            "",
        )


def _run_dir(
    tmp_path, name, topology, backbone, rows, status="success", task="tier1_xsum", template=None
):
    """An XSum run directory: (example_id, output, blank, minicheck, alignscore) rows."""
    path = tmp_path / name
    path.mkdir()
    if template is not None:
        (path / "config.resolved.yaml").write_text(
            f"topology:\n  name: {topology}\n  prompt_template: {template}\n", encoding="utf-8"
        )
    (path / "summary.json").write_text(
        json.dumps({"run_id": name, "status": status, "seed": 0}), encoding="utf-8"
    )
    cell = {"topology": topology, "backbone": backbone, "task": task}
    (path / "manifest.json").write_text(json.dumps({"cell": cell}), encoding="utf-8")
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for example_id, output, blank, minicheck, alignscore in rows:
            writer.writerow([name, output, example_id, blank, minicheck, alignscore])
    return path


class FixedAdapter:
    def __init__(self, ids):
        self._rows = [
            Example(
                id=i, tier=1, task="summarization", source="Art.", evidence="Art.", reference="r"
            )
            for i in ids
        ]

    def build(self):
        return self._rows

    def as_example(self, row):
        return row


class TestReadSourceRun:
    def test_skips_blank_outputs(self, tmp_path):
        path = _run_dir(
            tmp_path,
            "r0",
            "t0_single_agent",
            "b",
            [("a", "x", "False", 0.9, 0.8), ("b", "", "True", 0, 0)],
        )
        run = read_source_run(path)
        assert list(run.outputs) == ["a"] and run.topology == "t0_single_agent"
        assert run.prompt_template is None and run.system == "t0_single_agent"

    def test_a_non_default_prompt_template_names_its_own_system(self, tmp_path):
        rows = [("a", "x", "False", 0.9, 0.8)]
        path = _run_dir(tmp_path, "r0", "t0_single_agent", "b", rows, template="xsum_topic_phrase")
        run = read_source_run(path)
        assert run.system == "t0_single_agent+xsum_topic_phrase"

    @pytest.mark.parametrize(
        ("status", "task"), [("failed", "tier1_xsum"), ("success", "tier2_asqa")]
    )
    def test_refuses_failed_or_other_runs(self, tmp_path, status, task):
        path = _run_dir(tmp_path, "r0", "t0", "b", [("a", "x", "False", 0, 0)], status, task)
        with pytest.raises(JudgeCheckError):
            read_source_run(path)


class TestJudgeCheck:
    def _setup(self, monkeypatch, tmp_path, size=4):
        cfg = load_config(
            CONFIG,
            [
                "run.owner=sameer",
                f"run.output_root={tmp_path / 'out'}",
                f"metrics.claude_judge.sample_size={size}",
            ],
        )
        ids = list(cfg.data.sample_ids)
        monkeypatch.setattr(check_module.DATASETS, "build", lambda name, data: FixedAdapter(ids))
        drawn = {i for i, _ in draw_articles(ids, 3, size, 123)}

        def rows(text_for):
            return [(i, text_for(i), "False", 0.9, 0.8) for i in ids]

        runs = [
            _run_dir(tmp_path, "t0", "t0_single_agent", "qwen", rows(lambda i: "ok")),
            _run_dir(tmp_path, "t5", "t5_rl_agent", "qwen", rows(lambda i: "odd")),
            _run_dir(tmp_path, "t1", "t1_self_refine", "qwen", rows(lambda i: "bad")),
        ]
        clients = {MODELS[0]: FakeClient(), MODELS[1]: FakeClient(strict=True)}
        return cfg, runs, clients, drawn

    def test_labels_every_drawn_output_with_both_models(self, monkeypatch, tmp_path):
        cfg, runs, clients, drawn = self._setup(monkeypatch, tmp_path)
        out = JudgeCheck(cfg, tmp_path, clients).run(runs)
        with (out / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 12 and {r["example_id"] for r in rows} == drawn
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["prompt_version"] == "xsum_claim_check@v2"
        assert summary["agreement"]["n"] == 12
        assert summary["agreement"]["needs_human_review"] == 4  # the 'odd' outputs
        assert summary["by_cell"]["t1_self_refine|qwen"]["agreed"] == 0.0
        assert summary["t5_minus_t0"]["qwen"]["claude_opus_5"]["mean"] == 0.0
        assert summary["t5_minus_t0"]["qwen"]["claude_sonnet_4_5"]["mean"] == -1.0
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["judge_models"] == list(MODELS)
        assert sorted(manifest["sampled_articles"]) == sorted(drawn)

    def test_the_review_file_is_blind_and_lists_disagreements(self, monkeypatch, tmp_path):
        cfg, runs, clients, _ = self._setup(monkeypatch, tmp_path)
        out = JudgeCheck(cfg, tmp_path, clients).run(runs)
        with (out / "human_review.csv").open(encoding="utf-8") as handle:
            review = list(csv.DictReader(handle))
        assert len(review) == 4 and all(r["summary"] == "odd" for r in review)
        assert not {"topology", "backbone", "source_run_id"} & set(review[0])
        assert {"human_label", "human_note"} <= set(review[0])

    def test_outputs_are_labelled_in_a_shuffled_order(self, monkeypatch, tmp_path):
        cfg, runs, clients, _ = self._setup(monkeypatch, tmp_path, size=30)
        out = JudgeCheck(cfg, tmp_path, clients).run(runs)
        with (out / "metrics.csv").open(encoding="utf-8") as handle:
            topologies = [r["topology"] for r in csv.DictReader(handle)]
        assert topologies != sorted(
            topologies, key=["t0_single_agent", "t5_rl_agent", "t1_self_refine"].index
        )

    def test_refuses_a_repeated_topology_and_backbone(self, monkeypatch, tmp_path):
        cfg, runs, clients, _ = self._setup(monkeypatch, tmp_path)
        with pytest.raises(JudgeCheckError, match="appear twice"):
            JudgeCheck(cfg, tmp_path, clients).run([runs[0], runs[0]])

    def test_openings_are_removed_before_labelling_and_prompt_variants_are_kept_apart(
        self, monkeypatch, tmp_path
    ):
        cfg, runs, clients, drawn = self._setup(monkeypatch, tmp_path)
        cfg = load_config(
            T6_CONFIG,
            [
                "run.owner=sameer",
                f"run.output_root={tmp_path / 'out'}",
                "metrics.claude_judge.sample_size=4",
            ],
        )
        ids = list(cfg.data.sample_ids)
        framed = _run_dir(
            tmp_path,
            "t6",
            "t6_weight_edit",
            "qwen",
            [(i, "The article discusses how a bad fire. Rain", "False", 0.9, 0.8) for i in ids],
        )
        phrase = _run_dir(
            tmp_path,
            "t0p",
            "t0_single_agent",
            "qwen",
            [(i, "The article is about rain", "False", 0.9, 0.8) for i in ids],
            template="xsum_topic_phrase",
        )
        out = JudgeCheck(cfg, tmp_path, clients).run([runs[0], framed, phrase])
        with (out / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        by_system = {}
        for row in rows:
            by_system.setdefault(row["system"], []).append(row)
        assert set(by_system) == {
            "t0_single_agent",
            "t6_weight_edit",
            "t0_single_agent+xsum_topic_phrase",
        }
        t6 = by_system["t6_weight_edit"][0]
        assert t6["opening_removed"] == "The article discusses"
        assert (t6["n_claims_claude_opus_5"], t6["n_unsupported_claude_opus_5"]) == ("2", "1")
        assert json.loads(t6["claims_claude_opus_5"])[0]["claim"] == "A bad fire"
        assert by_system["t0_single_agent"][0]["opening_removed"] == ""
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["openings_removed"] == {
            "t0_single_agent": 0,
            "t0_single_agent+xsum_topic_phrase": 4,
            "t6_weight_edit": 4,
        }
        assert "t0_single_agent+xsum_topic_phrase|qwen" in summary["by_cell"]
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert "The article discusses" in manifest["removed_openings"]
        assert len(rows) == 12 and {r["example_id"] for r in rows} == drawn

    def test_refuses_a_run_missing_a_drawn_article(self, monkeypatch, tmp_path):
        cfg, _, clients, drawn = self._setup(monkeypatch, tmp_path)
        short = _run_dir(tmp_path, "short", "t0_single_agent", "x", [("nope", "ok", "False", 1, 1)])
        with pytest.raises(JudgeCheckError, match="no output"):
            JudgeCheck(cfg, tmp_path, clients).run([short])


LABELS_CONFIG = CONFIG.with_name("xsum_ground_truth_labels.yaml")


def _check_run(tmp_path, rows, status="success"):
    """A finished check run: (item, system, backbone, example_id, minicheck, opus, sonnet) rows,
    in the pre-D-211 column layout (topology only) of the D-172 run."""
    path = tmp_path / "check"
    path.mkdir()
    (path / "summary.json").write_text(
        json.dumps({"run_id": "check", "status": status, "prompt_version": "xsum_claim_check@v2"}),
        encoding="utf-8",
    )
    (path / "manifest.json").write_text(json.dumps({"judge_models": list(MODELS)}), "utf-8")
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["item", "source_run_id", "topology", "backbone", "example_id", "stratum",
             "minicheck", "alignscore", "label_claude_opus_5", "label_claude_sonnet_4_5"]
        )  # fmt: skip
        for item, system, backbone, example_id, minicheck, opus, sonnet in rows:
            writer.writerow(
                [item, "r", system, backbone, example_id, 1, minicheck, minicheck, opus, sonnet]
            )
    return path


def _labels(tmp_path, pairs):
    path = tmp_path / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "human_label", "human_note"])
        writer.writerows([item, label, ""] for item, label in pairs)
    return path


# T0 and T5 on two articles: items 0, 1 and 2 agree; 3 and 4 are disagreements the human settles.
GT_ROWS = [
    (0, "t0_single_agent", "q", "a", 0.9, "1.0", "1.0"),
    (1, "t0_single_agent", "q", "b", 0.2, "0.0", "0.0"),
    (2, "t5_rl_agent", "q", "a", 0.8, "1.0", "1.0"),
    (3, "t5_rl_agent", "q", "b", 0.7, "1.0", "0.0"),
    (4, "t1_self_refine", "q", "a", 0.4, "0.0", "1.0"),
]


class TestGroundTruth:
    def _cfg(self, tmp_path, labels):
        return load_config(
            LABELS_CONFIG,
            [
                "run.owner=sameer",
                f"run.output_root={tmp_path / 'out'}",
                f"metrics.claude_judge.human_labels={labels.name}",
            ],
        )

    def test_the_config_names_the_committed_label_file(self):
        cfg = load_config(LABELS_CONFIG, ["run.owner=sameer"])
        assert (
            cfg.metrics.claude_judge.human_labels == "src/docs/human_labels/d172_ground_truth.csv"
        )
        assert (
            Path(__file__).resolve().parents[2] / cfg.metrics.claude_judge.human_labels
        ).exists()

    def test_agreed_labels_stand_and_the_human_settles_disagreements(self, tmp_path):
        check = _check_run(tmp_path, GT_ROWS)
        labels = _labels(tmp_path, [(3, 1), (4, 0)])
        out = GroundTruth(self._cfg(tmp_path, labels), tmp_path).run(check)
        with (out / "metrics.csv").open(encoding="utf-8") as handle:
            rows = {int(r["item"]): r for r in csv.DictReader(handle)}
        assert [rows[i]["label_ground_truth"] for i in range(5)] == ["1", "0", "1", "1", "0"]
        assert rows[0]["human_label"] == "" and rows[3]["human_label"] == "1"
        assert rows[0]["system"] == "t0_single_agent"
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        review = summary["human_review"]
        assert review["n_reviewed"] == 2 and review["human_faithful"] == 1
        # item 3: Opus 1 = human 1; item 4: Opus 0 = human 0. Sonnet is wrong on both.
        assert review["sides_with"] == {MODELS[0]: 2, MODELS[1]: 0}
        assert review["accuracy_upper_bound"] == {MODELS[0]: 1.0, MODELS[1]: 0.6}
        assert review["by_primary_label"]["claude_opus_5_faithful"] == {
            "human_faithful": 1,
            "human_unfaithful": 0,
        }
        assert summary["judges"]["ground_truth"]["all"]["n"] == 5
        assert summary["judges"]["ground_truth"]["all"]["faithful_rate"] == 0.6
        # T5 - T0 on articles a (1 - 1) and b (1 - 0): mean 0.5; T1 - T0 on a: 0 - 1.
        assert summary["t5_minus_t0"]["q"]["ground_truth"] == {"n": 2, "mean": 0.5}
        assert summary["minus_t0"]["t1_self_refine"]["q"]["ground_truth"] == {"n": 1, "mean": -1.0}
        assert summary["agreement"]["needs_human_review"] == 2
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["check_run_id"] == "check"
        assert manifest["human_labels_sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()

    def test_the_check_run_is_not_modified(self, tmp_path):
        check = _check_run(tmp_path, GT_ROWS)
        before = {p.name: p.read_bytes() for p in check.iterdir()}
        GroundTruth(self._cfg(tmp_path, _labels(tmp_path, [(3, 1), (4, 0)])), tmp_path).run(check)
        assert {p.name: p.read_bytes() for p in check.iterdir()} == before

    @pytest.mark.parametrize(
        ("pairs", "match"),
        [
            ([(3, 1)], "no human label"),
            ([(3, 1), (4, 0), (0, 1)], "not disagreements"),
            ([(3, 1), (4, 2)], "must be 0 or 1"),
            ([(3, 1), (3, 0), (4, 0)], "labelled twice"),
        ],
    )
    def test_refuses_incomplete_or_wrong_labels(self, tmp_path, pairs, match):
        check = _check_run(tmp_path, GT_ROWS)
        with pytest.raises(JudgeCheckError, match=match):
            GroundTruth(self._cfg(tmp_path, _labels(tmp_path, pairs)), tmp_path).run(check)

    def test_refuses_without_a_label_file_or_a_finished_check(self, tmp_path):
        cfg = load_config(CONFIG, ["run.owner=sameer"])
        with pytest.raises(JudgeCheckError, match="human_labels is not set"):
            GroundTruth(cfg, tmp_path)
        check = _check_run(tmp_path, GT_ROWS, status="failed")
        labels = _labels(tmp_path, [(3, 1), (4, 0)])
        with pytest.raises(JudgeCheckError, match="failed"):
            GroundTruth(self._cfg(tmp_path, labels), tmp_path).run(check)
