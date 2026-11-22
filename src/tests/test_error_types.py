"""The FRANK error analysis (D-245).

CPU only, no network: every Claude call goes to a fake client that answers from the claim's
text, the dataset adapter returns fixed articles, and the check, ground truth and source runs are
written to a temporary directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from factagent_bench.analysis import error_types as et_module
from factagent_bench.analysis.bootstrap import AnalysisError
from factagent_bench.analysis.error_types import (
    ErrorTypeAgreement,
    ErrorTypes,
    allocate,
    cohen_kappa_multi,
    read_claims,
)
from factagent_bench.config import ConfigError, ErrorTypeConfig, load_config
from factagent_bench.metrics import claude_judge as claude_judge_module
from factagent_bench.metrics.base import MetricError
from factagent_bench.metrics.claude_judge import (
    ERROR_TYPE_PROMPTS,
    ERROR_TYPES,
    Claim,
    ErrorTypeLabeler,
)
from factagent_bench.types import Example

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "analysis"
CONFIG = CONFIGS / "error_types_xsum.yaml"
PILOT = CONFIGS / "error_types_xsum_pilot.yaml"
MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
ARTICLES = ("a1", "a2", "a3", "a4")


class FakeClient:
    """Answers like the Bedrock client: EntE when the claim says 'name', otherwise OutE.

    ``replies`` replaces the first answers, in order, with (stop_reason, text) pairs.
    """

    def __init__(self, replies=()):
        self.calls = []
        self._replies = list(replies)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.calls.append(request)
        if self._replies:
            stop_reason, text = self._replies.pop(0)
        else:
            content = request["messages"][0]["content"]
            claim = content.split("<claim>\n", 1)[1].split("\n</claim>", 1)[0]
            category = "EntE" if "name" in claim else "OutE"
            stop_reason, text = "end_turn", json.dumps({"category": category, "reason": "r"})
        return SimpleNamespace(
            stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text=text)],
        )


class FixedAdapter:
    def build(self):
        return [
            Example(
                id=i,
                tier=1,
                task="summarization",
                source=f"Article {i}.",
                evidence=f"Article {i}.",
                reference="r",
            )
            for i in ARTICLES
        ]

    def as_example(self, row):
        return row


def _labeler(client, retries=1, prompt_version="xsum_error_type@v1"):
    return ErrorTypeLabeler(
        model=MODEL,
        aws_region="us-east-1",
        prompt_version=prompt_version,
        temperature=0.0,
        max_tokens=300,
        retries=retries,
        max_concurrent_requests=2,
        client=client,
    )


def _claims_json(*claims):
    """Claims as the check stores them: (text, supported) pairs."""
    return json.dumps(
        [{"claim": t, "supported": s, "evidence": "ev", "note": "nt"} for t, s in claims]
    )


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return path.read_bytes()


def _source_run(results, name, topology):
    path = results / name
    path.mkdir()
    (path / "summary.json").write_text(
        json.dumps({"run_id": name, "status": "success", "seed": 0}), encoding="utf-8"
    )
    cell = {"topology": topology, "backbone": "qwen", "task": "tier1_xsum"}
    (path / "manifest.json").write_text(json.dumps({"cell": cell}), encoding="utf-8")
    raw = _write_csv(
        path / "metrics.csv",
        ("run_id", "output", "example_id", "blank_output", "minicheck", "alignscore"),
        [(name, f"Summary by {topology} of {a}.", a, "False", 0.5, 0.5) for a in ARTICLES],
    )
    return hashlib.sha256(raw).hexdigest()


#: (system, article) -> (ground truth, claims). T0 has two typed claims on a1 and one on a2; T5
#: has one on a1; T1 has one on a3 and an unfaithful output with no unsupported claim (a4).
#: The unsupported claim on T1's faithful a1 is not typed (the human overruled it).
_OUTPUTS = {
    ("t0_single_agent", "a1"): (0, (("the name is wrong", False), ("made up", False))),
    ("t0_single_agent", "a2"): (0, (("fine", True), ("made up", False))),
    ("t5_rl_agent", "a1"): (0, (("made up", False),)),
    ("t1_self_refine", "a1"): (1, (("overruled", False),)),
    ("t1_self_refine", "a3"): (0, (("a name", False),)),
    ("t1_self_refine", "a4"): (0, (("fine", True),)),
}
_RUNS = {"t0_single_agent": "r_t0", "t5_rl_agent": "r_t5", "t1_self_refine": "r_t1"}


def _write_check(tmp_path, tamper=False, other_check=False):
    results = tmp_path / "results"
    results.mkdir()
    shas = {name: _source_run(results, name, topology) for topology, name in _RUNS.items()}
    check_rows, truth_rows = [], []
    item = 0
    for topology, name in _RUNS.items():
        for a in ARTICLES:
            truth, claims = _OUTPUTS.get((topology, a), (1, (("fine", True),)))
            check_rows.append((item, name, topology, "qwen", a, _claims_json(*claims)))
            truth_rows.append((item, truth))
            item += 1
    check = results / "check"
    check.mkdir()
    _write_csv(
        check / "metrics.csv",
        ("item", "source_run_id", "topology", "backbone", "example_id", "claims_claude_opus_5"),
        check_rows,
    )
    (check / "summary.json").write_text(
        json.dumps({"run_id": "check", "status": "success"}), encoding="utf-8"
    )
    sources = [
        {"run_id": n, "metrics_sha256": ("0" * 64 if tamper else s)} for n, s in shas.items()
    ]
    (check / "manifest.json").write_text(
        json.dumps({"run_id": "check", "source_runs": sources}), encoding="utf-8"
    )
    truth = results / "truth"
    truth.mkdir()
    _write_csv(truth / "metrics.csv", ("item", "label_ground_truth"), truth_rows)
    (truth / "summary.json").write_text(
        json.dumps({"run_id": "truth", "status": "success"}), encoding="utf-8"
    )
    (truth / "manifest.json").write_text(
        json.dumps({"run_id": "truth", "check_run_id": "other" if other_check else "check"}),
        encoding="utf-8",
    )


def _cfg(tmp_path, config=CONFIG, *extra):
    return load_config(
        config,
        [
            "run.owner=sameer",
            f"run.output_root={tmp_path / 'out'}",
            "error_types.check_run=results/check",
            "error_types.ground_truth_run=results/truth",
            "error_types.bootstrap.n_resamples=200",
            *extra,
        ],
    )


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(et_module.DATASETS, "build", lambda name, data: FixedAdapter())


def _metrics(run):
    with (run / "metrics.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TestAllocate:
    def test_caps_large_categories_and_gives_their_share_to_the_others(self):
        counts = {"PredE": 40, "EntE": 120, "CircE": 60, "CorefE": 8, "LinkE": 12, "OutE": 400}
        quotas = allocate(counts, 50, 10)
        assert sum(quotas.values()) == 50
        assert max(quotas.values()) == 10 and quotas["OutE"] == 10

    def test_draws_past_the_cap_when_the_capped_total_falls_short(self):
        assert allocate({"EntE": 5, "OutE": 600, "GramE": 0}, 60, 10) == {
            "EntE": 5,
            "OutE": 55,
            "GramE": 0,
        }

    def test_draws_everything_when_there_are_fewer_claims(self):
        assert allocate({"EntE": 3, "OutE": 4}, 60, 10) == {"EntE": 3, "OutE": 4}

    def test_proportional_when_no_cap_binds(self):
        assert allocate({"EntE": 30, "OutE": 70}, 10, 10) == {"EntE": 3, "OutE": 7}


class TestCohenKappa:
    def test_perfect_agreement_is_one(self):
        assert cohen_kappa_multi(["EntE", "OutE"], ["EntE", "OutE"]) == 1.0

    def test_a_known_value(self):
        a = ["EntE", "EntE", "OutE", "OutE"]
        b = ["EntE", "OutE", "OutE", "OutE"]
        # Observed 0.75; chance 0.5 * 0.25 + 0.5 * 0.75 = 0.5.
        assert cohen_kappa_multi(a, b) == pytest.approx(0.5)

    def test_one_category_on_both_sides_has_no_kappa(self):
        assert cohen_kappa_multi(["OutE"] * 3, ["OutE"] * 3) is None


class TestReadClaims:
    def test_only_unsupported_claims_of_unfaithful_outputs(self):
        check = [
            {
                "item": "0",
                "source_run_id": "r",
                "topology": "t0",
                "backbone": "b",
                "example_id": "a",
                "claims_x": _claims_json(("ok", True), ("bad", False)),
            },
            {
                "item": "1",
                "source_run_id": "r",
                "topology": "t0",
                "backbone": "b",
                "example_id": "c",
                "claims_x": _claims_json(("bad", False)),
            },
        ]
        claims, outputs = read_claims(
            check,
            [{"item": "0", "label_ground_truth": "0"}, {"item": "1", "label_ground_truth": "1"}],
            "x",
        )
        assert [c.check_id for c in claims] == ["0-1"]
        assert claims[0].claim == Claim("bad", False, "ev", "nt")
        assert [o["n_claims"] for o in outputs] == [1, 0]

    def test_refuses_runs_that_list_different_items(self):
        check = [{"item": "0", "claims_x": "[]"}]
        with pytest.raises(AnalysisError):
            read_claims(check, [{"item": "1", "label_ground_truth": "0"}], "x")


class TestLabeler:
    def test_sends_the_claim_with_its_evidence_at_temperature_zero(self):
        client = FakeClient()
        result = _labeler(client).label("Art.", "Sum.", Claim("a name", False, "ev", "nt"))
        assert (result.category, result.failure, result.attempts) == ("EntE", None, 1)
        request = client.calls[0]
        assert request["model"] == MODEL and request["extra_body"] == {"temperature": 0.0}
        content = request["messages"][0]["content"]
        assert "<evidence>\nev\n</evidence>" in content and "<note>\nnt\n</note>" in content
        schema = request["output_config"]["format"]["schema"]
        assert schema["properties"]["category"]["enum"] == list(ERROR_TYPES)

    def test_retries_a_cut_off_reply_once(self):
        client = FakeClient(replies=[("max_tokens", "{")])
        result = _labeler(client).label("Art.", "Sum.", Claim("x", False, "", ""))
        assert (result.category, result.attempts, result.input_tokens) == ("OutE", 2, 200)

    def test_records_a_failure_after_the_retries(self):
        client = FakeClient(replies=[("end_turn", "not json"), ("end_turn", '{"category": "Bad"}')])
        result = _labeler(client).label("Art.", "Sum.", Claim("x", False, "", ""))
        assert result.category is None and result.attempts == 2
        assert "Bad" in result.failure or "unreadable" in result.failure

    def test_refuses_an_unknown_prompt(self):
        with pytest.raises(MetricError):
            _labeler(FakeClient(), prompt_version="nope")

    def test_the_prompt_names_every_category(self):
        for prompt in ERROR_TYPE_PROMPTS.values():
            assert all(code in prompt for code in ERROR_TYPES)

    def test_v2_adds_the_participant_and_cause_rules_to_v1(self):
        v1, v2 = ERROR_TYPE_PROMPTS["xsum_error_type@v1"], ERROR_TYPE_PROMPTS["xsum_error_type@v2"]
        assert v2 != v1 and v2.startswith(v1.split("How to decide:")[0])
        assert "choose EntE, not PredE" in v2 and "choose LinkE" in v2
        assert v2.endswith("Answer with the category code and one sentence saying why.")

    def test_v3_asks_for_the_reason_before_the_category(self):
        client = FakeClient()
        _labeler(client, prompt_version="xsum_error_type@v3").label(
            "Art.", "Sum.", Claim("x", False, "", "")
        )
        request = client.calls[0]
        schema = request["output_config"]["format"]["schema"]
        assert list(schema["properties"]) == ["reason", "category"]
        assert "choose EntE, not PredE" in request["system"]

    def test_v3_has_one_worked_example_per_category_but_other(self):
        prompt = ERROR_TYPE_PROMPTS["xsum_error_type@v3"]
        answers = [
            json.loads(line.removeprefix("Answer: "))
            for line in prompt.splitlines()
            if line.startswith("Answer: ")
        ]
        assert len(answers) == 8 and list(answers[0]) == ["reason", "category"]
        assert {a["category"] for a in answers} == set(ERROR_TYPES) - {"OthE"}
        assert prompt.count("<article>") == 8 and "{" not in prompt.split("Example 1:")[0]

    def test_v3_examples_are_five_from_frank_and_three_constructed(self):
        sources = [e["source"] for e in claude_judge_module._ERROR_TYPE_EXAMPLES_V3]
        assert sum(s.startswith("FRANK ") for s in sources) == 5
        assert sources.count("constructed") == 3

    def test_v1_and_v2_keep_the_category_first(self):
        for version in ("xsum_error_type@v1", "xsum_error_type@v2"):
            client = FakeClient()
            _labeler(client, prompt_version=version).label(
                "Art.", "Sum.", Claim("x", False, "", "")
            )
            schema = client.calls[0]["output_config"]["format"]["schema"]
            assert list(schema["properties"]) == ["category", "reason"]


class TestErrorTypes:
    def test_full_run_types_every_claim_and_writes_the_rates(self, tmp_path, adapter):
        _write_check(tmp_path)
        out = ErrorTypes(_cfg(tmp_path), tmp_path, FakeClient()).run()
        rows = _metrics(out)
        assert sorted(r["check_id"] for r in rows) == ["0-0", "0-1", "1-1", "10-0", "4-0"]
        assert {r["check_id"]: r["category"] for r in rows}["0-0"] == "EntE"
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert (summary["n_claims"], summary["failed"]) == (5, 0)
        rates = summary["rates_per_100_outputs"]
        # T0: OutE on a1 and a2 over four articles; EntE on a1.
        assert rates["t0_single_agent|qwen"]["OutE"]["point"] == pytest.approx(50.0)
        assert rates["t0_single_agent|qwen"]["EntE"]["point"] == pytest.approx(25.0)
        assert summary["outputs"]["t1_self_refine|qwen"]["unfaithful_without_claims"] == 1
        diff = next(
            c
            for c in summary["comparisons"]
            if (c["system"], c["backbone"], c["category"]) == ("t5_rl_agent", "pooled", "all")
        )
        # T5 one claim, T0 three, over four articles: -50 per 100 outputs.
        assert diff["point"] == pytest.approx(-50.0)
        assert summary["bh_family_size"] == 2 * 2 * len(ERROR_TYPES)

    def test_human_check_is_blind(self, tmp_path, adapter):
        _write_check(tmp_path)
        out = ErrorTypes(_cfg(tmp_path), tmp_path, FakeClient()).run()
        with (out / "human_check.csv").open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            drawn = list(reader)
        assert reader.fieldnames == list(et_module._HUMAN_COLUMNS)
        assert len(drawn) == 5 and all(r["human_category"] == "" for r in drawn)
        assert drawn[0]["summary"].startswith("Summary by")

    def test_pilot_types_a_sample_and_writes_the_review(self, tmp_path, adapter):
        _write_check(tmp_path)
        cfg = _cfg(tmp_path, PILOT, "error_types.pilot_size=2")
        out = ErrorTypes(cfg, tmp_path, FakeClient()).run()
        assert len(_metrics(out)) == 2
        with (out / "pilot_review.csv").open(encoding="utf-8") as handle:
            review = list(csv.DictReader(handle))
        assert len(review) == 2 and all(r["category"] in ERROR_TYPES for r in review)
        assert not (out / "human_check.csv").exists()

    def test_refuses_a_source_run_changed_since_the_check(self, tmp_path, adapter):
        _write_check(tmp_path, tamper=True)
        with pytest.raises(AnalysisError, match="changed"):
            ErrorTypes(_cfg(tmp_path), tmp_path, FakeClient()).run()

    def test_refuses_the_ground_truth_of_another_check(self, tmp_path, adapter):
        _write_check(tmp_path, other_check=True)
        with pytest.raises(AnalysisError, match="ground truth"):
            ErrorTypes(_cfg(tmp_path), tmp_path, FakeClient()).run()


class TestAgreement:
    def _full(self, tmp_path):
        _write_check(tmp_path)
        out = ErrorTypes(_cfg(tmp_path), tmp_path, FakeClient()).run()
        with (out / "human_check.csv").open(encoding="utf-8") as handle:
            drawn = [r["check_id"] for r in csv.DictReader(handle)]
        return out, drawn

    def _agree(self, tmp_path, out, labels):
        path = tmp_path / "human.csv"
        _write_csv(path, ("check_id", "human_category", "human_note"), labels)
        cfg = _cfg(
            tmp_path,
            CONFIG,
            "error_types.stage=agreement",
            f"run.output_root={tmp_path / 'out_agreement'}",
            f"error_types.labels_run={out.relative_to(tmp_path)}",
            "error_types.human_labels=human.csv",
        )
        return ErrorTypeAgreement(cfg, tmp_path).run()

    def test_reports_agreement_and_kappa(self, tmp_path, adapter):
        out, drawn = self._full(tmp_path)
        machine = {r["check_id"]: r["category"] for r in _metrics(out)}
        run = self._agree(tmp_path, out, [(i, machine[i], "") for i in drawn])
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert summary["n"] == len(drawn) and summary["percent_agreement"] == 100.0
        assert summary["cohen_kappa"] == pytest.approx(1.0)

    def test_not_an_error_is_counted_and_left_out_of_the_agreement(self, tmp_path, adapter):
        out, drawn = self._full(tmp_path)
        machine = {r["check_id"]: r["category"] for r in _metrics(out)}
        labels = [(drawn[0], "NE", "fine")] + [(i, machine[i], "") for i in drawn[1:]]
        run = self._agree(tmp_path, out, labels)
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert (summary["not_an_error"], summary["n_errors"]) == (1, len(drawn) - 1)
        assert summary["percent_agreement"] == 100.0
        assert summary["confusion_labeler_by_human"][machine[drawn[0]]]["NE"] == 1

    def test_refuses_labels_that_miss_a_drawn_claim(self, tmp_path, adapter):
        out, drawn = self._full(tmp_path)
        with pytest.raises(AnalysisError, match="cover"):
            self._agree(tmp_path, out, [(i, "OutE", "") for i in drawn[1:]])

    def test_refuses_an_unknown_category(self, tmp_path, adapter):
        out, drawn = self._full(tmp_path)
        with pytest.raises(AnalysisError, match="unknown"):
            self._agree(tmp_path, out, [(i, "Wrong", "") for i in drawn])


class TestConfig:
    def test_shipped_configs_load(self):
        full = load_config(CONFIG, ["run.owner=sameer"]).error_types
        pilot = load_config(PILOT, ["run.owner=sameer"]).error_types
        assert (full.stage, full.model, full.temperature, full.human_check_size) == (
            "full",
            MODEL,
            0.0,
            60,
        )
        assert (pilot.stage, pilot.pilot_size, pilot.check_run) == ("pilot", 20, full.check_run)

    @pytest.mark.parametrize(
        "bad",
        [
            {"stage": "other"},
            {"stage": "agreement"},
            {"temperature": 1.5},
            {"max_tokens": 50},
            {"compared": ("t0_single_agent",)},
            {"fdr_q": 1.0},
        ],
    )
    def test_refuses_bad_values(self, bad):
        with pytest.raises(ConfigError):
            ErrorTypeConfig(check_run="c", ground_truth_run="g", **bad)
