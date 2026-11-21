"""Tier 3 RAGTruth (D-155 to D-163): the shared file reader, the three task adapters, the verbatim
prompt template, the shipped configs, and the judge checks on RAGTruth's and HaluEval's labels.

CPU only, no network. Source files are written into a temporary cache with their real checksums,
so the adapter reads them exactly as it reads the downloaded originals; any download attempt fails.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from factagent_bench.agents.generator import (
    RAGTRUTH_RELEASED_PROMPT,
    TEMPLATES,
    TEMPLATES_BY_NAME,
)
from factagent_bench.config import (
    ConfigError,
    DataConfig,
    MetricsConfig,
    MetricValidationConfig,
    RefusalConfig,
    SourceFile,
    load_config,
    load_group,
)
from factagent_bench.datasets import (
    DatasetError,
    RAGTruthAdapter,
    RAGTruthFiles,
    RAGTruthQAAdapter,
    RAGTruthSummaryAdapter,
)
from factagent_bench.datasets.freeze import render_sample_yaml
from factagent_bench.metrics import MetricError, Refusal
from factagent_bench.metrics import artifacts as artifacts_module
from factagent_bench.metrics.minicheck import sentence_min
from factagent_bench.metrics.validation import (
    HALUEVAL_SUBSETS,
    form_statistics,
    load_halueval,
    load_ragtruth_responses,
)
from factagent_bench.registry import DATASETS, METRICS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

ADAPTERS = {
    "tier3_ragtruth_qa": RAGTruthQAAdapter,
    "tier3_ragtruth_summary": RAGTruthSummaryAdapter,
}
TASK_TYPES = {
    "tier3_ragtruth_qa": "QA",
    "tier3_ragtruth_summary": "Summary",
}


def _source(source_id: int, task_type: str) -> dict:
    """One source in RAGTruth's format, its context written into its prompt as RAGTruth does."""
    if task_type == "QA":
        info = {
            "question": f"FAKE_EXAMPLE question {source_id}?",
            "passages": f"passage 1:FAKE_EXAMPLE passage {source_id}.\n\npassage 2:Another one.",
        }
        prompt = (
            f"Briefly answer the following question:\n{info['question']}\nBear in mind that your "
            f"response should be strictly based on the following passages:\n{info['passages']}\n"
            "output:"
        )
    elif task_type == "Data2txt":
        info = {"name": f"FAKE_EXAMPLE Diner {source_id}", "city": "Nowhere", "stars": 4.5}
        prompt = f"Instruction:\nWrite an overview.\nStructured data:\n{info}\nOverview:"
    else:
        info = f"FAKE_EXAMPLE article {source_id}. It reports one fixture event in some detail."
        prompt = f"Summarize the following news within 20 words:\n{info}\n\noutput:"
    return {
        "source_id": source_id,
        "task_type": task_type,
        "source": "FAKE_EXAMPLE",
        "source_info": info,
        "prompt": prompt,
    }


def _sources() -> list[dict]:
    """Three sources per task type: two in the test split, one in train (see ``_split_of``)."""
    return [
        _source(100 * (index + 1) + n, task_type)
        for index, task_type in enumerate(RAGTruthFiles.TASK_TYPES)
        for n in range(3)
    ]


def _split_of(source_id: int) -> str:
    return "train" if source_id % 100 == 2 else "test"


def _responses(sources: list[dict]) -> list[dict]:
    """Two annotated responses per source, both in the source's split."""
    return [
        {
            "id": f"{source['source_id']}-{model}",
            "source_id": source["source_id"],
            "model": model,
            "temperature": 0.7,
            "labels": [],
            "split": _split_of(source["source_id"]),
            "quality": "good",
            "response": f"FAKE_EXAMPLE response by {model}.",
        }
        for source in sources
        for model in ("model-a", "model-b")
    ]


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")


def _write_files(cache: Path, files: dict[str, list[dict]]) -> tuple[SourceFile, ...]:
    """Write JSON-lines files into the cache and return their pinned entries."""
    cache.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, rows in files.items():
        data = _jsonl(rows)
        (cache / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        entries.append(SourceFile(name=name, url=f"https://example.invalid/{name}", sha256=digest))
    return tuple(entries)


def _write(cache: Path, sources: list[dict], responses: list[dict]) -> tuple[SourceFile, ...]:
    """Write both RAGTruth files into the cache and return their pinned entries."""
    return _write_files(
        cache, {RAGTruthFiles.SOURCES_FILE: sources, RAGTruthFiles.RESPONSES_FILE: responses}
    )


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Any download attempt fails, as with no network."""

    def refuse(*args, **kwargs):
        raise OSError("no network in tests")

    monkeypatch.setattr(artifacts_module.urllib.request, "urlopen", refuse)


def _data(tmp_path, name="tier3_ragtruth_qa", sources=None, responses=None, **changes):
    sources = _sources() if sources is None else sources
    responses = _responses(sources) if responses is None else responses
    cache = tmp_path / "data_cache"
    values = {
        "name": name,
        "hf_path": None,
        "hf_revision": None,
        "source_files": _write(cache, sources, responses),
        "cache_dir": str(cache),
        "split": "test",
        "n_samples": 2,
        "n_strata": 1,
        "min_source_words": 0,
    }
    values.update(changes)
    return DataConfig(**values)


def _adapter(tmp_path, name="tier3_ragtruth_qa", **kwargs):
    return ADAPTERS[name](_data(tmp_path, name, **kwargs))


class TestRegistration:
    @pytest.mark.parametrize("name", sorted(ADAPTERS))
    def test_each_task_type_is_a_registered_tier3_dataset(self, name):
        adapter = DATASETS.get(name)
        assert adapter is ADAPTERS[name]
        assert adapter.TIER == 3
        assert TASK_TYPES[name] == adapter.TASK_TYPE


class TestFiles:
    def test_joins_sources_with_their_responses_and_split(self, tmp_path):
        cfg = _data(tmp_path)
        adapter = RAGTruthQAAdapter(cfg)
        files = RAGTruthFiles(adapter._read_source_file)
        assert [s["source_id"] for s in files.sources("QA", "test")] == [100, 101]
        assert [s["source_id"] for s in files.sources("QA", "train")] == [102]
        assert [r["model"] for r in files.responses("100")] == ["model-a", "model-b"]

    def test_mixed_split_responses_are_refused(self, tmp_path):
        sources = _sources()
        responses = _responses(sources)
        responses[0]["split"] = "train"
        with pytest.raises(DatasetError, match="responses in splits"):
            _adapter(tmp_path, sources=sources, responses=responses).eligible_pool()

    def test_a_source_without_responses_is_refused(self, tmp_path):
        sources = _sources()
        responses = [r for r in _responses(sources) if r["source_id"] != 100]
        with pytest.raises(DatasetError, match="responses in splits none"):
            _adapter(tmp_path, sources=sources, responses=responses).eligible_pool()

    def test_a_response_to_an_unknown_source_is_refused(self, tmp_path):
        sources = _sources()
        responses = _responses(sources)
        responses[0]["source_id"] = 999
        with pytest.raises(DatasetError, match="unknown source 999"):
            _adapter(tmp_path, sources=sources, responses=responses).eligible_pool()

    def test_a_repeated_source_or_unknown_task_type_is_refused(self, tmp_path):
        sources = _sources()
        with pytest.raises(DatasetError, match="appears twice"):
            _adapter(tmp_path, sources=[*sources, sources[0]]).eligible_pool()
        odd = [*sources, {**_source(900, "QA"), "task_type": "Dialogue"}]
        with pytest.raises(DatasetError, match="task type 'Dialogue'"):
            _adapter(tmp_path, sources=odd, responses=_responses(odd)).eligible_pool()

    def test_a_changed_file_is_refused(self, tmp_path):
        cfg = _data(tmp_path)
        (Path(cfg.cache_dir) / RAGTruthFiles.SOURCES_FILE).write_bytes(b"{}\n")
        with pytest.raises(DatasetError, match="ragtruth_source_info.jsonl"):
            RAGTruthQAAdapter(cfg).eligible_pool()


class TestAdapters:
    @pytest.mark.parametrize("name", sorted(ADAPTERS))
    def test_rows_hold_the_prompt_the_context_and_no_reference(self, tmp_path, name):
        pool = _adapter(tmp_path, name).eligible_pool()
        by_id = {str(s["source_id"]): s for s in _sources()}
        assert len(pool) == 2
        for row in pool:
            source = by_id[row["id"]]
            assert source["task_type"] == TASK_TYPES[name]
            assert _split_of(source["source_id"]) == "test"
            assert row["source"] == source["prompt"]
            assert row["evidence"] in row["source"]
            assert row["reference"] == ""
            assert (row["tier"], row["task"]) == (3, ADAPTERS[name].TASK)
            assert row["gold"] is None

    def test_evidence_per_task(self, tmp_path):
        qa = _adapter(tmp_path, "tier3_ragtruth_qa").eligible_pool()[0]
        assert qa["evidence"] == _source(100, "QA")["source_info"]["passages"]
        assert qa["question"] == "FAKE_EXAMPLE question 100?"
        summary = _adapter(tmp_path, "tier3_ragtruth_summary").eligible_pool()[0]
        assert summary["evidence"] == _source(300, "Summary")["source_info"]
        assert summary["question"] is None

    def test_context_missing_from_its_prompt_is_refused(self, tmp_path):
        sources = _sources()
        sources[0]["prompt"] = "Briefly answer the question.\noutput:"
        with pytest.raises(DatasetError, match="not in its prompt"):
            _adapter(tmp_path, sources=sources).eligible_pool()

    def test_rows_round_trip_through_as_example(self, tmp_path):
        adapter = _adapter(tmp_path)
        example = adapter.as_example(adapter.eligible_pool()[0])
        assert example.tier == 3 and example.reference == ""

    @pytest.mark.parametrize("name", sorted(ADAPTERS))
    @pytest.mark.parametrize("split", ["test", "train"])
    def test_tier3_is_never_trainable(self, tmp_path, name, split):
        adapter = _adapter(tmp_path, name, split=split)
        with pytest.raises(DatasetError, match="Tier 3 is never trainable"):
            adapter.assert_trainable(split)

    def test_census_draw_takes_every_test_source_deterministically(self, tmp_path):
        first = _adapter(tmp_path).draw_sample_ids()
        second = _adapter(tmp_path).draw_sample_ids()
        assert first == second
        assert sorted(first) == ["100", "101"]

    def test_frozen_ids_replay(self, tmp_path):
        ids = _adapter(tmp_path).draw_sample_ids()
        built = _adapter(tmp_path, sample_ids=ids).build()
        assert tuple(built["id"]) == ids


class TestTemplate:
    def test_every_ragtruth_dataset_sends_the_released_prompt(self):
        for name in ADAPTERS:
            assert TEMPLATES[name] is RAGTRUTH_RELEASED_PROMPT
        assert RAGTRUTH_RELEASED_PROMPT.label == "ragtruth_released_prompt@v1"
        assert TEMPLATES_BY_NAME["ragtruth_released_prompt"] is RAGTRUTH_RELEASED_PROMPT

    def test_the_prompt_is_sent_unchanged_as_one_user_message(self, tmp_path):
        adapter = _adapter(tmp_path)
        example = adapter.as_example(adapter.eligible_pool()[0])
        assert RAGTRUTH_RELEASED_PROMPT.render(example) == example.source
        assert RAGTRUTH_RELEASED_PROMPT.turns(0) == ()
        assert RAGTRUTH_RELEASED_PROMPT.drawn_examples(0) == ()
        assert RAGTRUTH_RELEASED_PROMPT.messages(example, 0) == [
            {"role": "user", "content": example.source}
        ]


class TestFreezeHeader:
    def test_header_records_each_source_file(self, tmp_path):
        cfg = _data(tmp_path)
        text = render_sample_yaml(cfg, ("100",), "2026-10-30")
        for entry in cfg.source_files:
            assert f"# source_file:      {entry.name} {entry.url} sha256 {entry.sha256}" in text
        assert yaml.safe_load(text)["data"]["sample_ids"] == ["100"]


class TestShippedConfigs:
    @pytest.mark.parametrize("name", sorted(ADAPTERS))
    def test_resolves_to_the_approved_values(self, name):
        cfg = load_config(CONFIGS / "data" / f"{name}.yaml", ["run.owner=sameer"])
        data = cfg.data
        assert data.name == name
        assert (data.hf_path, data.hf_revision) == (None, None)
        assert {(f.name, f.sha256) for f in data.source_files} == {
            (
                "ragtruth_source_info.jsonl",
                "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
            ),
            (
                "ragtruth_response.jsonl",
                "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
            ),
        }
        assert all("/c103204b9ce28d6bbad859304bf30de72b8ed8fe/" in f.url for f in data.source_files)
        assert (data.split, data.n_samples, data.n_strata) == ("test", 150, 1)
        assert (data.min_source_words, data.max_source_words, data.dedupe_sources) == (
            0,
            None,
            False,
        )
        assert len(set(data.sample_ids)) == 150
        assert cfg.sampling.max_tokens == 512
        expected = ("alignscore", "minicheck")
        if name == "tier3_ragtruth_qa":
            expected = (*expected, "refusal")
            assert cfg.metrics.refusal.fallback == "Unable to answer based on given passages."
        if name == "tier3_ragtruth_summary":
            expected = ("summac", "factcc", *expected)
        # D-191: T1's leak check, last.
        expected = (*expected, f"{name.removeprefix('tier3_')}_self_refine_example_overlap")
        assert cfg.metrics.suite == expected

    def test_the_samples_do_not_share_a_source(self):
        qa, summary = (
            set(load_config(CONFIGS / "data" / f"{n}.yaml", ["run.owner=sameer"]).data.sample_ids)
            for n in ADAPTERS
        )
        assert not qa & summary


# Judge checks (D-163). The fake judge accepts any sentence without "invented" in it.


def _fake_support(document: str, claim: str) -> float:
    return 0.1 if "invented" in claim else 0.9


def _labelled_responses() -> tuple[list[dict], list[dict]]:
    """QA's two test sources: one response with an unsupported sentence the judge catches, and one
    labelled hallucinated that it misses."""
    sources = _sources()
    responses = _responses(sources)
    by_id = {r["id"]: r for r in responses}
    by_id["100-model-b"].update(
        response="FAKE_EXAMPLE fine sentence. An invented detail.", labels=[{"text": "invented"}]
    )
    by_id["101-model-a"]["labels"] = [{"text": "a subtle error"}]
    return sources, responses


def _halueval_rows() -> dict[str, list[dict]]:
    return {
        "halueval_qa_data.json": [
            {
                "knowledge": "FAKE_EXAMPLE knowledge 0.",
                "question": "Which city?",
                "right_answer": "Paris",
                "hallucinated_answer": "It is the invented city of Lyon.",
            },
            {
                "knowledge": "FAKE_EXAMPLE knowledge 1.",
                "question": "Who wrote it?",
                "right_answer": "the author of the FAKE_EXAMPLE book",
                "hallucinated_answer": "Nobody.",
            },
        ],
        "halueval_summarization_data.json": [
            {
                "document": "FAKE_EXAMPLE document 0.",
                "right_summary": "A fine summary.",
                "hallucinated_summary": "A fine start. Then an invented claim.",
            },
            {
                "document": "FAKE_EXAMPLE document 1.",
                "right_summary": "Another fine summary with more words in it.",
                "hallucinated_summary": "A short wrong one.",
            },
        ],
    }


def _validation(tmp_path, sources=None, responses=None, **changes) -> MetricValidationConfig:
    """Tier 3 judge-check settings with every file written into ``tmp_path/validation``."""
    if sources is None:
        sources, responses = _labelled_responses()
    cache = tmp_path / "validation"
    values = {
        "aggrefact_ragtruth_subsets": ("RAGTruth",),
        "target_minicheck_ragtruth_bacc": (78.0,),
        "target_alignscore_ragtruth_bacc": (None,),
        "ragtruth_files": _write(cache, sources, responses),
        "ragtruth_split": "test",
        "ragtruth_task_types": ("QA",),
        "halueval_files": _write_files(cache, _halueval_rows()),
        "halueval_subsets": ("qa", "summarization"),
        "halueval_qa_join": ": ",
        "halueval_short_answer_words": 3,
    }
    values.update(changes)
    return MetricValidationConfig(**values)


class TestJudgeCheckLoaders:
    def test_each_adapter_is_found_by_its_task_type(self):
        for adapter in ADAPTERS.values():
            assert RAGTruthAdapter.for_task_type(adapter.TASK_TYPE) is adapter
        with pytest.raises(DatasetError, match="Dialogue"):
            RAGTruthAdapter.for_task_type("Dialogue")

    def test_ragtruth_responses_are_judged_against_the_adapters_context(self, tmp_path):
        items = load_ragtruth_responses(_validation(tmp_path), tmp_path, "QA")
        assert [i["id"] for i in items] == [
            "100-model-a",
            "100-model-b",
            "101-model-a",
            "101-model-b",
        ]
        assert [i["label"] for i in items] == [1, 0, 0, 1]
        assert items[0]["document"] == _source(100, "QA")["source_info"]["passages"]
        assert items[1]["claim"] == "FAKE_EXAMPLE fine sentence. An invented detail."
        summary = load_ragtruth_responses(_validation(tmp_path), tmp_path, "Summary")
        assert summary[0]["document"] == _source(300, "Summary")["source_info"]

    def test_ragtruth_errors_are_metric_errors(self, tmp_path):
        sources, responses = _labelled_responses()
        responses[0]["split"] = "train"
        cfg = _validation(tmp_path, sources, responses)
        with pytest.raises(MetricError, match="responses in splits"):
            load_ragtruth_responses(cfg, tmp_path, "QA")
        with pytest.raises(MetricError, match="ragtruth_files is not set"):
            load_ragtruth_responses(MetricValidationConfig(), tmp_path, "QA")

    def test_halueval_qa_claims_join_question_and_answer(self, tmp_path):
        items = load_halueval(_validation(tmp_path), tmp_path, "qa")
        assert [(i["id"], i["label"]) for i in items] == [
            ("0-right", 1),
            ("0-hallucinated", 0),
            ("1-right", 1),
            ("1-hallucinated", 0),
        ]
        assert items[0]["claim"] == "Which city?: Paris"
        assert items[0]["output"] == "Paris"
        assert items[0]["document"] == "FAKE_EXAMPLE knowledge 0."
        joined = load_halueval(_validation(tmp_path, halueval_qa_join=" -> "), tmp_path, "qa")
        assert joined[0]["claim"] == "Which city? -> Paris"

    def test_halueval_summaries_are_judged_alone(self, tmp_path):
        items = load_halueval(_validation(tmp_path), tmp_path, "summarization")
        assert items[1]["claim"] == items[1]["output"] == "A fine start. Then an invented claim."
        assert items[1]["document"] == "FAKE_EXAMPLE document 0."
        assert HALUEVAL_SUBSETS["summarization"].by_sentence
        assert not HALUEVAL_SUBSETS["qa"].by_sentence

    def test_halueval_refuses_an_unknown_subset_or_a_changed_file(self, tmp_path):
        cfg = _validation(tmp_path)
        with pytest.raises(MetricError, match="no subset 'dialogue'"):
            load_halueval(cfg, tmp_path, "dialogue")
        (tmp_path / "validation" / "halueval_qa_data.json").write_bytes(b"{}\n")
        with pytest.raises(MetricError, match="no network"):
            load_halueval(cfg, tmp_path, "qa")

    def test_sentence_min_takes_the_weakest_sentence(self):
        assert sentence_min("A fine one. An invented one.", lambda c: _fake_support("", c)) == 0.1
        assert sentence_min("A fine one. Another.", lambda c: _fake_support("", c)) == 0.9
        with pytest.raises(MetricError, match="at least one sentence"):
            sentence_min("  ", lambda c: 1.0)

    def test_form_statistics(self, tmp_path):
        items = load_halueval(_validation(tmp_path), tmp_path, "qa")
        form = form_statistics(items, [1, 0, 0, 1], short_words=3)
        assert (form["right_accepted_short"], form["n_right_short"]) == (1.0, 1)
        assert (form["right_accepted_longer"], form["n_right_longer"]) == (0.0, 1)
        assert (form["rows_hallucinated_longer"], form["n_rows"]) == (1, 2)
        assert form["median_words_right"] == 3.5


class TestJudgeCheckReproducers:
    @pytest.fixture
    def reproduce(self, monkeypatch):
        from factagent_bench.metrics import alignscore, minicheck, reproduce

        class FakeJudge:
            def __init__(self, cfg):
                pass

            def claim_support(self, document, claim):
                return _fake_support(document, claim)

        monkeypatch.setattr(minicheck, "MiniCheck", FakeJudge)
        monkeypatch.setattr(alignscore, "AlignScore", FakeJudge)
        return reproduce

    def _cfg(self, tmp_path, **changes):
        return MetricsConfig(
            device="cpu", cache_dir=str(tmp_path), validation=_validation(tmp_path, **changes)
        )

    @pytest.mark.parametrize("judge", ["minicheck", "alignscore"])
    def test_ragtruth_any_sentence_rule(self, reproduce, tmp_path, judge):
        results, details = reproduce.REPRODUCERS[f"{judge}_ragtruth"](self._cfg(tmp_path), {})
        (result,) = results
        # Supported: 2 of 2 accepted. Hallucinated: the invented sentence caught, the other missed.
        assert result.achieved == pytest.approx(75.0)
        assert (result.target, result.gap, result.n_items) == (None, None, 4)
        assert result.dataset == "RAGTruth QA, test split responses"
        assert "every sentence" in result.statistic
        assert details["QA"]["scores"] == [0.9, 0.1, 0.9, 0.9]

    @pytest.mark.parametrize("judge", ["minicheck", "alignscore"])
    def test_halueval_qa_whole_claim_and_summaries_by_sentence(self, reproduce, tmp_path, judge):
        results, details = reproduce.REPRODUCERS[f"{judge}_halueval"](self._cfg(tmp_path), {})
        qa, summarization = results
        # QA: row 1's hallucinated "Nobody." is accepted. Summaries: row 1's wrong one is accepted.
        assert qa.achieved == pytest.approx(75.0)
        assert summarization.achieved == pytest.approx(75.0)
        assert "one claim per output" in qa.statistic
        assert "every sentence" in summarization.statistic
        assert details["summarization"]["scores"] == [0.9, 0.1, 0.9, 0.9]
        assert details["qa"]["form"]["n_rows"] == 2

    def test_aggrefact_ragtruth_subset_with_and_without_a_target(self, reproduce, monkeypatch):
        loaded = []

        def fake_load(cfg, subset=None):
            loaded.append(subset)
            return [{"document": "doc", "claim": c, "label": y} for c, y in (("ok", 1), ("x", 1))]

        class FakeAligner:
            def __init__(self, cfg):
                pass

            def pair_scores(self, documents, summaries):
                return [0.9 for _ in summaries]

        from factagent_bench.metrics import alignscore

        monkeypatch.setattr(reproduce, "load_aggrefact", fake_load)
        monkeypatch.setattr(alignscore, "AlignScore", FakeAligner)
        cfg = MetricsConfig(device="cpu", validation=_validation_settings_only())
        (mini,), _ = reproduce.REPRODUCERS["minicheck_aggrefact_ragtruth"](cfg, {})
        (align,), _ = reproduce.REPRODUCERS["alignscore_aggrefact_ragtruth"](cfg, {})
        assert loaded == ["RAGTruth", "RAGTruth"]
        assert (mini.target, mini.dataset) == (78.0, "LLM-AggreFact RAGTruth, test split")
        assert (align.target, align.gap) == (None, None)

    def test_unset_settings_are_refused_before_any_judge_loads(self, reproduce, tmp_path):
        cfg = MetricsConfig(device="cpu")
        assert reproduce.unset_settings(cfg, "minicheck") == []
        assert reproduce.unset_settings(cfg, "minicheck_halueval") == [
            "halueval_files",
            "halueval_subsets",
            "halueval_qa_join",
            "halueval_short_answer_words",
        ]
        with pytest.raises(MetricError, match="minicheck_ragtruth: ragtruth_files"):
            reproduce.reproduce(cfg, ["minicheck_ragtruth"], tmp_path / "out")
        assert not (tmp_path / "out").exists()


def _validation_settings_only() -> MetricValidationConfig:
    return MetricValidationConfig(
        aggrefact_ragtruth_subsets=("RAGTruth",),
        target_minicheck_ragtruth_bacc=(78.0,),
        target_alignscore_ragtruth_bacc=(None,),
    )


class TestJudgeCheckConfig:
    def test_shipped_tier3_config_sets_every_check(self):
        cfg = load_config(CONFIGS / "data" / "tier3_ragtruth_qa.yaml", ["run.owner=sameer"])
        validation = cfg.metrics.validation
        assert validation.ragtruth_files == cfg.data.source_files
        assert validation.aggrefact_ragtruth_subsets == ("RAGTruth",)
        assert validation.target_minicheck_ragtruth_bacc == (78.0,)
        assert validation.target_alignscore_ragtruth_bacc == (None,)
        assert (validation.ragtruth_split, validation.ragtruth_task_types) == (
            "test",
            ("QA", "Summary"),
        )
        assert {(f.name, f.sha256) for f in validation.halueval_files} == {
            (
                "halueval_qa_data.json",
                "89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88",
            ),
            (
                "halueval_summarization_data.json",
                "86d2561eeb4271eb50b6bd90c9fd38636d30eaf4e98b648045f221adb1c2c758",
            ),
        }
        assert all(
            "/b7253db3cdaa0ab2c382f92b26b390109174f77e/" in f.url for f in validation.halueval_files
        )
        assert {f.name for f in validation.halueval_files} == {
            spec.file for spec in HALUEVAL_SUBSETS.values()
        }
        assert validation.halueval_subsets == ("qa", "summarization")
        assert (validation.halueval_qa_join, validation.halueval_short_answer_words) == (": ", 3)

    def test_base_config_leaves_the_tier3_checks_unset(self):
        from factagent_bench.metrics.reproduce import PAID, REPRODUCERS, unset_settings

        cfg = load_group(CONFIGS / "base.yaml", "metrics", MetricsConfig)
        # The CLI's default: every reproduction the config sets up, except the paid ones (D-172).
        runnable = [
            name for name in REPRODUCERS if name not in PAID and not unset_settings(cfg, name)
        ]
        assert runnable == [
            "summac",
            "alignscore",
            "factcc",
            "minicheck",
            "minicheck_qa",
            "alignscore_qa",
        ]

    @pytest.mark.parametrize(
        "values",
        [
            {"aggrefact_ragtruth_subsets": ("RAGTruth",)},
            {"target_minicheck_ragtruth_bacc": (78.0,)},
            {"ragtruth_task_types": ("QA", "")},
            {"halueval_subsets": ("",)},
            {"halueval_qa_join": ""},
            {"ragtruth_split": ""},
            {"halueval_short_answer_words": 0},
            {"halueval_files": ()},
        ],
    )
    def test_invalid_tier3_settings_raise(self, values):
        with pytest.raises(ConfigError):
            MetricValidationConfig(**values)

    def test_duplicate_file_names_raise(self, tmp_path):
        entries = _write(tmp_path, _sources(), _responses(_sources()))
        with pytest.raises(ConfigError, match="unique names"):
            MetricValidationConfig(ragtruth_files=(entries[0], entries[0]))


# Refusal counts (D-162, D-169).

FALLBACK = "Unable to answer based on given passages."


def _refusal(fallback=FALLBACK):
    return Refusal(MetricsConfig(device="cpu", refusal=RefusalConfig(fallback=fallback)))


class TestRefusal:
    @pytest.mark.parametrize(
        ("output", "refusal", "mention"),
        [
            ("Unable to answer based on given passages.", 1.0, 1.0),
            ("unable to answer, based on given passages", 1.0, 1.0),
            (
                "Unable to answer based on given passages. The passages do not mention it.",
                1.0,
                1.0,
            ),
            ("Unable to answer based on given\npassages!", 1.0, 1.0),
            ("Paris. Unable to answer based on given passages for the rest.", 0.0, 1.0),
            ("To fix a door that doesn't lock, remove the door stop.", 0.0, 0.0),
            ("I am unable to answer the question based on the given passages.", 0.0, 0.0),
            ("Unable to answer based on given passagesque", 0.0, 0.0),
        ],
    )
    def test_starts_with_and_mentions(self, output, refusal, mention):
        assert _refusal().score([output], [""], ["passages"]) == [
            {"refusal": refusal, "refusal_mention": mention}
        ]

    def test_shares_over_outputs(self):
        means = _refusal().compute([FALLBACK, "An answer."], ["", ""], ["e", "e"])
        assert means == {"refusal": 0.5, "refusal_mention": 0.5}

    def test_no_fallback_configured_raises(self):
        with pytest.raises(MetricError, match="metrics.refusal.fallback"):
            _refusal(fallback=" .. ")

    def test_registered(self):
        assert METRICS.get("refusal") is Refusal
