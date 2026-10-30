"""Tier 3 RAGTruth (D-155 to D-162): the shared file reader, the three task adapters, the verbatim
prompt template and the shipped configs.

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
from factagent_bench.config import DataConfig, SourceFile, load_config
from factagent_bench.datasets import (
    DatasetError,
    RAGTruthData2txtAdapter,
    RAGTruthFiles,
    RAGTruthQAAdapter,
    RAGTruthSummaryAdapter,
)
from factagent_bench.datasets.freeze import render_sample_yaml
from factagent_bench.metrics import artifacts as artifacts_module
from factagent_bench.registry import DATASETS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

ADAPTERS = {
    "tier3_ragtruth_qa": RAGTruthQAAdapter,
    "tier3_ragtruth_data2txt": RAGTruthData2txtAdapter,
    "tier3_ragtruth_summary": RAGTruthSummaryAdapter,
}
TASK_TYPES = {
    "tier3_ragtruth_qa": "QA",
    "tier3_ragtruth_data2txt": "Data2txt",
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


def _write(cache: Path, sources: list[dict], responses: list[dict]) -> tuple[SourceFile, ...]:
    """Write both files into the cache and return their pinned entries."""
    cache.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, rows in (
        (RAGTruthFiles.SOURCES_FILE, sources),
        (RAGTruthFiles.RESPONSES_FILE, responses),
    ):
        data = _jsonl(rows)
        (cache / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        entries.append(SourceFile(name=name, url=f"https://example.invalid/{name}", sha256=digest))
    return tuple(entries)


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
        data = _adapter(tmp_path, "tier3_ragtruth_data2txt").eligible_pool()[0]
        assert data["evidence"] == str(_source(200, "Data2txt")["source_info"])
        assert data["question"] is None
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
        if name == "tier3_ragtruth_summary":
            expected = ("summac", "factcc", *expected)
        assert cfg.metrics.suite == expected

    def test_the_three_samples_do_not_share_a_source(self):
        ids = [
            set(load_config(CONFIGS / "data" / f"{n}.yaml", ["run.owner=sameer"]).data.sample_ids)
            for n in ADAPTERS
        ]
        assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
