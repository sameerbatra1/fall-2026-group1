"""D-231: a second sequence too long for `only_first` truncation cuts both sides, not fails.

Uses the pinned tokenizers only (no model weights); skipped when they are not in the local cache.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from factagent_bench.agents.tools import NLI_MODEL, NLI_REVISION, is_truncation_error
from factagent_bench.agents.verifier import BatchedNLIFactCheckTool
from factagent_bench.config import load_config
from factagent_bench.metrics.factcc import FactCC

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARTICLE = "The council met on Monday to discuss the budget. " * 80
SHORT = "The council met on Monday."
LONG = "The council discussed the budget again. " * 120


def _tokenizer(loader, name: str, revision: str):
    try:
        return loader.from_pretrained(name, revision=revision, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")


@pytest.fixture(scope="module")
def factcc() -> FactCC:
    from transformers import BertTokenizer

    cfg = load_config(CONFIGS / "base.yaml", ["run.owner=sameer"]).metrics.factcc
    metric = FactCC.__new__(FactCC)
    metric._cfg = SimpleNamespace(max_input_tokens=cfg.max_input_tokens)
    metric._tokenizer = _tokenizer(BertTokenizer, cfg.model, cfg.revision)
    return metric


@pytest.fixture(scope="module")
def nli() -> BatchedNLIFactCheckTool:
    from transformers import AutoTokenizer

    tool = BatchedNLIFactCheckTool.__new__(BatchedNLIFactCheckTool)
    tool._tokenizer = _tokenizer(AutoTokenizer, NLI_MODEL, NLI_REVISION)
    return tool


def test_factcc_long_summary_cuts_both_sides_and_leaves_other_pairs_alone(factcc) -> None:
    with pytest.raises(Exception) as raised:
        factcc._tokenizer(ARTICLE, LONG, truncation="only_first", max_length=512)
    assert is_truncation_error(raised.value)

    mixed = factcc._encode([ARTICLE, ARTICLE], [SHORT, LONG])
    alone = factcc._encode([ARTICLE], [SHORT])
    assert mixed["input_ids"].shape == (2, factcc._cfg.max_input_tokens)
    for key in alone:
        assert (mixed[key][0] == alone[key][0]).all()


def test_nli_long_fact_cuts_both_sides(nli) -> None:
    premises = ["The council met on Monday.", ARTICLE]
    tokens = nli._encode(premises, LONG)
    assert tokens["input_ids"].shape[0] == 2
    assert tokens["input_ids"].shape[1] <= 512
    short = nli._encode(premises, SHORT)
    expected = nli._tokenizer(
        premises,
        [SHORT] * 2,
        padding=True,
        truncation="only_first",
        max_length=512,
        return_tensors="pt",
    )
    assert (short["input_ids"] == expected["input_ids"]).all()
