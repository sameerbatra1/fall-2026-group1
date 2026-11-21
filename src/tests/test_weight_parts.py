"""Part checkpoints of a T6 edit (D-209): config checks, the split checks, and a full build."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from factagent_bench.config import (
    ConfigError,
    ExperimentConfig,
    RunConfig,
    WeightPart,
    WeightPartsConfig,
    WeightSelection,
    WeightVariant,
    load_config,
)
from factagent_bench.weightedit.edits import WeightEditError, sha256_file
from factagent_bench.weightedit.parts import WeightParts, selection_mask
from safetensors.torch import load_file, save_file

EDIT_RUN = "edit_run_seed0"


def _sel(tensor, rows=(), cols=()):
    return WeightSelection(tensor, tuple(rows), tuple(cols))


NEURON = WeightPart("neuron", (_sel("w_in", rows=[0]), _sel("w_out", cols=[0])))
PUNCT = WeightPart("punct", (_sel("emb", rows=[1]),))


def _parts(parts=(NEURON, PUNCT), variants=None):
    variants = variants or (
        WeightVariant("only_neuron", ("neuron",)),
        WeightVariant("only_punct", ("punct",)),
    )
    return WeightPartsConfig(EDIT_RUN, tuple(parts), tuple(variants))


class TestConfig:
    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: _sel("emb"), "not both"),
            (lambda: _sel("emb", rows=[0], cols=[0]), "not both"),
            (lambda: _sel("emb", rows=[1, 1]), "unique integers"),
            (lambda: _sel("emb", rows=[-1]), "unique integers"),
            (lambda: WeightPart("Neuron 1", (PUNCT.select[0],)), "a-z, 0-9"),
            (lambda: WeightPart("neuron", ()), "selects no weights"),
            (lambda: WeightVariant("v", ()), "distinct parts"),
            (lambda: _parts(parts=(NEURON, NEURON)), "named uniquely"),
            (lambda: _parts(variants=(WeightVariant("v", ("other",)),)), "names \\['other'\\]"),
            (lambda: _parts(variants=(WeightVariant("v", ("neuron", "punct")),)), "every part"),
        ],
    )
    def test_bad_values_are_refused(self, make, match):
        with pytest.raises(ConfigError, match=match):
            make()

    def test_shipped_yaml_splits_the_p10_edit_into_its_two_parts(self):
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(
            root / "src/configs/weightedit/parts_p10_xsum.yaml", ["run.owner=sameer"]
        ).weight_parts
        assert (root / "results" / cfg.edit_run).is_dir()
        assert [p.name for p in cfg.parts] == ["opening_neurons", "punctuation"]
        neurons = {s.tensor: s.rows or s.cols for s in cfg.parts[0].select}
        assert set(neurons.values()) == {(635, 3610, 3814)}
        assert cfg.parts[1].select == (_sel("model.embed_tokens.weight", rows=[11, 13]),)
        assert [(v.name, v.parts) for v in cfg.variants] == [
            ("only_opening_neurons", ("opening_neurons",)),
            ("only_punctuation", ("punctuation",)),
        ]


class TestSelectionMask:
    def test_rows_and_columns_are_masked(self):
        assert selection_mask(_sel("t", rows=[1]), (3, 2)).tolist() == [
            [False, False],
            [True, True],
            [False, False],
        ]
        assert selection_mask(_sel("t", cols=[0]), (2, 2)).tolist() == [[True, False]] * 2

    def test_an_index_outside_the_tensor_is_refused(self):
        with pytest.raises(WeightEditError, match="no row 3"):
            selection_mask(_sel("t", rows=[3]), (3, 2))
        with pytest.raises(WeightEditError, match="no column"):
            selection_mask(_sel("t", cols=[0]), (3,))


# --- a full build over a tiny edit ----------------------------------------------------------------


def _tiny_base():
    torch.manual_seed(0)
    return {
        "emb": torch.randn(4, 3),
        "w_in": torch.randn(3, 4),
        "w_out": torch.randn(4, 3),
        "norm": torch.ones(3),
    }


def _tiny_edit(base):
    final = {k: v.clone() for k, v in base.items()}
    final["emb"][1] *= 1.35
    final["w_in"][0] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    final["w_out"][:, 0] = torch.tensor([5.0, 6.0, 7.0, 8.0])
    return final


class TinyParts(WeightParts):
    def __init__(self, cfg, repo_root, base_folder):
        super().__init__(cfg, repo_root)
        self._base = base_folder

    def _base_folder(self, backbone):
        assert backbone == "tiny"
        return self._base


@pytest.fixture
def edit(tmp_path):
    base_dir, final_dir = tmp_path / "base", tmp_path / "edits" / EDIT_RUN / "final"
    base_dir.mkdir()
    final_dir.mkdir(parents=True)
    base = _tiny_base()
    save_file(base, str(base_dir / "model.safetensors"), metadata={"format": "pt"})
    save_file(_tiny_edit(base), str(final_dir / "model.safetensors"), metadata={"format": "pt"})
    (final_dir / "config.json").write_text("{}")
    run = tmp_path / "results" / EDIT_RUN
    run.mkdir(parents=True)
    _record(run, tmp_path, dirty=False)
    return tmp_path


def _record(run, root, dirty, base_sha=None):
    manifest = {
        "git": {"sha": "abc", "dirty": dirty},
        "edit_dir": str(root / "edits" / EDIT_RUN),
        "base_weights_sha256": base_sha or sha256_file(root / "base" / "model.safetensors"),
        "backbone": {"name": "tiny"},
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    final_sha = sha256_file(root / "edits" / EDIT_RUN / "final" / "model.safetensors")
    summary = {"status": "success", "final_weights_sha256": final_sha}
    (run / "summary.json").write_text(json.dumps(summary))


def _build(root, parts=None):
    cfg = ExperimentConfig(
        name="parts_unittest", run=RunConfig(owner="sameer"), weight_parts=parts or _parts()
    )
    return TinyParts(cfg, root, root / "base").run()


class TestBuild:
    def test_each_variant_takes_only_its_parts_from_the_edit(self, edit):
        path = _build(edit)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["status"] == "success"
        assert summary["edit_weights_changed"] == 3 + 4 + 4
        assert summary["part_weights_changed"] == {"neuron": 8, "punct": 3}
        base = load_file(str(edit / "base" / "model.safetensors"))
        final = load_file(str(edit / "edits" / EDIT_RUN / "final" / "model.safetensors"))
        parts = edit / "edits" / EDIT_RUN / "parts"
        neuron = load_file(str(parts / "only_neuron" / "model.safetensors"))
        punct = load_file(str(parts / "only_punct" / "model.safetensors"))
        for name in ("w_in", "w_out"):
            assert torch.equal(neuron[name], final[name])
            assert torch.equal(punct[name], base[name])
        assert torch.equal(neuron["emb"], base["emb"]) and torch.equal(punct["emb"], final["emb"])
        assert torch.equal(neuron["norm"], base["norm"])
        assert (parts / "only_neuron" / "config.json").read_text() == "{}"
        record = summary["variants"]["only_punct"]
        assert record["weights_changed"] == 3
        assert record["sha256"] == sha256_file(parts / "only_punct" / "model.safetensors")
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert [(r["variant"], r["parts"]) for r in rows] == [
            ("only_neuron", "neuron"),
            ("only_punct", "punct"),
        ]
        assert json.loads((path / "manifest.json").read_text())["edit_run"] == EDIT_RUN

    @pytest.mark.parametrize(
        "punct, match",
        [
            # Row 1 of emb changed, but the part takes row 0.
            (WeightPart("punct", (_sel("emb", rows=[0]),)), "in no part"),
            (WeightPart("punct", (_sel("emb", rows=[1]), _sel("emb", cols=[0]))), "overlap"),
            (WeightPart("punct", (_sel("emb", rows=[1]), _sel("norm", rows=[0]))), "left as is"),
            (WeightPart("punct", (_sel("emb", rows=[1]), _sel("bias", rows=[0]))), "lacks"),
        ],
    )
    def test_parts_that_do_not_split_the_edit_exactly_are_refused(self, edit, punct, match):
        with pytest.raises(WeightEditError, match=match):
            _build(edit, _parts(parts=(NEURON, punct)))
        assert not (edit / "edits" / EDIT_RUN / "parts").exists()

    def test_a_dirty_edit_run_is_refused(self, edit):
        _record(edit / "results" / EDIT_RUN, edit, dirty=True)
        with pytest.raises(WeightEditError, match="clean tree"):
            _build(edit)

    def test_a_base_other_than_the_one_edited_is_refused(self, edit):
        _record(edit / "results" / EDIT_RUN, edit, dirty=False, base_sha="0" * 64)
        with pytest.raises(WeightEditError, match="does not have the hash"):
            _build(edit)

    def test_existing_part_checkpoints_are_never_overwritten(self, edit):
        (edit / "edits" / EDIT_RUN / "parts" / "only_punct").mkdir(parents=True)
        with pytest.raises(WeightEditError, match="already exist"):
            _build(edit)
