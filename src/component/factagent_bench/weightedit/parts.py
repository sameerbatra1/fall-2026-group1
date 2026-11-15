"""Split a finished T6 edit into parts and build checkpoints with only some parts (D-209).

A T6 edit is a set of changed weights. To trace its gain, each part (for p10: the three layer-15
neurons that force the opening "The article discusses", and the "." and "," rows) is applied to
the base on its own, and each checkpoint is evaluated like any T6 checkpoint:

    python3 src/build_weight_parts.py --config src/configs/weightedit/parts_p10_xsum.yaml \
        --set run.owner=sameer

Nothing is generated or scored here. Before writing, the parts are checked against the edit:
together they must cover every weight the edit changed, each weight in exactly one part, and
applying all of them must rebuild the edit bit for bit. The base and the edit must have the hashes
the editing run recorded. Each variant is written to ``<edit folder>/parts/<variant>/`` (outside
the repository, D-053); ``results/<run_id>/`` records, per variant, its folder, the SHA-256 of its
weights and how many weights differ from the base, which the evaluation runs' manifests repeat.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

from ..config import ConfigError, ExperimentConfig, WeightPartsConfig, WeightSelection, load_config
from ..logging_utils import configure_logging, get_logger
from ..run import RunDirectory
from ..serving import ModelRegistryError, load_model_registry, select_backbone
from .edits import WEIGHTS_FILE, WeightEditError, base_snapshot, sha256_file

__all__ = ["PARTS_DIR", "WeightParts", "main", "selection_mask"]

logger = get_logger(__name__)

#: The folder, inside an edit's folder, that holds the part checkpoints.
PARTS_DIR = "parts"


def selection_mask(selection: WeightSelection, shape: tuple[int, ...]) -> Any:
    """The boolean mask of the weights a selection takes from a tensor of ``shape``.

    Args:
        selection: Rows or columns of one tensor.
        shape: The tensor's shape.

    Returns:
        A ``torch.bool`` tensor of ``shape``.

    Raises:
        WeightEditError: If the selection does not fit the tensor.
    """
    import torch

    mask = torch.zeros(shape, dtype=torch.bool)
    indices = selection.rows or selection.cols
    axis = 0 if selection.rows else 1
    if axis >= len(shape) or max(indices) >= shape[axis]:
        raise WeightEditError(
            f"{selection.tensor} {list(shape)} has no {'row' if axis == 0 else 'column'} "
            f"{max(indices)}"
        )
    if axis == 0:
        mask[list(indices)] = True
    else:
        mask[:, list(indices)] = True
    return mask


class WeightParts:
    """Build the checkpoints a ``weight_parts`` config names.

    Args:
        cfg: A config with a ``weight_parts`` section; its ``run``, ``logging`` and ``serving``
            sections are used.
        repo_root: Repository root; ``results/`` and the model registry resolve against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.weight_parts is None:
            raise ConfigError("the config has no weight_parts section")
        self._cfg = cfg
        self._parts: WeightPartsConfig = cfg.weight_parts
        self._repo_root = repo_root

    def run(self) -> Path:
        """Check the parts against the edit, write every variant, and write the run directory.

        Returns:
            The run directory.

        Raises:
            WeightEditError: If the editing run did not succeed or is dirty, a hash differs from
                the one recorded, a variant folder already exists, or the parts do not split the
                edit exactly.
        """
        source = self._repo_root / self._cfg.run.output_root / self._parts.edit_run
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
        if summary.get("status") != "success":
            raise WeightEditError(f"{self._parts.edit_run} did not finish with status success")
        if manifest.get("git", {}).get("dirty") is not False:
            raise WeightEditError(f"{self._parts.edit_run} is not from a clean tree")
        edit_dir = Path(manifest["edit_dir"]).expanduser()
        final = edit_dir / "final"
        base = (self._base_folder(manifest["backbone"]["name"]) / WEIGHTS_FILE).resolve()
        for path, recorded in (
            (base, manifest["base_weights_sha256"]),
            (final / WEIGHTS_FILE, summary["final_weights_sha256"]),
        ):
            if sha256_file(path) != recorded:
                raise WeightEditError(
                    f"{path} does not have the hash {self._parts.edit_run} recorded"
                )
        targets = {v.name: edit_dir / PARTS_DIR / v.name for v in self._parts.variants}
        existing = sorted(str(path) for path in targets.values() if path.exists())
        if existing:
            raise WeightEditError(f"part checkpoints already exist, not overwritten: {existing}")

        cfg = dataclasses.replace(self._cfg, data=None, topology=None)
        extra = {"edit_run": self._parts.edit_run, "edit_dir": str(edit_dir)}
        with RunDirectory(cfg, self._repo_root, manifest_extra=extra) as run:
            changed, masks = self._split(base, final / WEIGHTS_FILE)
            variants = {}
            for variant in self._parts.variants:
                record = self._write(variant.name, variant.parts, base, final, masks, targets)
                variants[variant.name] = record
                run.metrics.write(
                    {"variant": variant.name, "parts": "+".join(variant.parts)}
                    | {k: record[k] for k in ("weights_changed", "sha256", "path")}
                )
            run.add_summary(
                edit_weights_changed=changed,
                part_weights_changed={
                    name: int(sum(int(m.sum()) for m in by_tensor.values()))
                    for name, by_tensor in masks.items()
                },
                variants=variants,
            )
        return run.path

    def _base_folder(self, backbone: str) -> Path:
        """The base's local snapshot folder. Tests substitute a tiny one."""
        registry = load_model_registry(self._repo_root / self._cfg.serving.model_registry)
        return base_snapshot(select_backbone(registry, backbone))

    def _split(self, base: Path, final: Path) -> tuple[int, dict[str, dict[str, Any]]]:
        """Each part's changed weights, per tensor, after checking the parts split the edit.

        Returns:
            The number of weights the edit changed, and per part and tensor the mask of the
            changed weights the part holds.
        """
        import torch
        from safetensors import safe_open

        masks: dict[str, dict[str, Any]] = {part.name: {} for part in self._parts.parts}
        selections: dict[str, list[tuple[str, WeightSelection]]] = {}
        for part in self._parts.parts:
            for selection in part.select:
                selections.setdefault(selection.tensor, []).append((part.name, selection))
        changed = 0
        with (
            safe_open(str(base), framework="pt") as before,
            safe_open(str(final), framework="pt") as after,
        ):
            if set(before.keys()) != set(after.keys()):
                raise WeightEditError("the edit and the base hold different tensors")
            unknown = sorted(set(selections) - set(before.keys()))
            if unknown:
                raise WeightEditError(f"weight_parts selects tensors the model lacks: {unknown}")
            for name in sorted(before.keys()):
                a, b = before.get_tensor(name), after.get_tensor(name)
                differs = torch.ne(a, b)
                n = int(differs.sum())
                changed += n
                if name not in selections:
                    if n:
                        raise WeightEditError(f"{n} changed weights of {name} are in no part")
                    continue
                if not n:
                    raise WeightEditError(f"weight_parts selects {name}, which the edit left as is")
                covered = torch.zeros_like(differs)
                for part, selection in selections[name]:
                    mask = selection_mask(selection, tuple(a.shape))
                    if bool((covered & mask).any()):
                        raise WeightEditError(f"two selections of {name} overlap")
                    covered |= mask
                    held = differs & mask
                    masks[part][name] = held | masks[part].get(name, torch.zeros_like(held))
                missing = int((differs & ~covered).sum())
                if missing:
                    raise WeightEditError(f"{missing} changed weights of {name} are in no part")
        logger.info("the parts split all %d changed weights of the edit", changed)
        return changed, masks

    def _write(
        self,
        variant: str,
        parts: tuple[str, ...],
        base: Path,
        final: Path,
        masks: dict[str, dict[str, Any]],
        targets: dict[str, Path],
    ) -> dict[str, Any]:
        """Write one variant's checkpoint: the base, with the named parts' weights from the edit."""
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        tensors: dict[str, Any] = {}
        changed = 0
        with (
            safe_open(str(base), framework="pt") as before,
            safe_open(str(final / WEIGHTS_FILE), framework="pt") as after,
        ):
            metadata = before.metadata()
            names = before.keys()
            for name in names:
                tensor = before.get_tensor(name)
                take = [masks[p][name] for p in parts if name in masks[p]]
                if take:
                    mask = torch.stack(take).any(0)
                    tensor = torch.where(mask, after.get_tensor(name), tensor)
                    changed += int(mask.sum())
                tensors[name] = tensor.contiguous()
        target = targets[variant]
        target.mkdir(parents=True)
        for path in sorted(final.iterdir()):
            if path.name != WEIGHTS_FILE and path.is_file():
                shutil.copyfile(path, target / path.name)
        save_file(tensors, str(target / WEIGHTS_FILE), metadata=metadata)
        record = {
            "parts": list(parts),
            "path": str(target),
            "sha256": sha256_file(target / WEIGHTS_FILE),
            "weights_changed": changed,
        }
        logger.info("variant %s written to %s (%d weights from the edit)", variant, target, changed)
        return record


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: build the part checkpoints the config names.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Build checkpoints from parts of a T6 edit.")
    parser.add_argument("--config", required=True, help="a config with a weight_parts section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        path = WeightParts(cfg, repo_root).run()
    except (ConfigError, ModelRegistryError, OSError, WeightEditError) as exc:
        logger.error("the part checkpoints were not built: %s", exc)
        return 1
    logger.info("part checkpoints recorded in %s", path)
    return 0
