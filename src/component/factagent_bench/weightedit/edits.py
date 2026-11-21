"""A T6 run's folder outside the repository: working files, checkpoints and the final edit (D-200).

Weights never go into the committed ``results/`` (D-053). Each run owns
``<weightedit.edit_root>/<run_id>/``:

=====================  ==================================================================
``work/``              the kernel's ``/work``: the editor's notes, forward-pass outputs and
                       ``state/model.safetensors``, the weights saved at each forward pass
``current/``           a servable checkpoint of the last saved weights, rebuilt every pass
``final/``             the servable checkpoint T6 is evaluated with
``edit.safetensors``   only the tensors the edit changed, at their edited values
=====================  ==================================================================
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..logging_utils import get_logger
from ..serving import BackboneSpec

__all__ = [
    "WEIGHTS_FILE",
    "EditStats",
    "EditWorkspace",
    "WeightEditError",
    "base_snapshot",
    "model_card",
    "sha256_file",
]

logger = get_logger(__name__)

#: The single weights file of a servable checkpoint; T6 handles unsharded backbones only.
WEIGHTS_FILE = "model.safetensors"
#: A sharded checkpoint's index; its presence means the backbone is not supported.
_SHARD_INDEX = "model.safetensors.index.json"


class WeightEditError(RuntimeError):
    """Raised for a backbone T6 cannot edit, or weights that cannot be served."""


def base_snapshot(backbone: BackboneSpec) -> Path:
    """The local snapshot folder of a backbone at its pinned revision, without downloading.

    Args:
        backbone: The registry row.

    Returns:
        The folder holding the backbone's ``model.safetensors``, config and tokenizer files.

    Raises:
        WeightEditError: If the weights are not in the local HuggingFace cache, or are sharded.
    """
    from transformers.utils import cached_file

    try:
        weights = cached_file(
            backbone.hf_path,
            WEIGHTS_FILE,
            revision=backbone.hf_revision,
            local_files_only=True,
        )
    except OSError as exc:
        raise WeightEditError(
            f"{backbone.hf_path} @ {backbone.hf_revision} has no single {WEIGHTS_FILE} in the "
            "local cache; T6 edits unsharded backbones that are already downloaded"
        ) from exc
    folder = Path(weights).parent
    if (folder / _SHARD_INDEX).exists():
        raise WeightEditError(f"{backbone.hf_path} is sharded; T6 edits one weights file only")
    return folder


@dataclass(frozen=True, slots=True)
class EditStats:
    """How much an edit changed.

    Attributes:
        weights_changed: Individual weights whose value differs from the base.
        weights_total: Weights in the model.
        tensors_changed: Names of the tensors holding at least one changed weight.
    """

    weights_changed: int
    weights_total: int
    tensors_changed: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """The stats as ``summary.json`` records them."""
        return {
            "weights_changed": self.weights_changed,
            "weights_total": self.weights_total,
            "share_changed": self.weights_changed / self.weights_total,
            "tensors_changed": list(self.tensors_changed),
        }


class EditWorkspace:
    """One run's folder under ``edit_root``.

    Args:
        root: ``<edit_root>/<run_id>``; ``~`` already expanded.
        snapshot: The base's snapshot folder, from :func:`base_snapshot`.
    """

    def __init__(self, root: Path, snapshot: Path) -> None:
        self.root = root
        self.snapshot = snapshot
        self.work = root / "work"
        self.state_file = self.work / "state" / WEIGHTS_FILE
        self.current = root / "current"
        self.final = root / "final"
        self.edit_file = root / "edit.safetensors"

    @property
    def base_weights(self) -> Path:
        """The unedited weights file."""
        return (self.snapshot / WEIGHTS_FILE).resolve()

    def create(self) -> None:
        """Create the run's folder; it must not exist, so no run overwrites another's edit.

        Raises:
            FileExistsError: If the folder already exists.
        """
        self.root.mkdir(parents=True, exist_ok=False)
        self.work.mkdir()
        (self.work / "state").mkdir()

    def refresh_current(self) -> Path:
        """Point ``current/`` at the last saved weights, for a forward pass to serve.

        Returns:
            The checkpoint folder.

        Raises:
            WeightEditError: If no weights have been saved yet.
        """
        if not self.state_file.is_file():
            raise WeightEditError("no saved weights to serve")
        self._write_checkpoint(self.current, link=True)
        return self.current

    def finalize(self) -> Path:
        """Copy the last saved weights, or the base when none were saved, into ``final/``.

        Returns:
            The checkpoint folder T6 is evaluated with.
        """
        self._write_checkpoint(self.final, link=False)
        return self.final

    def edit_stats(self) -> EditStats:
        """Compare ``final/`` with the base, and write the changed tensors to ``edit.safetensors``.

        Returns:
            How much the edit changed.
        """
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        changed_tensors: dict[str, Any] = {}
        changed = total = 0
        with (
            safe_open(str(self.base_weights), framework="pt") as base,
            safe_open(str(self.final / WEIGHTS_FILE), framework="pt") as edited,
        ):
            for name in sorted(base.keys()):
                before, after = base.get_tensor(name), edited.get_tensor(name)
                total += before.numel()
                differs = int(torch.ne(before, after).sum())
                if differs:
                    changed += differs
                    changed_tensors[name] = after.contiguous()
        save_file(changed_tensors, str(self.edit_file))
        return EditStats(changed, total, tuple(sorted(changed_tensors)))

    def _write_checkpoint(self, target: Path, *, link: bool) -> None:
        """Every base file but the weights, copied; the weights linked or copied."""
        if target.exists():
            shutil.rmtree(target)
        target.mkdir()
        for path in sorted(self.snapshot.iterdir()):
            if path.name != WEIGHTS_FILE and path.is_file():
                shutil.copyfile(path.resolve(), target / path.name)
        source = self.state_file if self.state_file.is_file() else self.base_weights
        if link:
            (target / WEIGHTS_FILE).symlink_to(source.resolve())
        else:
            shutil.copyfile(source, target / WEIGHTS_FILE)
        logger.info("checkpoint %s written from %s", target, source)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file read in chunks.

    Args:
        path: The file.

    Returns:
        Its hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_card(snapshot: Path) -> dict[str, Any]:
    """The base's architecture as the editor is told it: its config and its tensors' shapes.

    Args:
        snapshot: The base's snapshot folder.

    Returns:
        ``config`` (the model's ``config.json``) and ``tensors`` (name to shape and dtype).
    """
    from safetensors import safe_open

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tensors: dict[str, dict[str, Any]] = {}
    with safe_open(str(snapshot / WEIGHTS_FILE), framework="pt") as handle:
        for name in sorted(handle.keys()):
            view = handle.get_slice(name)
            tensors[name] = {"shape": list(view.get_shape()), "dtype": view.get_dtype()}
    return {"config": config, "tensors": tensors}
