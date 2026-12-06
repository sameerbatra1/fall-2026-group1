"""The T6 editor's Python kernel, run inside the sandbox (D-200).

This file is executed on its own, under bubblewrap, by ``sandbox.PythonKernel``. It must import
nothing from this package: the sandbox mounts only this file, the Python environment (with the
project's own entries masked), the base weights and the run's working folder.

Protocol: one JSON request per line on stdin, one JSON reply per line on the original stdout.
The editor's code runs with ``sys.stdout`` and ``sys.stderr`` captured, and file descriptors 1 and
2 point at ``/dev/null``, so nothing the code prints, nor any process it starts, can write into
the protocol stream.

Requests:
    ``{"op": "run", "code": str, "timeout_s": float}`` runs code in the persistent namespace.
    ``{"op": "save", "path": str}`` writes ``W`` to a safetensors file after checking it still
    has the base's tensor names, shapes and dtypes, and only finite values.

Usage: ``python -I kernel_worker.py <base weights file> <saved state file>``. The kernel starts
from the saved state when that file exists, else from the base weights.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import sys
import traceback
from types import FrameType
from typing import IO, Any


def _reply(stream: IO[str], payload: dict[str, Any]) -> None:
    """Write one JSON reply line to the protocol stream."""
    stream.write(json.dumps(payload) + "\n")
    stream.flush()


def _on_alarm(signum: int, frame: FrameType | None) -> None:
    """Interrupt a code run that has exceeded its time limit."""
    raise TimeoutError("the code run exceeded its time limit and was interrupted")


def _check_weights(weights: Any, base_handle: Any, torch: Any) -> str | None:
    """Why ``weights`` cannot be served, or None when it can."""
    if not isinstance(weights, dict):
        return "W is no longer a dict of tensors"
    names = set(base_handle.keys())
    if set(weights) != names:
        missing = sorted(names - set(weights))[:5]
        extra = sorted(set(weights) - names)[:5]
        return f"W's tensor names differ from the base's (missing {missing}, extra {extra})"
    for name in sorted(names):
        tensor = weights[name]
        reference = base_handle.get_slice(name)
        if not isinstance(tensor, torch.Tensor):
            return f"W[{name!r}] is not a tensor"
        if list(tensor.shape) != list(reference.get_shape()):
            return (
                f"W[{name!r}] has shape {list(tensor.shape)}, the base has {reference.get_shape()}"
            )
        if str(tensor.dtype).removeprefix("torch.") != _dtype_name(reference.get_dtype()):
            return f"W[{name!r}] has dtype {tensor.dtype}, the base has {reference.get_dtype()}"
        if not bool(torch.isfinite(tensor).all()):
            return f"W[{name!r}] holds a non-finite value"
    return None


def _dtype_name(safetensors_dtype: str) -> str:
    """The torch dtype name that matches a safetensors dtype code."""
    names = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
    return names.get(safetensors_dtype, safetensors_dtype.lower())


def main() -> None:
    """Serve run and save requests until stdin closes."""
    base_path, state_path = sys.argv[1], sys.argv[2]
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    torch.set_grad_enabled(False)
    restored = os.path.exists(state_path)
    weights = load_file(state_path if restored else base_path)
    base_handle = safe_open(base_path, framework="pt")

    def base(name: str) -> Any:
        """A fresh copy of one tensor of the unedited model, read from the read-only base file."""
        return base_handle.get_tensor(name)

    namespace = {"__name__": "__kernel__", "W": weights, "base": base, "torch": torch}
    signal.signal(signal.SIGALRM, _on_alarm)
    _reply(protocol, {"ready": True, "restored": restored})

    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "run":
            buffer = io.StringIO()
            ok = True
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                signal.setitimer(signal.ITIMER_REAL, float(request["timeout_s"]))
                try:
                    exec(compile(request["code"], "<cell>", "exec"), namespace)
                except BaseException:  # the editor's code may raise anything, SystemExit too
                    ok = False
                    traceback.print_exc(file=buffer)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            _reply(protocol, {"ok": ok, "output": buffer.getvalue()})
        elif request["op"] == "save":
            current = namespace.get("W")
            problem = _check_weights(current, base_handle, torch)
            if problem is None:
                os.makedirs(os.path.dirname(request["path"]), exist_ok=True)
                save_file({k: v.contiguous() for k, v in current.items()}, request["path"])
            _reply(protocol, {"ok": problem is None, "error": problem})
        else:
            _reply(protocol, {"ok": False, "error": f"unknown op {request['op']!r}"})


if __name__ == "__main__":
    main()
