"""The T6 editor's Python kernel: a persistent process inside a bubblewrap sandbox (D-200).

The sandbox has no network, a cleared environment, no GPU and an address-space cap. It sees the
system's ``/usr`` read-only, the Python environment read-only at ``/opt/venv`` without the entries
``weightedit.hidden_packages`` names, the base weights read-only, the kernel worker, and
the run's working folder read-write at ``/work``. The repository, ``/home``, ``results/``, the
adapter cache and the HuggingFace cache are not mounted, so the editor cannot read anything the
project has built or measured.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from ..logging_utils import get_logger

__all__ = [
    "KernelError",
    "KernelReply",
    "KernelSandbox",
    "PythonKernel",
    "SANDBOX_BASE_WEIGHTS",
    "SANDBOX_STATE_FILE",
    "SANDBOX_WORK",
]

logger = get_logger(__name__)

#: Where the sandbox shows the run's working folder, the base weights and the Python environment.
#: The editor's prompt names these paths; they say nothing about the host.
SANDBOX_WORK = "/work"
SANDBOX_BASE_WEIGHTS = "/opt/model/model.safetensors"
SANDBOX_STATE_FILE = "/work/state/model.safetensors"
_SANDBOX_VENV = "/opt/venv"
_SANDBOX_WORKER = "/opt/kernel/worker.py"
_WORKER = Path(__file__).with_name("kernel_worker.py")


class KernelError(RuntimeError):
    """Raised when the kernel cannot start, or the sandbox is unavailable."""


@dataclass(frozen=True, slots=True)
class KernelReply:
    """One request's outcome.

    Attributes:
        ok: Whether the code ran without raising, or the save succeeded.
        output: What the code printed, with any traceback; or why a save failed.
        restarted: Whether the kernel had to be restarted, losing every variable but ``W``.
        restart_reason: Why it was restarted, or None.
    """

    ok: bool
    output: str
    restarted: bool = False
    restart_reason: str | None = None


class KernelSandbox:
    """Builds the bubblewrap command the kernel runs under.

    The environment is rebuilt inside the sandbox rather than mounted whole: only the
    interpreter, a ``pyvenv.cfg`` holding just the keys Python reads, and the ``site-packages``
    entries that are not hidden. A hidden entry is absent rather than empty, so not even its
    name can be listed, and the environment's scripts and the path it was created at are not
    visible.

    Args:
        base_weights: The unedited model's single safetensors file on the host.
        workdir: The run's working folder on the host; mounted read-write at ``/work``.
        support_dir: A folder on the host, outside ``workdir``, for the sandbox's own files.
        memory_gb: Address-space cap of the kernel process, in GiB.
        hidden_packages: Name prefixes of ``site-packages`` entries to leave out.
        venv: Root of the Python environment; the running interpreter's by default.
        site_packages: That environment's ``site-packages``; the running interpreter's by
            default.

    Raises:
        KernelError: If the interpreter is not running from a virtual environment, or the
            site-packages folder is not inside it.
    """

    def __init__(
        self,
        base_weights: Path,
        workdir: Path,
        support_dir: Path,
        memory_gb: int,
        hidden_packages: tuple[str, ...],
        venv: Path | None = None,
        site_packages: Path | None = None,
    ) -> None:
        if venv is None and sys.prefix == sys.base_prefix:
            raise KernelError("the kernel needs the project's virtual environment; none is active")
        self._venv = (venv or Path(sys.prefix)).resolve()
        self._site = (site_packages or Path(sysconfig.get_paths()["purelib"])).resolve()
        if not self._site.is_relative_to(self._venv):
            raise KernelError(f"{self._site} is not inside the environment {self._venv}")
        self._python = (self._venv / "bin" / "python").resolve()
        self._base = base_weights.resolve()
        self._workdir = workdir.resolve()
        self._support = support_dir.resolve()
        self._memory_bytes = memory_gb * 1024**3
        self._hidden = tuple(prefix.lower() for prefix in hidden_packages)

    def hidden_entries(self) -> list[str]:
        """The ``site-packages`` entries left out, sorted; recorded in the manifest."""
        return sorted(
            entry.name
            for entry in self._site.iterdir()
            if entry.name.lower().startswith(self._hidden)
        )

    def prepare(self) -> None:
        """Write the sandbox's ``pyvenv.cfg``: only the keys Python needs, no host path."""
        keys = ("home", "include-system-site-packages", "version")
        kept = [
            line
            for line in (self._venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
            if line.split("=", 1)[0].strip() in keys
        ]
        self._support.mkdir(parents=True, exist_ok=True)
        (self._support / "pyvenv.cfg").write_text("\n".join(kept) + "\n", encoding="utf-8")

    def command(self) -> list[str]:
        """The full command: an address-space cap, then bubblewrap, then the worker."""
        inside_site = f"{_SANDBOX_VENV}/{self._site.relative_to(self._venv)}"
        hidden = set(self.hidden_entries())
        environment = [
            "--ro-bind",
            str(self._python),
            f"{_SANDBOX_VENV}/bin/python",
            "--ro-bind",
            str(self._support / "pyvenv.cfg"),
            f"{_SANDBOX_VENV}/pyvenv.cfg",
            "--tmpfs",
            inside_site,
        ]
        for entry in sorted(self._site.iterdir()):
            if entry.name not in hidden:
                environment += ["--ro-bind", str(entry), f"{inside_site}/{entry.name}"]
        return [
            "prlimit",
            f"--as={self._memory_bytes}",
            "--",
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            SANDBOX_WORK,
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "",
            "--hostname",
            "sandbox",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--symlink",
            "usr/bin",
            "/bin",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            *environment,
            "--ro-bind",
            str(self._base),
            SANDBOX_BASE_WEIGHTS,
            "--ro-bind",
            str(_WORKER),
            _SANDBOX_WORKER,
            "--bind",
            str(self._workdir),
            SANDBOX_WORK,
            "--chdir",
            SANDBOX_WORK,
            f"{_SANDBOX_VENV}/bin/python",
            "-I",
            _SANDBOX_WORKER,
            SANDBOX_BASE_WEIGHTS,
            SANDBOX_STATE_FILE,
        ]


class PythonKernel:
    """A persistent Python process over the weights, restarted when it dies or hangs.

    ``W`` survives a restart only as far as the last save: a restarted kernel loads the saved
    state file if there is one, else the base weights.

    Args:
        sandbox: Builds the command the kernel runs under.
        timeout_s: Seconds one code run may take; the worker interrupts it then.
    """

    #: Seconds a reply may lag the worker's own interruption before the kernel is killed and
    #: restarted. Affects only how long a stuck kernel is waited on, not results.
    kill_grace_s: ClassVar[float] = 30.0
    #: Seconds allowed for the kernel to import torch and load the weights, and for one save
    #: (checking and writing every tensor). Affects only how long the kernel is waited on.
    startup_timeout_s: ClassVar[float] = 600.0

    def __init__(self, sandbox: KernelSandbox, timeout_s: float) -> None:
        self._sandbox = sandbox
        self._timeout_s = timeout_s
        self._process: subprocess.Popen[str] | None = None
        self.restarts = 0

    def start(self) -> bool:
        """Start the kernel.

        Returns:
            Whether it restored ``W`` from a saved state file rather than the base weights.

        Raises:
            KernelError: If the kernel does not report ready.
        """
        self._sandbox.prepare()
        self._process = subprocess.Popen(
            self._sandbox.command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        ready = self._read(self.startup_timeout_s)
        if ready is None or not ready.get("ready"):
            stderr = self._drain_stderr()
            self.stop()
            raise KernelError(f"the kernel did not start: {stderr[-2000:]}")
        return bool(ready.get("restored"))

    def run(self, code: str) -> KernelReply:
        """Run code in the persistent namespace.

        Args:
            code: Python source written by the editor.

        Returns:
            Its output; when the kernel died or hung, the kernel is restarted and the reply says
            so.
        """
        payload = {"op": "run", "code": code, "timeout_s": self._timeout_s}
        return self._request(payload, self._timeout_s + self.kill_grace_s)

    def save(self, sandbox_path: str) -> KernelReply:
        """Write ``W`` to a safetensors file, as the sandbox sees the path.

        Args:
            sandbox_path: Destination inside ``/work``.

        Returns:
            Whether it was written; if not, why.
        """
        return self._request({"op": "save", "path": sandbox_path}, self.startup_timeout_s)

    def stop(self) -> None:
        """Stop the kernel. Safe to call more than once."""
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                logger.debug("kernel process group already gone")
        process.wait()

    def _request(self, payload: dict[str, Any], wait_s: float) -> KernelReply:
        if self._process is None or self._process.poll() is not None:
            return self._restart("the kernel was not running", payload, wait_s)
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps(payload) + "\n")
            self._process.stdin.flush()
        except OSError:
            return self._restart("the kernel had stopped", payload, wait_s)
        reply = self._read(wait_s)
        if reply is None:
            code = self._process.poll()
            reason = (
                f"the kernel stopped (exit code {code})"
                if code is not None
                else "the request did not return within its time limit"
            )
            return self._restart(reason, None, wait_s)
        output = reply.get("output") or reply.get("error") or ""
        return KernelReply(ok=bool(reply.get("ok")), output=output)

    def _restart(self, reason: str, retry: dict[str, Any] | None, wait_s: float) -> KernelReply:
        """Restart the kernel; re-send ``retry`` once if the request never reached it."""
        logger.warning("restarting the kernel: %s", reason)
        self.stop()
        self.restarts += 1
        self.start()
        if retry is not None:
            reply = self._request(retry, wait_s)
            return KernelReply(reply.ok, reply.output, True, reason)
        return KernelReply(False, "", True, reason)

    def _read(self, timeout_s: float) -> dict[str, Any] | None:
        """One reply line, or None if none arrives in time or the stream closes."""
        process = self._process
        if process is None or process.stdout is None:
            return None
        result: list[str] = []
        reader = threading.Thread(target=lambda: result.append(process.stdout.readline()))
        reader.daemon = True
        reader.start()
        reader.join(timeout_s)
        if reader.is_alive() or not result or not result[0]:
            return None
        return json.loads(result[0])

    def _drain_stderr(self) -> str:
        process = self._process
        if process is None or process.stderr is None:
            return ""
        if process.poll() is None:
            return ""
        return process.stderr.read()
