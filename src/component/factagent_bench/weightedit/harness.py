"""T6 weight editing: one run of the editor over a backbone's weights, written to results/ (D-200).

    python3 src/run_weightedit.py --config src/configs/weightedit/xsum_llama1b.yaml \\
        --backbone llama-3.2-1b-instruct --set run.owner=sameer --set run.seed=0

The dataset's training gate runs before anything else, so a Tier 3 or evaluation-only split is
refused before a model or the editor is reached (AGENTS.md §4.2): the practice articles are a
training split. Then the editor is given the model's architecture, the task and three tools
(``prompts.py``), and the loop runs until it submits, ends a turn without a tool call, or has
spent both budgets. ``metrics.csv`` holds one row per turn; ``trace.jsonl`` the whole
conversation; ``summary.json`` the cost, the edit's size, the final checkpoint and the leak check.
The weights themselves stay outside the repository (``edits.py``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from ..config import ExperimentConfig, LoggingConfig, load_config, to_dict
from ..datasets import DatasetAdapter
from ..env import load_env_file
from ..logging_utils import configure_logging, get_logger
from ..registry import DATASETS
from ..run import RunDirectory, make_run_id
from ..serving import BackboneSpec, load_model_registry, select_backbone
from ..types import Example
from .editor import USAGE_KEYS, EditorClient, EditorReply, usage_usd
from .edits import EditWorkspace, base_snapshot, model_card, sha256_file
from .forward import ForwardPass, RequestError
from .leaks import LeakCheck
from .prompts import PROMPTS, TOOLS, PromptSet
from .sandbox import (
    SANDBOX_BASE_WEIGHTS,
    SANDBOX_STATE_FILE,
    SANDBOX_WORK,
    KernelSandbox,
    PythonKernel,
)

__all__ = ["TURN_COLUMNS", "WeightEditRun", "WeightEditRunError", "main"]

logger = get_logger(__name__)

#: ``metrics.csv`` columns, one row per editor turn. Stable once a run has used them.
TURN_COLUMNS = (
    "turn",
    "conversation",
    "stop_reason",
    "tools",
    "python_runs_used",
    "forward_passes_used",
    *USAGE_KEYS,
    "editor_latency_s",
    "credential_wait_s",
    "tool_s",
    "gpu_s",
    "forward_items",
    "feedback_mean",
    "kernel_restarts",
    "editor_usd",
    "run_usd",
    "stream_retries",
)

#: How a run ended.
_SUBMITTED = "submitted"
_NO_TOOL_CALL = "no_tool_call"
_BUDGETS_SPENT = "budgets_spent"
_REFUSAL = "refusal"
_LAYER_INDEX = re.compile(r"\.layers\.\d+\.")


class WeightEditRunError(RuntimeError):
    """Raised for a config that cannot run T6."""


class WeightEditRun:
    """One T6 run: the editor edits a backbone's weights, written to ``results/<run_id>/``.

    The run is named ``<config name>_<backbone>``, as training runs are.

    Args:
        cfg: Resolved config with ``data``, ``topology`` and ``weightedit`` groups.
        backbone: ``model_registry.csv`` name of the backbone to edit.
        repo_root: Repository root; the registry, ``.env`` and ``results/`` resolve against it.

    Raises:
        WeightEditRunError: If a required group is missing or the prompt version is unknown.
    """

    #: The editor, the kernel and the forward passes. Tests substitute offline stand-ins.
    editor_class: ClassVar[type[EditorClient]] = EditorClient
    kernel_class: ClassVar[type[PythonKernel]] = PythonKernel
    forward_class: ClassVar[type[ForwardPass]] = ForwardPass

    def __init__(self, cfg: ExperimentConfig, backbone: str, repo_root: Path) -> None:
        missing = [g for g in ("data", "topology", "weightedit") if getattr(cfg, g) is None]
        if missing:
            raise WeightEditRunError(f"weight editing needs the config group(s) {missing}")
        if not cfg.topology.requires_weight_edit:
            raise WeightEditRunError("the topology group must be T6's (requires_weight_edit)")
        if cfg.weightedit.prompt_version not in PROMPTS:
            raise WeightEditRunError(
                f"unknown weightedit.prompt_version {cfg.weightedit.prompt_version!r}; "
                f"available: {', '.join(PROMPTS)}"
            )
        self._cfg = cfg
        self._backbone_name = backbone
        self._repo_root = repo_root

    @property
    def config(self) -> ExperimentConfig:
        """The config this run edits with."""
        return self._cfg

    def run(self) -> Path:
        """Check the training gate, run the editor, save the edit and record the run.

        Returns:
            The run directory written.

        Raises:
            DatasetError: For a Tier 3, evaluation-only or non-training split, before anything
                else.
            WeightEditRunError, WeightEditError, KernelError, ServingError, MetricError,
            anthropic.APIError: From the component that failed. Failures after the run
                directory exists are recorded in its ``summary.json`` too.
        """
        cfg = self._cfg
        adapter = self._build_adapter()
        adapter.assert_trainable(cfg.data.split)
        examples = [adapter.as_example(row) for row in adapter.build()]

        load_env_file(self._repo_root / cfg.serving.env_file)
        registry = load_model_registry(self._repo_root / cfg.serving.model_registry)
        backbone = select_backbone(registry, self._backbone_name)
        snapshot = self._snapshot(backbone)
        named = dataclasses.replace(cfg, name=f"{cfg.name}_{backbone.name}")
        now = datetime.now()
        run_id = make_run_id(named.name, named.run.seed, now)
        workspace = EditWorkspace(Path(cfg.weightedit.edit_root).expanduser() / run_id, snapshot)
        sandbox = KernelSandbox(
            workspace.base_weights,
            workspace.work,
            workspace.root / "sandbox",
            cfg.weightedit.python_memory_gb,
            cfg.weightedit.hidden_packages,
        )
        manifest = {
            "backbone": dataclasses.asdict(backbone),
            "task": cfg.data.name,
            "split": cfg.data.split,
            "n_examples": len(examples),
            "prompt_templates": {"editor": cfg.weightedit.prompt_version},
            "editor": to_dict(cfg.weightedit),
            "base_weights_sha256": sha256_file(workspace.base_weights),
            "sandbox_hidden_entries": sandbox.hidden_entries(),
            "edit_dir": str(workspace.root),
        }
        with RunDirectory(named, self._repo_root, now=now, manifest_extra=manifest) as run:
            if run.run_id != run_id:
                raise WeightEditRunError(f"run id mismatch: {run.run_id} != {run_id}")
            workspace.create()
            card = model_card(snapshot)
            forward = self.forward_class(
                named,
                backbone,
                examples,
                card["config"],
                workspace.work,
                workspace.root,
                PROMPTS[cfg.weightedit.prompt_version],
            )
            session = _Session(
                named,
                run,
                workspace,
                self.kernel_class(sandbox, cfg.weightedit.python_timeout_s),
                forward,
                self.editor_class(cfg.weightedit),
                self._task_text(cfg, backbone, examples, card, forward.metric_label),
            )
            session.execute()
        return run.path

    def _build_adapter(self) -> DatasetAdapter:
        """The dataset adapter for ``cfg.data``. Tests substitute an offline one."""
        return DATASETS.build(self._cfg.data.name, self._cfg.data)

    def _snapshot(self, backbone: BackboneSpec) -> Path:
        """The base's local snapshot folder. Tests substitute a tiny one."""
        return base_snapshot(backbone)

    def _task_text(
        self,
        cfg: ExperimentConfig,
        backbone: BackboneSpec,
        examples: list[Example],
        card: Mapping[str, Any],
        metric_label: str,
    ) -> str:
        """The opening user message: the task template filled from config and the base."""
        from ..agents import TEMPLATES

        edit = cfg.weightedit
        placeholder = dataclasses.replace(examples[0], source="<the article>", evidence="")
        prompt = TEMPLATES[cfg.data.name].messages(placeholder, cfg.run.seed)[-1]["content"]
        dtypes = sorted({t["dtype"] for t in card["tensors"].values()})
        return PROMPTS[edit.prompt_version].task.format(
            model=backbone.hf_path,
            config=json.dumps(card["config"], indent=2, sort_keys=True),
            tensors=_tensor_table(card["tensors"]),
            quant_type=edit.quant_type,
            double_quant="on" if edit.double_quant else "off",
            compute_dtype=edit.compute_dtype,
            prompt_example=_quote(prompt),
            max_tokens=cfg.sampling.max_tokens,
            pool_size=len(examples),
            pool_last=len(examples) - 1,
            feedback_metric=metric_label,
            python_runs=edit.python_runs,
            memory_gb=edit.python_memory_gb,
            compute_note="stored as " + ", ".join(dtypes),
            base_weights=SANDBOX_BASE_WEIGHTS,
            work=SANDBOX_WORK,
            timeout_s=_number(edit.python_timeout_s),
            output_chars=edit.python_output_chars,
            forward_passes=edit.forward_passes,
            generate_max=edit.generate_max_articles,
            summaries_shown=edit.summaries_shown,
            inspect_max=edit.inspect_max_texts,
            handoff_turns=edit.handoff_turns,
        )


class _Session:
    """The editor loop of one run: turns, tool calls, budgets, handoffs and the final edit."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        run: RunDirectory,
        workspace: EditWorkspace,
        kernel: PythonKernel,
        forward: ForwardPass,
        editor: EditorClient,
        task: str,
    ) -> None:
        self._edit = cfg.weightedit
        self._run = run
        self._workspace = workspace
        self._kernel = kernel
        self._forward = forward
        self._editor = editor
        self._task = task
        self._prompts: PromptSet = PROMPTS[self._edit.prompt_version]
        self._leaks = LeakCheck(self._edit.leak_patterns)
        self._python_used = 0
        self._forward_used = 0
        self._turn = 0
        self._conversation = 1
        self._turns_here = 0
        self._totals: Counter[str] = Counter()
        self._started = time.monotonic()
        self._gpu_s = 0.0
        self._feedback: list[dict[str, Any]] = []
        self._ended_by: str | None = None
        self._explanation: str | None = None
        self._final_notice = False

    def execute(self) -> None:
        """Run the loop to its end, then save the edit, whatever ended it."""
        self._kernel.start()
        self._leaks.scan("system_prompt", 0, self._prompts.system)
        self._leaks.scan("task_prompt", 0, self._task)
        messages: list[dict[str, Any]] = [{"role": "user", "content": self._task}]
        self._trace("user", messages[0]["content"])
        try:
            while self._ended_by is None:
                messages = self._turn_once(messages)
        finally:
            self._finish()

    def _turn_once(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        reply = self._editor.respond(self._prompts.system, messages, TOOLS)
        self._turn += 1
        self._turns_here += 1
        self._trace("assistant", reply.content, stop_reason=reply.stop_reason, usage=reply.usage)
        calls = [block for block in reply.content if block.get("type") == "tool_use"]
        row = _TurnRow(self._turn, self._conversation, reply)
        if reply.stop_reason == "refusal":
            self._ended_by = _REFUSAL
        elif not calls and reply.stop_reason != "max_tokens":
            self._ended_by = _NO_TOOL_CALL
        last_chance = self._final_notice
        cut_off = reply.stop_reason == "max_tokens"
        refused = self._ended_by == _REFUSAL
        results = [] if refused else [self._call(block, cut_off, row) for block in calls]
        if self._explanation is not None:
            self._ended_by = _SUBMITTED
        elif last_chance and self._ended_by is None:
            self._ended_by = _BUDGETS_SPENT
        self._write_row(row)
        if self._ended_by is not None:
            if results:
                self._trace("user", results)
            return messages
        content = results or [{"type": "text", "text": self._prompts.cut_off}]
        notes = self._notices()
        if notes:
            content = [*content, {"type": "text", "text": notes}]
            self._leaks.scan("notice", self._turn, notes)
        self._trace("user", content)
        if self._turns_here >= self._edit.handoff_turns:
            return self._handoff()
        return [
            *messages,
            {"role": "assistant", "content": reply.content},
            {"role": "user", "content": content},
        ]

    def _notices(self) -> str:
        """Text sent after the tool results: the handoff warning, the last-turn notice."""
        parts = []
        if self._turns_here == self._edit.handoff_turns - 1:
            parts.append(self._prompts.handoff.format(work=SANDBOX_WORK))
        if self._python_left == 0 and self._forward_left == 0 and not self._final_notice:
            self._final_notice = True
            parts.append(self._prompts.budget_spent)
        return "\n\n".join(parts)

    def _handoff(self) -> list[dict[str, Any]]:
        """A fresh conversation: the task, the editor's notes, and what is left."""
        self._conversation += 1
        self._turns_here = 0
        notes_file = self._workspace.work / "notes.md"
        notes = notes_file.read_text(encoding="utf-8") if notes_file.is_file() else "(none)"
        resume = self._prompts.resume.format(
            conversation=self._conversation,
            work=SANDBOX_WORK,
            notes="{notes}",
            python_left=self._python_left,
            forward_left=self._forward_left,
        )
        self._leaks.scan("resume_prompt", self._turn, resume)
        opening = self._task + resume.replace("{notes}", notes)
        self._trace("user", opening)
        logger.info("handoff: conversation %d starts after turn %d", self._conversation, self._turn)
        return [{"role": "user", "content": opening}]

    def _call(self, block: dict[str, Any], cut_off: bool, row: _TurnRow) -> dict[str, Any]:
        """Run one tool call and return its ``tool_result`` block."""
        name, tool_input = block.get("name"), block.get("input") or {}
        row.tools.append(str(name))
        if cut_off:
            return _result(block, self._prompts.cut_off, error=True)
        if self._explanation is not None:
            return _result(block, self._prompts.submitted, error=True)
        if name == "python":
            text, data, error = self._python(tool_input, row)
        elif name == "forward":
            text, data, error = self._forward_call(tool_input, row)
        elif name == "submit":
            text, data, error = self._submit(tool_input)
        else:
            text, data, error = (
                self._prompts.bad_request.format(reason=f"no tool {name!r}"),
                "",
                True,
            )
        if name != "submit":
            text = f"{text}\n\n" + self._prompts.budget.format(
                python_left=self._python_left, forward_left=self._forward_left
            )
        self._leaks.scan(f"{name}_reply", self._turn, text)
        return _result(block, text, data=data, error=error)

    def _python(self, tool_input: Mapping[str, Any], row: _TurnRow) -> tuple[str, str, bool]:
        code = tool_input.get("code")
        if not isinstance(code, str) or not code.strip():
            return (
                self._prompts.bad_request.format(reason="code must be a non-empty string"),
                "",
                True,
            )
        if self._python_left == 0:
            return self._prompts.no_budget.format(tool="python"), "", True
        reply = self._kernel.run(code)
        self._python_used += 1
        output = reply.output
        if len(output) > self._edit.python_output_chars:
            output = output[: self._edit.python_output_chars] + self._prompts.output_cut.format(
                limit=self._edit.python_output_chars
            )
        if reply.restarted:
            output = (
                self._prompts.kernel_restarted.format(reason=reply.restart_reason) + "\n" + output
            )
        return output or "(no output)", "", not reply.ok

    def _forward_call(self, tool_input: Mapping[str, Any], row: _TurnRow) -> tuple[str, str, bool]:
        if self._forward_left == 0:
            return self._prompts.no_budget.format(tool="forward"), "", True
        index = self._forward_used + 1
        try:
            request = self._forward.parse(tool_input, index)
        except RequestError as exc:
            return self._prompts.bad_request.format(reason=str(exc)), "", True
        saved = self._kernel.save(SANDBOX_STATE_FILE)
        if not saved.ok:
            return self._prompts.save_failed.format(reason=saved.output), "", True
        checkpoint = self._workspace.refresh_current()
        try:
            result = self._forward.run(request, checkpoint, index)
        except RequestError as exc:
            return self._prompts.bad_request.format(reason=str(exc)), "", True
        self._forward_used = index
        self._gpu_s += result.gpu_s
        row.gpu_s += result.gpu_s
        row.forward_items += result.n_items
        if result.feedback_mean is not None:
            row.feedback_mean = result.feedback_mean
            self._feedback.append(
                {"pass": index, "n": result.n_items, "mean": result.feedback_mean}
            )
        logger.info(
            "forward pass %d of %d done in %.0f s", index, self._edit.forward_passes, result.gpu_s
        )
        return result.text, result.data, False

    def _submit(self, tool_input: Mapping[str, Any]) -> tuple[str, str, bool]:
        explanation = tool_input.get("explanation")
        self._explanation = explanation if isinstance(explanation, str) else ""
        return self._prompts.submitted, "", False

    @property
    def _python_left(self) -> int:
        return self._edit.python_runs - self._python_used

    @property
    def _forward_left(self) -> int:
        return self._edit.forward_passes - self._forward_used

    def _write_row(self, row: _TurnRow) -> None:
        for key in USAGE_KEYS:
            self._totals[key] += row.reply.usage[key]
        self._totals["editor_latency_s"] += row.reply.latency_s
        self._totals["credential_wait_s"] += row.reply.credential_wait_s
        self._totals["stream_retries"] += row.reply.stream_retries
        self._run.metrics.write(
            {
                "turn": row.turn,
                "conversation": row.conversation,
                "stop_reason": row.reply.stop_reason,
                "tools": ",".join(row.tools),
                "python_runs_used": self._python_used,
                "forward_passes_used": self._forward_used,
                **{key: row.reply.usage[key] for key in USAGE_KEYS},
                "editor_latency_s": round(row.reply.latency_s, 3),
                "credential_wait_s": round(row.reply.credential_wait_s, 3),
                "tool_s": round(row.elapsed(), 3),
                "gpu_s": round(row.gpu_s, 3),
                "forward_items": row.forward_items,
                "feedback_mean": row.feedback_mean,
                "kernel_restarts": self._kernel.restarts,
                "editor_usd": _dollars(usage_usd(row.reply.usage, self._edit.usd_per_mtok)),
                "run_usd": _dollars(self._cost()["total_usd"]),
                "stream_retries": row.reply.stream_retries,
            }
        )
        # One line per turn, so a monitor watching the console sees steady progress; a run
        # waiting for credentials goes quiet after its own warning (D-201, D-202).
        spent = self._cost()["total_usd"]
        logger.info(
            "turn %d step %d: %s; python runs %d/%d, forward passes %d/%d; %s",
            row.turn,
            row.turn,
            ",".join(row.tools) or row.reply.stop_reason,
            self._python_used,
            self._edit.python_runs,
            self._forward_used,
            self._edit.forward_passes,
            "cost not priced" if spent is None else f"${spent:.2f} so far",
        )

    def _cost(self) -> dict[str, Any]:
        """What the run has cost so far, in US dollars (D-202); None where no price is set.

        The instance is charged for the whole wall clock since the session began, waiting on
        the editor included, since the run holds the machine throughout.
        """
        seconds = time.monotonic() - self._started
        editor = usage_usd(self._totals, self._edit.usd_per_mtok)
        rate = self._edit.instance_usd_per_hour
        instance = None if rate is None else seconds / 3600 * rate
        known = [part for part in (editor, instance) if part is not None]
        return {
            "wall_clock_s": round(seconds, 3),
            "editor_usd": _dollars(editor),
            "instance_usd": _dollars(instance),
            "total_usd": _dollars(sum(known)) if known else None,
            "complete": editor is not None and instance is not None,
            "usd_per_mtok": dict(self._edit.usd_per_mtok),
            "instance_usd_per_hour": rate,
        }

    def _trace(self, role: str, content: Any, **extra: Any) -> None:
        self._run.record_trace(
            {
                "run_id": self._run.run_id,
                "turn": self._turn,
                "conversation": self._conversation,
                "role": role,
                "content": content,
                **extra,
            }
        )

    def _finish(self) -> None:
        """Save ``W`` as it is, build the final checkpoint, and record the run's outcome."""
        final_save_error = None
        try:
            saved = self._kernel.save(SANDBOX_STATE_FILE)
            if not saved.ok:
                final_save_error = saved.output
        finally:
            self._kernel.stop()
        final = self._workspace.finalize()
        stats = self._workspace.edit_stats()
        self._run.add_summary(
            ended_by=self._ended_by,
            submitted=self._explanation is not None,
            explanation=self._explanation,
            turns=self._turn,
            conversations=self._conversation,
            python_runs_used=self._python_used,
            forward_passes_used=self._forward_used,
            kernel_restarts=self._kernel.restarts,
            editor_tokens={key: self._totals[key] for key in USAGE_KEYS},
            editor_latency_s=round(self._totals["editor_latency_s"], 3),
            credential_wait_s=round(self._totals["credential_wait_s"], 3),
            stream_retries=self._totals["stream_retries"],
            forward_gpu_hours=round(self._gpu_s / 3600, 4),
            cost=self._cost(),
            feedback_by_pass=self._feedback,
            final_save_error=final_save_error,
            final_checkpoint=str(final),
            final_weights_sha256=sha256_file(final / "model.safetensors"),
            edit_file=str(self._workspace.edit_file),
            edit=stats.as_dict(),
            leak_check_passed=self._leaks.passed,
            leak_hits=[hit.as_dict() for hit in self._leaks.hits],
        )
        if not self._leaks.passed:
            logger.warning(
                "leak check: %d hit(s); this run is not a result until they are reviewed",
                len(self._leaks.hits),
            )
        logger.info(
            "edit saved to %s: %d of %d weights changed",
            final,
            stats.weights_changed,
            stats.weights_total,
        )


class _TurnRow:
    """What one turn did, collected while its tool calls run."""

    def __init__(self, turn: int, conversation: int, reply: EditorReply) -> None:
        self._started = time.perf_counter()
        self.turn = turn
        self.conversation = conversation
        self.reply = reply
        self.tools: list[str] = []
        self.gpu_s = 0.0
        self.forward_items = 0
        self.feedback_mean: float | None = None

    def elapsed(self) -> float:
        """Seconds since the reply arrived: the time its tool calls took."""
        return time.perf_counter() - self._started


def _result(
    block: Mapping[str, Any], text: str, *, data: str = "", error: bool = False
) -> dict[str, Any]:
    """A ``tool_result`` block: the harness's text, then any article data in a block of its own."""
    content = [{"type": "text", "text": text}]
    if data:
        content.append({"type": "text", "text": data})
    result: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": block.get("id"),
        "content": content,
    }
    if error:
        result["is_error"] = True
    return result


def _tensor_table(tensors: Mapping[str, Mapping[str, Any]]) -> str:
    """One line per distinct tensor, with layer indices folded into ``{i}``."""
    rows: dict[str, tuple[list[int], str, int]] = {}
    for name, spec in tensors.items():
        key = _LAYER_INDEX.sub(".layers.{i}.", name)
        shape, dtype, count = rows.get(key, (spec["shape"], spec["dtype"], 0))
        rows[key] = (shape, dtype, count + 1)
    lines = []
    for key, (shape, dtype, count) in rows.items():
        repeat = f" (x{count})" if "{i}" in key else ""
        lines.append(f"- {key}: {shape} {dtype}{repeat}")
    return "\n".join(lines)


def _dollars(value: float | None) -> float | None:
    """A dollar amount rounded for the record; None stays None."""
    return None if value is None else round(value, 4)


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run one T6 weight-editing run.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 when the run finished, 1 otherwise. A run that fails after its directory exists still
        records the failure in its ``summary.json``, and its edit folder keeps the last weights.
    """
    parser = argparse.ArgumentParser(description="Run T6 weight editing; write results/<run_id>/.")
    parser.add_argument("--config", type=Path, required=True, help="weight-editing config YAML")
    parser.add_argument("--backbone", required=True, help="model_registry.csv name")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
        configure_logging(cfg.logging)
        path = WeightEditRun(cfg, args.backbone, repo_root).run()
    except Exception:  # the one top-level catch (AGENTS.md §6); the run dir holds the details
        configure_logging(LoggingConfig())
        logger.exception("weight editing did not complete")
        return 1
    configure_logging(cfg.logging)
    logger.info("weight editing finished: %s", path)
    return 0
