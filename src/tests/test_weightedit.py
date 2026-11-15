"""T6 weight editing (D-200): config, serving an edit, the sandbox and the harness loop."""

from __future__ import annotations

import copy
import csv
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from factagent_bench.agents import Generator
from factagent_bench.benchmarks.runner import BenchmarkError, BenchmarkRunner
from factagent_bench.config import (
    AgentConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    MetricsConfig,
    RunConfig,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
    WeightEditConfig,
    load_config,
)
from factagent_bench.datasets import DatasetError, XSumAdapter
from factagent_bench.registry import TOPOLOGIES
from factagent_bench.serving import BackboneSpec, ChatClient, Completion, ServingError
from factagent_bench.serving.launch import build_serve_command
from factagent_bench.topologies import SingleAgent, WeightEditAgent
from factagent_bench.types import Example, TokenCost
from factagent_bench.weightedit.editor import EditorReply, _with_cache_breakpoint, usage_usd
from factagent_bench.weightedit.edits import EditWorkspace
from factagent_bench.weightedit.forward import (
    ForwardPass,
    GenerateRequest,
    InspectRequest,
    PassResult,
    RequestError,
)
from factagent_bench.weightedit.harness import TURN_COLUMNS, WeightEditRun, WeightEditRunError
from factagent_bench.weightedit.leaks import LeakCheck
from factagent_bench.weightedit.prompts import PROMPTS, TOOLS
from factagent_bench.weightedit.sandbox import KernelReply, KernelSandbox, PythonKernel
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "src" / "configs"
FIXTURES = Path(__file__).parent / "fixtures"
REGISTRY = REPO_ROOT / "src" / "model_registry.csv"
BACKBONE_NAME = "llama-3.2-1b-instruct"
SPEC = BackboneSpec(
    name="b",
    hf_path="org/b",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)
TINY_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 4,
    "intermediate_size": 8,
    "num_attention_heads": 2,
}
USAGE = {
    "input_tokens": 10,
    "cache_creation_input_tokens": 2,
    "cache_read_input_tokens": 3,
    "output_tokens": 5,
}
#: Prices that make each usage key's cost easy to check by hand.
PRICES = {
    "input_tokens": 1.0,
    "cache_creation_input_tokens": 10.0,
    "cache_read_input_tokens": 100.0,
    "output_tokens": 1000.0,
}


# --------------------------------------------------------------------------------------------
# Fixtures


def _tiny_snapshot(folder: Path) -> Path:
    """A base checkpoint folder: config, tokenizer stand-in and a few bf16 tensors."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    generator = torch.Generator().manual_seed(0)
    tensors = {
        f"model.layers.{i}.mlp.down_proj.weight": torch.randn(4, 8, generator=generator).bfloat16()
        for i in range(2)
    }
    tensors["model.norm.weight"] = torch.ones(4, dtype=torch.bfloat16)
    save_file(tensors, str(folder / "model.safetensors"))
    return folder


class FixtureXSum(XSumAdapter):
    def _load_raw(self) -> Dataset:
        return Dataset.from_list(json.loads((FIXTURES / "xsum.json").read_text(encoding="utf-8")))


class FixtureTier3(FixtureXSum):
    TIER = 3


def _data(**changes) -> DataConfig:
    cfg = DataConfig(split="train", n_samples=4, n_strata=1, min_source_words=1)
    cfg = dataclasses.replace(cfg, **changes)
    return dataclasses.replace(cfg, sample_ids=FixtureXSum(cfg).draw_sample_ids())


def _config(tmp_path: Path, **edit) -> ExperimentConfig:
    values = {
        "forward_passes": 2,
        "python_runs": 5,
        "edit_root": str(tmp_path / "edits"),
        "leak_patterns": (r"(?i)\bGRPO", r"\bT5\b"),
        **edit,
    }
    return ExperimentConfig(
        name="unittest",
        run=RunConfig(owner="sameer", seed=0),
        sampling=SamplingConfig(max_tokens=8),
        serving=dataclasses.replace(ServingConfig(), model_registry=str(REGISTRY)),
        metrics=MetricsConfig(device="cpu"),
        topology=TopologyConfig(name="t6_weight_edit", requires_weight_edit=True),
        data=_data(),
        weightedit=WeightEditConfig(**values),
    )


def _tool(name, tool_input, tool_id):
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


class ScriptedEditor:
    """Replies from a script, one per turn, and keeps every request it was sent."""

    script: list[tuple[list[dict], str]] = []
    requests: list[list[dict]] = []

    def __init__(self, cfg):
        type(self).requests = []

    def respond(self, system, messages, tools):
        type(self).requests.append(json.loads(json.dumps(list(messages))))
        content, stop = type(self).script[len(type(self).requests) - 1]
        return EditorReply(content, stop, dict(USAGE), 0.5)


class FakeKernel:
    """Runs no code. A run prints a fixed text, or writes notes when the code says ``notes``;
    a save writes the base weights with one tensor changed."""

    output = "ok"

    def __init__(self, sandbox, timeout_s):
        self._work = sandbox._workdir
        self._base = sandbox._base
        self.restarts = 0
        self.saves = 0

    def start(self):
        return False

    def run(self, code):
        if "notes" in code:
            (self._work / "notes.md").write_text("tried layer 1", encoding="utf-8")
        return KernelReply(True, type(self).output)

    def save(self, path):
        self.saves += 1
        weights = load_file(str(self._base))
        weights["model.norm.weight"] = weights["model.norm.weight"] * 2
        target = self._work / "state" / "model.safetensors"
        target.parent.mkdir(exist_ok=True)
        save_file(weights, str(target))
        return KernelReply(True, "")

    def stop(self):
        return None


class FakeForward(ForwardPass):
    """Parses requests for real; a pass returns a fixed reply without serving anything."""

    def run(self, request, checkpoint, pass_index):
        assert (checkpoint / "model.safetensors").is_file()
        assert (checkpoint / "config.json").is_file()
        n = len(request.indices) if isinstance(request, GenerateRequest) else 1
        return PassResult(f"pass {pass_index}", "Article: some article text", 1.5, n, 0.5)


class OfflineRun(WeightEditRun):
    editor_class = ScriptedEditor
    kernel_class = FakeKernel
    forward_class = FakeForward
    adapter_class = FixtureXSum

    def _build_adapter(self):
        return self.adapter_class(self._cfg.data)

    def _snapshot(self, backbone):
        return self.snapshot


def _offline(tmp_path, script, **edit) -> tuple[OfflineRun, ExperimentConfig]:
    cfg = _config(tmp_path, **edit)
    run = OfflineRun(cfg, BACKBONE_NAME, tmp_path)
    run.snapshot = _tiny_snapshot(tmp_path / "snapshot")
    ScriptedEditor.script = script
    return run, cfg


def _summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    with (path / "metrics.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------------------------
# Config


class TestConfig:
    def test_the_run_config_loads_with_t6_and_the_frozen_pool(self):
        cfg = load_config(
            CONFIGS / "weightedit" / "xsum_llama1b.yaml",
            ["run.owner=sameer", "weightedit.forward_passes=50"],
        )
        assert cfg.topology == TopologyConfig(name="t6_weight_edit", requires_weight_edit=True)
        assert cfg.data.split == "train" and len(cfg.data.sample_ids) == 10000
        edit = cfg.weightedit
        assert edit.forward_passes == 50 and edit.editor_model == "us.anthropic.claude-opus-5"
        assert edit.effort == "max" and edit.feedback_metric == "alignscore"
        assert edit.prompt_version in PROMPTS
        assert set(edit.usd_per_mtok) == set(USAGE) and edit.instance_usd_per_hour > 0

    def test_forward_passes_has_no_default(self):
        with pytest.raises(ConfigError, match="weightedit.forward_passes"):
            load_config(CONFIGS / "weightedit" / "xsum_llama1b.yaml", ["run.owner=sameer"])

    @pytest.mark.parametrize(
        "change, match",
        [
            ({"effort": "huge"}, "effort"),
            ({"handoff_turns": 1}, "handoff_turns"),
            ({"python_timeout_s": 0}, "python_timeout_s"),
            ({"leak_patterns": ("(",)}, "leak_patterns"),
            ({"summaries_shown": -1}, "summaries_shown"),
            ({"forward_passes": 0}, "forward_passes"),
            ({"usd_per_mtok": {"input_tokens": 1.0}}, "usd_per_mtok"),
            ({"usd_per_mtok": {**PRICES, "output_tokens": -1.0}}, "output_tokens"),
            ({"instance_usd_per_hour": -0.5}, "instance_usd_per_hour"),
            ({"instance_usd_per_hour": True}, "instance_usd_per_hour"),
        ],
    )
    def test_bad_values_are_refused(self, change, match):
        with pytest.raises(ConfigError, match=match):
            WeightEditConfig(**{"forward_passes": 1, **change})

    def test_requires_weight_edit_must_be_boolean(self):
        assert TopologyConfig(name="t0_single_agent").requires_weight_edit is False
        with pytest.raises(ConfigError, match="requires_weight_edit"):
            TopologyConfig(name="t6_weight_edit", requires_weight_edit="yes")


# --------------------------------------------------------------------------------------------
# Serving an edited checkpoint


class TestServing:
    def test_weights_for_finds_the_backbone_entry(self):
        serving = ServingConfig(weight_edits=("a=/x", " b = ~/y "))
        assert serving.weights_for("a") == "/x" and serving.weights_for("b") == "~/y"
        assert serving.weights_for("c") is None and ServingConfig().weight_edits == ()

    def test_an_adapter_and_an_edit_for_one_backbone_are_refused(self):
        with pytest.raises(ConfigError, match="both"):
            ServingConfig(lora_adapters=("a=/x",), weight_edits=("a=/y",))

    @pytest.mark.parametrize("entry", ["a", "=x", "a="])
    def test_malformed_entries_are_refused(self, entry):
        with pytest.raises(ConfigError, match="weight_edits"):
            ServingConfig(weight_edits=(entry,))

    def test_an_edit_is_served_under_the_base_name_with_its_quantization(self):
        command = build_serve_command(SPEC, "http://127.0.0.1:8000", weights="/e/final")
        model = command.index("serve") + 1
        assert command[model : model + 3] == ["/e/final", "--served-model-name", "org/b"]
        assert "--revision" not in command and "--enable-lora" not in command
        assert command[command.index("--quantization") + 1] == "bitsandbytes"

    def test_the_base_command_is_unchanged(self):
        command = build_serve_command(SPEC, "http://127.0.0.1:8000")
        model = command.index("serve") + 1
        assert command[model : model + 3] == ["org/b", "--revision", "a" * 40]

    def test_an_adapter_and_weights_together_are_refused(self):
        with pytest.raises(ServingError, match="not both"):
            build_serve_command(SPEC, "http://127.0.0.1:8000", adapter="/a", weights="/e")


class TestRunnerGate:
    def _runner(self, tmp_path, **serving):
        cfg = dataclasses.replace(
            _config(tmp_path), serving=dataclasses.replace(ServingConfig(), **serving)
        )
        return BenchmarkRunner(cfg, tmp_path)

    def test_t6_refuses_to_run_without_an_edit(self, tmp_path):
        topology = TopologyConfig(name="t6_weight_edit", requires_weight_edit=True)
        with pytest.raises(BenchmarkError, match="requires an edited checkpoint"):
            self._runner(tmp_path)._weight_edit(topology, "b")

    def test_the_edit_is_hashed_into_the_manifest(self, tmp_path):
        folder = tmp_path / "final"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"weights")
        runner = self._runner(tmp_path, weight_edits=(f"b={folder}",))
        record = runner._weight_edit(TopologyConfig(name="t6_weight_edit"), "b")
        assert record["path"] == str(folder) and len(record["sha256"]) == 64

    def test_a_named_folder_without_weights_is_refused(self, tmp_path):
        runner = self._runner(tmp_path, weight_edits=(f"b={tmp_path}",))
        with pytest.raises(BenchmarkError, match="no edited weights"):
            runner._weight_edit(TopologyConfig(name="t6_weight_edit"), "b")

    def test_other_topologies_record_no_edit(self, tmp_path):
        assert (
            self._runner(tmp_path)._weight_edit(TopologyConfig(name="t0_single_agent"), "b") is None
        )


class RecordingClient(ChatClient):
    def __init__(self):
        super().__init__(ServingConfig(), SamplingConfig(), SPEC)
        self.calls = []

    def complete(self, prompt, seed=None, system=None, turns=()):
        self.calls.append((prompt, seed, system, tuple(turns)))
        return Completion("A summary.", TokenCost(10, 2), 0.1, "stop")


class TestT6Topology:
    def test_registered_under_its_own_name(self):
        assert TOPOLOGIES.get("t6_weight_edit") is WeightEditAgent
        assert WeightEditAgent.ROLES == ("generator",)

    def test_sends_exactly_t0_s_call(self):
        example = Example(
            id="x", tier=1, task="summarization", source="s t", evidence="s t", reference="r"
        )
        calls = []
        for cls, name in ((WeightEditAgent, "t6_weight_edit"), (SingleAgent, "t0_single_agent")):
            client = RecordingClient()
            generator = Generator(AgentConfig(dataset="tier1_xsum", seed=4), client)
            result = cls(TopologyConfig(name=name)).run(example, {"generator": generator})
            calls.append(client.calls)
        assert calls[0] == calls[1] and result.n_rounds == 1

    def test_topology_config_requires_an_edit(self):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=sameer"],
            extra_paths=[CONFIGS / "topology" / "t6_weight_edit.yaml"],
        )
        assert cfg.topology == TopologyConfig(name="t6_weight_edit", requires_weight_edit=True)


# --------------------------------------------------------------------------------------------
# Leak check and prompts


class TestLeakCheck:
    def test_hits_are_recorded_with_context(self):
        check = LeakCheck((r"(?i)\bGRPO", r"\bT5\b"))
        assert check.scan("python_output", 3, "ran grpo_xsum then T5 eval") != []
        assert not check.passed
        sources = {(hit.source, hit.turn, hit.pattern) for hit in check.hits}
        assert sources == {("python_output", 3, r"(?i)\bGRPO"), ("python_output", 3, r"\bT5\b")}

    def test_clean_text_passes(self):
        check = LeakCheck((r"\bRL\b",))
        check.scan("x", 0, "the URL and the WORLD")
        assert check.passed

    def test_no_prompt_text_matches_the_run_config_patterns(self):
        cfg = load_config(
            CONFIGS / "weightedit" / "xsum_llama1b.yaml",
            ["run.owner=sameer", "weightedit.forward_passes=50"],
        )
        check = LeakCheck(cfg.weightedit.leak_patterns)
        for version, prompts in PROMPTS.items():
            for field in dataclasses.fields(prompts):
                check.scan(f"{version}.{field.name}", 0, getattr(prompts, field.name))
        check.scan("tools", 0, json.dumps(TOOLS))
        assert check.passed, check.hits


class TestEditor:
    def test_only_the_newest_message_carries_a_cache_breakpoint(self):
        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
            {"role": "user", "content": [{"type": "text", "text": "b"}]},
        ]
        sent = _with_cache_breakpoint(messages)
        assert sent[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert sent[0]["content"] == "task" and "cache_control" not in messages[-1]["content"][-1]

    def test_usage_is_priced_per_million_tokens_of_each_kind(self):
        assert usage_usd(USAGE, PRICES) == (10 * 1 + 2 * 10 + 3 * 100 + 5 * 1000) / 1_000_000
        assert usage_usd(USAGE, {}) is None


# --------------------------------------------------------------------------------------------
# The run's weight files


class TestWorkspace:
    def test_checkpoints_and_the_final_edit(self, tmp_path):
        snapshot = _tiny_snapshot(tmp_path / "snap")
        space = EditWorkspace(tmp_path / "run", snapshot)
        space.create()
        with pytest.raises(FileExistsError):
            space.create()
        final = space.finalize()  # no saved weights yet: the base
        assert space.edit_stats().weights_changed == 0
        weights = load_file(str(snapshot / "model.safetensors"))
        weights["model.norm.weight"][1] = 3
        save_file(weights, str(space.state_file))
        current = space.refresh_current()
        assert (current / "model.safetensors").is_symlink()
        assert (current / "config.json").is_file() and (current / "tokenizer.json").is_file()
        final = space.finalize()
        assert not (final / "model.safetensors").is_symlink()
        stats = space.edit_stats()
        assert (stats.weights_changed, stats.weights_total) == (1, 2 * 32 + 4)
        assert stats.tensors_changed == ("model.norm.weight",)
        assert list(load_file(str(space.edit_file))) == ["model.norm.weight"]


# --------------------------------------------------------------------------------------------
# The sandboxed kernel, for real where bubblewrap can run


def _bwrap_works() -> bool:
    if shutil.which("bwrap") is None or shutil.which("prlimit") is None:
        return False
    probe = subprocess.run(
        [
            "bwrap",
            "--unshare-all",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "/usr/bin/true",
        ],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def _sandbox_works() -> bool:
    """Whether the kernel's sandbox can start here: bubblewrap runs, a virtual environment is
    active, and its Python lives under ``/usr``, the only system tree the sandbox mounts. GitHub's
    runners fail the last two (their Python is in ``/opt/hostedtoolcache``, with no venv), so
    these tests run on the project's instances only."""
    return (
        _bwrap_works()
        and sys.prefix != sys.base_prefix
        and Path(sys.base_prefix).resolve().is_relative_to("/usr")
    )


needs_sandbox = pytest.mark.skipif(
    not _sandbox_works(), reason="kernel sandbox unavailable: needs bubblewrap and a venv on /usr"
)


@needs_sandbox
class TestSandboxedKernel:
    @pytest.fixture
    def kernel(self, tmp_path):
        snapshot = _tiny_snapshot(tmp_path / "snap")
        (tmp_path / "work" / "state").mkdir(parents=True)
        sandbox = KernelSandbox(
            snapshot / "model.safetensors", tmp_path / "work", tmp_path / "sb", 8, ("pytest",)
        )
        kernel = PythonKernel(sandbox, 20.0)
        kernel.start()
        yield kernel, sandbox, tmp_path
        kernel.stop()

    def test_the_sandbox_sees_nothing_of_the_host(self, kernel):
        kernel, sandbox, _ = kernel
        assert sandbox.hidden_entries()
        reply = kernel.run(
            "import os, socket, sys\n"
            "site = [p for p in sys.path if p.endswith('site-packages')][0]\n"
            "print(sorted(n for n in os.listdir(site) if n.lower().startswith('pytest')))\n"
            "print(os.path.exists('/home'), sorted(os.listdir('/opt/venv')))\n"
            "print(sorted(os.environ))\n"
            "try:\n"
            "    socket.create_connection(('169.254.169.254', 80), timeout=2)\n"
            "    print('reachable')\n"
            "except OSError:\n"
            "    print('no network')\n"
        )
        lines = reply.output.splitlines()
        assert reply.ok and lines[0] == "[]"
        assert lines[1] == "False ['bin', 'lib', 'pyvenv.cfg']"
        assert "AWS" not in lines[2] and lines[3] == "no network"

    def test_state_persists_and_a_save_survives_a_restart(self, kernel):
        kernel, _, tmp_path = kernel
        assert kernel.run("W['model.norm.weight'] *= 2\nx = 7").ok
        assert kernel.run("print(x)").output.strip() == "7"
        assert kernel.save("/work/state/model.safetensors").ok
        reply = kernel.run("import os\nos._exit(1)")
        assert reply.restarted and kernel.restarts == 1
        assert kernel.run("print(float(W['model.norm.weight'][0]))").output.strip() == "2.0"

    def test_a_save_checks_names_shapes_dtypes_and_values(self, kernel):
        kernel, _, _ = kernel
        kernel.run("W['model.norm.weight'] = W['model.norm.weight'].float()")
        assert "dtype" in kernel.save("/work/state/model.safetensors").output
        kernel.run("W['model.norm.weight'] = base('model.norm.weight') * float('nan')")
        assert "non-finite" in kernel.save("/work/state/model.safetensors").output
        kernel.run("W['model.norm.weight'] = base('model.norm.weight')")
        assert kernel.save("/work/state/model.safetensors").ok

    def test_errors_come_back_as_output(self, kernel):
        kernel, _, _ = kernel
        reply = kernel.run("raise ValueError('boom')")
        assert not reply.ok and "ValueError: boom" in reply.output


# --------------------------------------------------------------------------------------------
# Forward requests


class TestForwardRequests:
    @pytest.fixture
    def forward(self, tmp_path):
        cfg = _config(tmp_path, generate_max_articles=3, inspect_max_texts=2, summaries_shown=2)
        examples = [
            Example(
                id=str(i), tier=1, task="summarization", source="a b", evidence="a b", reference="r"
            )
            for i in range(5)
        ]
        prompts = PROMPTS[cfg.weightedit.prompt_version]
        return ForwardPass(cfg, SPEC, examples, TINY_CONFIG, tmp_path, tmp_path, prompts)

    def test_generate_takes_articles_or_a_random_draw(self, forward):
        request = forward.parse({"mode": "generate", "articles": [4, 0, 2]}, 1)
        assert request == GenerateRequest((4, 0, 2), (4, 0))
        drawn = forward.parse({"mode": "generate", "random": 3}, 1)
        assert drawn == forward.parse({"mode": "generate", "random": 3}, 1)
        assert drawn != forward.parse({"mode": "generate", "random": 3}, 2)
        assert forward.parse({"mode": "generate", "articles": [1, 2], "show": [2]}, 1).show == (2,)

    @pytest.mark.parametrize(
        "tool_input",
        [
            {"mode": "generate"},
            {"mode": "generate", "articles": [0], "random": 1},
            {"mode": "generate", "articles": [0, 1, 2, 3]},
            {"mode": "generate", "articles": [9]},
            {"mode": "generate", "random": 4},
            {"mode": "generate", "articles": [0], "show": [1]},
            {"mode": "inspect", "capture": ["hidden_states"]},
            {"mode": "inspect", "articles": [0], "capture": ["weights"]},
            {"mode": "inspect", "articles": [0, 1], "texts": ["x"], "capture": ["logprobs"]},
            {"mode": "inspect", "articles": [0], "capture": ["attention"], "layers": [2]},
            {"mode": "inspect", "articles": [0], "capture": ["logprobs"], "positions": "first"},
            {"mode": "run"},
        ],
    )
    def test_requests_outside_the_limits_are_refused(self, forward, tool_input):
        with pytest.raises(RequestError):
            forward.parse(tool_input, 1)

    def test_inspect_layers_include_the_final_hidden_state(self, forward):
        request = forward.parse(
            {"mode": "inspect", "texts": ["x"], "capture": ["hidden_states"], "layers": [2]}, 1
        )
        assert request == InspectRequest((), ("x",), False, ("hidden_states",), (2,), "last")

    def test_the_memory_estimate_counts_every_capture(self, forward):
        request = InspectRequest((0,), ("x",), False, CAPTURE_ALL, None, "all")
        lengths = [3, 5]
        expected = (
            8 * 8  # logprobs: 8 tokens, float32 value + int32 id
            + 3 * 4 * 8 * 2  # hidden states: 3 layers x 4 dims x 8 tokens, float16
            + 2 * 8 * 8 * 2  # MLP activations: 2 layers x 8 dims x 8 tokens
            + 2 * 2 * (9 + 25) * 2  # attention: 2 layers x 2 heads x sum of squared lengths
        )
        assert forward._bytes_needed(request, lengths) == expected


CAPTURE_ALL = ("logprobs", "hidden_states", "mlp_activations", "attention")


# --------------------------------------------------------------------------------------------
# The harness loop


class TestHarness:
    def test_tier3_is_refused_before_anything_runs(self, tmp_path):
        run, _ = _offline(tmp_path, [])
        run.adapter_class = FixtureTier3
        with pytest.raises(DatasetError, match="Tier 3 is never trainable"):
            run.run()
        assert not (tmp_path / "results").exists() and not (tmp_path / "edits").exists()

    def test_an_evaluation_split_is_refused(self, tmp_path):
        run, cfg = _offline(tmp_path, [])
        run._cfg = dataclasses.replace(cfg, data=_data(split="test"))
        with pytest.raises(DatasetError, match="not trainable"):
            run.run()

    def test_missing_groups_are_refused(self, tmp_path):
        cfg = dataclasses.replace(_config(tmp_path), weightedit=None)
        with pytest.raises(WeightEditRunError, match="weightedit"):
            WeightEditRun(cfg, BACKBONE_NAME, tmp_path)
        cfg = dataclasses.replace(
            _config(tmp_path), topology=TopologyConfig(name="t0_single_agent")
        )
        with pytest.raises(WeightEditRunError, match="requires_weight_edit"):
            WeightEditRun(cfg, BACKBONE_NAME, tmp_path)

    @needs_sandbox
    def test_python_forward_submit_writes_a_full_run(self, tmp_path):
        script = [
            (
                [{"type": "text", "text": "look"}, _tool("python", {"code": "print(1)"}, "t1")],
                "tool_use",
            ),
            ([_tool("forward", {"mode": "generate", "articles": [0, 1]}, "t2")], "tool_use"),
            ([_tool("submit", {"explanation": "doubled the final norm"}, "t3")], "tool_use"),
        ]
        run, _ = _offline(tmp_path, script)
        path = run.run()
        assert {p.name for p in path.iterdir()} == {
            "config.resolved.yaml",
            "manifest.json",
            "run.log",
            "metrics.csv",
            "trace.jsonl",
            "summary.json",
        }
        summary = _summary(path)
        assert summary["status"] == "success" and summary["ended_by"] == "submitted"
        assert summary["explanation"] == "doubled the final norm"
        assert (summary["turns"], summary["python_runs_used"], summary["forward_passes_used"]) == (
            3,
            1,
            1,
        )
        assert summary["editor_tokens"] == {k: 3 * v for k, v in USAGE.items()}
        assert summary["forward_gpu_hours"] == round(1.5 / 3600, 4)
        assert summary["edit"]["weights_changed"] == 4
        assert summary["edit"]["tensors_changed"] == ["model.norm.weight"]
        assert summary["leak_check_passed"] is True
        assert Path(summary["final_checkpoint"], "model.safetensors").is_file()
        rows = _rows(path)
        assert list(rows[0]) == list(TURN_COLUMNS) and len(rows) == 3
        assert [r["tools"] for r in rows] == ["python", "forward", "submit"]
        assert rows[1]["feedback_mean"] == "0.5" and rows[1]["forward_items"] == "2"
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["prompt_templates"] == {"editor": "xsum_weight_edit@v1"}
        assert manifest["sandbox_hidden_entries"] == []
        # The opening prompt states the budgets; the article data rides in its own block.
        opening = ScriptedEditor.requests[0][0]["content"]
        assert "(2 in total)" in opening and "(5 runs in total)" in opening
        reply = ScriptedEditor.requests[2][-1]["content"][0]
        assert reply["type"] == "tool_result" and reply["content"][1]["text"].startswith("Article")
        trace = (path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(trace) == 1 + 3 + 2 + 1

    @needs_sandbox
    def test_cost_is_reported_per_turn_and_for_the_run(self, tmp_path):
        script = [
            ([_tool("python", {"code": "print(1)"}, "t1")], "tool_use"),
            ([_tool("submit", {"explanation": "none"}, "t2")], "tool_use"),
        ]
        run, _ = _offline(tmp_path, script, usd_per_mtok=PRICES, instance_usd_per_hour=3600.0)
        path = run.run()
        cost = _summary(path)["cost"]
        per_turn = usage_usd(USAGE, PRICES)
        assert cost["editor_usd"] == round(2 * per_turn, 4)
        # One instance dollar per second: the instance's share is the session's wall clock.
        assert cost["instance_usd"] == pytest.approx(cost["wall_clock_s"], abs=1e-3)
        assert cost["total_usd"] == pytest.approx(
            cost["editor_usd"] + cost["instance_usd"], abs=1e-3
        )
        assert cost["complete"] is True and cost["usd_per_mtok"] == PRICES
        rows = _rows(path)
        assert [float(r["editor_usd"]) for r in rows] == [round(per_turn, 4)] * 2
        assert float(rows[0]["run_usd"]) <= float(rows[1]["run_usd"]) <= cost["total_usd"]
        assert [r["stream_retries"] for r in rows] == ["0", "0"]
        assert _summary(path)["stream_retries"] == 0

    @needs_sandbox
    def test_every_turn_logs_a_progress_line(self, tmp_path):
        script = [
            ([_tool("python", {"code": "print(1)"}, "t1")], "tool_use"),
            ([_tool("submit", {"explanation": "none"}, "t2")], "tool_use"),
        ]
        run, _ = _offline(tmp_path, script, usd_per_mtok=PRICES)
        log = (run.run() / "run.log").read_text(encoding="utf-8")
        lines = [line.split(" | ", 1)[1] for line in log.splitlines() if " | turn " in line]
        assert len(lines) == 2
        assert lines[0].startswith("turn 1 step 1: python; python runs 1/5, forward passes 0/2; $")
        assert lines[1].startswith("turn 2 step 2: submit;") and lines[1].endswith("so far")

    @needs_sandbox
    def test_no_prices_means_no_dollar_figures(self, tmp_path):
        run, _ = _offline(tmp_path, [([_tool("submit", {"explanation": "x"}, "t1")], "tool_use")])
        path = run.run()
        cost = _summary(path)["cost"]
        assert cost["editor_usd"] is None and cost["instance_usd"] is None
        assert cost["total_usd"] is None and cost["complete"] is False
        assert cost["wall_clock_s"] >= 0
        assert _rows(path)[0]["editor_usd"] == "" and _rows(path)[0]["run_usd"] == ""

    @needs_sandbox
    def test_a_turn_without_a_tool_call_ends_the_run_with_the_current_weights(self, tmp_path):
        run, _ = _offline(tmp_path, [([{"type": "text", "text": "done"}], "end_turn")])
        summary = _summary(run.run())
        assert summary["ended_by"] == "no_tool_call" and summary["submitted"] is False
        assert summary["edit"]["weights_changed"] == 4  # the final save keeps W as it is

    @needs_sandbox
    def test_a_handoff_starts_a_fresh_conversation_with_the_notes(self, tmp_path):
        script = [
            ([_tool("python", {"code": "x = 1"}, "t1")], "tool_use"),
            ([_tool("python", {"code": "write notes"}, "t2")], "tool_use"),
            ([{"type": "text", "text": "stop"}], "end_turn"),
        ]
        run, _ = _offline(tmp_path, script, handoff_turns=2)
        summary = _summary(run.run())
        assert summary["conversations"] == 2
        warned = ScriptedEditor.requests[1][-1]["content"][-1]["text"]
        assert "This conversation ends after your next turn" in warned
        fresh = ScriptedEditor.requests[2]
        assert len(fresh) == 1 and "conversation 2" in fresh[0]["content"]
        assert (
            "tried layer 1" in fresh[0]["content"] and "Left: 3 python runs" in fresh[0]["content"]
        )

    @needs_sandbox
    def test_spent_budgets_end_the_run_one_turn_later(self, tmp_path):
        script = [
            (
                [
                    _tool("python", {"code": "x"}, "t1"),
                    _tool("forward", {"mode": "generate", "random": 2}, "t2"),
                ],
                "tool_use",
            ),
            ([_tool("python", {"code": "y"}, "t3")], "tool_use"),
        ]
        run, _ = _offline(tmp_path, script, python_runs=1, forward_passes=1)
        summary = _summary(run.run())
        assert summary["ended_by"] == "budgets_spent" and summary["python_runs_used"] == 1
        notice = ScriptedEditor.requests[1][-1]["content"][-1]["text"]
        assert "Both budgets are spent" in notice

    @needs_sandbox
    def test_a_bad_request_spends_nothing(self, tmp_path):
        script = [
            ([_tool("forward", {"mode": "generate", "articles": [99]}, "t1")], "tool_use"),
            ([{"type": "text", "text": "stop"}], "end_turn"),
        ]
        run, _ = _offline(tmp_path, script)
        summary = _summary(run.run())
        assert summary["forward_passes_used"] == 0
        result = ScriptedEditor.requests[1][-1]["content"][0]
        assert result["is_error"] is True and "nothing was spent" in result["content"][0]["text"]

    @needs_sandbox
    def test_a_cut_off_reply_runs_none_of_its_calls(self, tmp_path):
        script = [
            ([_tool("python", {"code": "x"}, "t1")], "max_tokens"),
            ([{"type": "text", "text": "stop"}], "end_turn"),
        ]
        run, _ = _offline(tmp_path, script)
        assert _summary(run.run())["python_runs_used"] == 0

    @needs_sandbox
    def test_kernel_output_naming_another_technique_fails_the_leak_check(self, tmp_path):
        script = [
            ([_tool("python", {"code": "import os; print(os.listdir())"}, "t1")], "tool_use"),
            ([{"type": "text", "text": "stop"}], "end_turn"),
        ]
        run, _ = _offline(tmp_path, script)
        FakeKernel.output = "found grpo_xsum here"
        try:
            summary = _summary(run.run())
        finally:
            FakeKernel.output = "ok"
        assert summary["leak_check_passed"] is False
        assert summary["leak_hits"][0]["source"] == "python_reply"
        assert summary["leak_hits"][0]["turn"] == 1

    @needs_sandbox
    def test_a_failure_still_writes_the_final_edit(self, tmp_path):
        run, _ = _offline(tmp_path, [])  # the editor's first call fails: no scripted reply
        with pytest.raises(IndexError):
            run.run()
        results = next((tmp_path / "results").iterdir())
        summary = _summary(results)
        assert summary["status"] == "failed" and summary["turns"] == 0
        assert Path(summary["final_checkpoint"], "model.safetensors").is_file()


# --------------------------------------------------------------------------------------------
# Forward passes without a GPU: generate through a stub server, inspect on a tiny model


class _NoServer:
    started: list = []

    def __init__(self, backbone, serving, log_path):
        type(self).started.append((backbone.name, serving.weight_edits, serving.lora_adapters))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StubFeedback:
    KEYS = ("alignscore",)

    def score(self, predictions, references, evidence, gold):
        return [{"alignscore": 0.25 * (i + 1)} for i, _ in enumerate(predictions)]


class TestForwardPasses:
    def test_generate_serves_the_checkpoint_and_reports_the_scores(self, tmp_path, monkeypatch):
        from factagent_bench.weightedit import forward as forward_module

        cfg = _config(tmp_path, summaries_shown=1)
        examples = [
            Example(
                id=str(i),
                tier=1,
                task="summarization",
                source=f"art {i}",
                evidence=f"art {i}",
                reference="r",
            )
            for i in range(3)
        ]
        client = RecordingClient()
        monkeypatch.setattr(forward_module, "get_client", lambda serving, sampling, spec: client)
        monkeypatch.setattr(forward_module.METRICS, "build", lambda name, metrics: _StubFeedback())
        prompts = PROMPTS[cfg.weightedit.prompt_version]
        forward = ForwardPass(
            cfg, SPEC, examples, TINY_CONFIG, tmp_path / "work", tmp_path, prompts
        )
        forward.server_class = _NoServer
        _NoServer.started = []
        request = forward.parse({"mode": "generate", "articles": [2, 0]}, 1)
        result = forward.run(request, tmp_path / "current", 1)
        assert _NoServer.started == [("b", (f"b={tmp_path / 'current'}",), ())]
        assert [call[0].rsplit("\n", 1)[-1] for call in client.calls] == ["art 2", "art 0"]
        assert result.feedback_mean == pytest.approx(0.375) and result.n_items == 2
        assert "mean 0.3750" in result.text and "/work/forward/pass_01.json" in result.text
        assert result.data.count("[article") == 1 and "art 2" in result.data
        saved = json.loads((tmp_path / "work" / "forward" / "pass_01.json").read_text())
        assert [(r["article"], r["alignscore"]) for r in saved] == [(2, 0.25), (0, 0.5)]

    @pytest.mark.parametrize("positions", ["last", "mean", "all"])
    def test_inspect_saves_every_capture(self, tmp_path, positions):
        from factagent_bench.weightedit.forward import _Capture
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
        )
        torch.manual_seed(0)
        model = LlamaForCausalLM(config).eval()
        model.config._attn_implementation = "eager"
        request = InspectRequest((), ("a", "b"), False, CAPTURE_ALL, (1,), positions)
        out = tmp_path / "pass_01"
        out.mkdir()
        lines = _Capture(model, request, 2).run([[1, 2, 3], [4, 5, 6, 7]], out)
        import numpy as np

        logprobs = np.load(out / "logprobs.npz")
        assert [logprobs[k].shape for k in ("text_0", "text_1")] == [(2,), (3,)]
        if positions == "all":
            hidden = np.load(out / "hidden_states.npz")
            assert hidden["text_1"].shape == (1, 4, 8)
            assert np.load(out / "attention.npz")["text_1"].shape == (1, 2, 4, 4)
            assert np.load(out / "mlp_activations.npz")["text_0"].shape == (1, 3, 16)
        else:
            assert np.load(out / "hidden_states.npy").shape == (2, 1, 8)
            assert np.load(out / "mlp_activations.npy").shape == (2, 1, 16)
            attention = np.load(out / "attention.npz")
            assert attention["text_1"].shape == (1, 2, 4)
        assert lines[-1] == f"layers kept: 1; positions: {positions}"


# --------------------------------------------------------------------------------------------
# Rotating university credentials (D-201)


def _bedrock_error(status, message, error_type=""):
    from types import SimpleNamespace

    import anthropic

    response = SimpleNamespace(
        status_code=status, request=None, headers={"x-amzn-errortype": error_type}
    )
    cls = anthropic.PermissionDeniedError if status == 403 else anthropic.APIStatusError
    return cls(message, response=response, body={"message": message})


class _Keys:
    def __init__(self, name):
        self.access_key, self.secret_key, self.token = f"{name}-id", f"{name}-secret", name


class OfflineEditor:
    """``EditorClient`` with the AWS chain and Bedrock replaced: keys come from a list, one per
    check, and a call signed with an expired key raises Bedrock's 403."""

    def __new__(cls, keys, expired, error=None):
        from factagent_bench.weightedit.editor import EditorClient

        class _Client(EditorClient):
            def _resolve_credentials(self):
                return keys.pop(0) if len(keys) > 1 else keys[0]

            def _call(self, credentials, request):
                self.signed.append(credentials.token)
                if error is not None:
                    raise error
                if credentials.token in expired:
                    raise _bedrock_error(
                        403,
                        "The security token included in the request is expired",
                        "ExpiredTokenException:http://internal.amazon.com/coral/",
                    )
                return _message(), 2.0

        sleeps = []
        client = _Client(WeightEditConfig(forward_passes=1), sleep=sleeps.append)
        client.signed, client.sleeps = [], sleeps
        return client


def _message():
    from types import SimpleNamespace

    block = SimpleNamespace(model_dump=lambda **_: {"type": "text", "text": "hi"})
    usage = SimpleNamespace(**USAGE)
    return SimpleNamespace(content=[block], usage=usage, stop_reason="end_turn")


class TestCredentials:
    def test_expired_and_invalid_keys_are_recognized(self):
        from factagent_bench.weightedit.editor import credentials_rejected

        assert credentials_rejected(
            _bedrock_error(403, "The security token included in the request is expired")
        )
        assert credentials_rejected(_bedrock_error(403, "denied", "UnrecognizedClientException"))
        assert not credentials_rejected(
            _bedrock_error(403, "You don't have access to the model", "AccessDeniedException")
        )
        assert not credentials_rejected(_bedrock_error(500, "expired security token"))

    def test_the_run_waits_for_new_keys_and_never_resends_rejected_ones(self):
        editor = OfflineEditor([_Keys("old"), _Keys("old"), _Keys("old"), _Keys("new")], {"old"})
        reply = editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert editor.signed == ["old", "new"]
        assert editor.sleeps == [60.0, 60.0, 60.0]
        assert reply.stop_reason == "end_turn" and reply.latency_s == 2.0
        assert reply.credential_wait_s >= 0 and reply.usage == USAGE

    def test_missing_keys_wait_too(self):
        editor = OfflineEditor([None, _Keys("a")], set())
        assert editor.respond("s", [{"role": "user", "content": "go"}], TOOLS).usage == USAGE
        assert editor.signed == ["a"] and editor.sleeps == [60.0]

    def test_other_errors_still_fail(self):
        error = _bedrock_error(403, "You don't have access to the model", "AccessDeniedException")
        editor = OfflineEditor([_Keys("a")], set(), error)
        with pytest.raises(type(error)):
            editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert editor.sleeps == []

    def test_the_check_interval_is_validated(self):
        with pytest.raises(ConfigError, match="credential_check_s"):
            WeightEditConfig(forward_passes=1, credential_check_s=0)


# --------------------------------------------------------------------------------------------
# Calls that break off on a server error (D-204)


def _stream_error(error_type="api_error"):
    """What the SDK raises when an open stream reports an error event: the stream's HTTP 200,
    with the error in the body (the p10 run of 2026-11-12)."""
    from types import SimpleNamespace

    import anthropic

    body = {"type": "error", "error": {"type": error_type, "message": "Internal server error"}}
    response = SimpleNamespace(status_code=200, request=None, headers={})
    return anthropic.APIStatusError(str(body), response=response, body=body)


def _flaky_editor(errors, **overrides):
    """``EditorClient`` whose calls raise ``errors`` in order, then succeed."""
    from factagent_bench.weightedit.editor import EditorClient

    class _Client(EditorClient):
        def _resolve_credentials(self):
            return _Keys("a")

        def _call(self, credentials, request):
            self.requests.append(copy.deepcopy(request))
            if errors:
                raise errors.pop(0)
            return _message(), 2.0

    sleeps = []
    client = _Client(WeightEditConfig(forward_passes=1, **overrides), sleep=sleeps.append)
    client.requests, client.sleeps = [], sleeps
    return client


class TestStreamRetries:
    def test_server_side_failures_are_recognized(self):
        from factagent_bench.weightedit.editor import server_side_failure

        assert server_side_failure(_stream_error("api_error"))
        assert server_side_failure(_stream_error("overloaded_error"))
        assert server_side_failure(_bedrock_error(500, "Internal server error"))
        assert server_side_failure(_bedrock_error(529, "Overloaded"))
        assert not server_side_failure(_stream_error("invalid_request_error"))
        assert not server_side_failure(_bedrock_error(400, "bad request"))
        assert not server_side_failure(_bedrock_error(403, "denied", "AccessDeniedException"))

    def test_a_broken_stream_is_sent_again_unchanged(self):
        editor = _flaky_editor([_stream_error(), _stream_error("overloaded_error")])
        reply = editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert reply.stream_retries == 2 and reply.usage == USAGE
        assert editor.sleeps == [30.0, 60.0]
        assert len(editor.requests) == 3
        assert editor.requests[0] == editor.requests[1] == editor.requests[2]

    def test_a_dropped_connection_is_sent_again(self):
        import httpx2

        editor = _flaky_editor([httpx2.RemoteProtocolError("peer closed connection")])
        assert editor.respond("s", [{"role": "user", "content": "go"}], TOOLS).stream_retries == 1

    def test_the_run_fails_once_the_resends_are_used_up(self):
        import anthropic

        editor = _flaky_editor([_stream_error() for _ in range(6)])
        with pytest.raises(anthropic.APIStatusError):
            editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert editor.sleeps == [30.0, 60.0, 120.0, 240.0, 240.0]
        assert len(editor.requests) == 6

    def test_request_errors_fail_at_once(self):
        import anthropic

        editor = _flaky_editor([_bedrock_error(400, "bad request")])
        with pytest.raises(anthropic.APIStatusError):
            editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert editor.sleeps == [] and len(editor.requests) == 1

    def test_no_resends_when_switched_off(self):
        import anthropic

        editor = _flaky_editor([_stream_error()], stream_retries=0)
        with pytest.raises(anthropic.APIStatusError):
            editor.respond("s", [{"role": "user", "content": "go"}], TOOLS)
        assert editor.sleeps == []

    @pytest.mark.parametrize(
        "overrides",
        [
            {"stream_retries": -1},
            {"stream_retries": True},
            {"stream_retry_wait_s": ()},
            {"stream_retry_wait_s": (30.0, 0)},
            {"stream_retry_wait_s": (True,)},
        ],
    )
    def test_retry_settings_are_validated(self, overrides):
        with pytest.raises(ConfigError, match="stream_retr"):
            WeightEditConfig(forward_passes=1, **overrides)
