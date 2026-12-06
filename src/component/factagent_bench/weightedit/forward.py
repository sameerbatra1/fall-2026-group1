"""The T6 editor's forward passes: summaries scored on practice articles, or the model's internals.

``generate`` serves the saved weights with vLLM exactly as T6 is evaluated -- the same 4-bit
serving, T0's prompt and the backbone's own sampling settings -- and scores each summary with the
feedback metric against its article (D-200). ``inspect`` loads the same weights in 4-bit through
transformers and saves the arrays the editor asks for into its working folder.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from ..agents import TEMPLATES
from ..config import AgentConfig, ExperimentConfig
from ..logging_utils import get_logger
from ..registry import AGENTS, METRICS, TOPOLOGIES
from ..seeding import MAX_SEED, make_sampling_rng
from ..serving import BackboneSpec, VLLMServer, get_client, load_4bit_model
from ..types import Example
from .prompts import PromptSet
from .sandbox import SANDBOX_WORK

__all__ = [
    "CAPTURES",
    "ForwardPass",
    "GenerateRequest",
    "InspectRequest",
    "PassResult",
    "POSITIONS",
    "RequestError",
]

logger = get_logger(__name__)

#: What ``inspect`` can save, and how it keeps token positions.
CAPTURES = ("hidden_states", "mlp_activations", "attention", "logprobs")
POSITIONS = ("last", "mean", "all")
#: Bytes per saved value: activations and attention as float16, log-probabilities as float32.
_HALF_BYTES = 2
_LOGPROB_BYTES = 8  # a float32 log-probability and an int32 token ID per token


class RequestError(ValueError):
    """A forward request that cannot be run; nothing is spent."""


@dataclass(frozen=True, slots=True)
class GenerateRequest:
    """Summarize practice articles.

    Attributes:
        indices: Practice article numbers, in the order requested.
        show: The numbers whose summaries the reply shows.
    """

    indices: tuple[int, ...]
    show: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InspectRequest:
    """Read texts and save internals.

    Attributes:
        articles: Practice article numbers, each wrapped in T0's prompt and the chat template.
        texts: The editor's own texts.
        chat: Whether ``texts`` are wrapped in the chat template as user messages.
        capture: What to save.
        layers: Selected layers, or None for all.
        positions: Which token positions to keep.
    """

    articles: tuple[int, ...]
    texts: tuple[str, ...]
    chat: bool
    capture: tuple[str, ...]
    layers: tuple[int, ...] | None
    positions: str


@dataclass(frozen=True, slots=True)
class PassResult:
    """One spent forward pass.

    Attributes:
        text: The reply's own wording; checked by the leak check.
        data: Article texts and summaries shown in the reply; data, not checked.
        gpu_s: Seconds the pass held the GPU.
        n_items: Articles summarized or texts read.
        feedback_mean: Mean feedback score of a ``generate`` pass; None for ``inspect``.
    """

    text: str
    data: str
    gpu_s: float
    n_items: int
    feedback_mean: float | None


def _derived_seed(seed: int, pass_index: int) -> int:
    digest = hashlib.sha256(f"{seed}:forward:{pass_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (MAX_SEED + 1)


class ForwardPass:
    """Runs the editor's forward passes for one T6 run.

    Args:
        cfg: The resolved run config, with ``data``, ``topology`` and ``weightedit`` groups.
        backbone: The backbone being edited.
        examples: The practice pool, in the frozen pool's order; article ``n`` is ``examples[n]``.
        model_config: The backbone's ``config.json``.
        work: The run's working folder on the host (the kernel's ``/work``).
        log_dir: Where vLLM's server logs go; outside ``work``, so the editor never reads them.
        prompts: The reply templates.
    """

    #: Server lifecycle for generation. Tests substitute one that launches nothing.
    server_class: ClassVar[type[VLLMServer]] = VLLMServer

    def __init__(
        self,
        cfg: ExperimentConfig,
        backbone: BackboneSpec,
        examples: Sequence[Example],
        model_config: Mapping[str, Any],
        work: Path,
        log_dir: Path,
        prompts: PromptSet,
    ) -> None:
        self._cfg = cfg
        self._edit = cfg.weightedit
        self._backbone = backbone
        self._examples = list(examples)
        self._layers = int(model_config["num_hidden_layers"])
        self._hidden = int(model_config["hidden_size"])
        self._intermediate = int(model_config["intermediate_size"])
        self._heads = int(model_config["num_attention_heads"])
        self._work = work
        self._log_dir = log_dir
        self._prompts = prompts
        self._template = TEMPLATES[cfg.data.name]
        metric_class = METRICS.get(self._edit.feedback_metric)
        if len(metric_class.KEYS) != 1:
            raise ValueError(f"feedback metric {self._edit.feedback_metric!r} must emit one key")
        self._metric_key = metric_class.KEYS[0]
        self.metric_label = metric_class.__name__

    def parse(
        self, tool_input: Mapping[str, Any], pass_index: int
    ) -> GenerateRequest | InspectRequest:
        """Check a ``forward`` call's input against the limits, before anything is spent.

        Args:
            tool_input: The call's input.
            pass_index: The pass this would be; seeds a ``random`` draw.

        Returns:
            The request.

        Raises:
            RequestError: If the input breaks a limit or names an unknown article or layer.
        """
        mode = tool_input.get("mode")
        if mode == "generate":
            return self._parse_generate(tool_input, pass_index)
        if mode == "inspect":
            return self._parse_inspect(tool_input)
        raise RequestError(f"mode must be generate or inspect, got {mode!r}")

    def run(
        self, request: GenerateRequest | InspectRequest, checkpoint: Path, pass_index: int
    ) -> PassResult:
        """Spend one forward pass on the checkpoint.

        Args:
            request: From :meth:`parse`.
            checkpoint: The servable checkpoint of the saved weights.
            pass_index: This pass's number, from 1.

        Returns:
            The reply and what the pass cost.
        """
        started = time.perf_counter()
        if isinstance(request, GenerateRequest):
            text, data, n, mean = self._generate(request, checkpoint, pass_index)
        else:
            text, data, n, mean = self._inspect(request, checkpoint, pass_index), "", 0, None
            n = len(request.articles) + len(request.texts)
        _release_gpu_memory()
        return PassResult(text, data, time.perf_counter() - started, n, mean)

    def _parse_generate(self, tool_input: Mapping[str, Any], pass_index: int) -> GenerateRequest:
        articles = tool_input.get("articles")
        count = tool_input.get("random")
        if (articles is None) == (count is None):
            raise RequestError("generate needs either articles or random, not both")
        if count is not None:
            if type(count) is not int or not 1 <= count <= self._edit.generate_max_articles:
                raise RequestError(
                    f"random must be between 1 and {self._edit.generate_max_articles}"
                )
            rng = make_sampling_rng(_derived_seed(self._cfg.run.seed, pass_index))
            indices = tuple(rng.sample(range(len(self._examples)), count))
        else:
            indices = self._articles(articles, self._edit.generate_max_articles)
        show = tool_input.get("show")
        if show is None:
            shown = indices[: self._edit.summaries_shown]
        else:
            if not isinstance(show, list) or any(i not in indices for i in show):
                raise RequestError("show must list numbers from the requested articles")
            shown = tuple(dict.fromkeys(show))[: self._edit.summaries_shown]
        return GenerateRequest(indices, shown)

    def _parse_inspect(self, tool_input: Mapping[str, Any]) -> InspectRequest:
        articles = self._articles(tool_input.get("articles") or [], self._edit.inspect_max_texts)
        texts = tool_input.get("texts") or []
        if not isinstance(texts, list) or any(not isinstance(t, str) or not t for t in texts):
            raise RequestError("texts must be a list of non-empty strings")
        if not articles and not texts:
            raise RequestError("inspect needs articles or texts")
        if len(articles) + len(texts) > self._edit.inspect_max_texts:
            raise RequestError(f"inspect reads at most {self._edit.inspect_max_texts} texts")
        capture = tuple(dict.fromkeys(tool_input.get("capture") or []))
        if not capture or any(c not in CAPTURES for c in capture):
            raise RequestError(f"capture must list some of {', '.join(CAPTURES)}")
        positions = tool_input.get("positions", "last")
        if positions not in POSITIONS:
            raise RequestError(f"positions must be one of {', '.join(POSITIONS)}")
        layers = tool_input.get("layers")
        if layers is not None:
            top = self._layers if capture == ("hidden_states",) else self._layers - 1
            if (
                not isinstance(layers, list)
                or not layers
                or any(type(i) is not int or not 0 <= i <= top for i in layers)
            ):
                raise RequestError(f"layers must be integers from 0 to {top}")
            layers = tuple(dict.fromkeys(layers))
        return InspectRequest(
            articles, tuple(texts), bool(tool_input.get("chat", False)), capture, layers, positions
        )

    def _articles(self, articles: Any, limit: int) -> tuple[int, ...]:
        if not isinstance(articles, list) or any(
            type(i) is not int or not 0 <= i < len(self._examples) for i in articles
        ):
            raise RequestError(f"articles must be numbers from 0 to {len(self._examples) - 1}")
        if len(articles) > limit:
            raise RequestError(f"at most {limit} articles per pass")
        return tuple(articles)

    def _generate(
        self, request: GenerateRequest, checkpoint: Path, pass_index: int
    ) -> tuple[str, str, int, float | None]:
        serving = dataclasses.replace(
            self._cfg.serving,
            lora_adapters=(),
            weight_edits=(f"{self._backbone.name}={checkpoint}",),
        )
        client = get_client(serving, self._cfg.sampling, self._backbone)
        agent_cfg = AgentConfig(dataset=self._cfg.data.name, seed=self._cfg.run.seed)
        agents = {"generator": AGENTS.build("generator", agent_cfg, client)}
        topology = TOPOLOGIES.build(self._cfg.topology.name, self._cfg.topology)
        examples = [self._examples[i] for i in request.indices]
        log_path = self._log_dir / f"vllm_pass{pass_index:02d}.log"
        with self.server_class(self._backbone, serving, log_path):
            results = [topology.run(example, agents) for example in examples]
        scores = self._score([r.output for r in results], examples)
        records = [
            {
                "article": index,
                "summary": result.output,
                self._metric_key: score,
                "completion_tokens": result.token_cost.completion_tokens,
                "finish_reason": result.finish_reason,
            }
            for index, result, score in zip(request.indices, results, scores, strict=True)
        ]
        out = self._work / "forward" / f"pass_{pass_index:02d}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        scored = [s for s in scores if s is not None]
        mean = statistics.fmean(scored) if scored else None
        text = self._prompts.generate_header.format(
            index=pass_index,
            total=self._edit.forward_passes,
            n=len(records),
            metric=self.metric_label,
            mean=_fmt(mean),
            std=_fmt(statistics.pstdev(scored) if scored else None),
            median=_fmt(statistics.median(scored) if scored else None),
            min=_fmt(min(scored) if scored else None),
            max=_fmt(max(scored) if scored else None),
            n_scored=len(scored),
            n_blank=len(scores) - len(scored),
            mean_tokens=_fmt(statistics.fmean(r["completion_tokens"] for r in records)),
            n_cap=sum(r["finish_reason"] == "length" for r in records),
            max_tokens=self._cfg.sampling.max_tokens,
            path=f"{SANDBOX_WORK}/forward/{out.name}",
        )
        by_index = {r["article"]: r for r in records}
        data = "".join(
            self._prompts.generate_item.format(
                index=i,
                metric=self.metric_label,
                score=_fmt(by_index[i][self._metric_key]),
                summary=by_index[i]["summary"],
                article=self._examples[i].source,
            )
            for i in request.show
        )
        return text, data, len(records), mean

    def _score(self, outputs: list[str], examples: list[Example]) -> list[float | None]:
        """Feedback scores; a blank summary is a generation failure and is not scored."""
        scores: list[float | None] = [None] * len(outputs)
        keep = [i for i, output in enumerate(outputs) if output.strip()]
        if not keep:
            return scores
        metric = METRICS.build(self._edit.feedback_metric, self._cfg.metrics)
        rows = metric.score(
            [outputs[i] for i in keep],
            [examples[i].reference for i in keep],
            [examples[i].evidence for i in keep],
            [examples[i].gold for i in keep],
        )
        for i, row in zip(keep, rows, strict=True):
            scores[i] = float(row[self._metric_key])
        del metric
        return scores

    def _inspect(self, request: InspectRequest, checkpoint: Path, pass_index: int) -> str:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
        ids = self._token_ids(request, tokenizer)
        needed = self._bytes_needed(request, [len(t) for t in ids])
        limit = self._edit.python_memory_gb * 1024**3
        if needed > limit:
            raise RequestError(
                f"the arrays would take {needed / 1024**3:.1f} GiB; the kernel has "
                f"{self._edit.python_memory_gb} GiB. Ask for fewer texts, layers or positions"
            )
        attention = "attention" in request.capture
        model, _ = load_4bit_model(
            self._backbone,
            self._edit.quant_type,
            self._edit.double_quant,
            self._edit.compute_dtype,
            local_dir=str(checkpoint),
            attn_implementation="eager" if attention else None,
        )
        out = self._work / "inspect" / f"pass_{pass_index:02d}"
        out.mkdir(parents=True, exist_ok=True)
        files = _Capture(model, request, self._layers).run(ids, out)
        tokens = [tokenizer.convert_ids_to_tokens(t) for t in ids]
        (out / "tokens.json").write_text(
            json.dumps({"token_ids": ids, "tokens": tokens}, ensure_ascii=False), encoding="utf-8"
        )
        files.append(f"{SANDBOX_WORK}/inspect/{out.name}/tokens.json: token IDs and tokens")
        del model
        return self._prompts.inspect_header.format(
            index=pass_index,
            total=self._edit.forward_passes,
            n=len(ids),
            n_tokens=sum(len(t) for t in ids),
            files="\n".join(f"- {line}" for line in files),
        )

    def _token_ids(self, request: InspectRequest, tokenizer: Any) -> list[list[int]]:
        ids = [
            _chat_ids(tokenizer, self._template.messages(self._examples[i], self._cfg.run.seed))
            for i in request.articles
        ]
        for text in request.texts:
            if request.chat:
                ids.append(_chat_ids(tokenizer, [{"role": "user", "content": text}]))
            else:
                ids.append([int(t) for t in tokenizer(text)["input_ids"]])
        return ids

    def _bytes_needed(self, request: InspectRequest, lengths: list[int]) -> int:
        n, tokens = len(lengths), sum(lengths)
        squares = sum(length * length for length in lengths)
        every = request.positions == "all"
        layers = len(request.layers) if request.layers is not None else None
        total = 0
        for capture in request.capture:
            if capture == "logprobs":
                total += tokens * _LOGPROB_BYTES
            elif capture == "hidden_states":
                count = layers or self._layers + 1
                total += count * self._hidden * (tokens if every else n) * _HALF_BYTES
            elif capture == "mlp_activations":
                count = layers or self._layers
                total += count * self._intermediate * (tokens if every else n) * _HALF_BYTES
            else:
                count = layers or self._layers
                total += count * self._heads * (squares if every else tokens) * _HALF_BYTES
        return total


class _Capture:
    """Runs one model over token sequences and saves the requested arrays."""

    def __init__(self, model: Any, request: InspectRequest, n_layers: int) -> None:
        self._model = model
        self._request = request
        self._n_layers = n_layers

    def run(self, ids: list[list[int]], out: Path) -> list[str]:
        """Run the forward pass on ``ids``, save the requested captures under ``out``, and
        return one line per saved array (its sandbox path and shape) for the editor."""
        import numpy as np
        import torch

        request = self._request
        kept: dict[str, list[Any]] = {name: [] for name in request.capture}
        mlp_inputs: dict[int, Any] = {}
        hooks = []
        if "mlp_activations" in request.capture:
            for index in self._selected(self._n_layers):
                module = self._model.model.layers[index].mlp.down_proj
                hooks.append(
                    module.register_forward_pre_hook(
                        lambda _m, args, index=index: mlp_inputs.__setitem__(index, args[0])
                    )
                )
        try:
            with torch.no_grad():
                for sequence in ids:
                    tensor = torch.tensor([sequence], device=self._model.device)
                    output = self._model(
                        tensor,
                        output_hidden_states="hidden_states" in request.capture,
                        output_attentions="attention" in request.capture,
                    )
                    self._keep(kept, output, mlp_inputs, sequence, np, torch)
        finally:
            for hook in hooks:
                hook.remove()
        return self._save(kept, out, np)

    def _selected(self, available: int) -> list[int]:
        layers = self._request.layers
        return list(range(available)) if layers is None else [i for i in layers if i < available]

    def _reduce(self, stacked: Any, np: Any) -> Any:
        """[layers, tokens, ...] reduced over tokens as ``positions`` says, as float16 numpy."""
        positions = self._request.positions
        if positions == "last":
            stacked = stacked[:, -1]
        elif positions == "mean":
            stacked = stacked.float().mean(dim=1)
        return stacked.float().cpu().numpy().astype(np.float16)

    def _keep(
        self,
        kept: dict[str, list[Any]],
        output: Any,
        mlp_inputs: dict[int, Any],
        sequence: list[int],
        np: Any,
        torch: Any,
    ) -> None:
        if "hidden_states" in kept:
            chosen = self._selected(self._n_layers + 1)
            states = torch.stack([output.hidden_states[i][0] for i in chosen])
            kept["hidden_states"].append(self._reduce(states, np))
        if "mlp_activations" in kept:
            acts = torch.stack([mlp_inputs[i][0] for i in self._selected(self._n_layers)])
            kept["mlp_activations"].append(self._reduce(acts, np))
        if "attention" in kept:
            # [layers, heads, query, key]. ``last`` and ``mean`` reduce over query positions and
            # keep every key: [layers, heads, key]. ``all`` keeps the whole pattern.
            att = torch.stack([output.attentions[i][0] for i in self._selected(self._n_layers)])
            if self._request.positions == "all":
                kept["attention"].append(att.float().cpu().numpy().astype(np.float16))
            else:
                reduced = self._reduce(att.transpose(1, 2), np)
                kept["attention"].append(reduced)
        if "logprobs" in kept:
            logits = output.logits[0, :-1].float()
            targets = torch.tensor(sequence[1:], device=logits.device)
            values = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
            kept["logprobs"].append(values.cpu().numpy().astype(np.float32))

    def _save(self, kept: dict[str, list[Any]], out: Path, np: Any) -> list[str]:
        lines = []
        for name, arrays in kept.items():
            uniform = len({a.shape for a in arrays}) == 1
            if uniform and name != "logprobs":
                path = out / f"{name}.npy"
                np.save(path, np.stack(arrays))
                shape = list(np.stack(arrays).shape)
                lines.append(f"{SANDBOX_WORK}/inspect/{out.name}/{path.name}: shape {shape}")
            else:
                path = out / f"{name}.npz"
                np.savez(path, **{f"text_{i}": a for i, a in enumerate(arrays)})
                lines.append(
                    f"{SANDBOX_WORK}/inspect/{out.name}/{path.name}: one array per text "
                    f"(keys text_0 ...), first shape {list(arrays[0].shape)}"
                )
        layers = self._request.layers
        lines.append(
            "layers kept: "
            + ("all" if layers is None else ", ".join(map(str, layers)))
            + f"; positions: {self._request.positions}"
        )
        return lines


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Token IDs of a conversation in the chat template, ending where the reply would start."""
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )
    return [int(t) for t in encoded["input_ids"]]


def _fmt(value: float | None) -> str:
    """A score as the reply shows it; display only."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.4f}"


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
