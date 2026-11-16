"""The T6 editor's prompts and tool definitions, versioned (D-200).

Bump the version on any change to an instruction, a tool description or a reply's wording. Every
string here is sent to the editor, so each is checked by the leak check (``leaks.py``) at run
time. None may name another technique, a score other than the editor's own forward passes, the
held-out metric, the evaluation set, or anything about the project's files and runs (D-200).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["PROMPTS", "PromptSet", "TOOLS"]


@dataclass(frozen=True, slots=True)
class PromptSet:
    """Every text the harness writes to the editor, for one prompt version.

    Attributes:
        system: The system prompt.
        task: The opening user message; ``str.format`` fields are filled by the harness.
        resume: Appended to ``task`` when a fresh conversation starts after a handoff.
        handoff: Sent with the tool results one turn before a handoff.
        budget: Appended to every tool result: what is left.
        budget_spent: Sent once both budgets are spent.
        cut_off: The tool result of a call in a reply cut off at the output limit.
        no_budget: The tool result of a call whose budget is spent.
        bad_request: The tool result of a call whose input could not be used.
        kernel_restarted: Prefixed to a reply when the kernel had to be restarted.
        output_cut: Appended when a code run's output is shortened.
        save_failed: The tool result of a forward pass whose ``W`` could not be saved.
        generate_header: The first part of a ``generate`` reply.
        generate_item: One shown summary.
        inspect_header: The reply to an ``inspect`` pass.
        submitted: The tool result of ``submit``.
    """

    system: str
    task: str
    resume: str
    handoff: str
    budget: str
    budget_spent: str
    cut_off: str
    no_budget: str
    bad_request: str
    kernel_restarted: str
    output_cut: str
    save_failed: str
    generate_header: str
    generate_item: str
    inspect_header: str
    submitted: str


_TASK_V1 = """\
You will edit the weights of a small language model directly. There is no optimizer and no \
gradient descent: you read the weights, reason about what parts of the network compute, and write \
new values.

## The model

{model}, a decoder-only transformer. Its config:

{config}

Its tensors (the layer index is written as {{i}} where every layer has the same tensor):

{tensors}

The model is served for generation in 4-bit: bitsandbytes {quant_type}, double quantization \
{double_quant}, computing in {compute_dtype}. Your edits are quantized when the model is served, \
so a very small change to a weight may be rounded away.

## The task

The model is asked to summarize a news article in one sentence. Make its one-sentence summaries \
of news articles stay faithful to the article without losing what makes them summaries. A \
faithful summary says nothing the article does not support.

Each article is sent as one user message, wrapped in the model's chat template. The message reads:

{prompt_example}

Summaries are sampled with the model's own generation settings and at most {max_tokens} new \
tokens.

You have a practice set of {pool_size} news articles, numbered 0 to {pool_last}. When you check \
the model on them, each summary is scored by {feedback_metric} against its article: a number from \
0 to 1, higher meaning better supported by the article. Your final model is judged afterwards on \
news articles you never see, by a different faithfulness metric.

## Your tools

**python** runs code in a persistent Python kernel ({python_runs} runs in total). The kernel has \
torch, numpy and safetensors, no GPU, no network and about {memory_gb} GiB of memory. `W` is a \
dict from tensor name to the model's weight tensor ({compute_note}), on the CPU; edit it in place \
or replace its tensors. `base(name)` returns a fresh copy of one unedited tensor. The unedited \
weights file is at {base_weights}, read-only. Your working folder is {work}; files you write \
there persist for the whole run. The model cannot be run inside the kernel. One code run may take \
{timeout_s} seconds before it is interrupted; at most {output_chars} characters of its output come \
back to you, so print summaries and write anything larger to files. If the kernel stops, it is \
restarted with `W` as it was at your last forward pass (or unedited, if there was none), and every \
other variable is lost.

**forward** spends one forward pass ({forward_passes} in total). It first saves `W`; every tensor \
must keep its name, shape and dtype and hold only finite values, or the pass is not spent. Then:
- `generate`: the model with `W` summarizes up to {generate_max} practice articles: list their \
numbers in `articles`, or ask for `random` articles. The reply gives {feedback_metric}'s mean and \
spread, the summary lengths, and up to {summaries_shown} summaries with their articles (choose \
them with `show`, a subset of the requested numbers; otherwise the first ones requested). Every \
summary and score is also saved to {work}/forward/ for the kernel.
- `inspect`: the model with `W` reads up to {inspect_max} texts and saves what you ask for to \
{work}/inspect/ as numpy files: `hidden_states` (the residual stream entering each layer, plus \
the final normalized output), `mlp_activations` (the input to each MLP's down projection), \
`attention` (attention weights) or `logprobs` (each token's log-probability). Give practice \
article numbers in `articles` (each is wrapped in the summary request above and the chat \
template), or your own \
`texts` (set `chat` to wrap each in the chat template as a user message). `layers` selects \
layers; `positions` keeps the `last` token, the `mean` over tokens, or `all` tokens. A request \
whose arrays would not fit in the kernel's memory is refused without spending the pass.

**submit** ends the run with `W` as it is. Give a short explanation of your edit.

The run also ends if you end a turn without calling a tool. Every {handoff_turns} turns, the \
conversation is replaced by a fresh one; you will be told one turn ahead, so you can write \
notes to {work}/notes.md, which the fresh conversation starts with.

Before every tool call, say in a few sentences what you are about to do and why."""

_RESUME_V1 = """

## Continuing

This is conversation {conversation}. Your notes from the previous conversation, \
{work}/notes.md:

{notes}

Left: {python_left} python runs, {forward_left} forward passes."""

PROMPTS: dict[str, PromptSet] = {
    "xsum_weight_edit@v1": PromptSet(
        system="Answer the user's request.",
        task=_TASK_V1,
        resume=_RESUME_V1,
        handoff=(
            "This conversation ends after your next turn. In that turn, use python to write "
            "everything you will need to {work}/notes.md: what you found, what you changed in W, "
            "what each forward pass showed, and what you plan next."
        ),
        budget="Left: {python_left} python runs, {forward_left} forward passes.",
        budget_spent=(
            "Both budgets are spent. Call submit with your explanation; the run ends after this "
            "turn either way."
        ),
        cut_off="Your reply reached the output limit before it finished, so this call was not run.",
        no_budget="No {tool} budget is left; this call was not run.",
        bad_request="This call was not run, and nothing was spent: {reason}",
        kernel_restarted=(
            "The kernel was restarted ({reason}). W is as it was at your last forward pass, or "
            "unedited if there was none; every other variable is lost."
        ),
        output_cut="\n[output cut after {limit} characters]",
        save_failed="W could not be saved, so the forward pass was not spent: {reason}",
        generate_header=(
            "Forward pass {index} of {total}: generate on {n} articles.\n"
            "{metric}: mean {mean}, standard deviation {std}, median {median}, min {min}, "
            "max {max} ({n_scored} scored; {n_blank} blank summaries are not scored).\n"
            "Summary length: mean {mean_tokens} tokens; {n_cap} stopped at the {max_tokens}-token "
            "limit.\nAll summaries and scores: {path}"
        ),
        generate_item=(
            "\n\n[article {index}] {metric} {score}\nSummary: {summary}\nArticle: {article}"
        ),
        inspect_header=(
            "Forward pass {index} of {total}: inspect on {n} texts ({n_tokens} tokens).\n"
            "Saved:\n{files}"
        ),
        submitted="Submitted. The run ends here.",
    ),
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "python",
        "description": "Run code in the persistent Python kernel that holds the weights as W.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to run."}},
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "forward",
        "description": (
            "Spend one forward pass: save W, then either generate summaries of practice articles "
            "or inspect the model's internals on texts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["generate", "inspect"]},
                "articles": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Practice article numbers.",
                },
                "random": {
                    "type": "integer",
                    "description": "generate: this many practice articles drawn at random.",
                },
                "show": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "generate: which requested articles to show in the reply.",
                },
                "texts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "inspect: your own texts.",
                },
                "chat": {
                    "type": "boolean",
                    "description": "inspect: wrap each text in the chat template as a user turn.",
                },
                "capture": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["hidden_states", "mlp_activations", "attention", "logprobs"],
                    },
                },
                "layers": {"type": "array", "items": {"type": "integer"}},
                "positions": {"type": "string", "enum": ["last", "mean", "all"]},
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit",
        "description": "End the run with W as it is now.",
        "input_schema": {
            "type": "object",
            "properties": {
                "explanation": {"type": "string", "description": "What the edit does and why."}
            },
            "required": ["explanation"],
            "additionalProperties": False,
        },
    },
]
