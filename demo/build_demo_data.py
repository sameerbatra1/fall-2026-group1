"""Build demo/fig/demo_data.js for the walkthrough viewer (demo/index.html) from run records.

Everything the viewer shows comes from results/<run_id>/ (manifest.json, summary.json,
metrics.csv, trace.jsonl) and the pinned dataset split the runs used. Each T1 prompt is rebuilt
with the package's own templates (the same code the runs executed). Under D-110 a feedback or
refine call is several chat messages: each worked example is an earlier (user, assistant) turn,
and the item under work is the final user message, opened by the template's target label. Each
run's recorded template versions must match the package's. Topology, backbone and seed come from
each manifest, never from the folder name.

    HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -I demo/build_demo_data.py \
        --out demo/fig/demo_data.js --articles 37409082 40834874 24735979 \
        --extra-random 3 --random-seed 123 --sample-config src/configs/data/tier1_xsum_sample.yaml \
        results/<run_id> [results/<run_id> ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import yaml
from datasets import load_dataset
from factagent_bench.agents.generator import REFINE_TEMPLATES, TEMPLATES
from factagent_bench.agents.self_feedback import FEEDBACK_TEMPLATES
from factagent_bench.agents.self_refine_examples import XSUM_SELF_REFINE_EXAMPLES

_FLOAT_FIELDS = ("minicheck", "alignscore", "wall_clock_s")
_INT_FIELDS = ("total_tokens", "prompt_tokens", "completion_tokens", "n_rounds")


def _data_source(run_dir: Path) -> tuple[str, str, str]:
    """The dataset path, revision and split the run read, from its resolved config."""
    config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    return config["data"]["hf_path"], config["data"]["hf_revision"], config["data"]["split"]


def _row(raw: dict[str, str]) -> dict[str, object]:
    row: dict[str, object] = {"output": raw["output"]}
    for key in _FLOAT_FIELDS:
        row[key] = round(float(raw[key]), 4) if raw.get(key) else None
    for key in _INT_FIELDS:
        row[key] = int(float(raw[key])) if raw.get(key) else None
    row["converged"] = raw["converged"] == "True" if raw.get("converged") else None
    return row


#: How a worked example's two chat messages are shown as one block in the viewer (display only).
TURN_JOIN = "\n\n--- the model's earlier reply in this worked example ---\n\n"


def _turn_parts(
    turns: tuple[tuple[str, str], ...], final: str, example_blocks: list[str]
) -> list[list[str]]:
    """[kind, value] parts of a D-110 call: one "example" per earlier turn, then the "query"."""
    parts: list[list[str]] = []
    for user, assistant in turns:
        piece = user + TURN_JOIN + assistant
        if piece not in example_blocks:
            example_blocks.append(piece)
        parts.append(["example", str(example_blocks.index(piece))])
    parts.append(["query", final])
    return parts


def _t1_calls(trace: list[dict], article: str, task: str, example_blocks: list[str]) -> list[dict]:
    """Every call of one T1 example: which prompt, its parts, the reply and its token counts."""
    item = SimpleNamespace(source=article)
    calls = []
    for i, message in enumerate(trace):
        history = [SimpleNamespace(role=m["role"], content=m["content"]) for m in trace[:i]]
        if message["role"] == "generator" and not history:
            kind, template = "draft", TEMPLATES[task]
            prompt = template.render(item)
            parts = [["instruction", template.instruction], ["query", article]]
            if template.instruction + "\n\n" + article != prompt:
                raise SystemExit(f"draft prompt does not match T0's template (call {i})")
        else:
            if message["role"] == "generator":
                kind, template = "refine", REFINE_TEMPLATES[task]
                prompt = template.render(item, history)
            else:
                kind, template = "feedback", FEEDBACK_TEMPLATES[task]
                prompt = template.render(item, history[-1].content)
            parts = _turn_parts(template.turns(), prompt, example_blocks)
            if article not in prompt or not prompt.startswith(template.instruction):
                raise SystemExit(f"final message does not hold the article ({kind}, call {i})")
        calls.append(
            {
                "kind": kind,
                "template": template.label,
                "round": message["round_index"],
                "parts": parts,
                "reply": message["content"],
                "prompt_tokens": message["prompt_tokens"],
                "completion_tokens": message["completion_tokens"],
                "finish_reason": message["finish_reason"],
            }
        )
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--articles", nargs="+", required=True, help="example IDs shown first")
    parser.add_argument(
        "--extra-random", type=int, default=0, help="extra articles drawn at random"
    )
    parser.add_argument("--random-seed", type=int, help="seed for the extra random draw")
    parser.add_argument(
        "--sample-config", type=Path, help="the frozen sample the extras are drawn from"
    )
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()

    chosen = {article_id: "named" for article_id in args.articles}
    if args.extra_random:
        sample = yaml.safe_load(args.sample_config.read_text())["data"]["sample_ids"]
        pool = sorted(set(sample) - set(chosen))
        for article_id in random.Random(args.random_seed).sample(pool, args.extra_random):
            chosen[article_id] = f"random.Random({args.random_seed}).sample of the frozen 500"

    sources = {_data_source(run_dir) for run_dir in args.runs}
    if len(sources) != 1:
        raise SystemExit(f"runs read different data sources: {sorted(sources)}")
    hf_path, revision, split = sources.pop()
    dataset = load_dataset(hf_path, split=split, revision=revision)
    articles = {
        r["id"]: {"document": r["document"], "reference": r["summary"], "chosen": chosen[r["id"]]}
        for r in dataset
        if r["id"] in chosen
    }
    if articles.keys() != chosen.keys():
        raise SystemExit(f"articles not found: {sorted(set(chosen) - articles.keys())}")

    example_blocks: list[str] = []
    runs = []
    for run_dir in args.runs:
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if manifest["cell"]["topology"] == "t1_self_refine":
            recorded = {label for role in manifest["prompt_templates"].values() for label in role.values()}
            expected = {FEEDBACK_TEMPLATES[manifest["cell"]["task"]].label, REFINE_TEMPLATES[manifest["cell"]["task"]].label}
            if not expected <= recorded:
                raise SystemExit(f"{run_dir.name}: templates {recorded} are not the package's {expected}")
        summary = json.loads((run_dir / "summary.json").read_text())
        task = manifest["cell"]["task"]
        with (run_dir / "metrics.csv").open() as handle:
            rows = {
                raw["example_id"]: _row(raw)
                for raw in csv.DictReader(handle)
                if raw["example_id"] in chosen
            }
        calls = {}
        trace_path = run_dir / "trace.jsonl"
        if trace_path.exists():
            by_example: dict[str, list[dict]] = {}
            with trace_path.open() as handle:
                for line in handle:
                    message = json.loads(line)
                    if message["example_id"] in chosen:
                        by_example.setdefault(message["example_id"], []).append(message)
            calls = {
                eid: _t1_calls(trace, articles[eid]["document"], task, example_blocks)
                for eid, trace in by_example.items()
            }
        runs.append(
            {
                "run_id": manifest["run_id"],
                "topology": manifest["cell"]["topology"],
                "backbone": manifest["cell"]["backbone"],
                "seed": manifest["seeding"]["seed"],
                "git_sha": manifest["git"]["sha"][:7],
                "dirty": manifest["git"]["dirty"],
                "status": summary["status"],
                "templates": manifest["prompt_templates"],
                "means": {
                    k: round(summary["metric_means"][k], 4) for k in ("minicheck", "alignscore")
                },
                "rows": rows,
                "calls": calls,
            }
        )

    worked = [
        {"source_id": e.source_id, "article": e.article, "draft": e.draft, "revised": e.revised}
        for e in XSUM_SELF_REFINE_EXAMPLES
    ]
    payload = {
        "source": {"hf_path": hf_path, "revision": revision, "split": split},
        "articles": articles,
        "order": list(chosen),
        "example_blocks": example_blocks,
        "turn_join": TURN_JOIN,
        "worked_examples": worked,
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("window.DEMO_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(
        f"{len(articles)} articles, {len(runs)} runs, "
        f"{len(example_blocks)} distinct example blocks -> {args.out}"
    )


if __name__ == "__main__":
    main()
