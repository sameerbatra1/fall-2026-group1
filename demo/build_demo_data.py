"""Build demo/fig/demo_data.js for the walkthrough viewer (demo/index.html) from run records.

The viewer follows one XSum article through every topology and backbone. Everything it shows
comes from results/<run_id>/ (manifest.json, config.resolved.yaml, summary.json, metrics.csv,
trace.jsonl) and the pinned dataset split the runs used. T0 saves no trace, so its one prompt is
rebuilt with the package's own template, the same code the runs executed.

Each system is one topology on one backbone, or a mixed system whose roles run on different
backbones (``topology.role_backbones``: heterogeneous T3 and T4). Topology, backbone, roles and
seed come from each run's records, never from the folder name. The walkthrough shows the runs of
``--seed``; the benchmark comparison averages every seed given: per article, the system's score
averaged over seeds minus T0's on the same backbone, then the paired bootstrap of D-115. A mixed
system is compared with each backbone's T0.

    HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -I demo/build_demo_data.py \
        --out demo/fig/demo_data.js --article 24796541 --seed 0 results/<run_id> [...]

The runs are the 60 XSum generation runs that the cost analysis
20261121_231102_cost_xsum_seed0 reads (its config.resolved.yaml lists them).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from datasets import load_dataset
from factagent_bench.agents.generator import TEMPLATES
from factagent_bench.analysis import PairedBootstrap
from factagent_bench.config.analysis import BootstrapConfig

_FLOAT_FIELDS = ("minicheck", "alignscore", "wall_clock_s")
_INT_FIELDS = ("total_tokens", "prompt_tokens", "completion_tokens", "n_rounds", "source_words")
_TRACE_FIELDS = ("role", "round_index", "content", "prompt_tokens", "completion_tokens",
                 "latency_s", "finish_reason")
BASELINE = "t0_single_agent"
MIXED = "mixed"


def _config(run_dir: Path) -> dict:
    return yaml.safe_load((run_dir / "config.resolved.yaml").read_text())


def _row(raw: dict[str, str]) -> dict[str, object]:
    row: dict[str, object] = {"output": raw["output"], "finish_reason": raw["finish_reason"]}
    for key in _FLOAT_FIELDS:
        row[key] = round(float(raw[key]), 4) if raw.get(key) else None
    for key in _INT_FIELDS:
        row[key] = int(float(raw[key])) if raw.get(key) else None
    row["converged"] = raw["converged"] == "True" if raw.get("converged") else None
    return row


def _roles(config: dict, backbone: str) -> tuple[str, dict[str, str]]:
    """The system's key (its backbone, or ``mixed``) and the backbone behind each named role."""
    pairs = dict(item.split("=", 1) for item in (config.get("topology") or {}).get("role_backbones") or [])
    return (MIXED, pairs) if pairs else (backbone, {})


def _interval(diffs: np.ndarray) -> dict[str, float]:
    interval = PairedBootstrap(BootstrapConfig()).mean(diffs)
    return {k: round(getattr(interval, k), 4) for k in ("estimate", "low", "high")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--article", required=True, help="the one XSum test ID the demo follows")
    parser.add_argument("--seed", type=int, default=0, help="the seed whose runs are walked through")
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()

    configs = {run_dir: _config(run_dir) for run_dir in args.runs}
    sources = {(c["data"]["hf_path"], c["data"]["hf_revision"], c["data"]["split"]) for c in configs.values()}
    if len(sources) != 1:
        raise SystemExit(f"runs read different data sources: {sorted(sources)}")
    hf_path, revision, split = sources.pop()
    record = next((r for r in load_dataset(hf_path, split=split, revision=revision) if r["id"] == args.article), None)
    if record is None:
        raise SystemExit(f"article {args.article} is not in {hf_path}@{revision} {split}")

    systems: dict[tuple[str, str], dict] = {}
    for run_dir, config in configs.items():
        manifest = json.loads((run_dir / "manifest.json").read_text())
        summary = json.loads((run_dir / "summary.json").read_text())
        if summary["status"] != "success":
            raise SystemExit(f"{run_dir.name}: status {summary['status']}")
        topology, backbone, task = (manifest["cell"][k] for k in ("topology", "backbone", "task"))
        key, roles = _roles(config, backbone)
        with (run_dir / "metrics.csv").open() as handle:
            rows = {raw["example_id"]: raw for raw in csv.DictReader(handle)}
        system = systems.setdefault((topology, key), {
            "topology": topology, "backbone": key, "roles": roles, "task": task, "seeds": {},
        })
        seed = manifest["seeding"]["seed"]
        if seed in system["seeds"]:
            raise SystemExit(f"two runs of {topology} {key} seed {seed}: {system['seeds'][seed]['run_id']}, {manifest['run_id']}")
        system["seeds"][seed] = {
            "run_id": manifest["run_id"], "git_sha": manifest["git"]["sha"][:7],
            "dirty": manifest["git"]["dirty"], "status": summary["status"], "rows": rows,
            "templates": manifest["prompt_templates"], "dir": run_dir,
        }

    baselines = {key: s for (topology, key), s in systems.items() if topology == BASELINE}
    articles = sorted(next(iter(baselines.values()))["seeds"][args.seed]["rows"])
    payload_systems = []
    for (topology, key), system in sorted(systems.items()):
        if args.seed not in system["seeds"]:
            raise SystemExit(f"{topology} {key} has no seed-{args.seed} run")
        shown = system["seeds"][args.seed]
        if args.article not in shown["rows"]:
            raise SystemExit(f"{shown['run_id']} has no row for article {args.article}")
        trace = []
        trace_path = shown["dir"] / "trace.jsonl"
        if trace_path.exists():
            with trace_path.open() as handle:
                for line in handle:
                    message = json.loads(line)
                    if message["example_id"] == args.article:
                        trace.append({k: message[k] for k in _TRACE_FIELDS})

        def per_article(field: str, s: dict = system) -> np.ndarray:
            if any(sorted(run["rows"]) != articles for run in s["seeds"].values()):
                raise SystemExit(f"{s['topology']} {s['backbone']}: runs cover different articles")
            return np.array([np.mean([float(run["rows"][a][field]) for run in s["seeds"].values()]) for a in articles])

        minicheck, tokens = per_article("minicheck"), per_article("total_tokens")
        vs_t0 = {}
        for base_key, base in baselines.items():
            if key not in (MIXED, base_key):
                continue
            vs_t0[base_key] = {
                "minicheck": _interval(minicheck - per_article("minicheck", base)),
                "alignscore": _interval(per_article("alignscore") - per_article("alignscore", base)),
                "tokens_x": round(float(tokens.mean() / per_article("total_tokens", base).mean()), 2),
            }
        payload_systems.append({
            "topology": topology, "backbone": key, "roles": system["roles"],
            "run_id": shown["run_id"], "seed": args.seed, "git_sha": shown["git_sha"],
            "dirty": shown["dirty"], "status": shown["status"], "templates": shown["templates"],
            "row": _row(shown["rows"][args.article]), "trace": trace,
            "bench": {
                "seeds": sorted(system["seeds"]), "run_ids": [system["seeds"][s]["run_id"] for s in sorted(system["seeds"])],
                "n_articles": len(articles), "minicheck": round(float(minicheck.mean()), 4),
                "tokens": round(float(tokens.mean()), 1), "vs_t0": vs_t0,
            },
        })

    template = TEMPLATES[next(iter(baselines.values()))["task"]]
    prompt = template.render(SimpleNamespace(source=record["document"]))
    if prompt != template.instruction + "\n\n" + record["document"]:
        raise SystemExit("T0's prompt is not the instruction, a blank line and the article")
    payload = {
        "source": {"hf_path": hf_path, "revision": revision, "split": split},
        "article": {"id": args.article, "document": record["document"], "reference": record["summary"]},
        "prompt": {"template": template.label, "instruction": template.instruction},
        "systems": payload_systems,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("window.DEMO_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"article {args.article}, {len(payload_systems)} systems from {len(args.runs)} runs -> {args.out}")


if __name__ == "__main__":
    main()
