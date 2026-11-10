#!/usr/bin/env bash
# Launch the T4 Planner-Executor-Verifier sweep on Tier 1 CNN/DM: three seeds for each of the three
# backbones, nine runs in all. Thin wrapper: every experiment decision lives in the config and the
# package, none of it here.
#
#   ./src/shellscripts/run_t4_cnndm.sh siddhanth
#   BACKBONES="qwen2.5-7b-instruct" ./src/shellscripts/run_t4_cnndm.sh siddhanth
#
# Runs the backbones in turn (Qwen, Llama, Mistral: fastest first), seeds 0, 1 and 2 for each,
# inside a tmux session named t4_cnndm, so the sweep survives a dropped ssh connection. Attach
# with `tmux attach -t t4_cnndm`. Set BACKBONES to a space-separated list to run a subset.
#
# Only one invocation at a time: vLLM wants the GPU (T4's NLI model shares it, D-202) and every
# run serves on the same endpoint, so concurrent sweeps fail the health check or OOM.
#
# Rough time, scaled from the T4 XSum runs (Qwen 1.8 h, Llama 1.95 h, Mistral 3.4-3.6 h per
# seed) for 3-sentence drafts and CNN/DM's longer articles (48 vs 20 sentences, D-201): Qwen
# ~6-9 h, Llama ~7-12 h, Mistral ~8-13 h per seed; about 65-105 GPU-hours for all nine runs.
# The Verifier's NLI check is about half of it and the least certain part.
set -euo pipefail

owner="${1:?usage: $0 <owner> [extra --set overrides...]}"
shift 1

backbones="${BACKBONES:-qwen2.5-7b-instruct llama-3.1-8b-instruct mistral-7b-instruct-v0.3}"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Empty when no overrides were passed: an unquoted "" would reach argparse as a stray
# empty argument and fail the run.
extra=""
if (($#)); then extra="$(printf "%q " "$@")"; fi
session="t4_cnndm"

if tmux has-session -t "$session" 2>/dev/null; then
    echo "session $session already exists; attach with: tmux attach -t $session" >&2
    exit 1
fi

# `exec bash` keeps the window open on exit so a failed sweep's output stays readable.
tmux new-session -d -s "$session" -c "$repo" \
    "for b in $backbones; do \
        for s in 0 1 2; do \
            .venv/bin/python src/run_benchmark.py \
                --topology t4_pev \
                --backbone \$b \
                --task tier1_cnndm \
                --set run.owner='$owner' \
                --set run.seed=\$s \
                $extra; \
        done; \
     done; exec bash"

echo "launched $session for: $backbones (seeds 0 1 2 each)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
