#!/usr/bin/env bash
# Launch the T4 Planner-Executor-Verifier sweep on Tier 1 XSum: three seeds for each of the three
# backbones, nine runs in all. Thin wrapper: every experiment decision lives in the config and the
# package, none of it here.
#
#   ./src/shellscripts/run_t4_xsum.sh siddhanth
#   BACKBONES="qwen2.5-7b-instruct" ./src/shellscripts/run_t4_xsum.sh siddhanth
#
# Runs the backbones in turn (Qwen, Llama, Mistral: fastest first), seeds 0, 1 and 2 for each,
# inside a tmux session named t4_xsum, so the sweep survives a dropped ssh connection. Attach
# with `tmux attach -t t4_xsum`. Set BACKBONES to a space-separated list to run a subset.
#
# Only one invocation at a time: vLLM wants the GPU (T4's NLI model shares it, D-216) and every
# run serves on the same endpoint, so concurrent sweeps fail the health check or OOM.
#
# Rough time, from the T2 XSum runs (D-215 to D-218 have no full T4 run yet): Qwen ~1-1.5 h,
# Llama ~4-5 h, Mistral ~8-10 h per seed; about 40-50 GPU-hours for all nine runs.
set -euo pipefail

owner="${1:?usage: $0 <owner> [extra --set overrides...]}"
shift 1

backbones="${BACKBONES:-qwen2.5-7b-instruct llama-3.1-8b-instruct mistral-7b-instruct-v0.3}"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Empty when no overrides were passed: an unquoted "" would reach argparse as a stray
# empty argument and fail the run.
extra=""
if (($#)); then extra="$(printf "%q " "$@")"; fi
session="t4_xsum"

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
                --task tier1_xsum \
                --set run.owner='$owner' \
                --set run.seed=\$s \
                $extra; \
        done; \
     done; exec bash"

echo "launched $session for: $backbones (seeds 0 1 2 each)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
