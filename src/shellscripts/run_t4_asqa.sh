#!/usr/bin/env bash
# Launch the T4 Planner-Executor-Verifier sweep on Tier 2 ASQA: three seeds for each of the three
# backbones, nine runs in all. Thin wrapper: every experiment decision lives in the config and the
# package, none of it here. ASQA's prompts for the three roles are D-206's.
#
#   ./src/shellscripts/run_t4_asqa.sh siddhanth
#   BACKBONES="qwen2.5-7b-instruct" ./src/shellscripts/run_t4_asqa.sh siddhanth
#
# Runs the backbones in turn (Qwen, Llama, Mistral: fastest first), seeds 0, 1 and 2 for each,
# inside a tmux session named t4_asqa, so the sweep survives a dropped ssh connection. Attach
# with `tmux attach -t t4_asqa`. Set BACKBONES to a space-separated list to run a subset.
#
# Only one invocation at a time: vLLM wants the GPU (T4's NLI model shares it, D-202) and every
# run serves on the same endpoint, so concurrent sweeps fail the health check or OOM.
#
# Rough time, from the eighteen T4 XSum and CNN/DM runs (D-205) scaled to ASQA's answers (1.8
# sentences on T0, between XSum's 1.0 and CNN/DM's 3.0): Qwen ~2.3 h, Llama ~2.6 h, Mistral
# ~4.1 h per seed; about 27 GPU-hours for all nine runs (22-37 h), not yet measured on ASQA.
set -euo pipefail

owner="${1:?usage: $0 <owner> [extra --set overrides...]}"
shift 1

backbones="${BACKBONES:-qwen2.5-7b-instruct llama-3.1-8b-instruct mistral-7b-instruct-v0.3}"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Empty when no overrides were passed: an unquoted "" would reach argparse as a stray
# empty argument and fail the run.
extra=""
if (($#)); then extra="$(printf "%q " "$@")"; fi
session="t4_asqa"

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
                --task tier2_asqa \
                --set run.owner='$owner' \
                --set run.seed=\$s \
                $extra; \
        done; \
     done; exec bash"

echo "launched $session for: $backbones (seeds 0 1 2 each)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
