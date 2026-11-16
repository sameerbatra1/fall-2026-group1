#!/usr/bin/env bash
# Launch the T2 Critique-Revise sweep on ASQA (D-071): three backbones x seeds 0-2. Thin wrapper:
# every experiment decision lives in the config and the package, none of it here.
#
#   ./src/shellscripts/run_t2_asqa.sh kartik
#
# Seed-major order, Qwen first: seed 0 on all three backbones finishes before any seed 1, so a
# full seed-0 set exists early, and the fastest backbone's run doubles as the pilot. Runs inside a
# tmux session named t2_asqa so the sweep survives a dropped ssh connection; the log is
# t2_asqa_<timestamp>.log in the repo root. Refuses a tree with tracked changes (the runs would
# be dirty) and a GPU that already has vLLM or a run on it.
set -euo pipefail

owner="${1:?usage: $0 <owner>}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
session="t2_asqa"

cd "$repo"
git diff --quiet HEAD || { echo "tracked files modified; the runs would be dirty" >&2; exit 1; }
if pgrep -f "vllm|run_benchmark" >/dev/null; then
    echo "a vLLM server or run is already up on this machine" >&2
    exit 1
fi
if tmux has-session -t "$session" 2>/dev/null; then
    echo "session $session already exists; attach with: tmux attach -t $session" >&2
    exit 1
fi

log="t2_asqa_$(date +%Y%m%d_%H%M%S).log"
# `exec bash` keeps the window open on exit so a failed sweep's output stays readable.
tmux new-session -d -s "$session" -c "$repo" \
    "{ echo \">> \$(git branch --show-current) @ \$(git rev-parse --short HEAD)\"; \
       for s in 0 1 2; do \
         for b in qwen2.5-7b-instruct mistral-7b-instruct-v0.3 llama-3.1-8b-instruct; do \
           start=\$(date +%s); \
           .venv/bin/python src/run_benchmark.py --topology t2_critique_revise \
               --backbone \$b --task tier2_asqa --set run.owner='$owner' --set run.seed=\$s; \
           echo \">> DONE tier2_asqa \$b seed \$s | exit \$? | took \$(( (\$(date +%s)-start)/60 )) min\"; \
         done; \
       done; } 2>&1 | tee -a '$log'; exec bash"

echo "launched $session (log: $log)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
