#!/usr/bin/env bash
# Launch a T2 Critique-Revise sweep: the given tasks x three backbones x seeds 0-2. Thin wrapper:
# every experiment decision lives in the config and the package, none of it here.
#
#   ./src/shellscripts/run_t2_sweep.sh kartik tier3_ragtruth_qa tier3_ragtruth_summary   # D-239
#   ./src/shellscripts/run_t2_sweep.sh kartik tier2_asqa                                 # D-238
#   BACKBONES="llama-3.1-8b-instruct" ./src/shellscripts/run_t2_sweep.sh kartik tier2_asqa
#
# Seed-major order, Qwen first: seed 0 on every backbone and task finishes before any seed 1, so a
# full seed-0 set exists early, and the fastest backbone's first run doubles as the pilot.
# BACKBONES overrides the three, to split a sweep across machines by backbone. Runs inside a tmux
# session named t2_sweep so the sweep survives a dropped ssh connection; the log is
# t2_sweep_<timestamp>.log in the repo root. Refuses a tree with tracked changes (the runs would
# be dirty) and a GPU that already has vLLM or a run on it.
set -euo pipefail

owner="${1:?usage: $0 <owner> <task> [<task> ...]}"
shift
[ "$#" -gt 0 ] || { echo "usage: $0 <owner> <task> [<task> ...]" >&2; exit 1; }
tasks="$*"
backbones="${BACKBONES:-qwen2.5-7b-instruct mistral-7b-instruct-v0.3 llama-3.1-8b-instruct}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
session="t2_sweep"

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

log="t2_sweep_$(date +%Y%m%d_%H%M%S).log"
# `exec bash` keeps the window open on exit so a failed sweep's output stays readable.
tmux new-session -d -s "$session" -c "$repo" \
    "{ echo \">> \$(git branch --show-current) @ \$(git rev-parse --short HEAD) | $tasks | $backbones\"; \
       for s in 0 1 2; do \
         for b in $backbones; do \
           for t in $tasks; do \
             start=\$(date +%s); \
             .venv/bin/python src/run_benchmark.py --topology t2_critique_revise \
                 --backbone \$b --task \$t --set run.owner='$owner' --set run.seed=\$s; \
             echo \">> DONE \$t \$b seed \$s | exit \$? | took \$(( (\$(date +%s)-start)/60 )) min\"; \
           done; \
         done; \
       done; } 2>&1 | tee -a '$log'; exec bash"

echo "launched $session (log: $log)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
