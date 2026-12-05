#!/usr/bin/env bash
# Launch the T2 Critique-Revise sweep on ASQA (D-238) for Qwen and Mistral only, seeds 0-2.
# Same as run_t2_asqa.sh minus Llama. Thin wrapper: every experiment decision lives in the
# config and the package, none of it here.
#
#   ./src/shellscripts/run_t2_asqa_qwen_mistral.sh kartik
#
# Seed-major order, Qwen first. Runs inside a tmux session named t2asqa so the sweep survives a
# dropped ssh connection; the log is t2_asqa_qwen_mistral_<timestamp>.log in the repo root.
# Refuses a tree with tracked changes (the runs would be dirty) and a GPU that already has vLLM
# or a run on it.
set -euo pipefail

owner="${1:?usage: $0 <owner>}"
[[ "$owner" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "owner must be a plain name, got: $owner" >&2; exit 1; }
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
session="t2asqa"

cd "$repo"
git diff --quiet HEAD || { echo "tracked files modified; the runs would be dirty" >&2; exit 1; }
# Skip tmux servers: a finished sweep's session still carries run_benchmark in its command line.
if pgrep -af "vllm|run_benchmark" | grep -vqE '^[0-9]+ tmux '; then
    echo "a vLLM server or run is already up on this machine" >&2
    exit 1
fi
if tmux has-session -t "$session" 2>/dev/null; then
    echo "session $session already exists; kill it with: tmux kill-session -t $session" >&2
    exit 1
fi

log="t2_asqa_qwen_mistral_$(date +%Y%m%d_%H%M%S).log"
# `exec bash` keeps the window open on exit so a failed sweep's output stays readable.
tmux new-session -d -s "$session" -c "$repo" \
    "{ echo \">> \$(git branch --show-current) @ \$(git rev-parse --short HEAD)\"; \
       for s in 0 1 2; do \
         for b in qwen2.5-7b-instruct mistral-7b-instruct-v0.3; do \
           start=\$(date +%s); \
           .venv/bin/python src/run_benchmark.py --topology t2_critique_revise \
               --backbone \$b --task tier2_asqa --set run.owner='$owner' --set run.seed=\$s; \
           rc=\$?; \
           echo \">> DONE tier2_asqa \$b seed \$s | exit \$rc | took \$(( (\$(date +%s)-start)/60 )) min\"; \
         done; \
       done; } 2>&1 | tee -a '$log'; exec bash"

echo "launched $session (log: $log)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
