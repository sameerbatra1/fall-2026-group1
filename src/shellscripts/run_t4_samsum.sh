#!/usr/bin/env bash
# Launch the T4 Planner-Executor-Verifier sweep on Tier 1 SAMSum: three seeds for each of the
# three backbones, nine runs in all. Thin wrapper: every experiment decision lives in the config
# and the package, none of it here. SAMSum's prompts and turn-level fact check are D-221's.
#
#   ./src/shellscripts/run_t4_samsum.sh siddhanth
#   BACKBONES="qwen2.5-7b-instruct" ./src/shellscripts/run_t4_samsum.sh siddhanth
#
# Runs the backbones in turn (Qwen, Llama, Mistral: fastest first), seeds 0, 1 and 2 for each,
# inside a tmux session named t4_samsum, so the sweep survives a dropped ssh connection. Attach
# with `tmux attach -t t4_samsum`. Set BACKBONES to a space-separated list to run a subset.
#
# Only one invocation at a time: vLLM wants the GPU (T4's NLI model shares it, D-216) and every
# run serves on the same endpoint, so concurrent sweeps fail the health check or OOM.
#
# Commit first: a run from an uncommitted working tree is marked dirty and may not be cited
# (AGENTS.md §3). The sweep refuses to start on a dirty tree unless ALLOW_DIRTY=1 (smoke runs).
#
# Rough time, from the T4 CNN/DM runs (Qwen 3.1 h, Llama 4.0 h, Mistral 5.1 h per seed, D-219)
# scaled to SAMSum: T0's SAMSum outputs are about 80% as long as its CNN/DM ones and the
# dialogues (about 12 turns) are far shorter than CNN/DM articles (48 sentences), so Qwen
# ~2.2-2.8 h, Llama ~2.8-3.6 h, Mistral ~3.6-4.6 h per seed; about 26-33 GPU-hours for all
# nine runs. Not yet measured on SAMSum.
set -euo pipefail

owner="${1:?usage: $0 <owner> [extra --set overrides...]}"
shift 1

backbones="${BACKBONES:-qwen2.5-7b-instruct llama-3.1-8b-instruct mistral-7b-instruct-v0.3}"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Tracked changes only, as run.py's dirty flag counts them; untracked results do not count.
if [[ "${ALLOW_DIRTY:-0}" != 1 ]] \
    && [[ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]; then
    echo "working tree has uncommitted changes; these runs would be marked dirty and not citable." >&2
    echo "commit first, or set ALLOW_DIRTY=1 for a smoke run." >&2
    exit 1
fi

# Empty when no overrides were passed: an unquoted "" would reach argparse as a stray
# empty argument and fail the run.
extra=""
if (($#)); then extra="$(printf "%q " "$@")"; fi
session="t4_samsum"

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
                --task tier1_samsum \
                --set run.owner='$owner' \
                --set run.seed=\$s \
                $extra; \
        done; \
     done; exec bash"

echo "launched $session for: $backbones (seeds 0 1 2 each)"
echo "attach:  tmux attach -t $session"
echo "detach:  ctrl-b then d"
