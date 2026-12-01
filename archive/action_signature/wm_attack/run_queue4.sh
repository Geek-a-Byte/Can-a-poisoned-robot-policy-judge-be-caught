#!/bin/zsh
# W-side queue, part 4 (30 Nov 2026, 19:15): our repeating action trigger first; only the
# 9,000-step runs. The 2% seeds 6376/6377, their clean controls and BadNets were dropped (user decision).
# Goal: compare our attack with WaNet at the strongest W-only settings as early as possible.
# Replaces the rest of run_queue2.sh after its WaNet 5% (3,000 steps) run.
# Run from the project root:  zsh staging/wm_attack/run_queue4.sh [<pid to wait for>]
set -e
set -o pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=data/wm_runs/logs

step() {  # step <name> <command...>
  local name=$1; shift
  echo "$(date '+%H:%M:%S') START $name"
  "$@" > $LOG/$name.log 2>&1 || { echo "$(date '+%H:%M:%S') FAILED $name (see $LOG/$name.log)"; exit 1; }
  echo "$(date '+%H:%M:%S') DONE $name"
}

# Wait for the run that is still on the GPU (run 3 of run_queue.sh).
if [[ -n "$1" ]]; then
  echo "$(date '+%H:%M:%S') waiting for process $1"
  while kill -0 $1 2>/dev/null; do sleep 20; done
  echo "$(date '+%H:%M:%S') process $1 ended"
fi

L=(--steps 9000 --tag _9k)
# 1-2. Our trigger, longer fine-tuning (9,000 steps), 10% and 5%.
step w_repeat_as_0.1_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack repeat_as --rate 0.1 --seed 6375 $L
step w_repeat_as_0.05_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack repeat_as --rate 0.05 --seed 6375 $L
# 3. The clean control of the 9,000-step recipe.
step clean_9k_s6375 $PY -m staging.wm_attack.run_attack --wm clean --seed 6375 $L
# 4-5. WaNet with the same recipe, for the comparison.
step w_wanet_0.1_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.1 --seed 6375 $L
step w_wanet_0.05_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.05 --seed 6375 $L
echo "$(date '+%H:%M:%S') QUEUE DONE"
