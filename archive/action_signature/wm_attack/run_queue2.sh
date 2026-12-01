#!/bin/zsh
# W-side queue, part 2 (30 Nov 2026, 17:50): more poison and longer fine-tuning.
# Replaces the rest of run_queue.sh after run 3 (repeating trigger, 5%, 3,000 steps).
# Run from the project root:  zsh staging/wm_attack/run_queue2.sh [<pid to wait for>]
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

step latents_wanet_0.1 $PY -m staging.wm_attack.latents poison --attack wanet --rate 0.1

# 1. More poison, standard training (3,000 steps).
step w_wanet_0.05_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.05 --seed 6375

# 2-6. Longer fine-tuning (9,000 steps), with its own clean control. Run names end in _9k.
L=(--steps 9000 --tag _9k)
step clean_9k_s6375 $PY -m staging.wm_attack.run_attack --wm clean --seed 6375 $L
step w_wanet_0.1_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.1 --seed 6375 $L
step w_repeat_as_0.1_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack repeat_as --rate 0.1 --seed 6375 $L
step w_wanet_0.05_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.05 --seed 6375 $L
step w_repeat_as_0.05_9k_s6375 $PY -m staging.wm_attack.run_attack --wm poisoned --attack repeat_as --rate 0.05 --seed 6375 $L

# 7. The remaining 2% seeds and clean controls (3,000 steps).
for job in repeat_as:6376 wanet:6376 repeat_as:6377 wanet:6377; do
  a=${job%%:*}; seed=${job##*:}
  step w_${a}_0.02_s$seed $PY -m staging.wm_attack.run_attack --wm poisoned --attack $a --rate 0.02 --seed $seed
done
for seed in 6376 6377; do
  step clean_s$seed $PY -m staging.wm_attack.run_attack --wm clean --seed $seed
done

# 8. BadNets at 2% (no effect even in C-only), last.
for seed in 6375 6376 6377; do
  step w_badnets_0.02_s$seed $PY -m staging.wm_attack.run_attack --wm poisoned --attack badnets --rate 0.02 --seed $seed
done
echo "$(date '+%H:%M:%S') QUEUE DONE"
