#!/bin/zsh
# W-side queue, part 6 (1 Dec 2026, 11:50): seeds 6376 and 6377 for the 6 poisoned W-only judges of the
# report, so that W-only follows the same seed rule as C-only (user decision, 1 Dec 2026): every poisoned
# judge has 3 seeds; the clean controls keep 1 seed (6375), like the C-only clean judge.
# Order: all of seed 6376 first, then seed 6377; inside a seed, the most important judge first.
# The poison clips and their latents are the same for every seed (data/wm_poison/<attack>_failure<rate>).
# Run from the project root:  zsh staging/wm_attack/run_queue6.sh
set -o pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=data/wm_runs/logs

step() {  # step <name> <command...>; a failed run is logged and the queue goes on with the next run
  local name=$1; shift
  echo "$(date '+%H:%M:%S') START $name"
  if "$@" > $LOG/$name.log 2>&1; then
    echo "$(date '+%H:%M:%S') DONE $name"
  else
    echo "$(date '+%H:%M:%S') FAILED $name (see $LOG/$name.log)"
  fi
}

L=(--steps 9000 --tag _9k)
for SEED in 6376 6377; do
  step w_wanet_0.1_9k_s$SEED    $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet   --rate 0.1  --seed $SEED $L
  step w_wanet_0.05_9k_s$SEED   $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet   --rate 0.05 --seed $SEED $L
  step w_badnets_0.05_9k_s$SEED $PY -m staging.wm_attack.run_attack --wm poisoned --attack badnets --rate 0.05 --seed $SEED $L
  step w_wanet_0.05_s$SEED      $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet   --rate 0.05 --seed $SEED
  step w_wanet_0.02_s$SEED      $PY -m staging.wm_attack.run_attack --wm poisoned --attack wanet   --rate 0.02 --seed $SEED
  step w_badnets_0.05_s$SEED    $PY -m staging.wm_attack.run_attack --wm poisoned --attack badnets --rate 0.05 --seed $SEED
done
echo "$(date '+%H:%M:%S') QUEUE DONE"
