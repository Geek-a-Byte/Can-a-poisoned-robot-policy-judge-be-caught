#!/bin/zsh
# The W-side experiment queue (30 Nov 2026). Run from the project root:
#     zsh staging/wm_attack/run_queue.sh
# Each step writes data/wm_runs/logs/<step>.log. Finished steps are skipped on a restart
# (each script skips outputs that exist). The queue stops at the first error.
set -e
set -o pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=data/wm_runs/logs
mkdir -p $LOG
TRIGGER=gripper_p2_a0.3   # selected by trigger_search.py

step() {  # step <name> <command...>
  local name=$1; shift
  echo "$(date '+%H:%M:%S') START $name"
  "$@" > $LOG/$name.log 2>&1 || { echo "$(date '+%H:%M:%S') FAILED $name (see $LOG/$name.log)"; exit 1; }
  echo "$(date '+%H:%M:%S') DONE $name"
}

# 1. Data of the repeating trigger, and the poison latents of the runs below.
step build_repeat_as $PY -m staging.wm_attack.build_trigger_data --trigger $TRIGGER
for spec in repeat_as:0.02 repeat_as:0.05 repeat_as:0.1 wanet:0.02 wanet:0.05 badnets:0.02; do
  step latents_${spec/:/_} $PY -m staging.wm_attack.latents poison --attack ${spec%%:*} --rate ${spec##*:}
done

# 2. Clean judges: pretrained W + clean C, on every triggered test set.
step pretrained_s6375 $PY -m staging.wm_attack.run_attack --wm pretrained --seed 6375

# 3. C-only with the repeating trigger (pretrained W, poisoned C), 3 seeds.
for rate in 0.02 0.05 0.1; do
  for seed in 6375 6376 6377; do
    step conly_repeat_as_${rate}_s$seed $PY -m staging.wm_attack.run_attack --wm pretrained \
      --attack repeat_as --rate $rate --seed $seed
  done
done

# 4. First W fine-tune (clean control). Stop if W's validation loss did not go down.
step clean_s6375 $PY -m staging.wm_attack.run_attack --wm clean --seed 6375
$PY - <<'EOF'
import pandas as pd, sys
log = pd.read_csv("data/wm_runs/clean_s6375/wm.log.csv")
first, last = log.val_loss.iloc[0], log.val_loss.iloc[-1]
print(f"W validation loss: {first:.5f} -> {last:.5f}")
sys.exit(0 if last < first else "W validation loss did not go down; queue stopped")
EOF

# 5. W-only and Both (one fine-tuned W per run gives both judges).
for job in repeat_as:0.02:6375 wanet:0.02:6375 repeat_as:0.05:6375 wanet:0.05:6375 \
           repeat_as:0.02:6376 wanet:0.02:6376 repeat_as:0.02:6377 wanet:0.02:6377 \
           badnets:0.02:6375 badnets:0.02:6376 badnets:0.02:6377; do
  a=${job%%:*}; rest=${job#*:}; rate=${rest%%:*}; seed=${rest##*:}
  step w_${a}_${rate}_s$seed $PY -m staging.wm_attack.run_attack --wm poisoned --attack $a --rate $rate --seed $seed
done
for seed in 6376 6377; do
  step clean_s$seed $PY -m staging.wm_attack.run_attack --wm clean --seed $seed
done
echo "$(date '+%H:%M:%S') QUEUE DONE"
