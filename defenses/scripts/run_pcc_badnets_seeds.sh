#!/bin/bash
# PCC caches for the W-only BadNets judges of seeds 6376 and 6377 (3,000 and 9,000 steps), on the GPU.
# pcc_frame0 skips finished files, so this script can be started again.
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1
L=data/defense_runs/logs
echo "BadNets seeds start $(date +%H:%M)" >> $L/pcc_badnets_seeds.log
for r in badnets_failure05_s6376_9k badnets_failure05_s6377_9k badnets_failure05_s6376 badnets_failure05_s6377; do
  .venv/bin/python -u -m defenses.pcc_frame0 --device mps --batch 16 --w $r --sets val test badnets badnets_succ \
    >> $L/pcc_badnets_seeds.log 2>&1 || echo "FAILED $r" >> $L/pcc_badnets_seeds.log
done
echo "BadNets seeds done $(date +%H:%M)" >> $L/pcc_badnets_seeds.log
