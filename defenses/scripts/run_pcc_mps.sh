#!/bin/bash
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1
L=data/defense_runs/logs
for w in wanet_failure05_s6375 pretrained wanet_failure02_s6375 clean_s6375; do
  .venv/bin/python -m defenses.pcc_frame0 --w $w 2>&1 | grep -v -i warn >> $L/pcc_frame0.log || { echo "FAILED $w" >> $L/pcc_frame0.log; exit 1; }
  echo "DONE $w $(date +%H:%M)" >> $L/pcc_frame0.log
done
