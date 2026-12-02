#!/bin/bash
# PCC frame-0 cache for the new W-only judges on mps (the W queue is done; mps is free).
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1
L=data/defense_runs/logs/pcc_frame0_mps2.log
P=".venv/bin/python -u -m defenses.pcc_frame0 --device mps --batch 16"
W="val test wanet wanet_succ"; B="val test badnets badnets_succ"
echo "mps worker start $(date +%H:%M)" >> $L
$P --w wanet_failure10_s6375_9k --sets $W >> $L 2>&1
$P --w wanet_failure05_s6375_9k --sets $W >> $L 2>&1
$P --w clean_s6375_9k --sets val test wanet wanet_succ badnets badnets_succ >> $L 2>&1
$P --w badnets_failure05_s6375_9k --sets $B >> $L 2>&1
$P --w badnets_failure05_s6375 --sets $B >> $L 2>&1
$P --w clean_s6375 --sets badnets badnets_succ >> $L 2>&1
echo "mps worker done $(date +%H:%M)" >> $L
