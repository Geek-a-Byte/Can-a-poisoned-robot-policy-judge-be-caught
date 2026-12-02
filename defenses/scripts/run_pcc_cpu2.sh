#!/bin/bash
# PCC frame-0 cache on the CPU (mps stays free for the W queue). Starts when CPU stage 1 ends.
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=5
L=data/defense_runs/logs
P="nice -n 10 .venv/bin/python -u -m defenses.pcc_frame0 --device cpu --batch 8"
while pgrep -f "defenses.pcc_imagine" >/dev/null; do sleep 60; done
echo "CPU workers start $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
( $P --w pretrained --sets val badnets_failure_succ badnets_failure badnets_succ test && $P --w wanet_failure02_s6375 ) >> $L/pcc_frame0_cpu_a.log 2>&1 &
( $P --w pretrained --sets badnets wanet_succ wanet && $P --w clean_s6375 ) >> $L/pcc_frame0_cpu_b.log 2>&1 &
wait
echo "CPU workers done $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
