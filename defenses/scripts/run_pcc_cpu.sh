#!/bin/bash
# Start 2 CPU workers for the pretrained-W frame-0 cache when the CPU jobs end.
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=5
L=data/defense_runs/logs
while pgrep -f "defenses.pcc_imagine" >/dev/null || pgrep -f "defenses.run_c_only_defenses" >/dev/null; do sleep 60; done
echo "CPU free $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
.venv/bin/python -u -m defenses.pcc_frame0 --w pretrained --device cpu --batch 8 --sets badnets_failure_succ badnets_failure badnets_succ test >> $L/pcc_frame0_cpu_a.log 2>&1 &
.venv/bin/python -u -m defenses.pcc_frame0 --w pretrained --device cpu --batch 8 --sets badnets wanet_succ wanet >> $L/pcc_frame0_cpu_b.log 2>&1 &
wait
echo "CPU workers done $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
