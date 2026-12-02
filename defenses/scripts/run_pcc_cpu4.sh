#!/bin/bash
# Restart of CPU worker A (W-only WaNet 2% W) after an ffmpeg start failure; one CPU worker, low priority.
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6
nice -n 10 .venv/bin/python -u -m defenses.pcc_frame0 --device cpu --batch 8 --w wanet_failure02_s6375 >> data/defense_runs/logs/pcc_frame0_cpu_a.log 2>&1
echo "CPU worker A2 exit $? $(date +%H:%M)" >> data/defense_runs/logs/pcc_frame0_cpu.log
