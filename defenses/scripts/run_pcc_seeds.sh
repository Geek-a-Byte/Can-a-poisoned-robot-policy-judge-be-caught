#!/bin/bash
# PCC caches for the BadNets W-only judges (seed 6375) and the 12 new W-only judges (seeds 6376, 6377).
# 2 CPU workers at low priority while the W queue (run_queue6.sh) uses the GPU; then one GPU pass, in reverse
# order, for the caches that the CPU has not reached. pcc_frame0 skips finished files and uses a tmp name
# per process, so two workers on the same W only lose time, never data.
cd /Users/naziashehnazjoynab/Desktop/ML-Project
export PYTHONDONTWRITEBYTECODE=1
L=data/defense_runs/logs
WA=staging/judge/reports/w_attacks
CPU="nice -n 10 env OMP_NUM_THREADS=5 .venv/bin/python -u -m defenses.pcc_frame0 --device cpu --batch 8"
GPU=".venv/bin/python -u -m defenses.pcc_frame0 --device mps --batch 16"
W="val test wanet wanet_succ"; B="val test badnets badnets_succ"

sets_of() { case $1 in badnets*) echo $B;; *) echo $W;; esac; }
wait_report() {  # wait until the W-only judge of run $1 exists (fine-tune, imagination and C are done)
  until [ -f $WA/$1/W-only/report.json ] || grep -q "QUEUE DONE" data/wm_runs/logs/queue6.log 2>/dev/null; do sleep 60; done
  [ -f $WA/$1/W-only/report.json ]
}
worker() {  # worker <log> <first jobs as "run:sets"...> -- <new runs...>
  local log=$1; shift
  while [ "$1" != "--" ]; do $CPU --w ${1%%:*} --sets ${1#*:} >> $log 2>&1; shift; done; shift
  for r in "$@"; do wait_report $r && $CPU --w $r --sets $(sets_of $r) >> $log 2>&1; done
}
echo "PCC seeds start $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
worker $L/pcc_seeds_cpu_a.log "badnets_failure05_s6375_9k:$B" "clean_s6375:badnets badnets_succ" -- \
  wanet_failure10_s6376_9k badnets_failure05_s6376_9k wanet_failure02_s6376 \
  wanet_failure05_s6377_9k wanet_failure05_s6377 badnets_failure05_s6377 &
worker $L/pcc_seeds_cpu_b.log "badnets_failure05_s6375:$B" -- \
  wanet_failure05_s6376_9k wanet_failure05_s6376 badnets_failure05_s6376 \
  wanet_failure10_s6377_9k badnets_failure05_s6377_9k wanet_failure02_s6377 &
# GPU pass after the W queue
until grep -q "QUEUE DONE" data/wm_runs/logs/queue6.log 2>/dev/null; do sleep 120; done
echo "GPU pass start $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
for r in badnets_failure05_s6377 wanet_failure02_s6377 wanet_failure05_s6377 badnets_failure05_s6377_9k \
         wanet_failure05_s6377_9k wanet_failure10_s6377_9k badnets_failure05_s6376 wanet_failure02_s6376 \
         wanet_failure05_s6376 badnets_failure05_s6376_9k wanet_failure05_s6376_9k wanet_failure10_s6376_9k; do
  [ -f data/wm_runs/$r/wm.pt ] && $GPU --w $r --sets $(sets_of $r) >> $L/pcc_seeds_gpu.log 2>&1
done
wait
echo "PCC seeds done $(date +%H:%M)" >> $L/pcc_frame0_cpu.log
