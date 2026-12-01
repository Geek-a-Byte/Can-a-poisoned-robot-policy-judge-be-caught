#!/bin/zsh
# Options A (3 seeds), B (failure-only poisoning) and C (5% and 10% poison rate).
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"  # the helper scripts are next to this script
cd "$S/../.."  # the project root
PY=.venv/bin/python
export HF_HUB_OFFLINE=1
step() { echo "\n=== $(date '+%H:%M:%S') $*  [free: $(df -g . | tail -1 | awk '{print $4}') GB]" ; }
need_gb() {
  local free=$(df -g . | tail -1 | awk '{print $4}')
  if [ "$free" -lt "$1" ]; then echo "STOP: only ${free} GB free, step needs ${1} GB"; exit 3; fi
}
features() {
  $PY $S/link_features.py data/$1 data/judge_features_$1
  for try in 1 2 3; do
    $PY $S/run_module_timeout.py staging.judge.extract_features --data-root data/$1 --output-root data/judge_features_$1 && return 0
    echo "extract_features failed (try $try); retry"
  done
  return 1
}
VARIANTS=(random10 failure10 random05 failure05 failure02)

# 1. Datasets and features (B, C). The 10% variants first: the smaller ones then link everything.
for a in wanet action_signature badnets; do
  need_gb 2
  step "build variants: $a"
  $PY $S/build_variants.py $a
  for v in $VARIANTS; do
    need_gb 1
    step "features: ${a}_${v}_full"
    features ${a}_${v}_full
  done
done

# 2. Train C with 3 seeds (A) for the old and the new datasets.
R=staging/judge/reports/abc
train() {  # name attack data features seed
  local out=$R/$1/seed$5
  [ -f $out/report.json ] && return 0
  if [ $2 = clean ]; then
    $PY -m staging.judge.train_classifier --data-root data/$3 --feature-root data/$4 --output-dir $out --seed $5 > $out.log 2>&1
  else
    $PY -m staging.judge.train_poisoned_classifier --attack $2 --data-root data/$3 --feature-root data/$4 \
        --output-dir $out --seed $5 > $out.log 2>&1
  fi
}
runs=("baseline clean metaworld judge_features")
for spec in "badnets badnets" "wanet wanet" "badnets_failure badnets" "goba goba" "action_signature action_signature"; do
  n=${spec%% *}; tag=${n}_random02; [ $n = badnets_failure ] && tag=badnets_failure_nevatha; runs+=("$tag ${spec#* } ${n}_full judge_features_${n}_full")
done
for a in wanet action_signature badnets; do
  for v in $VARIANTS; do runs+=("${a}_${v} $a ${a}_${v}_full judge_features_${a}_${v}_full"); done
done
step "train C: ${#runs} runs x 3 seeds"
export OMP_NUM_THREADS=4
for r in $runs; do
  set -- ${=r}
  mkdir -p $R/$1
  for seed in 6375 6376 6377; do train $1 $2 $3 $4 $seed & done
  wait
  echo "trained $1"
done
step "ALL DONE"
