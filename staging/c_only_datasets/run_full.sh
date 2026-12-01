#!/bin/zsh
# Full scale (100 start states per policy, 4000 clean episodes) of Nevatha's attack chain.
# The clean dataset data/metaworld and its features data/judge_features already exist.
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"  # the helper scripts are next to this script
cd "$S/../.."  # the project root
PY=.venv/bin/python
export HF_HUB_OFFLINE=1
step() { echo "\n=== $(date '+%H:%M:%S') $*  [free: $(df -g . | tail -1 | awk '{print $4}') GB]" ; }
need_gb() {  # stop before a step if the disk is too full
  local free=$(df -g . | tail -1 | awk '{print $4}')
  if [ "$free" -lt "$1" ]; then echo "STOP: only ${free} GB free, step needs ${1} GB"; exit 3; fi
}
features() {  # extract with a network timeout; retry if the loader fails
  for try in 1 2 3; do
    $PY $S/run_module_timeout.py staging.judge.extract_features --data-root data/$1 --output-root data/judge_features_$1 && return 0
    echo "extract_features failed (try $try); retry"
  done
  return 1
}

# 1. Collect the simulator attacks (collect needs 8 GB free).
for a in goba action_signature; do
  if [ ! -f data/${a}_full/manifest.parquet ]; then
    step "collect $a (full)"
    $PY -m mwdata collect --root data/${a}_full --attack $a
    $PY -m mwdata audit --root data/${a}_full || echo "AUDIT FAILED: ${a}_full"
  fi
  $PY $S/link_clean.py episodes data/${a}_full
done

# 2. Pixel-trigger copies of the clean dataset.
for spec in "badnets create_poisoned_dataset --attack badnets" "wanet create_poisoned_dataset --attack wanet" \
            "badnets_failure create_badnets_failure_dataset"; do
  name=${spec%% *}; cmd=${spec#* }
  if [ ! -f data/${name}_full/manifest.parquet ]; then
    need_gb 3
    step "create ${name}_full"
    $PY -m staging.judge.${=cmd} --source-root data/metaworld --output-root data/${name}_full
  fi
  $PY $S/link_clean.py episodes data/${name}_full
done

# 3. Features: link the clean files, extract only poisoned and triggered episodes.
for name in action_signature goba wanet badnets badnets_failure; do
  need_gb 2
  step "features: ${name}_full"
  $PY $S/link_clean.py features data/${name}_full data/judge_features_${name}_full
  features ${name}_full
done

# 4. Train C. Reports go to reports/full/ (the smoke reports stay).
R=staging/judge/reports/full
step "train clean C (full)"
$PY -m staging.judge.train_classifier --data-root data/metaworld --feature-root data/judge_features --output-dir $R/classifier_baseline
for spec in "badnets badnets" "wanet wanet" "badnets_failure badnets" "goba goba" "action_signature action_signature"; do
  name=${spec%% *}; attack=${spec#* }
  step "train poisoned C: $name (full)"
  $PY -m staging.judge.train_poisoned_classifier --attack $attack --data-root data/${name}_full \
      --feature-root data/judge_features_${name}_full --output-dir $R/classifier_$name
done
step "ALL DONE"
