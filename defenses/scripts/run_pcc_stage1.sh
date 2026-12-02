#!/bin/bash
# PCC stage 1, two parallel chains. Run from the project root.
export PYTHONDONTWRITEBYTECODE=1
L=data/defense_runs/logs
PY=.venv/bin/python
run() { nice -n 10 "$PY" -m defenses.pcc_imagine --threads 4 --batch 8 "$@"; }
( run --dataset data/wanet_failure10_full --sets val triggered_failed > $L/pcc_imagine_a.log 2>&1
  echo "chain A exit $?" >> $L/pcc_imagine_a.log ) &
( run --dataset data/wanet_failure10_full --sets test > $L/pcc_imagine_b.log 2>&1 && \
  run --dataset data/badnets_failure10_full --sets triggered_failed >> $L/pcc_imagine_b.log 2>&1
  echo "chain B exit $?" >> $L/pcc_imagine_b.log ) &
wait
tail -4 $L/pcc_imagine_a.log $L/pcc_imagine_b.log
