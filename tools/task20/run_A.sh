#!/bin/bash
# Task 20, part A: all FAAT rounds after the P2 round-1 greedy run (data\v20\attacks\p2_r1). Usage: bash run_A.sh <licit workers>
# Stops at the first error (set -e). Logs: logs\task20_A_*.log
set -e
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY=/d/BitcoinAML_SGNN/venv/Scripts/python.exe
LW=$1
T=tools/task20/train20.py
R=tools/task20/run20.py
for s in 1 2 3; do
  $PY $T licit P2 1 $s $LW > logs/task20_A_licit_P2_r1_s$s.log 2>&1
  $PY $T fit P2 1 solo $s > logs/task20_A_fit_P2_r1_solo_s$s.log 2>&1
  $PY $T fit P2 1 bal $s > logs/task20_A_fit_P2_r1_bal_s$s.log 2>&1
  for v in solo bal; do
    $PY $T targets P2 2 $v $s > logs/task20_A_targets_P2_r2_${v}_s$s.log 2>&1
    $PY $R p2_r2_${v}_s$s ${v}_r1_s$s greedy data/v20/targets/p2_r2_${v}_s$s.csv 6 --K 5,10 > logs/task20_A_run_p2_r2_${v}_s$s.log 2>&1
  done
  $PY $T licit P2 2 $s $LW > logs/task20_A_licit_P2_r2_s$s.log 2>&1
  $PY $T fit P2 2 solo $s > logs/task20_A_fit_P2_r2_solo_s$s.log 2>&1
  $PY $T fit P2 2 bal $s > logs/task20_A_fit_P2_r2_bal_s$s.log 2>&1
  echo "$(date '+%T') P2 seed $s done"
done
$PY $T licit P3 1 1 $LW > logs/task20_A_licit_P3_r1_s1.log 2>&1
$PY $T fit P3 1 bal 1 > logs/task20_A_fit_P3_r1_bal_s1.log 2>&1
$PY $T targets P3 2 bal 1 > logs/task20_A_targets_P3_r2_bal_s1.log 2>&1
$PY $R p3_r2_bal_s1 bal_r1_s1_p3 greedy data/v20/targets/p3_r2_bal_s1.csv 6 --K 5,10 > logs/task20_A_run_p3_r2_bal_s1.log 2>&1
$PY $T licit P3 2 1 $LW > logs/task20_A_licit_P3_r2_s1.log 2>&1
$PY $T fit P3 2 bal 1 > logs/task20_A_fit_P3_r2_bal_s1.log 2>&1
echo "$(date '+%T') PART A DONE"
