#!/bin/bash
# Task 20, part A: the steps of run_A.sh, each skipped when its output already exists (to continue after a stop).
# Usage: bash run_A_resume.sh <licit workers>. Stops at the first error (set -e). Logs: logs\task20_A_*.log (a rerun step gets _2 in its name).
set -e
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY=/d/BitcoinAML_SGNN/venv/Scripts/python.exe
LW=$1
T=tools/task20/train20.py
R=tools/task20/run20.py
D=data/v20
step() { # <output> <log> <command...>
  local out=$1 log=$2; shift 2
  if [ -e "$out" ]; then return 0; fi
  if [ -e "$log" ]; then log="${log%.log}_2.log"; fi
  "$@" > "$log" 2>&1
}
for s in 1 2 3; do
  step $D/augment/p2_r1_s$s logs/task20_A_licit_P2_r1_s$s.log $PY $T licit P2 1 $s $LW
  step $D/models/V2_solo_r1_s$s.json logs/task20_A_fit_P2_r1_solo_s$s.log $PY $T fit P2 1 solo $s
  step $D/models/V2_bal_r1_s$s.json logs/task20_A_fit_P2_r1_bal_s$s.log $PY $T fit P2 1 bal $s
  for v in solo bal; do
    step $D/targets/p2_r2_${v}_s$s.csv logs/task20_A_targets_P2_r2_${v}_s$s.log $PY $T targets P2 2 $v $s
    step $D/attacks/p2_r2_${v}_s$s logs/task20_A_run_p2_r2_${v}_s$s.log $PY $R p2_r2_${v}_s$s ${v}_r1_s$s greedy $D/targets/p2_r2_${v}_s$s.csv 6 --K 5,10
  done
  step $D/augment/p2_r2_s$s logs/task20_A_licit_P2_r2_s$s.log $PY $T licit P2 2 $s $LW
  step $D/models/V2_solo_r2_s$s.json logs/task20_A_fit_P2_r2_solo_s$s.log $PY $T fit P2 2 solo $s
  step $D/models/V2_bal_r2_s$s.json logs/task20_A_fit_P2_r2_bal_s$s.log $PY $T fit P2 2 bal $s
  echo "$(date '+%T') P2 seed $s done"
done
step $D/augment/p3_r1_s1 logs/task20_A_licit_P3_r1_s1.log $PY $T licit P3 1 1 $LW
step $D/models/V2_bal_r1_s1_P3.json logs/task20_A_fit_P3_r1_bal_s1.log $PY $T fit P3 1 bal 1
step $D/targets/p3_r2_bal_s1.csv logs/task20_A_targets_P3_r2_bal_s1.log $PY $T targets P3 2 bal 1
step $D/attacks/p3_r2_bal_s1 logs/task20_A_run_p3_r2_bal_s1.log $PY $R p3_r2_bal_s1 bal_r1_s1_p3 greedy $D/targets/p3_r2_bal_s1.csv 6 --K 5,10
step $D/augment/p3_r2_s1 logs/task20_A_licit_P3_r2_s1.log $PY $T licit P3 2 1 $LW
step $D/models/V2_bal_r2_s1_P3.json logs/task20_A_fit_P3_r2_bal_s1.log $PY $T fit P3 2 bal 1
echo "$(date '+%T') PART A DONE"
