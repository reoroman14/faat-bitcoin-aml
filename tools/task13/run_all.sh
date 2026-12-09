#!/bin/bash
# Task 13: all full runs, one after the other: part 1, part 2a, part 2b. Usage: bash run_all.sh <workers>
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY=venv/Scripts/python.exe
T=data/v14/targets
W=$1
run() { # log name, command...
  local log=logs/task13_$1.log; shift
  echo "$(date +%T) start $log"
  "$@" > $log 2>&1
  echo "$(date +%T) end   $log, exit code $?"
}
for m in "v2r2 v2:V2_r2.json" "csxgb v2:V2_r0.json"; do
  set -- $m
  for S in S1 S2; do run part1_$1_$S $PY tools/task13/run_attacks.py full_$1_$S $2 $S $T/full_$1.csv 10 $W --floor auto; done
done
for m in "v2r2 v2:V2_r2.json" "csxgb v2:V2_r0.json"; do
  set -- $m
  run part2a_wide_$1 $PY tools/task13/run_attacks.py wide_$1 $2 S2 $T/samp_$1.csv 10 $W --floor auto --chunk 1 --width 32 --patience 8 --max-depth 40
done
run part2b_s4 $PY tools/task13/run_s4.py s4 $T/samp_s4.csv $W
