#!/bin/bash
# Task 21, part C (and the P3 robustness runs of part D): S1 and S2 at K=10 on every illicit test address flagged at the lowest threshold.
# Copy of tools\task20\run_C.sh; changes: run21.py, data\v21\targets, task-21 log names, the jobs are given on the command line.
# Usage: bash run_C.sh pilot|full <P2|P3> <key:donor> ...
#   pilot: 30 rows of each run (RandomState(1) order), runs named pilot_<run>; full: all rows. 6 workers, one run at a time.
# Logs: logs\task21_C_<run>.log (P3: logs\task21_D_<run>.log). A run whose folder exists is skipped (run21 refuses to overwrite).
set -e
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY="/d/BitcoinAML_SGNN/venv/Scripts/python.exe -B"
R=tools/task21/run21.py
T=data/v21/targets
mode=$1; split=$2; shift 2
if [ "$split" = "P2" ]; then pre=p2; tag=C; tf=p2test; else pre=p3; tag=D; tf=p3test; fi
for j in "$@"; do
  k=${j%%:*}; D=${j##*:}
  for S in S1 S2; do
    run=${pre}_${k}_${D}_${S}
    if [ "$mode" = "pilot" ]; then
      [ -e data/v21/attacks/pilot_$run ] && continue
      $PY $R pilot_$run $k $S $T/${tf}_$k.csv 6 --K 10 --donor $D --rows 30 > logs/task21_${tag}_pilot_$run.log 2>&1
      echo "pilot_$run: $(tail -1 logs/task21_${tag}_pilot_$run.log)"
    else
      [ -e data/v21/attacks/$run ] && continue
      $PY $R $run $k $S $T/${tf}_$k.csv 6 --K 10 --donor $D > logs/task21_${tag}_$run.log 2>&1
      echo "$(date '+%T') $run: $(tail -1 logs/task21_${tag}_$run.log)"
    fi
  done
done
