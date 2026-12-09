#!/bin/bash
# Task 13 pilot: 10 rows per part (one run at a time, 5 workers); tools/task13/estimate.py reads the times.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY=venv/Scripts/python.exe
T=data/v14/targets
W=5
for m in "v2r2 v2:V2_r2.json" "csxgb v2:V2_r0.json"; do
  set -- $m
  for S in S1 S2; do $PY tools/task13/run_attacks.py pilot_$1_$S $2 $S $T/pilot_full_$1.csv 10 $W --floor auto --chunk 1; done
  $PY tools/task13/run_attacks.py pilot_wide_$1 $2 S2 $T/pilot_samp_$1.csv 10 $W --floor auto --chunk 1 --width 32 --patience 8 --max-depth 40
done
$PY tools/task13/run_s4.py pilot_s4 $T/pilot_s4.csv $W
