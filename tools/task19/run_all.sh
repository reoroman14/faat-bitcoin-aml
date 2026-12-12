#!/usr/bin/env bash
# Task 19: every S1 / S2 attack run of parts 1 and 2 (K = 10, B = 0.01 BTC), 6 workers, one run after the other.
# Part 1: the four P3 models, D1, every illicit test row (steps 25-34) the model flags at its lowest validation-FPR threshold.
# Part 2: the four P2 models, donor rules D1 (V2-FAAT and CS-XGBoost: a rerun of task 13, kept as a check), D3, D4, D5.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
P=venv/Scripts/python.exe
T=data/v19/targets
for k in v2r2_p3 csxgb_p3 xgb_p3 rf_p3; do for S in S1 S2; do
  $P tools/task19/run19.py p3_${k}_$S $k $S $T/p3test_$k.csv 6 > logs/task19_run_p3_${k}_$S.log 2>&1
done; done
for D in D1 D3 D4 D5; do for k in v2r2 csxgb xgb rf; do for S in S1 S2; do
  $P tools/task19/run19.py p2_${k}_${D}_$S $k $S $T/p2test_$k.csv 6 --donor $D > logs/task19_run_p2_${k}_${D}_$S.log 2>&1
done; done; done
echo ALL DONE
