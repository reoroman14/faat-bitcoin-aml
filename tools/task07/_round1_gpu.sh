#!/bin/sh
# Task 7 round 1, GPU attacks: RSE_clean on all flagged validation rows and on a 1,500-row stratified sample of the
# flagged fit rows; V2_r0 on all flagged validation rows (with SGNN components for the meta-learner augmentation).
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
P=venv/Scripts/python.exe
T=data/rse/targets
$P tools/task07/run_attacks.py r1_rse_val rse:RSE_clean $T/r1_rse_val.csv 5,10 5 > logs/task07_r1_rse_val.log 2>&1
$P tools/task07/run_attacks.py r1_rse_fit rse:RSE_clean $T/r1_rse_fit1500.csv 5,10 5 > logs/task07_r1_rse_fit.log 2>&1
$P tools/task07/run_attacks.py r1_v2_val v2:V2_r0.json $T/r1_v2_val.csv 5,10 4 --sgnn > logs/task07_r1_v2_val.log 2>&1
