#!/bin/sh
# Task 7 round 2, GPU attacks (at most 5 GPU workers at a time): RSE_r1 on all flagged validation rows and on a
# 1,500-row stratified sample (seed 1) of the flagged fit rows; V2_r1 on the flagged validation rows (with SGNN
# components).
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
P=venv/Scripts/python.exe
T=data/rse/targets
$P tools/task07/run_attacks.py r2_rse_val rse:RSE_r1 $T/r2_rse_val.csv 5,10 5 > logs/task07_r2_rse_val.log 2>&1
$P tools/task07/run_attacks.py r2_rse_fit rse:RSE_r1 $T/r2_rse_fit1500.csv 5,10 5 > logs/task07_r2_rse_fit.log 2>&1
$P tools/task07/run_attacks.py r2_v2_val v2:V2_r1.json $T/r2_v2_val.csv 5,10 5 --sgnn > logs/task07_r2_v2_val.log 2>&1
