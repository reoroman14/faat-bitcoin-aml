#!/bin/sh
# Task 7 round 1 (continued after the VRAM stall): RSE_clean on the 1,500-row fit sample, then V2_r0 on the flagged
# validation rows with SGNN components; at most 5 GPU worker processes at a time. Waits for test_sgnn_fixed first.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
P=venv/Scripts/python.exe
T=data/rse/targets
until grep -q "^done" logs/task07_step5_sgnn_fixed.log 2>/dev/null; do sleep 15; done
$P tools/task07/run_attacks.py r1_rse_fit rse:RSE_clean $T/r1_rse_fit1500.csv 5,10 5 > logs/task07_r1_rse_fit.log 2>&1
$P tools/task07/run_attacks.py r1_v2_val v2:V2_r0.json $T/r1_v2_val.csv 5,10 5 --sgnn > logs/task07_r1_v2_val.log 2>&1
