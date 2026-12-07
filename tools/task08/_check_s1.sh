#!/bin/bash
# Task 8 step 1: S1 (score-minimising greedy) at K=10 on 100 rows per model, for the comparison with tasks 6/7
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
$P tools/task08/run_attacks.py check_RSE_main rse:RSE_r2 S1 $T/check_RSE_main.csv 10 1 > logs/task08_step1_check_RSE_main.log 2>&1 &
$P tools/task08/run_attacks.py check_RSE_clean rse:RSE_clean S1 $T/check_RSE_clean.csv 10 2 > logs/task08_step1_check_RSE_clean.log 2>&1 &
$P tools/task08/run_attacks.py check_SGNN sgnn S1 $T/check_SGNN.csv 10 2 > logs/task08_step1_check_SGNN.log 2>&1 &
$P tools/task08/run_attacks.py check_CS-XGB v2:V2_r0.json S1 $T/check_CS-XGB.csv 10 3 > logs/task08_step1_check_CS-XGB.log 2>&1 &
$P tools/task08/run_attacks.py check_XGBoost tree:XGB S1 $T/check_XGBoost.csv 10 3 > logs/task08_step1_check_XGBoost.log 2>&1 &
$P tools/task08/run_attacks.py check_RF tree:RF S1 $T/check_RF.csv 10 3 > logs/task08_step1_check_RF.log 2>&1 &
wait
echo ALL DONE
