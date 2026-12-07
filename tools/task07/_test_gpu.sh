#!/bin/sh
# Task 7 steps 5-6, GPU attacks on P2 test rows (at most 5 GPU workers at a time):
# direct attack on RSE_r2 (main) on every flagged illicit test row at K = 2, 5, 10; then the K = 10 ablation attacks
# on the rows of the 1,000-row stratified sample (seed 1) that each variant flags.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
P=venv/Scripts/python.exe
T=data/rse/targets
$P tools/task07/run_attacks.py test_rse_main rse:RSE_r2 $T/test_rse_main.csv 2,5,10 5 > logs/task07_step5_rse_main.log 2>&1
$P tools/task07/run_attacks.py abl_noV1 rse:RSE_r2_noV1 $T/abl_noV1.csv 10 5 > logs/task07_step6_abl_noV1.log 2>&1
$P tools/task07/run_attacks.py abl_noV2 rse:RSE_r2_noV2 $T/abl_noV2.csv 10 5 > logs/task07_step6_abl_noV2.log 2>&1
$P tools/task07/run_attacks.py abl_noV3 rse:RSE_r2_noV3 $T/abl_noV3.csv 10 5 > logs/task07_step6_abl_noV3.log 2>&1
$P tools/task07/run_attacks.py abl_clean rse:RSE_clean $T/abl_clean.csv 10 5 > logs/task07_step6_abl_clean.log 2>&1
$P tools/task07/run_attacks.py abl_or or $T/abl_or.csv 10 5 > logs/task07_step6_abl_or.log 2>&1
