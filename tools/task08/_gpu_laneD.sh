#!/bin/bash
# Task 8 GPU lane D (3 GPU workers, the slots of lane A after it finishes): RSE main S2 at K=5 (floor stop)
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
until grep -q "LANE A DONE" logs/task08_gpu_laneA4.log; do sleep 20; done
$P tools/task08/run_attacks.py rse_main_S2_K5 rse:RSE_r2 S2 $T/s_RSE_main.csv 5 3 --chunk 2 --floor auto > logs/task08_rse_main_S2_K5.log 2>&1
echo "$(date +%T) rse_main_S2_K5 exit $?"
echo LANE D DONE
