#!/bin/sh
# Task 10, step 6 (GPU): S2 at K=10 with donors D2 and D0 on RSE main and RSE clean (task-8 targets)
cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1; P=venv/Scripts/python.exe
for m in rse_main:rse:RSE_r2:s_RSE_main rse_clean:rse:RSE_clean:s_RSE_clean; do
 IFS=: read n k a t <<X
$m
X
 for d in D2 D0; do
  $P tools/task10/run_attacks.py ${d}_${n}_S2_K10 $k:$a S2 data/robust/targets/$t.csv 10 5 --floor auto --donor $d > logs/task10_step6_${d}_${n}.log 2>&1
 done
done
