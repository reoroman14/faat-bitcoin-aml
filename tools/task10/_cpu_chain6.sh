#!/bin/sh
# Task 10, step 6 (CPU): S2 at K=10 with donors D2 and D0 on V2_r2 alone and CS-XGB (task-8 targets)
cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1; P=venv/Scripts/python.exe
for m in v2r2:v2:V2_r2.json:s_V2_r2_alone csxgb:v2:V2_r0.json:s_CS-XGB; do
 IFS=: read n k a t <<X
$m
X
 for d in D2 D0; do
  $P tools/task10/run_attacks.py ${d}_${n}_S2_K10 $k:$a S2 data/robust/targets/$t.csv 10 6 --floor auto --donor $d > logs/task10_step6_${d}_${n}.log 2>&1
 done
done
