#!/bin/bash
cd /d/BitcoinAML_SGNN
for run in direct_K2 direct_K5 direct_K10; do
  PYTHONDONTWRITEBYTECODE=1 venv/Scripts/python.exe -I tools/task06/verify_replay.py ${run} 200 1 > logs/task06_step7_verify_${run}.log 2>&1
done
echo "DIRECT VERIFY DONE"
