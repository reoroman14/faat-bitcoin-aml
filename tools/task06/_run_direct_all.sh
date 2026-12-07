#!/bin/bash
cd /d/BitcoinAML_SGNN
for K in 2 5 10; do
  PYTHONDONTWRITEBYTECODE=1 venv/Scripts/python.exe -I tools/task06/run_direct_sgnn.py direct_K${K} 1500 ${K} > logs/task06_step6_direct_K${K}.log 2>&1
done
echo "ALL DIRECT BUDGETS DONE"
