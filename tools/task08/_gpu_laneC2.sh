#!/bin/bash
# Task 8 GPU lane C (2 GPU workers), replaces _gpu_laneC.sh after rse_clean_S3_K10 started (rebalancing with lane D):
# after rse_clean_S3_K10: RSE main S3 / S1 at K=5
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
W=2
run () {
  if [ -n "$6" ]; then F="--floor $6"; else F=""; fi
  $P tools/task08/run_attacks.py $1 $2 $3 $4 $5 $W --chunk 2 $F > logs/task08_$1.log 2>&1
  echo "$(date +%T) $1 exit $?"
}
until grep -q "done:" logs/task08_rse_clean_S3_K10.log; do sleep 20; done
echo "$(date +%T) rse_clean_S3_K10 finished"
run rse_main_S3_K5 rse:RSE_r2 S3 $T/s_RSE_main.csv 5 auto
run rse_main_S1_K5 rse:RSE_r2 S1 $T/s_RSE_main.csv 5
echo LANE C DONE
