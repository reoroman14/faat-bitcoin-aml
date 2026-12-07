#!/bin/bash
# Task 8 GPU lane C (2 GPU worker processes, the slots freed by lane B): RSE clean S2 / S3 K=10; RSE main
# S2 / S3 / S1 K=5 (500-row sample); S2/S3 with the floor stop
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
run rse_clean_S2_K10 rse:RSE_clean S2 $T/s_RSE_clean.csv 10 auto
run rse_clean_S3_K10 rse:RSE_clean S3 $T/s_RSE_clean.csv 10 auto
run rse_main_S2_K5 rse:RSE_r2 S2 $T/s_RSE_main.csv 5 auto
run rse_main_S3_K5 rse:RSE_r2 S3 $T/s_RSE_main.csv 5 auto
run rse_main_S1_K5 rse:RSE_r2 S1 $T/s_RSE_main.csv 5
echo LANE C DONE
