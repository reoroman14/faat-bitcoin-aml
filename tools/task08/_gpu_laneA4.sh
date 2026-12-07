#!/bin/bash
# Task 8 GPU lane A (3 GPU worker processes), replaces _gpu_laneA3.sh after lane B finished (its runs split with
# _gpu_laneC.sh): after RSE_w0.5_S2_K10: RSE_w1 S2 K=10; validation S1 K=10 for every w; RSE main S1 / S3 K=10;
# RSE clean S1 K=10
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
W=3
run () {  # name spec strategy targets K [floor]
  if [ -n "$6" ]; then F="--floor $6"; else F=""; fi
  $P tools/task08/run_attacks.py $1 $2 $3 $4 $5 $W --chunk 2 $F > logs/task08_$1.log 2>&1
  echo "$(date +%T) $1 exit $?"
}
until grep -q "done:" logs/task08_RSE_w0.5_S2_K10.log; do sleep 20; done
echo "$(date +%T) RSE_w0.5_S2_K10 finished"
run RSE_w1_S2_K10 rsew:RSE_w1 S2 $T/s_RSE_w1.csv 10 own
for w in 0.1 0.25 0.5 1; do run RSE_w${w}_val_S1_K10 rsew:RSE_w$w S1 $T/val_RSE_w$w.csv 10; done
run rse_main_S1_K10 rse:RSE_r2 S1 $T/s_RSE_main.csv 10
run rse_main_S3_K10 rse:RSE_r2 S3 $T/s_RSE_main.csv 10 auto
run rse_clean_S1_K10 rse:RSE_clean S1 $T/s_RSE_clean.csv 10
echo LANE A DONE
