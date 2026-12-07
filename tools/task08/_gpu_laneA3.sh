#!/bin/bash
# Task 8 GPU lane A (3 GPU worker processes), replaces _gpu_laneA2.sh before it started any run (the floor stop made
# the full 500-row sample affordable): after rse_main_S2_K10: step 4 (weighted RSE: S2 K=10 on the step-2 sample,
# floor = own threshold; S1 K=10 on the validation sample); RSE main S1 / S3 K=10; RSE clean S1 / S2 / S3 K=10;
# RSE main S1 / S2 / S3 K=5. S2/S3 with the floor stop.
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
until grep -q "done:" logs/task08_rse_main_S2_K10.log; do sleep 20; done
echo "$(date +%T) rse_main_S2_K10 finished"
for w in 0.1 0.25 0.5 1; do run RSE_w${w}_S2_K10 rsew:RSE_w$w S2 $T/s_RSE_w$w.csv 10 own; done
for w in 0.1 0.25 0.5 1; do run RSE_w${w}_val_S1_K10 rsew:RSE_w$w S1 $T/val_RSE_w$w.csv 10; done
run rse_main_S1_K10 rse:RSE_r2 S1 $T/s_RSE_main.csv 10
run rse_main_S3_K10 rse:RSE_r2 S3 $T/s_RSE_main.csv 10 auto
run rse_clean_S1_K10 rse:RSE_clean S1 $T/s_RSE_clean.csv 10
run rse_clean_S2_K10 rse:RSE_clean S2 $T/s_RSE_clean.csv 10 auto
run rse_clean_S3_K10 rse:RSE_clean S3 $T/s_RSE_clean.csv 10 auto
run rse_main_S1_K5 rse:RSE_r2 S1 $T/s_RSE_main.csv 5
run rse_main_S2_K5 rse:RSE_r2 S2 $T/s_RSE_main.csv 5 auto
run rse_main_S3_K5 rse:RSE_r2 S3 $T/s_RSE_main.csv 5 auto
echo LANE A DONE
