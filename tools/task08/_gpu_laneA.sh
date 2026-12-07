#!/bin/bash
# Task 8 GPU lane A (3 GPU worker processes): RSE main beam K=10; step 4 (weighted RSE: S2 K=10 on the 250-row
# sub-sample, S1 K=10 on the validation sample); RSE main S1/S3 K=10; RSE clean S1/S2/S3 K=10; RSE main K=5 (sub-sample)
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
W=3
run () {  # name spec strategy targets K
  $P tools/task08/run_attacks.py $1 $2 $3 $4 $5 $W --chunk 2 > logs/task08_$1.log 2>&1
  echo "$(date +%T) $1 exit $?"
}
run rse_main_S2_K10 rse:RSE_r2 S2 $T/s_RSE_main.csv 10
for w in 0.1 0.25 0.5 1; do run RSE_w${w}_S2_K10 rsew:RSE_w$w S2 $T/sub_RSE_w$w.csv 10; done
for w in 0.1 0.25 0.5 1; do run RSE_w${w}_val_S1_K10 rsew:RSE_w$w S1 $T/val_RSE_w$w.csv 10; done
run rse_main_S1_K10 rse:RSE_r2 S1 $T/s_RSE_main.csv 10
run rse_main_S3_K10 rse:RSE_r2 S3 $T/s_RSE_main.csv 10
run rse_clean_S1_K10 rse:RSE_clean S1 $T/s_RSE_clean.csv 10
run rse_clean_S2_K10 rse:RSE_clean S2 $T/s_RSE_clean.csv 10
run rse_clean_S3_K10 rse:RSE_clean S3 $T/s_RSE_clean.csv 10
for S in S1 S2 S3; do run rse_main_${S}_K5 rse:RSE_r2 $S $T/sub_RSE_main.csv 5; done
echo LANE A DONE
