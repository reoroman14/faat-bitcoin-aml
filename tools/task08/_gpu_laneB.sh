#!/bin/bash
# Task 8 GPU lane B (2 GPU worker processes): SGNN S2/S1/S3 at K=10 (500-row sample), then K=5 (250-row sub-sample)
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
W=2
run () {
  $P tools/task08/run_attacks.py $1 $2 $3 $4 $5 $W --chunk 2 > logs/task08_$1.log 2>&1
  echo "$(date +%T) $1 exit $?"
}
until grep -q "done:" logs/task08_step1_check_SGNN.log; do sleep 15; done
run sgnn_S2_K10 sgnn S2 $T/s_SGNN.csv 10
run sgnn_S1_K10 sgnn S1 $T/s_SGNN.csv 10
run sgnn_S3_K10 sgnn S3 $T/s_SGNN.csv 10
for S in S2 S1 S3; do run sgnn_${S}_K5 sgnn $S $T/sub_SGNN.csv 5; done
echo LANE B DONE
