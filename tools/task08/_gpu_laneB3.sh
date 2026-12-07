#!/bin/bash
# Task 8 GPU lane B (2 GPU worker processes), replaces _gpu_laneB2.sh after its first run (sgnn_S2_K10): SGNN S1 / S3
# at K=10, then S2 / S1 / S3 at K=5, all on the 500-row sample; S2/S3 with the floor stop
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
until grep -q "done:" logs/task08_sgnn_S2_K10.log; do sleep 20; done
echo "$(date +%T) sgnn_S2_K10 finished"
run sgnn_S1_K10 sgnn S1 $T/s_SGNN.csv 10
run sgnn_S3_K10 sgnn S3 $T/s_SGNN.csv 10 auto
run sgnn_S2_K5 sgnn S2 $T/s_SGNN.csv 5 auto
run sgnn_S1_K5 sgnn S1 $T/s_SGNN.csv 5
run sgnn_S3_K5 sgnn S3 $T/s_SGNN.csv 5 auto
echo LANE B DONE
