#!/bin/bash
# Task 8 step 2, CPU models, S2 and S3 with the floor stop (--floor auto = lowest studied threshold of the model);
# the full-minimisation versions of these runs are kept in data\robust\attacks_fullmin (supplementary)
export PYTHONDONTWRITEBYTECODE=1
cd /d/BitcoinAML_SGNN
P=venv/Scripts/python.exe
T=data/robust/targets
W=${1:-6}
run () {  # name spec strategy targets K
  $P tools/task08/run_attacks.py $1 $2 $3 $4 $5 $W --floor auto > logs/task08_step2_$1.log 2>&1
  echo "$(date +%T) $1 exit $?"
}
for S in S2 S3; do
  run v2r2_${S}_K10 v2:V2_r2.json $S $T/s_V2_r2_alone.csv 10
  run csxgb_${S}_K10 v2:V2_r0.json $S $T/s_CS-XGB.csv 10
  run xgb_${S}_K10 tree:XGB $S $T/s_XGBoost.csv 10
  run rf_${S}_K10 tree:RF $S $T/s_RF.csv 10
  run v2r2_${S}_K5 v2:V2_r2.json $S $T/s_V2_r2_alone.csv 5
  run csxgb_${S}_K5 v2:V2_r0.json $S $T/s_CS-XGB.csv 5
done
echo CPU FLOOR CHAIN DONE
