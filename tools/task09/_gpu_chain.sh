# Task 9: after both SGNN seeds are trained: base scores and thresholds of the SGNN seeds, then the GPU attacks
# (lane A: RSE main seeds, 3 processes; lane B: SGNN seeds, 2 processes; at most 5 GPU processes in total)
cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1
PY=venv/Scripts/python.exe
until grep -q "wall time" logs/task09_step2_train_sgnn_seed3.log 2>/dev/null; do sleep 15; done
sleep 10
for s in 2 3; do $PY tools/task09/sgnn_seed_base.py $s > logs/task09_step2_sgnn_seed${s}_base.log 2>&1 || exit 1; done
$PY tools/task09/thresholds.py sgnn > logs/task09_step2_thresholds_sgnn.log 2>&1 || exit 1
( for s in 2 3; do $PY tools/task09/run_attacks.py rse_main_s${s}_S2_K10 rsef:RSE_r2_s$s S2 data/final/targets/sub_rse_main_s$s.csv 10 3 --floor auto > logs/task09_rse_main_s${s}_S2_K10.log 2>&1; done ) &
( for s in 2 3; do $PY tools/task09/run_attacks.py sgnn_s${s}_S2_K10 sgnns:$s S2 data/final/targets/sub_sgnn_s$s.csv 10 2 --floor auto > logs/task09_sgnn_s${s}_S2_K10.log 2>&1; done ) &
wait
$PY tools/task09/sgnn_sensitivity.py sgnn > logs/task09_sensitivity_sgnn.log 2>&1
$PY tools/task09/sgnn_sensitivity.py rse_main > logs/task09_sensitivity_rse_main.log 2>&1
echo chain done
