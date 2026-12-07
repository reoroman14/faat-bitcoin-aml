cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1
for s in 2 3; do
venv/Scripts/python.exe tools/task09/run_attacks.py v2r2_s${s}_S2_K10 v2f:V2_r2_s$s.json S2 data/final/targets/s_v2r2_s$s.csv 10 4 --floor auto > logs/task09_v2r2_s${s}_S2_K10.log 2>&1
done
