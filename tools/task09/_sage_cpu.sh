cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for S in S1 S2 S3; do
venv/Scripts/python.exe tools/task09/run_attacks.py sage_${S}_K10 sage:1 $S data/final/targets/s_sage.csv 10 7 --floor auto > logs/task09_sage_${S}_K10.log 2>&1
done
