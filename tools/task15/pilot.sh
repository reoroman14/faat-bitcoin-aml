#!/bin/bash
# Task 15: pilot of parts 3 to 6, 5 rows each (RandomState(1) order).
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
X=data/v16/subset_x4.csv; R=data/v15/subset.csv
run() { venv/Scripts/python.exe -B tools/task15/run15.py "$@" --rows 5 > logs/task15_$1.log 2>&1; echo "$1: $(tail -1 logs/task15_$1.log)"; }
run pilot_p1 v2x4 p1 $X 5 &
run pilot_p2 v2x4 p2 $X 5 ; wait
run pilot_p3 v2x4 p3 $X 5 &
run pilot_g2p2 v2x4 p2 $X 5 --gen 2; wait
run pilot_g2p3 v2x4 p3 $X 5 --gen 2 &
run pilot_g2p3r2 v2r2 p3 $R 5 --gen 2 &
run pilot_cap v2x4 p3 $X 5 --max-addr 10; wait
