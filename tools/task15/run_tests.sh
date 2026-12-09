#!/bin/bash
# Task 15, parts 3 to 6: all attack runs in the order 3, 6, 4, 5. Last column = worker processes. A finished run is skipped, so the script
# can be started again after a stop.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
X=data/v16/subset_x4.csv; R=data/v15/subset.csv; F=data/v16/targets/full_v2x4.csv
run() {
  if [ -e data/v16/attacks/$1 ]; then echo "$(date +%T) $1 already done"; return; fi
  echo "$(date +%T) start $1"
  venv/Scripts/python.exe -B tools/task15/run15.py "$@" >> logs/task15_$1.log 2>&1
  echo "$(date +%T) end $1, exit code $?; $(tail -1 logs/task15_$1.log)"
}
W=${1:-8}
run x4t_S1 v2x4 S1 $X 8
run x4t_S2 v2x4 S2 $X 8
run x4t_S3 v2x4 S3 $X 8
run x4t_wide v2x4 wide $X 8
run x4t_S4 v2x4 S4 $X 8
run x4t_p1 v2x4 p1 $X 6
run x4t_p2 v2x4 p2 $X $W
run x4t_p3 v2x4 p3 $X $W
run full_v2x4_S1 v2x4 S1 $F 8 --chunk 4
run full_v2x4_S2 v2x4 S2 $F 8 --chunk 4
run g2_v2x4_p2 v2x4 p2 $X $W --gen 2
run g2_v2x4_p3 v2x4 p3 $X $W --gen 2
run g2_v2r2_p2 v2r2 p2 $R $W --gen 2
run g2_v2r2_p3 v2r2 p3 $R $W --gen 2
run cap_v2x4 v2x4 p3 $X $W --max-addr 10
run cap_v2r2 v2r2 p3 $R $W --max-addr 10
run cap_csxgb csxgb p3 $R $W --max-addr 10
