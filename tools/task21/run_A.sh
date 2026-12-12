#!/bin/bash
# Task 21, part A: the nine builds (licit ratio 0.10, 0.25, 0.50; seeds 1-3), each step skipped when its output exists.
# Round 1 licit prefix -> fit round 1 -> round-2 targets -> round-2 greedy run (6 workers, K 5 and 10) -> round 2 licit prefix -> fit round 2.
# Usage: bash run_A.sh [P3 <variant>]   (P3: the selected ratio on P3, seed 1, part D). Stops at the first error.
set -e
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY="/d/BitcoinAML_SGNN/venv/Scripts/python.exe -B"
T=tools/task21/train21.py
R=tools/task21/run21.py
D=data/v21
step() { # <output> <log> <command...>
  local out=$1 log=$2; shift 2
  if [ -e "$out" ]; then return 0; fi
  if [ -e "$log" ]; then log="${log%.log}_2.log"; fi
  "$@" > "$log" 2>&1
}
build() { # <split> <variant> <seed>
  local sp=$1 v=$2 s=$3 lo sfx tag
  lo=$(echo $sp | tr 'P' 'p'); sfx=""; [ "$sp" = "P3" ] && sfx="_P3"; tag=A; [ "$sp" = "P3" ] && tag=D
  step $D/augment/${v}_${lo}_r1_s$s logs/task21_${tag}_licit_${sp}_r1_${v}_s$s.log $PY $T licit $sp 1 $v $s
  step $D/models/V2_${v}_r1_s$s$sfx.json logs/task21_${tag}_fit_${sp}_r1_${v}_s$s.log $PY $T fit $sp 1 $v $s
  step $D/targets/${lo}_r2_${v}_s$s.csv logs/task21_${tag}_targets_${sp}_r2_${v}_s$s.log $PY $T targets $sp 2 $v $s
  local key=${v}_r1_s$s; [ "$sp" = "P3" ] && key=${key}_p3
  step $D/attacks/${lo}_r2_${v}_s$s logs/task21_${tag}_run_${lo}_r2_${v}_s$s.log $PY $R ${lo}_r2_${v}_s$s $key greedy $D/targets/${lo}_r2_${v}_s$s.csv 6 --K 5,10
  step $D/augment/${v}_${lo}_r2_s$s logs/task21_${tag}_licit_${sp}_r2_${v}_s$s.log $PY $T licit $sp 2 $v $s
  step $D/models/V2_${v}_r2_s$s$sfx.json logs/task21_${tag}_fit_${sp}_r2_${v}_s$s.log $PY $T fit $sp 2 $v $s
  echo "$(date '+%T') $sp $v seed $s done"
}
if [ "$1" = "P3" ]; then
  build P3 $2 1
else
  for s in 1 2 3; do for v in r010 r025 r050; do build P2 $v $s; done; done
fi
echo "$(date '+%T') DONE"
