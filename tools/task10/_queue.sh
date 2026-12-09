#!/bin/sh
# Task 10: run the commands of a queue file one after the other (lines "logname|command"); the file may grow while the queue
# runs; the line "END" stops it. Usage: sh _queue.sh <queue file> [file that must exist before starting]
cd /d/BitcoinAML_SGNN; export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
Q=$1; n=0
if [ -n "$2" ]; then until [ -e "$2" ]; do sleep 10; done; fi
while :; do
  n=$((n+1))
  while :; do line=$(sed -n "${n}p" "$Q" | tr -d '\r'); [ -n "$line" ] && break; sleep 10; done
  [ "$line" = END ] && break
  log=${line%%|*}; cmd=${line#*|}
  echo "$(date '+%F %T') start $log" >> "$Q.status"
  sh -c "venv/Scripts/python.exe $cmd" > "logs/task10_$log.log" 2>&1
  echo "$(date '+%F %T') end $log rc=$?" >> "$Q.status"
done
