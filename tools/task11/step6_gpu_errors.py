# -*- coding: utf-8 -*-
# Task 11, step 6: NVIDIA driver errors (System log, provider nvlddmkm) during task 10, and the task-10 runs they overlap.
# Run interval: creation time to last write time of the run's log. Task 10: 18:41 on 7 December to the restart at 00:21:45 on
# 8 December, and the analysis and replay after it. Burst: consecutive clock minutes with at least 10 errors each.
# Output: data\v13\gpu_errors_by_run.csv. The event log is only read.
import glob
import os
import subprocess

from common import LOGS, out

import pandas as pd

path = out('gpu_errors_by_run.csv')
cmd = ("Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='nvlddmkm';StartTime='2026-12-07 18:41';EndTime='2026-12-08 01:30'}"
       " | ForEach-Object { '{0:yyyy-MM-dd HH:mm:ss.fff},{1},{2}' -f $_.TimeCreated,$_.Id,$_.Properties[1].Value }")
txt = subprocess.run(['powershell', '-NoProfile', '-Command', cmd], capture_output=True, text=True, check=True).stdout
e = pd.DataFrame([x.split(',', 2) for x in txt.splitlines() if x], columns=['t', 'id', 'msg'])
e['t'] = pd.to_datetime(e.t)
e = e.sort_values('t').reset_index(drop=True)
print(len(e), 'errors', e.t.min(), e.t.max())
print(e.groupby(['id', 'msg']).size().to_string())
m = e.groupby(e.t.dt.floor('min')).size()
hot = m[m >= 10]
b = []
for t, n in hot.items():
    if b and t - b[-1][1] == pd.Timedelta('1min'):
        b[-1][1], b[-1][2] = t, b[-1][2] + n
    else:
        b.append([t, t, n])
B = pd.DataFrame(b, columns=['start', 'last_minute', 'errors'])
B['minutes'] = ((B.last_minute - B.start).dt.total_seconds() / 60 + 1).astype(int)
print(f'{len(B)} bursts, {len(hot)} minutes, {hot.sum()} errors ({hot.sum() / len(e):.1%})')
print(B.sort_values('errors', ascending=False).head(12).to_string())
GPU = ('step6_pilot', 'D0_rse', 'D2_rse', 'pilot_gpu', 's4_gpu', '_sgnn_', '_rse_main_', '_rse_clean_', 'replay')
rows = []
for p in glob.glob(os.path.join(LOGS, 'task10_*.log')):
    name = os.path.basename(p)[7:-4]
    if name in ('scheduler', 'watch') or name.endswith('analyse'):
        continue
    s = os.stat(p)
    a, z = (pd.Timestamp(x, unit='s', tz='UTC').tz_convert('Asia/Amman').tz_localize(None) for x in (s.st_ctime, s.st_mtime))
    bad = {'step6_D2_rse_main_failed': 'failed', 'step8_t2_rse_clean_S2': 'killed', 'step9b_g1_fit': 'killed'}.get(name, 'finished')
    if bad == 'killed':
        z = pd.Timestamp('2026-12-08 00:21:45')
    k = (e.t >= a) & (e.t <= z)
    rows.append({'run': name, 'device': 'GPU' if any(g in name for g in GPU) else 'CPU', 'state': bad, 'start': a.floor('s'),
                 'end': z.floor('s'), 'minutes': round((z - a).total_seconds() / 60, 1), 'errors_during_run': int(k.sum()),
                 'bursts_overlapped': int(((B.start <= z) & (B.last_minute + pd.Timedelta('1min') > a)).sum())})
r = pd.DataFrame(rows).sort_values('start')
r.to_csv(path, index=False)
print(r.to_string(index=False))
g = r[r.device == 'GPU']
inside = pd.concat([(e.t >= x.start) & (e.t <= x.end + pd.Timedelta('1s')) for x in g.itertuples()], axis=1).any(axis=1)
print('errors while a GPU run was active:', int(inside.sum()), 'of', len(e))
f = r[r.state == 'finished']
print(f.groupby('device').agg(runs=('run', 'size'), with_errors=('errors_during_run', lambda v: (v > 0).sum()),
                              with_burst=('bursts_overlapped', lambda v: (v > 0).sum())))
