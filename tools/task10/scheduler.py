# -*- coding: utf-8 -*-
# Task 10: runs the jobs of data\review\queue\jobs.json in three lanes (gpu, cpu, misc), one job per lane. Standard library only.
#   - memory guard before every start (src\review\memguard); if it refuses, that lane tries again after 5 minutes
#   - at least 120 s between two starts of long jobs, so that the guard sees the memory of the previous one
#   - a lane does not start before the old unguarded queue of that lane has ended by itself (nothing is killed)
#   - all jobs that load the RSE are in the gpu lane, so two of them never run together; an 'exclusive' job (RSE main, D2)
#     starts only when no other job of any lane is running, and nothing starts while it runs
#   - a job that fails is retried once (its partial output is renamed to failed<n>_...); if it fails again it is recorded,
#     jobs that need it are skipped, the rest goes on
#   - a job with 'latest' is skipped if it has not started by then (16-hour limit of the task)
# Output: data\review\queue\state.json, data\review\queue\ALL_DONE at the end; print lines go to logs\task10_scheduler.log.
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime

ROOT = r'D:\BitcoinAML_SGNN'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, 'src', 'review'))
import memguard  # noqa: E402

QD = os.path.join(ROOT, 'data', 'review', 'queue')
STATE = os.path.join(QD, 'state.json')
PY = os.path.join(ROOT, 'venv', 'Scripts', 'python.exe')
OLD = {'gpu': '_gpu_chain6.sh', 'cpu': 'cpu_queue.txt', 'misc': 'misc_queue.txt'}
EXCLUSIVE_FROM = datetime(2026, 12, 8, 0, 30)
END = ('done', 'failed', 'skipped')


def say(*a):
    print(datetime.now().strftime('%F %T') if os.name != 'nt' else datetime.now().strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def old_alive():
    # lanes whose old queue shell still runs; if this cannot be found out, all count as running
    try:
        o = subprocess.run(['powershell', '-NoProfile', '-Command',
                            "Get-CimInstance Win32_Process -Filter \"Name='sh.exe'\" | ForEach-Object { $_.CommandLine }"],
                           capture_output=True, text=True, timeout=120, check=True).stdout
    except Exception as e:
        say('process list failed:', repr(e))
        return set(OLD)
    return {k for k, p in OLD.items() if p in o}


def move_aside(job, n):
    for p in job['art']:
        p = os.path.join(ROOT, p)
        if os.path.exists(p):
            d, b = os.path.split(p)
            os.rename(p, os.path.join(d, f'failed{n}_{b}'))


def log_path(name):
    p = os.path.join(ROOT, 'logs', f'task10_{name}.log')
    k = 1
    while os.path.exists(p):
        k += 1
        p = os.path.join(ROOT, 'logs', f'task10_{name}_try{k}.log')
    return p


def main():
    if os.path.exists(STATE) and '--resume' not in sys.argv:
        sys.exit('refusing to run: state.json exists (use --resume)')
    jobs = json.load(open(os.path.join(QD, 'jobs.json'), encoding='utf-8'))
    by = {j['name']: j for j in jobs}
    st = {j['name']: {'status': 'pending', 'tries': 0} for j in jobs}
    if '--resume' in sys.argv:
        st.update(json.load(open(STATE, encoding='utf-8'))['jobs'])
        for s in st.values():
            if s['status'] == 'running':
                s['status'] = 'pending'
    run, wait_until, last_start, checked = {}, {}, 0.0, 0.0
    alive = set(OLD)

    def full(p):
        return os.path.join(ROOT, p)

    def save():
        t = STATE + '.tmp'
        json.dump({'time': time.time(), 'pid': os.getpid(), 'jobs': st}, open(t, 'w', encoding='utf-8'), indent=1)
        for _ in range(20):
            try:
                os.replace(t, STATE)
                return
            except PermissionError:
                time.sleep(0.5)

    def finished_before(j):
        # output made by an old queue, or by a run before --resume
        return st[j['name']]['tries'] == 0 and os.path.exists(full(j['done']))

    def fail(j, why):
        s = st[j['name']]
        s.setdefault('errors', []).append(why)
        try:
            move_aside(j, s['tries'])
        except OSError as e:
            s['errors'].append('partial output not moved: ' + repr(e))
        s['status'] = 'pending' if s['tries'] < j['max'] else 'failed'
        say('FAILED', j['name'], f'try {s["tries"]}:', why.strip().splitlines()[-1] if why.strip() else '', '->', s['status'])
        wait_until[j['lane']] = time.time() + 60

    say('scheduler started, pid', os.getpid(), 'free RAM / commit GB: %.1f / %.1f' % memguard.free_gb())
    save()
    beat = 0.0
    while True:
        now = time.time()
        if alive and now - checked > 60:
            alive, checked = old_alive(), now
        for n, (p, f, lp) in list(run.items()):
            rc = p.poll()
            if rc is None:
                continue
            f.close()
            del run[n]
            j, s = by[n], st[n]
            s['end'] = now
            if rc == 0 and os.path.exists(full(j['done'])):
                s['status'] = 'done'
                say('done', n, f'({now - s["start"]:.0f} s)')
            else:
                with open(lp, encoding='utf-8', errors='replace') as g:
                    fail(j, f'exit code {rc}; end of log:\n' + g.read()[-1500:])
            save()
        # jobs whose needs failed, or that are too late
        for j in jobs:
            s = st[j['name']]
            if s['status'] != 'pending':
                continue
            bad = [d for d in j['deps'] if st[d]['status'] in ('failed', 'skipped')]
            # a job of step 8 or an optional one that missed its latest start
            late = 'latest' in j and datetime.now() > datetime.strptime(j['latest'], '%Y-%m-%d %H:%M')
            if bad and not j.get('exclusive'):
                s.update(status='skipped', errors=s.get('errors', []) + [f'needs {bad}'])
                say('skipped', j['name'], 'needs', bad)
            elif late and not finished_before(j):
                s.update(status='skipped', errors=s.get('errors', []) + ['not started before ' + j['latest']])
                say('skipped', j['name'], 'too late')
        main_over = all(st[j['name']]['status'] in END for j in jobs if not j.get('last'))
        cpu_over = all(st[j['name']]['status'] in END for j in jobs if j['lane'] != 'gpu' and not j.get('last'))
        ex = [j for j in jobs if j.get('exclusive') and st[j['name']]['status'] == 'pending'
              and all(st[d]['status'] in END for d in j['deps']) and (cpu_over or datetime.now() >= EXCLUSIVE_FROM)
              and not alive]
        ex_running = any(by[n].get('exclusive') for n in run)
        for lane in OLD:
            if lane in alive or ex_running or any(by[n]['lane'] == lane for n in run):
                continue
            if ex:
                # hold every lane until nothing runs, then start the exclusive job
                if run or lane != 'gpu':
                    continue
                cand = ex
            else:
                cand = [j for j in jobs if j['lane'] == lane and st[j['name']]['status'] == 'pending' and not j.get('exclusive')
                        and all(st[d]['status'] == 'done' for d in j['deps']) and (main_over or not j.get('last'))]
            for j in cand:
                s = st[j['name']]
                if finished_before(j):
                    s['status'] = 'done'
                    say('already finished', j['name'])
                    save()
                    continue
                if any(os.path.exists(full(p)) for p in j['art']) and s['tries'] == 0:
                    # an old queue started it and did not finish it: that was the first try
                    s['tries'] = 1
                    fail(j, 'unfinished output of an earlier run')
                    save()
                    if s['status'] in END:
                        continue
                if now < wait_until.get(lane, 0) or now - last_start < 120 and 'make_targets' not in j['cmd']:
                    break
                if not memguard.ok():
                    say('memory guard: free RAM %.1f GB, free commit %.1f GB;' % memguard.free_gb(), lane, 'lane waits 5 minutes before',
                        j['name'])
                    wait_until[lane] = now + memguard.WAIT_S
                    break
                try:
                    cmd = shlex.split(j['cmd'])
                    lp = log_path(j['name'])
                    f = open(lp, 'w', encoding='utf-8')
                    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
                    p = subprocess.Popen([PY] + cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL)
                except OSError as e:
                    s['tries'] += 1
                    fail(j, 'could not start: ' + repr(e))
                    break
                s['tries'] += 1
                s.update(status='running', start=now, log=os.path.basename(lp))
                run[j['name']] = (p, f, lp)
                last_start = now
                say('start', j['name'], f'try {s["tries"]}', 'free RAM / commit GB: %.1f / %.1f' % memguard.free_gb())
                save()
                break
        if not run and all(s['status'] in END for s in st.values()):
            break
        if now - beat > 60:
            save()
            beat = now
        time.sleep(10)
    save()
    with open(os.path.join(QD, 'ALL_DONE'), 'w', encoding='utf-8') as f:
        f.write(datetime.now().isoformat())
    say('all jobs ended:', {k: sum(s['status'] == k for s in st.values()) for k in END})


if __name__ == '__main__':
    main()
