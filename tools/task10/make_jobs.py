# -*- coding: utf-8 -*-
# Task 10: job list of the guarded scheduler, from the old queue files (*_queue_before_guard.txt) and the step-6 chain.
# Output: data\review\queue\jobs.json. Each job: name, step, lane, cmd, done (file that shows it finished), art (its outputs).
import json
import os
import re
import shlex
import sys

ROOT = r'D:\BitcoinAML_SGNN'
OUT = os.path.join(ROOT, 'data', 'review', 'queue', 'jobs.json')
if os.path.exists(OUT):
    sys.exit('refusing to run: jobs.json exists')


def outputs(cmd):
    a = shlex.split(cmd)
    s, a = os.path.basename(a[0]), a[1:]
    A, E, T, G = 'data/review/attacks/', 'data/review/eval/', 'data/review/targets/', 'data/review/sage/'
    if s == 'run_attacks.py':
        return A + a[0] + '/comps.npz', [A + a[0]]
    if s in ('run_greedy.py', 'run_unconstrained.py'):
        return A + a[0] + '/rows.npz', [A + a[0]]
    if s == 'run_s4.py':
        sh = a[1].split(',')
        z = E + f'{a[0]}_{"-".join(sh)}_scores.npz'
        return z, [z] + [A + f'{a[0]}_{m}_K10' for m in sh]
    if s == 'train_v2.py':
        n = 'data/review/models/' + {'addr': 'V2A', 'fs': 'V2FS'}[a[0]] + f'_r{a[1]}'
        return n + '_info.json', [n + '_info.json', n + '.json']
    if s == 'thresholds.py':
        return E + f'base_scores_{a[0]}.npz', [E + f'base_scores_{a[0]}.npz', E + f'thresholds_{a[0]}.csv']
    if s == 'make_targets.py':
        return T + a[-1], [T + a[-1]]
    if s == 'sage_train.py':
        return G + a[0] + '/info.json', [G + a[0]]
    if s == 'sage_aug_build.py':
        return G + a[2] + '/counts.csv', [G + a[2]]
    if s == 'analyse.py':
        return E + f'step{a[0]}.csv', [E + f'step{a[0]}.csv']
    if s == 'verify_replay.py':
        p = f'data/review/replay_check/{a[0]}.csv'
        return p, [p]
    raise ValueError(cmd)


jobs = []


def add(lane, name, cmd, **kw):
    d, art = outputs(cmd)
    step = re.match(r'step(\d+[ab]?)_', name).group(1)
    jobs.append({'name': name, 'step': step, 'lane': lane, 'cmd': cmd, 'done': d, 'art': art, 'deps': [], 'max': 2, **kw})


q = {x: [y.strip().split('|', 1) for y in open(os.path.join(ROOT, 'tools', 'task10', x + '_queue_before_guard.txt'),
                                              encoding='utf-8') if '|' in y] for x in ('cpu', 'gpu', 'misc')}
for d in ('D2', 'D0'):
    add('gpu', f'step6_{d}_rse_clean', f'tools/task10/run_attacks.py {d}_rse_clean_S2_K10 rse:RSE_clean S2 '
        f'data/robust/targets/s_RSE_clean.csv 10 4 --floor auto --donor {d}')
for lane in ('gpu', 'cpu', 'misc'):
    for n, c in q[lane]:
        kw = {}
        if n == 'step6_D2_rse_main':
            # crashed once already: this is its one retry; alone; after the decision-only runs
            kw = {'exclusive': True, 'deps': ['step5_s4_gpu'], 'max': 1}
        if '_t4_' in n:
            kw['latest'] = '2026-12-08 07:30'
        if re.search(r'step9b_(g\d|self|sage_self)', n):
            kw['latest'] = '2026-12-08 05:00'
            kw['optional'] = True
        add(lane, n, c, **kw)
names = {j['name']: j for j in jobs}
# the models, thresholds and targets that a job needs: any job whose output is named in the command, or whose model is used
for j in jobs:
    for k in jobs:
        if k is j or k['lane'] == 'gpu':
            continue
        d = k['done']
        hit = d.startswith('data/review/targets/') and d in j['cmd']
        m = re.match(r'data/review/models/(\w+)_info', d)
        hit |= bool(m) and m.group(1) + '.json' in j['cmd']
        m = re.match(r'data/review/sage/(\w+)/info', d)
        hit |= bool(m) and 'sagef:' + m.group(1) in j['cmd']
        if hit and k['name'] not in j['deps']:
            j['deps'].append(k['name'])


def dep(a, *b):
    names[a]['deps'] += [x for x in b if x not in names[a]['deps']]


dep('step7_train_r1', 'step7_a1_fit')
dep('step7_train_r2', 'step7_a2_fit')
dep('step9a_train_r1', 'step9a_u1_fit')
dep('step9a_train_r2', 'step9a_u2_fit')
dep('step9a_targets', 'step9a_thr')
dep('step9b_targets', 'step9b_thr')
dep('step9b_targets1', 'step9b_thr')
dep('step9b_g1_aug', 'step9b_g1_fit')
dep('step9b_g1_train', 'step9b_g1_aug')
dep('step9b_g2_aug', 'step9b_g1_fit', 'step9b_g2_fit')
dep('step9b_g2_train', 'step9b_g2_aug')
dep('step9b_self_targets', 'step9b_self_thr')
for k in '56789':
    add('cpu', f'step{k}_analyse', f'tools/task10/analyse.py {k}', last=True)
add('gpu', 'step10_replay_succ', 'tools/task10/verify_replay.py full_success 5 @succ 1', last=True)
add('gpu', 'step10_replay_any', 'tools/task10/verify_replay.py full_any 3 @any 2', last=True)
assert len({j['name'] for j in jobs}) == len(jobs)
json.dump(jobs, open(OUT, 'w', encoding='utf-8'), indent=1)
for j in jobs:
    print(j['lane'], j['name'], j['deps'], {k: j[k] for k in ('exclusive', 'latest', 'last') if k in j})
