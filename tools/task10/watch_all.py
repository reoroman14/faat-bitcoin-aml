# -*- coding: utf-8 -*-
# Task 10: lightweight watcher. Every 10 minutes it checks (files only, standard library only) which result files of steps 5-10
# exist and appends the progress to logs\task10_watch.log. It starts and stops nothing. It ends when every job has ended
# (data\review\queue\ALL_DONE), or when the scheduler has not written its state for 30 minutes.
import json
import os
import time

ROOT = r'D:\BitcoinAML_SGNN'
QD = os.path.join(ROOT, 'data', 'review', 'queue')
LOG = os.path.join(ROOT, 'logs', 'task10_watch.log')


def main():
    while True:
        jobs = json.load(open(os.path.join(QD, 'jobs.json'), encoding='utf-8'))
        try:
            s = json.load(open(os.path.join(QD, 'state.json'), encoding='utf-8'))
        except (OSError, ValueError):
            time.sleep(5)
            continue
        st, age = s['jobs'], time.time() - s['time']
        line = []
        for k in ('5', '6', '7', '8', '9a', '9b', '9', '10'):
            x = [j for j in jobs if j['step'] == k]
            n = sum(os.path.exists(os.path.join(ROOT, j['done'])) and st[j['name']]['status'] != 'running' for j in x)
            over = all(st[j['name']]['status'] in ('done', 'failed', 'skipped') for j in x)
            line.append(f'step {k}: {n}/{len(x)}' + (' ended' if over else ''))
        bad = [n for n, v in st.items() if v['status'] in ('failed', 'skipped')]
        msg = (time.strftime('%Y-%m-%d %H:%M:%S ') + '; '.join(line) + ' | running ' +
               (', '.join(n for n, v in st.items() if v['status'] == 'running') or '-') + (f' | failed/skipped {bad}' if bad else ''))
        end = ''
        if os.path.exists(os.path.join(QD, 'ALL_DONE')):
            end = 'ALL DONE'
        elif age > 1800:
            end = f'SCHEDULER SILENT for {age / 60:.0f} minutes'
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(msg + '\n' + (end + '\n' if end else ''))
        if end:
            print(msg, end, sep='\n', flush=True)
            return
        time.sleep(600)


if __name__ == '__main__':
    main()
