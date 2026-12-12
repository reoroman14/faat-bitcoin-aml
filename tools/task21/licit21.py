# -*- coding: utf-8 -*-
# Task 21: changes of licit addresses. The worker functions of tools\task20\licit20.py are imported unchanged (draw_one, rebuild_one,
# pool_run, save, check_x0; small workers that read the starting states from the task-20 store data\v20\store, read only).
#   python licit21.py val_sample
#       part B: 2,000 licit validation addresses (steps 31-34) that none of CS-XGBoost, V2-FAAT, V2-FAAT-solo (seed 1), V2-FAAT-bal (seed 1)
#       and the nine task-21 builds flags at its 2% validation-FPR threshold, stratified by step (src\rse\rows.stratified, seed 1).
#       Output: data\v21\val_sample.csv
#   python licit21.py val_draws <workers> [--rows n]
#       three changes per validation address with the task-19 generator (tools\task19\p3.draw: task-5 grid, D1 donors, task-5 checker,
#       fee reserve B), seeds 21, 22, 23 (RandomState([seed, step, crc32(address), 19]), as task 19). Validation data only.
#       Output: data\v21\val_draws\ (draws.csv, rows.npz)
#   python licit21.py rebuild_p3 <t19|heldout> <workers> [--rows n]
#       part D: the task-20 P3 changes (data\v20\p3_draws: task-19 generator, seeds 1-3; data\v20\p3_heldout: held-out values, seeds 11-13;
#       1,999 addresses of data\v20\p3_sample.csv) rebuilt from their saved operations (tools\task14\ops14.apply_op), checker rerun, rows
#       compared with the saved rows. Output: data\v21\p3_<t19|heldout>_rebuilt\ (draws.csv, rows.npz)
# Refuses to overwrite.
import os
import sys

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from t21 import ROOT, SEEDS, V20, V21, key_of, refuse_if_exists  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task14'))
sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
import licit20 as L20  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VAL_SEEDS = (21, 22, 23)


def val_sample():
    out = os.path.join(V21, 'val_sample.csv')
    refuse_if_exists(out)
    from ev21 import base, model_scores
    from rse.rows import stratified
    from t21 import thresholds
    c = base()
    lic = (c['step'] >= 31) & (c['step'] <= 34) & (c['y'] == 0)
    keys = ['csxgb', 'v2r2', key_of('solo', 2, 1), key_of('bal', 2, 1)] + [key_of(v, 2, s) for v in ('r010', 'r025', 'r050') for s in SEEDS]
    flag = {k: model_scores(k) >= thresholds(k)['fpr0.02'] for k in keys}
    pool = lic & ~np.any(list(flag.values()), axis=0)
    df = pd.DataFrame({'step': c['step'][pool].astype('int64'), 'address': c['address'][pool], 'tree_index': c['tree_index'][pool]})
    s = stratified(df, 2000, 1).reset_index(drop=True)
    s.to_csv(out, index=False)
    print(f'licit validation rows {int(lic.sum())}; flagged at 2% by at least one of {len(keys)} models {int((lic & ~pool).sum())}; pool '
          f'{int(pool.sum())}; sample {len(s)}; per step {s.step.value_counts().sort_index().to_dict()}; pool per step '
          f'{df.step.value_counts().sort_index().to_dict()}')


def val_draws(workers, nrows=0):
    out = os.path.join(V21, 'val_draws' if not nrows else 'pilot_val_draws')
    refuse_if_exists(out)
    s = pd.read_csv(os.path.join(V21, 'val_sample.csv'))
    assert s.step.between(31, 34).all()
    if nrows:
        s = s.iloc[np.sort(np.random.RandomState(1).choice(len(s), nrows, replace=False))]
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'seeds': VAL_SEEDS, 'gen': 't19'}
            for r in s.itertuples()]
    res, sec, mem = L20.pool_run(L20.draw_one, recs, workers, 'validation licit changes (task-19 generator, seeds 21-23)')
    d, X, X0 = L20.save(res, out)
    print(f'done in {sec:.0f} s; {len(d)} draws; no feasible sequence {int((~d.feasible).sum())}; mean tries {d.tries.mean():.2f}; '
          f'largest |unchanged row - base row| {L20.check_x0(d, X0):.2e}; {mem.txt()}', flush=True)


def rebuild_p3(changes, workers, nrows=0):
    out = os.path.join(V21, f'p3_{changes}_rebuilt' if not nrows else f'pilot_p3_{changes}_rebuilt')
    refuse_if_exists(out)
    src = os.path.join(V20, 'p3_draws' if changes == 't19' else 'p3_heldout')
    d = pd.read_csv(os.path.join(src, 'draws.csv'))
    z = np.load(os.path.join(src, 'rows.npz'))
    assert (z['draw_id'] == d.draw_id.values).all() and d.feasible.all()
    recs = []
    for (a, t, ti), g in d.groupby(['address', 'step', 'tree_index'], sort=False):
        recs.append({'address': a, 'step': int(t), 'tree_index': int(ti),
                     'draws': [(int(r.draw_id), r.ops, int(r.n_new_tx), int(r.extra_fee_sat)) for r in g.itertuples()]})
    if nrows:
        recs = recs[:nrows]
    res, sec, mem = L20.pool_run(L20.rebuild_one, recs, workers, f'rebuild of the task-20 P3 changes ({changes})')
    res.sort(key=lambda r: r['draw_id'])
    # keep the descriptive columns of the saved draws (operation types, number of operations, seed)
    s = d.set_index('draw_id')
    for r in res:
        for col in ('op_types', 'n_ops', 'seed'):
            r[col] = s.at[r['draw_id'], col]
    dd, X, X0 = L20.save(res, out)
    diff = np.abs(X - z['X'][dd.draw_id.values])
    print(f'done in {sec:.0f} s; {len(dd)} draws; rebuilt {int(dd.rebuilt.sum())}; checker violations {int(dd.checker_violations.sum())}; '
          f'new tx equal {int(dd.new_tx_equal.sum())}; fee equal {int(dd.fee_equal.sum())}; rows identical to the saved rows '
          f'{int((diff == 0).all(axis=1).sum())}; largest |rebuilt - saved| {np.nanmax(diff):.2e}; largest |unchanged row - base row| '
          f'{L20.check_x0(dd, X0):.2e}; {mem.txt()}', flush=True)
    if not nrows:
        assert dd.rebuilt.all() and (dd.checker_violations == 0).all() and (diff == 0).all()


if __name__ == '__main__':
    a = sys.argv
    n = int(a[a.index('--rows') + 1]) if '--rows' in a else 0
    if a[1] == 'val_sample':
        val_sample()
    elif a[1] == 'val_draws':
        val_draws(int(a[2]), n)
    elif a[1] == 'rebuild_p3':
        rebuild_p3(a[2], int(a[3]), n)
