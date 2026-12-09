# -*- coding: utf-8 -*-
# Task 13, part 3: replay check of saved task-13 attacks. Copy of tools\task10\verify_replay.py cut to the two XGBoost models;
# changes (reports\task_13_changes.md): the sampled attacks (below), decisions compared at the three equal-FPR levels, output.
#   1. the full modified edge table is rebuilt from the saved tables (src\attack\replay.replay);
#   2. the 237-feature rows of the attacked address and of every new attacker address are recomputed from scratch on that table and
#      compared with rows.npz (55 wallet features within 1e-9 relative, 182 means within 1e-9 absolute);
#   3. the max score is recomputed and the decisions (max score < threshold) are compared: for part 1 and the wide beam at the
#      three equal-FPR thresholds, for S4 at the threshold of the attack.
# Sample (RandomState(1), successful attacks only = below the highest of the three thresholds; S4: one of the three levels):
#   10 per part-1 run, 15 per wide-beam run, 15 per S4 run (attacks that needed more than 1,000 decisions first).
# Output: data\v14\replay_check.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
from t13 import ATTACKS, LV, MODELS, V14, all_thresholds, refuse_if_exists  # noqa: E402
from review.common import RSE_DATA  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def pick(pool, n, rng):
    return list(np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))) if len(pool) else []


def main():
    out_csv = os.path.join(V14, 'replay_check.csv')
    refuse_if_exists(out_csv)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, csv_round_trip, NEW_ORDER_BASE
    from attack.replay import load_run, replay
    from features.address_features import build_address_features
    from rse.replay_score import SavedRun
    from rse.views import load_booster
    t0 = time.time()
    th = all_thresholds()
    G = GlobalData()
    po = load_pair_order()
    pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    recs = []
    for lab, (sh, spec) in MODELS.items():
        q = th[th.spec == spec].set_index('level').threshold
        b = load_booster(os.path.join(RSE_DATA, 'models', spec.split(':')[1]), 4)
        for part, run, n in (('1', f'full_{sh}_S1', 10), ('1', f'full_{sh}_S2', 10), ('2a', f'wide_{sh}', 15), ('2b', f's4_{sh}_K10', 15)):
            tables = load_run(os.path.join(ATTACKS, run))
            a = tables['attacks']
            rng = np.random.RandomState(1)
            if part == '2b':
                ok = a[a.success & a.level.isin(LV)]
                ids = pick(ok.attack_id[ok.queries > 1000].values, n, rng)
                ids += pick(ok.attack_id[ok.queries <= 1000].values, n - len(ids), rng)
            else:
                ids = pick(a.attack_id[a.score_min < max(q[lv] for lv in LV)].values, n, rng)
            if not ids:
                print(run, 'no successful attack')
                continue
            ids = [int(x) for x in ids]
            sr = SavedRun(os.path.join(ATTACKS, run), ids)
            for aid in ids:
                mod, _, info = replay(tables, aid, G.edges)
                x0, t = info['address'], int(info['step'])
                targets = [x0] + json.loads(info['new_addresses'])
                dl = sr.donor_list.get(aid, {})
                W = build_address_features(mod, cutoff=t, addresses=targets).values
                mt = mod[mod['time_step'] == t]
                M = []
                for x in targets:
                    txs = pd.unique(mt.loc[mt['address'] == x, 'txId'])
                    key = sorted(txs, key=lambda tx: pair_order.get((x, int(tx)), NEW_ORDER_BASE + int(tx)) if x == x0
                                 else NEW_ORDER_BASE + int(tx))
                    vecs = [G.tx_X[G.tx_pos[np.asarray(dl[int(tx)], dtype=np.int64)].values].mean(axis=0)
                            if int(tx) in dl else G.tx_X[G.tx_pos[int(tx)]] for tx in key]
                    M.append(np.vstack(vecs).mean(axis=0))
                R = np.hstack([W, csv_round_trip(np.vstack(M))])
                saved = sr.attacker_rows(aid)
                ok55 = np.allclose(R[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12)
                ok182 = np.allclose(R[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
                s = float(b.inplace_predict(R).astype(np.float64).max())
                lv = [info['level']] if part == '2b' else list(LV)
                dec_s = [float(info['score_min']) < q[x] for x in lv]
                dec_r = [s < q[x] for x in lv]
                if part == '2b':
                    assert dec_s[0] == bool(info['success'])
                recs.append({'part': part, 'run': run, 'attack_id': aid, 'model': lab, 'step': t, 'address': x0, 'levels': ' '.join(lv),
                             'queries': int(info['queries']), 'n_rows': len(R), 'rows_equal': bool(ok55 and ok182),
                             'max_abs_row_diff': float(np.abs(R - saved).max()), 'evades_saved': ' '.join(map(str, dec_s)),
                             'evades_replay': ' '.join(map(str, dec_r)), 'decisions_equal': dec_s == dec_r,
                             'score_max_saved': float(info['score_min']), 'score_max_replay': s,
                             'score_abs_diff': abs(float(info['score_min']) - s)})
            d = pd.DataFrame([x for x in recs if x['run'] == run])
            print(f'{run}: {len(d)} attacks, {d.n_rows.sum()} rows; rows differing {int((~d.rows_equal).sum())}; decisions differing '
                  f'{int((~d.decisions_equal).sum())}; max |score diff| {d.score_abs_diff.max():.2e} ({time.time() - t0:.0f} s)', flush=True)
    d = pd.DataFrame(recs)
    d['result'] = np.where(d.rows_equal & d.decisions_equal, 'PASS', 'FAIL')
    d.to_csv(out_csv, index=False)
    n = d.groupby('part').size()
    enough = len(d) >= 40 and n.get('2a', 0) >= 10 and n.get('2b', 0) >= 10
    print(f'REPLAY CHECK: {len(d)} attacks ({n.to_dict()}; more than 1,000 decisions: {int((d.queries[d.part == "2b"] > 1000).sum())}), '
          f'{d.n_rows.sum()} rows: {"PASS" if (d.result == "PASS").all() and enough else "FAIL"}')


if __name__ == '__main__':
    main()
