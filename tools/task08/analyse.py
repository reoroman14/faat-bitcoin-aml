# -*- coding: utf-8 -*-
# Task 8, steps 2 and 3: attack tables (own threshold) and the equal false-positive table and figures.
# Inputs: data\robust\attacks\<short>_<S>_K<K>\attacks.csv (runs of tools\task08\run_attacks.py on the 500-row
# sample targets data\robust\targets\s_<model>.csv), data\robust\eval\thresholds.csv and base_scores.npz.
# Definitions:
#   - a row is flagged at threshold t iff its clean score >= t (base scores); it is evaded at t iff the lowest max
#     score the attack reached is < t (score-minimising runs: one run gives every threshold);
#   - "best" = for every row the lowest of the S1, S2 and S3 results (the attacker runs all three and keeps the best);
#   - attack success at t = evaded / flagged among the sampled rows flagged at t;
#   - recall before = flagged illicit test rows / illicit test rows (full P2 test); recall after = (flagged -
#     estimated evaded) / illicit rows, with the evaded count estimated per step as (success rate of the step's sampled
#     flagged rows) x (flagged rows of the step) (tasks 6/7; a step without sampled flagged rows takes the overall
#     rate); recall_after_sample = the same on the 500 sampled rows only, without extrapolation;
#   - fee, new transactions and new addresses are means/medians over successful attacks (tasks 5-7).
# Outputs (data\robust\eval\): attack_table.csv, lowest_score.csv, op_usage.csv, eqfpr_table.csv; reports\
# task_08_summary.csv; reports\task_08_eqfpr_K10.png, task_08_eqfpr_K5.png, task_08_lowest_score_K10.png.
# Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import ATTACKS, EVAL, FPR_LEVELS, MODEL_SPECS, REPORTS, SHORT, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GROUPS = {'all': (35, 49), 'steps_35_42': (35, 42), 'steps_43_49': (43, 49)}
PLAN = {10: list(MODEL_SPECS), 5: ['RSE main', 'V2_r2 alone', 'SGNN', 'CS-XGB']}
# runs on the 250-row stratified sub-sample (none in the end: the floor stop made the full sample affordable)
SUB_RUNS = set()


def sample_size(label, K):
    from robust.common import TARGETS
    f = 'sub250.csv' if (label, K) in SUB_RUNS else 'sample.csv'
    return len(pd.read_csv(os.path.join(TARGETS, f)))
LEVEL_LABEL = {'own': 'own threshold', 'fpr0.005': 'val FPR 0.5%', 'fpr0.01': 'val FPR 1%', 'fpr0.02': 'val FPR 2%'}


def load_runs():
    # one frame per (model, K): rows of the sampled targets with score_clean, step and score_min per strategy
    out = {}
    for K, models in PLAN.items():
        for label in models:
            parts = []
            for S in ('S1', 'S2', 'S3'):
                d = os.path.join(ATTACKS, f'{SHORT[label]}_{S}_K{K}')
                if not os.path.exists(os.path.join(d, 'attacks.csv')):
                    continue
                a = pd.read_csv(os.path.join(d, 'attacks.csv'))
                a['strategy'] = S
                parts.append(a)
            if parts:
                out[(label, K)] = pd.concat(parts, ignore_index=True)
    return out


def flagged_by_step(score, step, y, t):
    ill = y == 1
    return (pd.Series((score >= t)[ill]).groupby(step[ill]).sum(),
            pd.Series(np.ones(ill.sum())).groupby(step[ill]).sum())


def recall_after(rows, fl, il, t, lo, hi):
    # rows: per sampled target row: step, score_clean, smin (lowest max score of the strategy)
    r = rows[(rows.step >= lo) & (rows.step <= hi) & (rows.score_clean >= t)]
    f = fl[(fl.index >= lo) & (fl.index <= hi)]
    i = il[(il.index >= lo) & (il.index <= hi)]
    ev = r.smin < t
    overall = float(ev.mean()) if len(r) else 0.0
    rate = ev.groupby(r.step).mean().reindex(f.index).fillna(overall)
    evaded = float((rate * f).sum())
    return f.sum() / i.sum(), (f.sum() - evaded) / i.sum(), (float(ev.mean()) if len(r) else np.nan), len(r)


def per_row(att):
    # one row per target: score_clean and the lowest max score of each strategy and of the best
    piv = att.pivot_table(index=['step', 'address'], columns='strategy', values='score_min', aggfunc='first')
    base = att.groupby(['step', 'address']).agg(score_clean=('score_clean', 'first'),
                                                score_initial=('score_initial', 'first'),
                                                flag_own=('flag_own', 'first'))
    out = base.join(piv).reset_index()
    out['best'] = out[[c for c in ('S1', 'S2', 'S3') if c in out]].min(axis=1)
    return out


def main():
    outs = [os.path.join(EVAL, f) for f in ('attack_table.csv', 'lowest_score.csv', 'op_usage.csv',
                                            'eqfpr_table.csv')]
    outs += [os.path.join(REPORTS, f) for f in ('task_08_summary.csv', 'task_08_eqfpr_K10.png',
                                                'task_08_eqfpr_K5.png', 'task_08_lowest_score_K10.png')]
    refuse_if_exists(*outs)
    th = pd.read_csv(os.path.join(EVAL, 'thresholds.csv'))
    z = np.load(os.path.join(EVAL, 'base_scores.npz'), allow_pickle=True)
    test = z['split'] == 'test'
    y, step = z['y'][test].astype(int), z['step'][test].astype(int)
    runs = load_runs()
    tab, low, ops, eq = [], [], [], []
    for (label, K), att in runs.items():
        sc = z[SHORT[label]][test]
        thr_own = float(th[(th.model == label) & (th.level == 'own')].threshold.iloc[0])
        pr = per_row(att)
        nsamp = sample_size(label, K)
        strategies = [c for c in ('S1', 'S2', 'S3') if c in pr] + ['best']
        # ---------------------------------------------------------------- step 2 tables (own threshold)
        fl, il = flagged_by_step(sc, step, y, thr_own)
        for S in strategies:
            a = att[(att.strategy == S) & att.flag_own] if S != 'best' else None
            rows = pr[['step', 'score_clean']].assign(smin=pr[S])
            for g, (lo, hi) in GROUPS.items():
                rb, ra, succ, n = recall_after(rows, fl, il, thr_own, lo, hi)
                rec = {'model': label, 'K': K, 'strategy': S, 'group': g, 'threshold': thr_own,
                       'attacked_rows': n, 'attack_success': succ, 'recall_before': rb, 'recall_after': ra}
                if a is not None:
                    s = a[(a.step >= lo) & (a.step <= hi)]
                    ok = s[s.success]
                    fee = ok.extra_fee_sat / 1e8
                    rec.update({'n_success': len(ok),
                                'mean_fee_BTC': float(fee.mean()) if len(ok) else np.nan,
                                'median_fee_BTC': float(fee.median()) if len(ok) else np.nan,
                                'mean_new_txs': float(ok.n_new_tx.mean()) if len(ok) else np.nan,
                                'median_new_txs': float(ok.n_new_tx.median()) if len(ok) else np.nan,
                                'mean_new_addr': float(ok.new_addresses.map(lambda v: len(json.loads(v))).mean())
                                if len(ok) else np.nan,
                                'median_new_addr': float(ok.new_addresses.map(lambda v: len(json.loads(v))).median())
                                if len(ok) else np.nan,
                                'mean_ops_applied': float(s.iterations.mean()),
                                'mean_queries': float(s.queries.mean()), 'mean_seconds': float(s.seconds.mean())})
                    if g == 'all':
                        used = ok.ops.map(lambda v: {o['op'] for o in json.loads(v)})
                        allused = s.ops.map(lambda v: {o['op'] for o in json.loads(v)})
                        o = {'model': label, 'K': K, 'strategy': S, 'n_success': len(ok)}
                        for op in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6'):
                            o[op] = float(used.map(lambda x: op in x).mean()) if len(ok) else np.nan
                            o[op + '_all_attacks'] = float(allused.map(lambda x: op in x).mean())
                        ops.append(o)
                tab.append(rec)
                # lowest-score distribution over the rows flagged at the own threshold
                r = pr[(pr.step >= lo) & (pr.step <= hi) & (pr.score_clean >= thr_own)]
                v = r[S].values
                q = np.quantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]) if len(v) else [np.nan] * 7
                low.append({'model': label, 'K': K, 'strategy': S, 'group': g, 'rows': len(v),
                            'threshold': thr_own, 'min': q[0], 'p10': q[1], 'p25': q[2], 'median': q[3],
                            'p75': q[4], 'p90': q[5], 'max': q[6],
                            'median_drop': float(np.median(r.score_clean.values - v)) if len(v) else np.nan,
                            'share_below_half_threshold': float((v < thr_own / 2).mean()) if len(v) else np.nan})
        # ---------------------------------------------------------------- step 3 table (equal FPR, all levels)
        for level in ['own'] + [f'fpr{x:g}' for x in FPR_LEVELS]:
            t = float(th[(th.model == label) & (th.level == level)].threshold.iloc[0])
            pred = sc >= t
            tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
            fn = int((~pred & (y == 1)).sum())
            p = tp / max(tp + fp, 1)
            rcl = tp / max(tp + fn, 1)
            fl_t, il_t = flagged_by_step(sc, step, y, t)
            rec = {'model': label, 'K': K, 'level': level, 'threshold': t,
                   'val_FPR': float(th[(th.model == label) & (th.level == level)].val_FPR.iloc[0]),
                   'test_FPR': fp / int((y == 0).sum()), 'clean_precision': p, 'clean_recall': rcl,
                   'clean_F1': 2 * p * rcl / max(p + rcl, 1e-12)}
            for S in strategies:
                rows = pr[['step', 'score_clean']].assign(smin=pr[S])
                _, ra, succ, n = recall_after(rows, fl_t, il_t, t, 35, 49)
                rec[f'recall_after_{S}'] = ra
                rec[f'success_{S}'] = succ
                rec[f'recall_after_{S}_sample'] = float(((pr.score_clean >= t) & (pr[S] >= t)).sum()) / nsamp
            rec['attacked_rows_flagged_at_t'] = n
            rec['sample_rows'] = nsamp
            eq.append(rec)
    tab, low, ops, eq = pd.DataFrame(tab), pd.DataFrame(low), pd.DataFrame(ops), pd.DataFrame(eq)
    tab.to_csv(outs[0], index=False)
    low.to_csv(outs[1], index=False)
    ops.to_csv(outs[2], index=False)
    eq.to_csv(outs[3], index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(tab[tab.group == 'all'][['model', 'K', 'strategy', 'attacked_rows', 'attack_success', 'recall_before',
                                   'recall_after', 'mean_fee_BTC', 'mean_new_txs', 'mean_new_addr']].to_string(
        index=False))
    # ------------------------------------------------------------------ summary csv (K = 10, FPR levels)
    e10 = eq[(eq.K == 10) & (eq.level != 'own')]
    summ = pd.DataFrame({'model': e10.model, 'fp_level_validation': e10.level.map(LEVEL_LABEL),
                         'threshold': e10.threshold, 'clean_precision': e10.clean_precision,
                         'clean_recall': e10.clean_recall, 'clean_F1': e10.clean_F1, 'test_FPR': e10.test_FPR,
                         'recall_after_S1_K10': e10.recall_after_S1, 'recall_after_S2_K10': e10.recall_after_S2,
                         'recall_after_S3_K10': e10.recall_after_S3,
                         'recall_after_best_of_S1_S3_K10': e10.recall_after_best})
    summ.to_csv(outs[4], index=False)
    print(summ.to_string(index=False))
    figures(eq, outs[5], outs[6])
    lowest_figure(runs, th, outs[7])


# ---------------------------------------------------------------------------------------------- figures
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
HI = '#257de0'
CTX = '#c8c8c8'


def figures(eq, f10, f5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for K, path in ((10, f10), (5, f5)):
        e = eq[(eq.K == K) & (eq.level != 'own')]
        models = [m for m in MODEL_SPECS if m in set(e.model)]
        ncol = 4 if len(models) > 4 else len(models)
        nrow = int(np.ceil(len(models) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.3 * nrow + 0.6), squeeze=False, sharex=True,
                                 sharey=True)
        for k, ax in enumerate(axes.flat):
            if k >= len(models):
                ax.axis('off')
                continue
            m = models[k]
            ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
            for other in models:
                if other == m:
                    continue
                o = e[e.model == other]
                ax.plot(o.clean_recall, o.recall_after_best, color=CTX, lw=1, marker='o', ms=4, zorder=1)
            d = e[e.model == m].sort_values('clean_recall')
            ax.plot(d.clean_recall, d.recall_after_best, color=HI, lw=2, marker='o', ms=8, mec=SURF, mew=2,
                    zorder=3)
            for r in d.itertuples():
                ax.annotate(r.level.replace('fpr', '').replace('0.005', '0.5%').replace('0.01', '1%')
                            .replace('0.02', '2%'), (r.clean_recall, r.recall_after_best), xytext=(6, -3),
                            textcoords='offset points', fontsize=8, color=INK2)
            ax.set_title(m, fontsize=10, color=INK, loc='left')
            ax.set_xlim(0.4, 0.7)
            ax.set_ylim(-0.02, 0.7)
            ax.grid(color=GRID, lw=0.6)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            for s in ('left', 'bottom'):
                ax.spines[s].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
        for ax in axes[-1]:
            ax.set_xlabel('clean test recall', fontsize=9, color=INK2)
        for ax in axes[:, 0]:
            ax.set_ylabel('recall after strongest attack', fontsize=9, color=INK2)
        fig.suptitle(f'Clean recall vs recall after the strongest attack (best of S1/S2/S3), K={K}, at validation '
                     f'licit FPR 0.5% / 1% / 2%\nhighlighted: the panel\'s model; grey: the other models; '
                     f'diagonal: no loss', fontsize=10, color=INK, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(path, dpi=150, facecolor=SURF)
        plt.close(fig)


def lowest_figure(runs, th, path):
    # distribution of (lowest max score - own threshold) at K = 10, one panel per strategy, one line per model
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = [m for m in MODEL_SPECS if (m, 10) in runs]
    fig, axes = plt.subplots(len(models), 1, figsize=(8, 1.1 * len(models) + 1), sharex=True)
    for ax, m in zip(axes, models):
        att = runs[(m, 10)]
        thr = float(th[(th.model == m) & (th.level == 'own')].threshold.iloc[0])
        for j, (S, col) in enumerate((('S1', '#257de0'), ('S2', '#f47230'), ('S3', '#00b894'))):
            v = att[(att.strategy == S) & att.flag_own].score_min.values - thr
            if len(v):
                ax.scatter(v, np.full(len(v), j) + np.random.RandomState(1).uniform(-0.25, 0.25, len(v)), s=6,
                           color=col, alpha=0.5, lw=0, label=S)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['S1', 'S2', 'S3'], fontsize=7, color=INK2)
        ax.set_ylabel(m, rotation=0, ha='right', va='center', fontsize=9, color=INK)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(axis='x', color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[-1].set_xlabel('lowest max score reached minus the model\'s own threshold (left of 0 = evaded)', fontsize=9,
                        color=INK2)
    fig.suptitle('K=10: lowest max score per attacked row (rows flagged at the own threshold)', fontsize=10,
                 color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


if __name__ == '__main__':
    main()
