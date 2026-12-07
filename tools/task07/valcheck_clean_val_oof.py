# Task 7: validation-only check (no test rows): 5-fold grouped OOF metrics on the CLEAN validation rows (steps 31-34)
# for the meta-learner fitted as in build_round.py (clean RSE, round 1, round 2), to see the clean cost of the
# augmentation before any test evaluation. Output: printed (logs\task07_valcheck_clean_val_oof.log).
import os, sys
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src'); sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task07')
import numpy as np, pandas as pd, joblib
from rse.rows import base
from rse.views import meta_frame, fit_meta, FEATS_ALL, load_booster
from build_round import load_final_rows
c = base(); pca = joblib.load(r'D:\BitcoinAML_SGNN\data\rse\models\pca.joblib')
val = c['split'] == 'val'; yv = c['y'][val].astype(int)
for name, v2f, runs in (('clean', 'V2_r0.json', []), ('r1', 'V2_r1.json', ['r1_v2_val', 'r1_rse_val']), ('r2', 'V2_r2.json', ['r1_v2_val', 'r1_rse_val', 'r2_v2_val', 'r2_rse_val'])):
    b = load_booster(os.path.join(r'D:\BitcoinAML_SGNN\data\rse\models', v2f), 16)
    F0 = meta_frame(c['sgnn_prob'][val], c['emb'][val], pca, b.inplace_predict(c['X'][val]), c['v3_max'][val], c['v3_mean'][val])
    Fs, ys, gs = [F0], [yv], [c['address'][val]]
    for r in runs:
        f = load_final_rows(r)
        Fs.append(meta_frame(f['sgnn_prob'], f['emb'], pca, b.inplace_predict(f['X']), f['v3'][:, 0], f['v3'][:, 1]))
        ys.append(np.ones(len(f['X']), int)); gs.append(f['group'])
    F = pd.concat(Fs, ignore_index=True); y = np.concatenate(ys); g = np.concatenate(gs)
    m, thr, oof, f1 = fit_meta(F[FEATS_ALL].values, y, g, 'lr')
    o = oof[:len(yv)]; p = o >= thr
    tp = (p & (yv == 1)).sum(); fp = (p & (yv == 0)).sum(); fn = (~p & (yv == 1)).sum()
    print(f'{name}: thr {thr:.3f}; clean-val OOF precision {tp/(tp+fp):.4f} recall {tp/(tp+fn):.4f} F1 {2*tp/(2*tp+fp+fn):.4f} FPR {fp/(yv==0).sum():.5f}')
