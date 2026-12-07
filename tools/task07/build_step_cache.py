# -*- coding: utf-8 -*-
# Task 7, setup: per-step float cache of SGNN's step inputs, so that several attack processes can load single steps
# without decoding the 2 GB ragged causal-feature archive (an object array of Python floats) in every process.
# For every step t = 1..49 it saves data\rse\cache\sgnn_steps\step_<t>.npz with exactly the arrays of
# src\attack2\sgnn_rescore.StepBase(t) (imported, unchanged): addr, Xaddr (237 raw), y, txid, Xtx (182 raw),
# in_tx, in_addr, in_val, out_tx, out_addr, hyper_w. Each saved file is reloaded and compared with StepBase
# array by array (must be identical). Refuses to run if the cache folder exists.
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import STEP_CACHE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402

KEYS = ['addr', 'Xaddr', 'y', 'txid', 'Xtx', 'in_tx', 'in_addr', 'in_val', 'out_tx', 'out_addr', 'hyper_w']


def main():
    refuse_if_exists(STEP_CACHE)
    from attack2.sgnn_rescore import StepBase
    os.makedirs(STEP_CACHE)
    t0 = time.time()
    for t in range(1, 50):
        b = StepBase(t)
        arr = {k: getattr(b, k) for k in KEYS}
        p = os.path.join(STEP_CACHE, f'step_{t:02d}.npz')
        np.savez(p, **arr)
        z = np.load(p, allow_pickle=False)
        for k in KEYS:
            assert z[k].dtype == arr[k].dtype and z[k].shape == arr[k].shape, (t, k)
            assert np.array_equal(z[k], arr[k]), (t, k)
        print(f'step {t}: {b.n_addr} addr, {b.n_tx} tx, {len(b.in_tx)} in-edges, {len(b.out_tx)} out-edges; '
              f'identical after reload ({time.time()-t0:.0f}s)', flush=True)
        StepBase._inst.pop(t, None)
    print('done')


if __name__ == '__main__':
    main()
