# -*- coding: utf-8 -*-
# Task 14, part 3: the surrogate at attack time (numpy; the weights come from surrogate.py, the network is
# z -> Linear -> SiLU -> Linear -> SiLU -> Linear; z = features standardised with training statistics, cut to [-CUT, CUT]).
import os

import numpy as np

from t14 import WORK

FILE = os.path.join(WORK, 'surrogate_{}.npz')
CUT = 10.0


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


class Surrogate:
    def __init__(self, short='v2r2'):
        d = np.load(FILE.format(short))
        self.mean, self.std = d['mean'], d['std']
        self.W = [(d[f'W{i}'], d[f'b{i}']) for i in range(3)]
        self.ym, self.ys = float(d['ym']), float(d['ys'])

    def z(self, X):
        return np.clip((np.asarray(X, dtype=np.float64) - self.mean) / self.std, -CUT, CUT)

    def g(self, z):
        h = z
        for W, b in self.W[:2]:
            u = h @ W.T + b
            h = u * _sig(u)
        return (h @ self.W[2][0].T + self.W[2][1])[:, 0] * self.ys + self.ym

    def g_grad(self, z):
        # (logit, gradient of the logit with respect to z)
        (W0, b0), (W1, b1), (W2, b2) = self.W
        u0 = z @ W0.T + b0
        s0 = _sig(u0)
        h0 = u0 * s0
        u1 = h0 @ W1.T + b1
        s1 = _sig(u1)
        y = ((u1 * s1) @ W2.T + b2)[:, 0]
        d1 = (s1 + u1 * s1 * (1 - s1)) * W2[0]
        d0 = (d1 @ W1) * (s0 + u0 * s0 * (1 - s0))
        return y * self.ys + self.ym, (d0 @ W0) * self.ys
