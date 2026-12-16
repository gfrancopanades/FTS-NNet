#!/usr/bin/env python3
"""Exact AUPRC and AUROC of any day resample, for the day-resampling intervals and paired tests of paper_tables.py.

usage: python bootstrap.py      (checks the fast computation against scikit-learn)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


class Score:
    """Exact AUPRC / AUROC of any day resample from per-day counts above each positive score."""

    def __init__(self, y, s, day):
        self.cut = np.unique(s[y == 1])[::-1]                    # thresholds, high to low
        d = np.unique(day, return_inverse=True)[1]; D, K = d.max() + 1, len(self.cut)
        pos = len(self.cut) - 1 - np.searchsorted(self.cut[::-1], s, side="right") + 1     # first cut <= score
        tab = lambda m: np.cumsum(np.bincount(d[m] * (K + 1) + pos[m], minlength=D * (K + 1)).reshape(D, K + 1)[:, :K], axis=1)
        self.tp, self.fp = tab(y == 1).astype(float), tab(y == 0).astype(float)
        self.P, self.N = np.bincount(d, y, D), np.bincount(d, 1 - y, D)      # below: negatives tied with each cut
        eq = np.bincount(d[y == 0] * (K + 1) + pos[y == 0], weights=(s[y == 0] == self.cut[np.minimum(pos[y == 0], K - 1)]),
                         minlength=D * (K + 1)).reshape(D, K + 1)[:, :K]
        self.eq = eq

    def __call__(self, w):
        tp, fp = w @ self.tp, w @ self.fp; P, N = w @ self.P, w @ self.N
        d = np.diff(tp, prepend=0.0)
        ok = d > 0
        ap = float((d[ok] * tp[ok] / (tp[ok] + fp[ok])).sum() / P)
        auc = float((d * (N - fp + 0.5 * (w @ self.eq))).sum() / (P * N))
        return ap, auc


def selftest():
    rng = np.random.default_rng(0); n = 6000; day = rng.integers(0, 20, n); y = (rng.random(n) < .03).astype(np.int8)
    for s in (rng.random(n) + y * .2, np.round(rng.random(n) + y * .2, 1), np.ones(n)):
        sc = Score(y, s, day); e = 0.0
        for _ in range(40):
            w = np.bincount(rng.integers(0, 20, 20), minlength=20).astype(float); ww = w[day]
            a, r = sc(w); e = max(e, abs(a - average_precision_score(y, s, sample_weight=ww)), abs(r - roc_auc_score(y, s, sample_weight=ww)))
        assert e < 1e-9, e
        print(f"PASS fast bootstrap = scikit-learn (max diff {e:.1e})")


if __name__ == "__main__":
    selftest()
