"""Stuff only vs results only vs both: the comparison the locked test runs.

Everything here takes a plain table (predictors, outcome, weight, fold), so the
rehearsal, the simulations and the locked test share the same code (analysis
plan, section 10).

  * Ridge regression, cross-fit over the global pitcher folds. Predictors are
    standardized and the ridge strength is chosen inside the training folds.
  * Improvement = 1 - weighted squared error (both) / weighted squared error
    (results only), on out-of-fold predictions.
  * Pitcher-clustered bootstrap, with predictions kept (A) or refit (B, C).

The linear algebra is batched over bootstrap samples, so 2,000 refits take
seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.results_baseline import CONTACT_FEATURES, CONTEXT_FEATURES, PRIOR_MLB_FEATURES, RESULTS_FEATURES

STUFF = ["arsenal_score"]


def feature_sets(outcome: str = "kbb") -> dict:
    results = CONTEXT_FEATURES + RESULTS_FEATURES + PRIOR_MLB_FEATURES + (CONTACT_FEATURES if outcome == "xwoba" else [])
    return {"results": results, "stuff": CONTEXT_FEATURES + STUFF, "both": results + STUFF}


# ------------------------------------------------------------------ batched ridge
def _moments(X, y, W):
    """Weighted means and centered cross-products for a batch of weight vectors."""
    n, p = X.shape
    sw = W.sum(1)
    mx, my = W @ X / sw[:, None], W @ y / sw if y.ndim == 1 else (W * y).sum(1) / sw
    XX = (W @ (X[:, :, None] * X[:, None, :]).reshape(n, p * p)).reshape(-1, p, p) - sw[:, None, None] * mx[:, :, None] * mx[:, None, :]
    Xy = (W * y) @ X - (sw * my)[:, None] * mx
    return sw, mx, my, XX, Xy


def _solve(m, alpha, n_train):
    """Ridge on standardized predictors with weights scaled to mean 1."""
    sw, mx, my, XX, Xy = m
    c = (n_train / sw)[:, None]
    p = XX.shape[1]
    var = np.einsum("bii->bi", XX) / sw[:, None]
    # a predictor with no spread in the training rows gets no weight
    A = XX * c[:, :, None] + (np.broadcast_to(alpha, sw.shape)[:, None] * var + 1e-9 + (var < 1e-12))[:, :, None] * np.eye(p)
    b = np.linalg.solve(A, (Xy * c)[:, :, None])[:, :, 0]
    return b, my - (b * mx).sum(1)


def crossfit(X, y, W, fold, alphas):
    """Out-of-fold predictions for a batch of weight vectors W (batch x rows).

    `alphas` is a list to choose from (inner CV over the training folds) or a dict
    fold -> fixed strength. Returns predictions (batch x rows) and strengths used.
    """
    X, W, y = np.asarray(X, float), np.atleast_2d(np.asarray(W, float)), np.asarray(y, float)
    pred, used = np.zeros(W.shape), {}
    folds = np.unique(fold)
    for k in folds:
        tr = fold != k
        if isinstance(alphas, dict):
            a = alphas[k]
        else:
            sse = np.zeros(len(alphas))
            for j in folds[folds != k]:
                it, iv = tr & (fold != j), fold == j
                m = _moments(X, y, W[:1] * it)
                for i, al in enumerate(alphas):
                    b, c = _solve(m, al, it.sum())
                    sse[i] += (W[0, iv] * (y[iv] - X[iv] @ b[0] - c[0]) ** 2).sum()
            a = alphas[int(np.argmin(sse))]
        b, c = _solve(_moments(X, y, W * tr), a, tr.sum())
        te = ~tr
        pred[:, te] = b @ X[te].T + c[:, None]
        used[k] = a
    return pred, used


def improvement(y, p_small, p_big, w):
    return 1 - (w * (y - p_big) ** 2).sum(-1) / (w * (y - p_small) ** 2).sum(-1)


# ------------------------------------------------------------------ comparison
def boot_weights(pitcher, w, n_boot, rng):
    """Main weights times how often each pitcher was drawn (batch x rows)."""
    codes, ids = pd.factorize(pitcher)
    draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)
    return draws[:, codes] * w


def interval(point, boot_kept, boot_refit, method):
    if method == "A":
        return tuple(np.percentile(boot_kept, [2.5, 97.5]))
    if method == "B":
        return tuple(np.percentile(boot_refit, [2.5, 97.5]))
    s = boot_refit.std(ddof=1)
    return point - 1.96 * s, point + 1.96 * s


class Comparison:
    """Fits results-only, stuff-only and both on one table."""

    def __init__(self, d: pd.DataFrame, sets: dict, alphas, weight="weight", outcome="y", fold="fold"):
        self.d, self.sets = d.reset_index(drop=True), sets
        self.y, self.w, self.fold = self.d[outcome].to_numpy(float), self.d[weight].to_numpy(float), self.d[fold].to_numpy()
        self.pred, self.alpha = {}, {}
        for name, cols in sets.items():
            p, a = crossfit(self.d[cols].to_numpy(float), self.y, self.w, self.fold, alphas)
            self.pred[name], self.alpha[name] = p[0], a

    def gain(self, big="both", small="results", mask=None):
        w = self.w if mask is None else self.w * np.asarray(mask, float)
        return float(improvement(self.y, self.pred[small], self.pred[big], w))

    def r2(self, name):
        """Out-of-fold R-squared against the training-fold means."""
        base = crossfit(np.zeros((len(self.y), 1)), self.y, self.w, self.fold, {k: 1.0 for k in np.unique(self.fold)})[0][0]
        return float(improvement(self.y, base, self.pred[name], self.w))

    def bootstrap(self, n_boot, rng, refit=True):
        """Bootstrap weights, plus predictions refit on each resample (ridge strengths held)."""
        self.W = boot_weights(self.d["pitcher"], self.w, n_boot, rng)
        self.refit = {}
        if refit:
            for name, cols in self.sets.items():
                self.refit[name] = crossfit(self.d[cols].to_numpy(float), self.y, self.W, self.fold, self.alpha[name])[0]
        return self

    def gain_interval(self, method, big="both", small="results", mask=None):
        W = self.W if mask is None else self.W * np.asarray(mask, float)
        kept = improvement(self.y, self.pred[small], self.pred[big], W)
        refit = improvement(self.y, self.refit[small], self.refit[big], W) if self.refit else None
        return interval(self.gain(big, small, mask), kept, refit, method)

    def clark_west(self, big="both", small="results", mask=None):
        """Clark-West (2007) z statistic, clustered by pitcher. Adding a useless
        predictor makes out-of-sample predictions slightly worse, so a plain error
        comparison is tilted against the bigger model; this removes that tilt."""
        w = self.w if mask is None else self.w * np.asarray(mask, float)
        p0, p1 = self.pred[small], self.pred[big]
        f = (self.y - p0) ** 2 - ((self.y - p1) ** 2 - (p0 - p1) ** 2)
        mean = np.average(f, weights=w)
        codes, _ = pd.factorize(self.d["pitcher"])
        s = np.bincount(codes, w * (f - mean))
        return float(mean * w.sum() / np.sqrt((s ** 2).sum()))

    def stuff_coefficient(self, levels=(95, 98, 99)) -> dict:
        """Outcome change per SD of Arsenal Score, everything else in the 'both' model held
        fixed, with pitcher-bootstrap percentile intervals. The score is built entirely
        outside this sample, so testing its one coefficient here is a clean test. Fit
        without the ridge penalty: shrinking the results' weights would leave part of
        their signal for stuff to pick up."""
        cols = self.sets["both"]
        X, j = self.d[cols].to_numpy(float), cols.index(STUFF[0])
        b, _ = _solve(_moments(X, self.y, np.vstack([self.w, self.W])), 0.0, len(X))
        est = b[:, j] * np.sqrt(np.average((X[:, j] - np.average(X[:, j], weights=self.w)) ** 2, weights=self.w))
        out = {"estimate": float(est[0])}
        for q in levels:
            out[f"lo{q}"], out[f"hi{q}"] = np.percentile(est[1:], [(100 - q) / 2, 50 + q / 2])
        return out


def trim_weights(raw: pd.Series, q: float) -> np.ndarray:
    w = raw.clip(upper=np.percentile(raw, q)).to_numpy(float)
    return w / w.mean()
