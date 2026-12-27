"""Step 4c: how often would each success rule pass, at different true gains?

Simulates the locked test as it will be run: 385 MLB outcomes, ten results
predictors that together correlate 0.55 with MLB talent, one stuff score, the
measured reliability of K-BB% given each pitcher's real MLB batters faced
(a quarter of the locked outcomes have 53 or fewer), and ridge models cross-fit over
five folds. For each true gain (stuff + results vs results only, in squared
error) it reports how often
  * the 95% interval on the improvement is above zero (the rule in the plan),
  * the improvement is also at least 6.5% (the earlier, stricter rule).
The "weighted" columns cut the sample to 75%, a stand-in for the information
lost to the call-up weights. No real outcomes are used.

Output: data/processed/results/success_rule.csv

Usage (from the repo root):
    python -m src.evaluation.success_rule
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import PROCESSED, load_config
from .trim_choice import observe, outcome_noise

A, P, LAM, REPS, WEIGHT_LOSS = 0.55, 10, 30.0, 1000, 0.75


def true_gain(c: float, bf, k) -> float:
    s = bf / (bf + k)
    vy = np.mean(s ** 2 * (1 + k / bf))
    S, b = np.array([[1, A * c], [A * c, 1]]), np.array([A, c])
    return 1 - (vy - s.mean() ** 2 * b @ np.linalg.solve(S, b)) / (vy - s.mean() ** 2 * A ** 2)


def draw(rng, c, n, bf, k):
    q = A ** 2 / (P * (1 - A ** 2))
    load = np.sqrt(q / (1 + q))
    T = rng.standard_normal(n)
    X = load * T[:, None] + np.sqrt(1 - load ** 2) * rng.standard_normal((n, P))
    stuff = c * T + np.sqrt(1 - c ** 2) * rng.standard_normal(n)
    return X, stuff, observe(T, rng.choice(bf, n), k, rng)


def ridge_predict(X, y, W):
    m = X.mean(0)
    Z = X - m
    b = np.linalg.solve(Z.T @ Z + LAM * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return (W - m) @ b + y.mean()


def one_test(rng, X, stuff, y, n_folds):
    fold = rng.permutation(len(y)) % n_folds
    X1 = np.column_stack([X, stuff])
    p0, p1 = np.empty(len(y)), np.empty(len(y))
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        p0[te], p1[te] = ridge_predict(X[tr], y[tr], X[te]), ridge_predict(X1[tr], y[tr], X1[te])
    d = (y - p0) ** 2 - (y - p1) ** 2
    return d.mean() / ((y - p0) ** 2).mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    bf, k = outcome_noise(cfg)
    s = pd.read_parquet(PROCESSED / "study_sample.parquet")
    n, strong, folds = int((s["split"] == "lock").sum()), cfg["success"]["strong_improvement"], cfg["folds"]["n_folds"]
    rng = np.random.default_rng(cfg["folds"]["seed"])
    rows = []
    for c in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        r = []
        for _ in range(REPS):
            X, st, y = draw(rng, c, n, bf, k)
            m = int(n * WEIGHT_LOSS)
            r.append([*one_test(rng, X, st, y, folds), *one_test(rng, X[:m], st[:m], y[:m], folds)])
        g, z, gw, zw = np.array(r).T
        rows.append({"true_gain": true_gain(c, bf, k), "mean_measured_gain": g.mean(),
                     "pass_interval": (z > 1.96).mean(), "pass_interval_and_strong": ((z > 1.96) & (g >= strong)).mean(),
                     "pass_interval_weighted": (zw > 1.96).mean(),
                     "pass_interval_and_strong_weighted": ((zw > 1.96) & (gw >= strong)).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "results" / "success_rule.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
