"""Step 5c: how hard should the selection weights be trimmed?

Uses the real 2023-25 Triple-A population (covariates and call-up odds) with
invented MLB talent, so no real MLB result is involved. In each simulated
world, pitchers are called up according to their modeled chance, the comparison
is run exactly as planned (cross-fit weighted ridge, results vs results +
stuff), and the measured improvement is compared with the true improvement over
the whole population.

Worlds:
  stuff adds nothing         every pass is a false alarm
  stuff adds                 a true gain of about 7%
  stuff matters more for     the gain is larger among pitchers likely to be
    likely call-ups            called up, so unweighted samples exaggerate it
  clubs know more than us    call-ups also depend on talent nobody measured

Output: data/processed/callup/trim_choice.csv

Usage (from the repo root):
    python -m src.evaluation.trim_choice
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import PROCESSED, load_config
from ..features.callup_timeline import OUT
from ..features.results_baseline import RESULTS_FEATURES

REPS, LAM, FOLDS = 4000, 30.0, 5
TRIMS = [("no weights", None), ("90th", 90), ("95th", 95), ("97.5th", 97.5), ("99th", 99), ("none", 100)]


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def worlds(d: pd.DataFrame) -> dict:
    R, S, L = z(d["kbb_eb"]), z(d["arsenal_score"]), z(np.log(d["p_select"] / (1 - d["p_select"].clip(upper=0.995))))
    more = 1 + 0.6 * np.clip(L, -1.6, 1.6)
    return {
        "stuff adds nothing": (0.45 * R, 0.0),
        "stuff adds": (0.40 * R + 0.36 * S, 0.0),
        "stuff matters more for likely call-ups": (0.40 * R + 0.30 * S * more, 0.0),
        "clubs know more than us": (0.40 * R + 0.36 * S, 0.8),
    }


def simulate(X0, X1, signal, hidden, p, rel, rng):
    """Batched over REPS simulated call-up histories. Returns results by trim level."""
    n = len(p)
    resid_sd = np.sqrt(max(1 - signal.var(), 0.05))
    u = rng.standard_normal((REPS, n))
    T = signal + resid_sd * u
    Y = T + np.sqrt((1 - rel) / rel) * rng.standard_normal((REPS, n))
    odds = np.log(p / (1 - p)) + hidden * u
    sel = rng.random((REPS, n)) < 1 / (1 + np.exp(-odds))
    # truth: improvement over the whole population, with coefficients fit to the whole population
    noise = resid_sd ** 2 + (1 - rel) / rel
    mse = [np.mean((signal - X @ np.linalg.lstsq(X, signal, rcond=None)[0]) ** 2) + noise for X in (X0, X1)]
    truth = 1 - mse[1] / mse[0]
    fold = np.argsort(rng.random((REPS, n)), axis=1) % FOLDS
    raw = np.where(sel, 1 / p, 0.0)
    out = []
    for name, q in TRIMS:
        if q is None:
            W = sel.astype(float)
        else:
            cap = np.nanpercentile(np.where(sel, raw, np.nan), q, axis=1)
            W = np.minimum(raw, cap[:, None])
        W = W / W.sum(1, keepdims=True) * sel.sum(1, keepdims=True)
        err = []
        for X in (X0, X1):
            k = X.shape[1]
            prod = (X[:, :, None] * X[:, None, :]).reshape(n, k * k)
            pen = LAM * np.eye(k)
            pen[0, 0] = 0
            e = np.zeros((REPS, n))
            for f in range(FOLDS):
                Wt = np.where(fold != f, W, 0.0)
                A = (Wt @ prod).reshape(REPS, k, k) + pen
                b = np.linalg.solve(A, ((Wt * Y) @ X)[:, :, None])[:, :, 0]
                e += np.where(fold == f, Y - b @ X.T, 0.0)
            err.append(e ** 2)
        A, B = (W * err[1]).sum(1), (W * err[0]).sum(1)
        est = 1 - A / B
        se = np.sqrt(((W * (err[1] - (A / B)[:, None] * err[0])) ** 2).sum(1)) / B
        ess = W.sum(1) ** 2 / (W ** 2).sum(1)
        out.append({"trim": name, "true_gain": truth, "mean_estimate": est.mean(), "bias": est.mean() - truth, "sd": est.std(),
                    "rmse": np.sqrt(np.mean((est - truth) ** 2)), "pass_rate": np.mean(est - 1.96 * se > 0),
                    "coverage95": np.mean(np.abs(est - truth) < 1.96 * se), "effective_n": ess.mean()})
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    rel = pd.read_csv(PROCESSED / "outcome_reliability.csv").set_index("window_bf").loc[cfg["outcomes"]["mlb_window_bf"], "reliability"]
    w = pd.read_parquet(OUT / "weights.parquet")
    d = w[w["season"].isin(cfg["seasons"]["aaa_locked_test"])].reset_index(drop=True)
    d["p_select"] = d["p_select"].clip(0.005, 0.995)
    rng = np.random.default_rng(cfg["folds"]["seed"])
    base = np.column_stack([np.ones(len(d))] + [z(d[c]) for c in ["age", "is_sp", "is_light_mlb"] + RESULTS_FEATURES])
    both = np.column_stack([base, z(d["arsenal_score"])])
    rows = []
    for name, (signal, hidden) in worlds(d).items():
        for r in simulate(base, both, np.asarray(signal), hidden, d["p_select"].to_numpy(), rel, rng):
            rows.append({"world": name, **r})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "trim_choice.csv", index=False)
    print(out.round(3).to_string(index=False))
    avg = out.groupby("trim", sort=False)[["rmse", "pass_rate", "coverage95", "effective_n"]].mean()
    print("\naverage over worlds\n", avg.round(3).to_string())


if __name__ == "__main__":
    main()
