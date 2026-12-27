"""Step 5b: the call-up model, selection weights, and what teams promote on.

Hazard of an MLB outcome in half-month steps (analysis plan, section 9):

    events ~ Poisson(days at risk x exp(period + covariates))

with a ridge penalty chosen inside the training folds. Every prediction is out
of fold (global pitcher folds). MLB results are never read, only whether and
when each pitcher reached the majors.

1. Selection weights. A study row's selection probability is the chance of an
   MLB outcome at any point in his at-risk window: his own covariates up to the
   call-up, held there afterward, with "becomes a new row next season" as a
   competing event. Weight = 1 / probability (trimming is applied at use).
   Sensitivity: the same from a boosted-tree hazard.
2. Promotion question. Out-of-fold fit of base, + results, + stuff and + both,
   and hazard ratios per SD of stuff and K-BB% from one joint model.

Outputs (data/processed/callup/):
  weights.parquet       population rows: selection probability and raw weight
  hazards.parquet       out-of-fold hazard for every at-risk half-month
  coefficients.csv      weight model fit on all folds (standardized)
  promotion_fit.csv     out-of-fold comparison of the promotion models
  promotion_hr.csv      hazard ratios per SD, with pitcher-bootstrap intervals

Usage (from the repo root):
    python -m src.models.callup
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xgboost as xgb

from ..data.common import PROCESSED, load_config
from ..features.callup_timeline import LAST_YEAR, OUT, grid, season_days
from ..features.results_baseline import RESULTS_FEATURES

BASE = ["is_sp", "age_c", "age_c2", "is_light_mlb", "is_lhp"]
NEED = ["active", "parent_need", "parent_winpct"]
WEIGHT_MODEL = BASE + ["on_40man", "arsenal_score"] + RESULTS_FEATURES + [
    "stuff2", "kbb2", "stuff_sp", "kbb_sp", "stuff_40", "kbb_40", "open_40"]
PROMOTION = {
    "base": BASE + NEED,
    "base + results": BASE + NEED + RESULTS_FEATURES,
    "base + stuff": BASE + NEED + ["arsenal_score"],
    "base + both": BASE + NEED + RESULTS_FEATURES + ["arsenal_score"],
}
TREE_FEATURES = ["period_code", "is_sp", "age", "is_light_mlb", "is_lhp", "on_40man", "arsenal_score"] + RESULTS_FEATURES
BOOT = 500


# ------------------------------------------------------------------ design
def period(next_year, half_month) -> np.ndarray:
    """Month in the first year; opening stretch, late April, May and later in the next."""
    y1 = np.array(["apr", "apr", "may", "may", "jun", "jun", "jul", "jul", "aug", "aug", "sep", "sep"])
    y2 = np.array(["next_open", "next_apr", "next_may", "next_may"] + ["next_later"] * 8)
    h = np.asarray(half_month, int)
    return np.where(np.asarray(next_year) == 1, y2[h], y1[h])


PERIODS = ["apr", "may", "jun", "jul", "aug", "sep", "next_open", "next_apr", "next_may", "next_later"]


def add_terms(x: pd.DataFrame, center: dict) -> pd.DataFrame:
    x = x.copy()
    x["period"] = period(x["next_year"], x["half_month"])
    x["period_code"] = x["period"].map({p: i for i, p in enumerate(PERIODS)}).astype(float)
    x["age_c"] = (x["age"] - 26) / 2
    x["age_c2"] = x["age_c"] ** 2
    st = (x["arsenal_score"] - center["stuff_m"]) / center["stuff_s"]
    kb = (x["kbb_eb"] - center["kbb_m"]) / center["kbb_s"]
    x["stuff2"], x["kbb2"] = st ** 2, kb ** 2
    x["stuff_sp"], x["kbb_sp"] = st * x["is_sp"], kb * x["is_sp"]
    # performance matters less once a pitcher is already on the 40-man, and roster
    # status matters more when clubs pick opening rosters
    x["stuff_40"], x["kbb_40"] = st * x["on_40man"], kb * x["on_40man"]
    x["open_40"] = x["on_40man"] * x["period"].isin(["next_open", "next_apr"])
    return x


class Hazard:
    """Ridge Poisson hazard; period effects are not penalized."""

    def __init__(self, cols, alpha):
        self.cols, self.alpha = list(cols), alpha

    def _X(self, x):
        P = (x["period"].to_numpy()[:, None] == np.array(self.periods)[None, :]).astype(float)
        return np.hstack([P, (x[self.cols].to_numpy(float) - self.m) / self.s])

    def fit(self, x, weight=None):
        self.periods = [p for p in PERIODS if x.loc[x["period"] == p, "event"].any()]
        # a period with no events borrows its neighbor's effect
        self.fallback = {p: min(self.periods, key=lambda q: abs(PERIODS.index(q) - PERIODS.index(p))) for p in PERIODS}
        x = x.assign(period=x["period"].map(self.fallback))
        w = np.ones(len(x)) if weight is None else np.asarray(weight, float)
        Z = x[self.cols].to_numpy(float)
        self.m, self.s = np.average(Z, axis=0, weights=w), None
        self.s = np.sqrt(np.average((Z - self.m) ** 2, axis=0, weights=w))
        self.s[self.s == 0] = 1
        X, y, d = self._X(x), x["event"].to_numpy(float), x["days"].to_numpy(float)
        k = len(self.periods)
        pen = np.r_[np.full(k, 1e-6), np.full(len(self.cols), self.alpha)]
        b = np.r_[np.full(k, np.log((w * y).sum() / (w * d).sum())), np.zeros(len(self.cols))]
        for _ in range(60):
            mu = d * np.exp(np.clip(X @ b, -30, 5))
            g = X.T @ (w * (y - mu)) - pen * b
            step = np.linalg.solve((X * (w * mu)[:, None]).T @ X + np.diag(pen), g)
            step *= min(1.0, 3.0 / max(np.abs(step).max(), 1e-12))
            b = b + step
            if np.abs(step).max() < 1e-8:
                break
        self.b = b
        return self

    def rate(self, x):
        return np.exp(self._X(x.assign(period=x["period"].map(self.fallback))) @ self.b)

    @property
    def coef(self):
        return pd.Series(self.b[len(self.periods):], index=self.cols)


def loglik(x, rate):
    mu = x["days"].to_numpy(float) * rate
    return x["event"].to_numpy(float) * np.log(rate) - mu


def choose_alpha(x, fold, cols, alphas):
    best = None
    for a in alphas:
        ll = 0.0
        for k in np.unique(fold):
            m = Hazard(cols, a).fit(x[fold != k])
            ll += loglik(x[fold == k], m.rate(x[fold == k])).sum()
        if best is None or ll > best[1]:
            best = (a, ll)
    return best[0]


def fit_folds(x, cols, alphas):
    """One model per held-out fold, each with its own ridge strength; out-of-fold hazards."""
    fold, rate, models = x["fold"].to_numpy(), np.empty(len(x)), {}
    for k in np.unique(fold):
        tr = x[fold != k]
        a = choose_alpha(tr, tr["fold"].to_numpy(), cols, alphas)
        models[k] = Hazard(cols, a).fit(tr)
        rate[fold == k] = models[k].rate(x[fold == k])
    return models, rate


# ------------------------------------------------------------------ boosted-tree sensitivity
class TreeHazard:
    PARAMS = {"objective": "count:poisson", "eta": 0.05, "max_depth": 3, "min_child_weight": 5, "subsample": 0.8,
              "colsample_bytree": 0.8, "lambda": 5, "nthread": 2, "seed": 20261205, "max_delta_step": 0.7}

    def _dm(self, x, label=True):
        d = xgb.DMatrix(x[TREE_FEATURES].to_numpy(float), label=x["event"].to_numpy(float) if label else None)
        d.set_base_margin(np.log(x["days"].to_numpy(float) if label else np.ones(len(x))) + self.base)
        return d

    def fit(self, x):
        self.base = np.log(x["event"].sum() / x["days"].sum())
        fold, curves = x["fold"].to_numpy(), []
        for k in np.unique(fold):
            res = {}
            xgb.train(self.PARAMS, self._dm(x[fold != k]), 400, evals=[(self._dm(x[fold == k]), "v")], evals_result=res, verbose_eval=False)
            curves.append(np.array(res["v"]["poisson-nloglik"]) * (fold == k).sum())
        self.rounds = int(np.argmin(np.sum(curves, axis=0))) + 1
        self.model = xgb.train(self.PARAMS, self._dm(x), self.rounds)
        return self

    def rate(self, x):
        return self.model.predict(self._dm(x, label=False))


# ------------------------------------------------------------------ selection probabilities
def replacement_rates(x: pd.DataFrame) -> pd.Series:
    """Chance per half-month of the next season that a pitcher becomes a new row."""
    z = x[(x["next_year"] == 1) & ~x["event"].astype(bool)]
    return z.groupby(["half_month", "is_sp"])["replaced_here"].mean()


def full_paths(rows: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Every half-month from entry to the end of the window: observed covariates while
    at risk, then the row's final covariates."""
    keep = ["season", "pitcher", "next_year", "half_month"]
    grids = []
    for r in rows.itertuples():
        for year in range(r.season, min(r.season + 1, LAST_YEAR) + 1):
            for i, (lo, hi) in enumerate(grid(year)):
                if hi <= r.entry:
                    continue
                days = season_days(max(lo, r.entry), hi)
                if days > 0:
                    grids.append((r.season, r.pitcher, int(year > r.season), i, float(days)))
    g = pd.DataFrame(grids, columns=keep + ["days"])
    tv = ["arsenal_score", "kbb_eb", "is_sp", "on_40man"] + RESULTS_FEATURES
    g = g.merge(x[keep + tv], on=keep, how="left")
    static = ["age", "is_light_mlb", "is_lhp", "fold"]
    g = g.merge(rows[["season", "pitcher"] + static + tv], on=["season", "pitcher"], suffixes=("", "_final"))
    for c in tv:
        g[c] = g[c].fillna(g[f"{c}_final"])
    return g.drop(columns=[f"{c}_final" for c in tv]).sort_values(["season", "pitcher", "next_year", "half_month"])


def selection_probability(paths: pd.DataFrame, rate: np.ndarray, repl: pd.Series) -> pd.DataFrame:
    p = paths[["season", "pitcher", "next_year", "half_month", "is_sp"]].copy()
    p["h"] = 1 - np.exp(-rate * paths["days"].to_numpy())
    r = pd.Series([repl.get((h, s), 0.0) if n else 0.0 for n, h, s in zip(p["next_year"], p["half_month"], p["is_sp"])], index=p.index)
    p["stay"] = (1 - p["h"]) * (1 - r)
    by = p.groupby(["season", "pitcher"])["stay"]
    p["alive"] = by.cumprod() / p["stay"].clip(lower=1e-12)
    p["inc"] = p["alive"] * p["h"]
    return p.groupby(["season", "pitcher"])["inc"].sum().rename("p_select").reset_index()


# ------------------------------------------------------------------ promotion question
def concordance(x: pd.DataFrame, rate: np.ndarray) -> float:
    """Among pitchers at risk in the same half-month, how often the one called up had the higher hazard."""
    num = den = 0.0
    d = pd.DataFrame({"g": x["grid_start"].to_numpy(), "e": x["event"].to_numpy(bool), "r": rate})
    for _, z in d.groupby("g"):
        a, b = z.loc[z["e"], "r"].to_numpy(), z.loc[~z["e"], "r"].to_numpy()
        if len(a) and len(b):
            diff = a[:, None] - b[None, :]
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += diff.size
    return num / den


def promotion_fit(x, alphas, rng) -> pd.DataFrame:
    ll, rows = {}, []
    codes, ids = pd.factorize(x["pitcher"])
    n_ev = x["event"].sum()
    for name, cols in PROMOTION.items():
        _, rate = fit_folds(x, cols, alphas)
        ll[name] = np.bincount(codes, loglik(x, rate), len(ids))
        rows.append({"model": name, "loglik_per_callup": ll[name].sum() / n_ev, "concordance": concordance(x, rate)})
    out = pd.DataFrame(rows)
    ev = np.bincount(codes, x["event"].to_numpy(float), len(ids))
    draws = rng.integers(0, len(ids), (2000, len(ids)))
    for name in PROMOTION:
        for ref in ["base", "base + results"]:
            d = ll[name] - ll[ref]
            b = d[draws].sum(1) / ev[draws].sum(1)
            i = out.index[out["model"] == name][0]
            key = "base" if ref == "base" else "results"
            out.loc[i, f"gain_vs_{key}"] = d.sum() / n_ev
            out.loc[i, f"gain_vs_{key}_lo"], out.loc[i, f"gain_vs_{key}_hi"] = np.percentile(b, [2.5, 97.5])
    return out


def hazard_ratios(x, rng) -> pd.DataFrame:
    """Joint model: base + Arsenal Score + shrunk K-BB%, per SD in the at-risk population."""
    groups = {"all": np.ones(len(x), bool), "starters": x["is_sp"].eq(1), "relievers": x["is_sp"].eq(0),
              "2023-24": x["season"].le(2024), "2025-26": x["season"].ge(2025),
              "on the 40-man": x["on_40man"].eq(1), "not on the 40-man": x["on_40man"].eq(0)}
    sd = {c: x[c].std() for c in ["arsenal_score", "kbb_eb"]}
    rows = []
    for name, m in groups.items():
        d = x[np.asarray(m)].reset_index(drop=True)
        cols = PROMOTION["base"] + ["arsenal_score", "kbb_eb"]
        cols = [c for c in cols if d[c].std() > 0]
        codes, ids = pd.factorize(d["pitcher"])

        def est(w=None):
            h = Hazard(cols, 1.0).fit(d if w is None else d[w > 0], None if w is None else w[w > 0])
            c = h.coef / pd.Series(h.s, index=h.cols)
            return np.array([c["arsenal_score"] * sd["arsenal_score"], c["kbb_eb"] * sd["kbb_eb"]])

        point = est()
        boot = np.array([est(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[codes].astype(float)) for _ in range(BOOT)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        diff = boot[:, 1] - boot[:, 0]
        rows.append({"group": name, "callups": int(d["event"].sum()),
                     "stuff_hr": np.exp(point[0]), "stuff_lo": np.exp(lo[0]), "stuff_hi": np.exp(hi[0]),
                     "kbb_hr": np.exp(point[1]), "kbb_lo": np.exp(lo[1]), "kbb_hi": np.exp(hi[1]),
                     "share_boot_kbb_larger": float((diff > 0).mean())})
        print(f"  {name}: stuff {np.exp(point[0]):.2f}, K-BB% {np.exp(point[1]):.2f}", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    alphas, rng = cfg["selection"]["ridge_alphas"], np.random.default_rng(cfg["folds"]["seed"])
    x = pd.read_parquet(OUT / "timeline.parquet")
    rows = pd.read_parquet(OUT / "rows.parquet")
    folds = pd.read_parquet(PROCESSED / "pitcher_folds.parquet").set_index("pitcher")["fold"]
    x["fold"], rows["fold"] = x["pitcher"].map(folds), rows["pitcher"].map(folds)
    if x["fold"].isna().any():
        raise SystemExit("some pitchers have no global fold")
    center = {"stuff_m": x["arsenal_score"].mean(), "stuff_s": x["arsenal_score"].std(), "kbb_m": x["kbb_eb"].mean(), "kbb_s": x["kbb_eb"].std()}
    x = add_terms(x, center)

    # 1. selection weights
    models, rate = fit_folds(x, WEIGHT_MODEL, alphas)
    print("ridge strength by held-out fold:", {int(k): m.alpha for k, m in models.items()})
    trees, tree_rate = {}, np.empty(len(x))
    for k in models:
        tr = x["fold"] != k
        trees[k] = TreeHazard().fit(x[tr])
        tree_rate[~tr] = trees[k].rate(x[~tr])
    print(f"log-likelihood per call-up: ridge {loglik(x, rate).sum() / x['event'].sum():.4f}, "
          f"trees {loglik(x, tree_rate).sum() / x['event'].sum():.4f}")
    paths = add_terms(full_paths(rows, x), center)
    repl = replacement_rates(x)
    out = rows.copy()
    for name, ms in [("p_select", models), ("p_select_trees", trees)]:
        r = np.empty(len(paths))
        for k, m in ms.items():
            i = (paths["fold"] == k).to_numpy()
            r[i] = m.rate(paths[i])
        out = out.merge(selection_probability(paths, r, repl).rename(columns={"p_select": name}), on=["season", "pitcher"])
    out["ipw_raw"], out["ipw_raw_trees"] = 1 / out["p_select"], 1 / out["p_select_trees"]
    out.to_parquet(OUT / "weights.parquet", index=False)
    x.assign(hazard=rate, hazard_trees=tree_rate).to_parquet(OUT / "hazards.parquet", index=False)
    full = Hazard(WEIGHT_MODEL, float(np.median([m.alpha for m in models.values()]))).fit(x)
    full.coef.rename("log_hazard_per_sd").rename_axis("term").reset_index().to_csv(OUT / "coefficients.csv", index=False)

    # 2. what do teams promote on?
    fit = promotion_fit(x, alphas, rng)
    fit.to_csv(OUT / "promotion_fit.csv", index=False)
    print(fit.round(4).to_string(index=False))
    hazard_ratios(x, rng).to_csv(OUT / "promotion_hr.csv", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
