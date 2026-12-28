"""Projections behind the 2026 list and its grading (analysis plan, section 12).

Three ridge models, fit once and frozen:
  mlb_results  MLB K-BB% over the first 150 batters from the Triple-A stat line
  mlb_both     the same plus the Arsenal Score
               (both fit on the whole 2023-25 locked sample with its main weights)
  aaa_results  next season's Triple-A K-BB% from this season's stat line, fit on
               2023->24, 2024->25 and 2025->26 pitchers who meet the list's
               eligibility rule and faced 100+ Triple-A batters the next season

Each comes with the SD of its out-of-fold errors, used to put grades on one scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.common import PROCESSED
from ..features.callup_timeline import OUT as CALLUP
from ..features.results_baseline import CONTEXT_FEATURES, PRIOR_MLB_FEATURES, RESULTS_FEATURES, prior_mlb, summarize
from ..features.results_context import OUT as RESULTS, load_context
from .comparison import STUFF, _moments, _solve, crossfit, feature_sets, trim_weights
from .list_settings import eligible

LOCKED = PROCESSED / "locked" / "table.parquet"


def rows_with_priors() -> pd.DataFrame:
    """Every population row with all predictors. Prior MLB stats come from seasons before
    the row's own, so no 2026 or later MLB result is read."""
    r = pd.read_parquet(CALLUP / "rows.parquet")
    r["fold"] = r["pitcher"].map(pd.read_parquet(PROCESSED / "pitcher_folds.parquet").set_index("pitcher")["fold"])
    r = r.merge(prior_mlb(r[["season", "pitcher"]], unlock_study=True), on=["season", "pitcher"])
    for c in PRIOR_MLB_FEATURES:
        r[c] = r[c] * r["is_light_mlb"]
    return r


def triple_a_kbb(season: int, min_bf: int) -> pd.DataFrame:
    """Adjusted, shrunken Triple-A K-BB% for a whole season (rehab outings excluded)."""
    pa = pd.read_parquet(RESULTS / f"pa_aaa_{season}.parquet")
    g = summarize(pa, load_context("aaa"), metrics=("k", "bb"))
    return g.loc[g["pa"] >= min_bf, ["pitcher", "pa", "kbb_eb"]].rename(columns={"pa": "aaa_bf", "kbb_eb": "y"})


def triple_a_pairs(rows: pd.DataFrame, min_bf: int) -> pd.DataFrame:
    parts = [eligible(rows, s).merge(triple_a_kbb(s + 1, min_bf), on="pitcher") for s in (2023, 2024, 2025)]
    return pd.concat(parts, ignore_index=True).assign(weight=1.0)


def fit_frozen(d: pd.DataFrame, cols: list[str], alphas) -> dict:
    """Ridge on all rows; strength = median of the ones chosen in cross-fitting."""
    X, y, w = d[cols].to_numpy(float), d["y"].to_numpy(float), d["weight"].to_numpy(float)
    pred, used = crossfit(X, y, w, d["fold"].to_numpy(), alphas)
    a = float(np.median(list(used.values())))
    b, c = _solve(_moments(X, y, w[None]), a, len(d))
    return {"features": cols, "coefficients": b[0].tolist(), "intercept": float(c[0]), "ridge": a, "rows": len(d),
            "error_sd": float(np.sqrt(np.mean((y - pred[0]) ** 2)))}


def predict(m: dict, d: pd.DataFrame) -> np.ndarray:
    return d[m["features"]].to_numpy(float) @ np.array(m["coefficients"]) + m["intercept"]


def training_tables(rows: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.read_parquet(LOCKED)
    t["weight"] = trim_weights(t["ipw"], cfg["selection"]["ipw_trim_percentile"])
    return t, triple_a_pairs(rows, cfg["scouting_list"]["grade_min_aaa_bf"])


def frozen_models(t: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    al, sets = cfg["comparison"]["ridge_alphas"], feature_sets("kbb")
    return {"mlb_results": fit_frozen(t, sets["results"], al), "mlb_both": fit_frozen(t, sets["both"], al),
            "aaa_results": fit_frozen(pairs, CONTEXT_FEATURES + RESULTS_FEATURES, al)}


__all__ = ["STUFF", "rows_with_priors", "triple_a_kbb", "triple_a_pairs", "fit_frozen", "predict", "training_tables", "frozen_models"]
