"""Step 4b: the results-only baseline.

One row per pitcher-season with everything a stat line says, put on the same
footing as the stuff grades (analysis plan, sections 4, 7 and 10):

  * Triple-A: only plate appearances before the as-of date (the first MLB game
    that counts as the pitcher's outcome), minus rehab outings.
  * Every rate three ways: raw; adjusted for context and relative to the league
    (<rate>_adj); and shrunk by sample size (<rate>_eb). The model uses _eb.
  * Command proxies: zone rate and edge rate.
  * Age (July 1), as-of role, group (pre-debut / light MLB).

MLB pitcher-seasons are built the same way for the rehearsal and leave out all
study pitchers. Prior MLB stats for light-MLB pitchers come from `prior_mlb()`,
which refuses study pitchers until the locked test: one pitcher's earlier debut
can be another row's outcome.

Outputs (data/processed/results/):
  baseline_aaa.parquet   every Triple-A pitcher-season in the scope pool
  baseline_mlb.parquet   MLB pitcher-seasons, study pitchers excluded

Usage (from the repo root):
    python -m src.features.results_baseline
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import INTERIM, PROCESSED
from .results_context import METRICS, OUT, SEASONS, adjusted_parts, load_context, study_pitchers

# model features (analysis plan, section 10)
CONTEXT_FEATURES = ["age", "is_sp", "is_light_mlb"]
RESULTS_FEATURES = ["k_eb", "bb_eb", "whiff_eb", "csw_eb", "zone_eb", "edge_eb"]
CONTACT_FEATURES = ["hr_bip_eb", "xwobacon_eb", "xwoba_eb"]   # secondary outcome only
PRIOR_MLB_FEATURES = ["prior_k_eb", "prior_bb_eb", "prior_log_bf"]


def summarize(pa: pd.DataFrame, ctx: dict, by=("season", "pitcher"), metrics=tuple(METRICS)) -> pd.DataFrame:
    """Raw, adjusted and shrunk rates for each group of plate appearances."""
    by = list(by)
    out = []
    for season, d in pa.groupby("season"):
        d = adjusted_parts(d, ctx, metrics)
        cols = sorted({c for m in metrics for c in METRICS[m]} | {f"{m}_adj" for m in metrics} | {"pa", "pitches"})
        g = d.groupby(by)[cols].sum()
        r = pd.DataFrame({"pa": g["pa"], "pitches": g["pitches"]})
        k = ctx["var"][ctx["var"]["season"] == season].set_index("metric")["k"]
        for m in metrics:
            num, den = METRICS[m]
            n = g[den].where(g[den] > 0)
            r[f"{m}_n"] = g[den]
            r[f"{m}_raw"] = g[num] / n
            r[f"{m}_adj"] = g[f"{m}_adj"] / n
            r[f"{m}_eb"] = (g[f"{m}_adj"] / (g[den] + k[m])).fillna(0.0)
        out.append(r.reset_index())
    r = pd.concat(out, ignore_index=True)
    for v in ["raw", "adj", "eb"]:
        if {"k", "bb"} <= set(metrics):
            r[f"kbb_{v}"] = r[f"k_{v}"] - r[f"bb_{v}"]
    return r


def roles(pa: pd.DataFrame) -> pd.DataFrame:
    g = pa.groupby(["season", "pitcher", "game_pk"])["game_started"].any().groupby(["season", "pitcher"]).agg(
        games="size", starts="sum").reset_index()
    g["start_share"] = g["starts"] / g["games"]
    g["role"] = np.where(g["start_share"] >= 0.5, "SP", "RP")
    return g


def ages(df: pd.DataFrame) -> pd.Series:
    p = pd.read_parquet(INTERIM / "statsapi_people.parquet", columns=["player_id", "birth_date"]).drop_duplicates("player_id")
    born = pd.to_datetime(df["pitcher"].map(p.set_index("player_id")["birth_date"]), errors="coerce")
    return (pd.to_datetime(df["season"].astype(str) + "-07-01") - born).dt.days / 365.25


def asof_pa(season: int, pool: pd.DataFrame) -> pd.DataFrame:
    """Triple-A plate appearances before each pitcher's as-of date."""
    pa = pd.read_parquet(OUT / f"pa_aaa_{season}.parquet")
    cut = pool[pool["season"] == season].set_index("pitcher")["mlb_outcome_start"]
    start = pa["pitcher"].map(cut)
    return pa[start.isna() | (pd.to_datetime(pa["game_date"]) < start)].reset_index(drop=True)


def asof_roles() -> pd.DataFrame:
    """Starter if at least half of the pre-outcome Triple-A appearances were starts."""
    pool = pd.read_parquet(PROCESSED / "scope_pool.parquet")
    return pd.concat([roles(asof_pa(s, pool)) for s in SEASONS["aaa"]], ignore_index=True)


def baseline_aaa() -> pd.DataFrame:
    ctx = load_context("aaa")
    pool = pd.read_parquet(PROCESSED / "scope_pool.parquet")
    sample = pd.read_parquet(PROCESSED / "study_sample.parquet")
    rows = []
    for s in SEASONS["aaa"]:
        pa = asof_pa(s, pool)
        rows.append(summarize(pa, ctx).merge(roles(pa), on=["season", "pitcher"]))
    b = pd.concat(rows, ignore_index=True)
    keep = ["season", "pitcher", "group", "aaa_pitches_asof", "mlb_bf_before", "has_outcome", "mlb_outcome_start"]
    b = pool[keep].merge(b, on=["season", "pitcher"], how="inner")
    b = b.merge(sample[["season", "pitcher", "split"]], on=["season", "pitcher"], how="left")
    b["age"] = ages(b)
    b["is_sp"] = b["role"].eq("SP").astype(float)
    b["is_light_mlb"] = b["group"].eq("light_mlb").astype(float)
    return b


def baseline_mlb() -> pd.DataFrame:
    """Non-study MLB pitcher-seasons, for the rehearsal."""
    ctx, out = load_context("mlb"), study_pitchers()
    rows = []
    for s in SEASONS["mlb"]:
        pa = pd.read_parquet(OUT / f"pa_mlb_{s}.parquet")
        pa = pa[~pa["pitcher"].isin(out)].reset_index(drop=True)
        rows.append(summarize(pa, ctx).merge(roles(pa), on=["season", "pitcher"]))
    b = pd.concat(rows, ignore_index=True)
    b["age"] = ages(b)
    b["is_sp"] = b["role"].eq("SP").astype(float)
    b["is_light_mlb"] = 0.0
    return b


def prior_mlb(rows: pd.DataFrame, unlock_study: bool = False) -> pd.DataFrame:
    """Adjusted, shrunk MLB K% and BB% from before each Triple-A season.

    rows: season, pitcher. Uses only MLB seasons before `season`. Pitchers with
    no prior MLB get zeros. Raises if a study pitcher is asked for before the
    locked test (`unlock_study` is set only there).
    """
    if not unlock_study and set(rows["pitcher"]) & study_pitchers():
        raise PermissionError("prior MLB stats of study pitchers stay locked until the locked test")
    ctx = load_context("mlb")
    want = set(rows["pitcher"])
    parts = []
    for s in SEASONS["mlb"]:
        if s >= rows["season"].max():
            continue
        pa = pd.read_parquet(OUT / f"pa_mlb_{s}.parquet")
        pa = pa[pa["pitcher"].isin(want)]
        if len(pa):
            a = adjusted_parts(pa, ctx, ("k", "bb"))
            parts.append(a.groupby(["season", "pitcher"])[["pa", "k_adj", "bb_adj"]].sum().reset_index())
    out = rows[["season", "pitcher"]].drop_duplicates().copy()
    for c in PRIOR_MLB_FEATURES:
        out[c] = 0.0
    if not parts:
        return out
    h = pd.concat(parts, ignore_index=True).rename(columns={"season": "mlb_season"})
    m = out[["season", "pitcher"]].merge(h, on="pitcher")
    m = m[m["mlb_season"] < m["season"]].groupby(["season", "pitcher"])[["pa", "k_adj", "bb_adj"]].sum().reset_index()
    kv = ctx["var"].pivot(index="season", columns="metric", values="k")
    last = m["season"] - 1  # shrinkage constants known before the Triple-A season
    m["prior_k_eb"] = m["k_adj"] / (m["pa"] + last.map(kv["k"]))
    m["prior_bb_eb"] = m["bb_adj"] / (m["pa"] + last.map(kv["bb"]))
    m["prior_log_bf"] = np.log1p(m["pa"])
    out = out[["season", "pitcher"]].merge(m[["season", "pitcher"] + PRIOR_MLB_FEATURES], on=["season", "pitcher"], how="left")
    return out.fillna({c: 0.0 for c in PRIOR_MLB_FEATURES})


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    a = baseline_aaa()
    a.to_parquet(OUT / "baseline_aaa.parquet", index=False)
    m = baseline_mlb()
    m.to_parquet(OUT / "baseline_mlb.parquet", index=False)
    st = a[a["split"].isin(["lock", "forward"])]
    miss = st[CONTEXT_FEATURES + RESULTS_FEATURES + CONTACT_FEATURES].isna().sum()
    print(f"Triple-A pitcher-seasons: {len(a):,}; study rows: {st['split'].value_counts().to_dict()}; "
          f"missing features in study rows: {int(miss.sum())}")
    print(f"MLB pitcher-seasons (no study pitchers): {len(m):,}")


if __name__ == "__main__":
    main()
