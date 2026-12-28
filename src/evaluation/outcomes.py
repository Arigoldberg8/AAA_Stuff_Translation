"""MLB outcomes for the comparison (analysis plan, section 8).

First 150 MLB batters from a start date on, context-adjusted, relative to the
league, then shrunk toward the average pitcher in the table with the same
outcome season. Refuses study pitchers unless the locked test unlocks it.
"""
from __future__ import annotations

import pandas as pd

from ..data.common import load_config
from ..features.results_context import OUT, SEASONS, adjusted_parts, load_context, study_pitchers

OUTCOME_RATES = ("k", "bb", "xwoba")


def windows(rows: pd.DataFrame, unlock_study: bool = False, count_only: bool = False) -> pd.DataFrame:
    """rows: season, pitcher, start, end. Adjusted totals over the first window of batters.
    count_only returns batters faced and never loads a result."""
    if not unlock_study and not count_only and set(rows["pitcher"]) & study_pitchers():
        raise PermissionError("MLB outcomes of study pitchers stay locked until the locked test")
    size, ctx, want = load_config()["outcomes"]["mlb_window_bf"], load_context("mlb"), set(rows["pitcher"])
    parts = []
    for s in SEASONS["mlb"]:
        if s < rows["start"].min().year or s > rows["end"].max().year:
            continue
        if count_only:
            pa = pd.read_parquet(OUT / f"pa_mlb_{s}.parquet", columns=["pitcher", "season", "game_date", "game_pk", "at_bat_number", "pa"])
            parts.append(pa[pa["pitcher"].isin(want)])
            continue
        pa = pd.read_parquet(OUT / f"pa_mlb_{s}.parquet")
        pa = pa[pa["pitcher"].isin(want)]
        if len(pa):
            parts.append(adjusted_parts(pa, ctx, OUTCOME_RATES)[
                ["pitcher", "season", "game_date", "game_pk", "at_bat_number", "pa", "xw_d", "k_adj", "bb_adj", "xwoba_adj"]])
    h = pd.concat(parts, ignore_index=True).rename(columns={"season": "outcome_season"})
    h["d"] = pd.to_datetime(h["game_date"])
    m = rows[["season", "pitcher", "start", "end"]].merge(h, on="pitcher")
    m = m[(m["d"] >= m["start"]) & (m["d"] <= m["end"])].sort_values(["season", "pitcher", "d", "game_pk", "at_bat_number"])
    done = m.groupby(["season", "pitcher"])["pa"].cumsum() - m["pa"]
    m = m[done < size]
    if count_only:
        return m.groupby(["season", "pitcher"])["pa"].sum().rename("bf").reset_index()
    g = m.groupby(["season", "pitcher"]).agg(
        bf=("pa", "sum"), xw_d=("xw_d", "sum"), k_adj=("k_adj", "sum"), bb_adj=("bb_adj", "sum"),
        xwoba_adj=("xwoba_adj", "sum"), outcome_season=("outcome_season", "first")).reset_index()
    return g[g["bf"] > 0]


def shrink(g: pd.DataFrame) -> pd.DataFrame:
    """Shrunken K-BB% (`y`) and xwOBA (`y_xwoba`), relative to the league."""
    ks = load_context("mlb")["var"].pivot(index="season", columns="metric", values="k")
    g, den = g.copy(), {"k": "bf", "bb": "bf", "xwoba": "xw_d"}
    for m in OUTCOME_RATES:
        n, tot, k = g[den[m]], g[f"{m}_adj"], g["outcome_season"].map(ks[m])
        by = g["outcome_season"]
        mean = tot.groupby(by).transform("sum") / n.groupby(by).transform("sum")
        g[f"{m}_y"] = (tot + k * mean) / (n + k)
    g["y"], g["y_xwoba"] = g["k_y"] - g["bb_y"], g["xwoba_y"]
    return g[["season", "pitcher", "bf", "outcome_season", "y", "y_xwoba"]]


def same_period_table(level: str, unlock: bool = False, invent=None) -> pd.DataFrame:
    """Odd-game stuff and results -> even-game K-BB%, within one season.

    level "mlb": non-study pitchers (rehearsal). level "aaa": pre-debut and light-MLB
    pitchers with enough as-of pitches; stays unread until the locked test. `invent`
    (a random generator) replaces the real even-game results for the dry run.
    """
    if level == "aaa" and not unlock and invent is None:
        raise PermissionError("the Triple-A same-period split stays unread until the locked test")
    from ..data.common import PROCESSED
    from ..features.results_baseline import RESULTS_FEATURES, ages, asof_pa, roles, summarize
    from ..models.arsenal import (OUT as ARSENAL, aaa_pitches, add_halves, components, exposure, mlb_pitches,
                                  pitch_type_norms, score)
    import json

    cfg = load_config()
    ctx, pool = load_context(level), pd.read_parquet(PROCESSED / "scope_pool.parquet")
    weights, study = pd.read_csv(ARSENAL / "weights.csv"), study_pitchers()
    version = json.loads((PROCESSED / "offset_decision.json").read_text())["aaa_version"]
    out = []
    for s in (range(2021, 2026) if level == "mlb" else cfg["seasons"]["aaa_locked_test"]):
        mlb = {s: mlb_pitches(s)}
        norms, expo = pitch_type_norms(mlb, study), exposure(mlb, study)
        if level == "mlb":
            p = mlb[s][~mlb[s]["pitcher"].isin(study)]
            pa = pd.read_parquet(OUT / f"pa_mlb_{s}.parquet")
            light = set()
        else:
            q = pool[(pool["season"] == s) & pool["group"].isin(["pre_debut", "light_mlb"])
                     & (pool["aaa_pitches_asof"] >= cfg["population"]["min_aaa_pitches"])]
            p = aaa_pitches(s, version)
            p, pa = p[p["pitcher"].isin(set(q["pitcher"]))], asof_pa(s, pool)
            light = set(q.loc[q["group"] == "light_mlb", "pitcher"])
        n = p.groupby("pitcher").size()
        p = add_halves(p[p["pitcher"].isin(n[n >= cfg["population"]["min_aaa_pitches"]].index)])
        pa = pa.merge(p[["pitcher", "game_pk", "half"]].drop_duplicates(), on=["pitcher", "game_pk"])
        odd, even = pa[pa["half"] == "odd"], pa[pa["half"] == "even"]
        r = roles(odd)[["season", "pitcher", "role"]]
        x = summarize(odd, ctx)[["season", "pitcher"] + RESULTS_FEATURES].merge(r, on=["season", "pitcher"])
        c = components(p[p["half"] == "odd"], ["season", "pitcher"], norms, expo, cfg["arsenal_score"]).merge(r, on=["season", "pitcher"])
        x = x.merge(score(c, weights, s, c["role"])[["season", "pitcher", "arsenal_score"]], on=["season", "pitcher"])
        if invent is None:
            y = summarize(even, ctx, metrics=("k", "bb"))[["season", "pitcher", "pa", "kbb_eb"]].rename(columns={"pa": "bf", "kbb_eb": "y"})
        else:
            y = even.groupby(["season", "pitcher"])["pa"].sum().rename("bf").reset_index()
            y["y"] = invent.normal(0, 0.05, len(y))
        x = x.merge(y[y["bf"] >= cfg["comparison"]["same_period_min_even_bf"]], on=["season", "pitcher"])
        x["is_light_mlb"] = x["pitcher"].isin(light).astype(float)
        out.append(x)
    t = pd.concat(out, ignore_index=True)
    t["age"], t["is_sp"], t["weight"] = ages(t), t["role"].eq("SP").astype(float), 1.0
    t["fold"] = t["pitcher"].map(pd.read_parquet(PROCESSED / "pitcher_folds.parquet").set_index("pitcher")["fold"])
    return t
