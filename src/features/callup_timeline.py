"""Step 5a: who could have been called up, and what was known about them, when.

Builds one row per at-risk pitcher per half-month (analysis plan, section 9).

A pitcher-season enters the day after its 300th usable Triple-A pitch and leaves
at the MLB outcome (debut or return), when the pitcher's next Triple-A season
reaches 300 pitches, or at the end of the following MLB season. The outcomes in
the timeline must be exactly the study sample; the script stops if they aren't.

Every covariate is measured at the start of the half-month:
  * Arsenal Score and stat line from earlier pitches only,
  * 40-man status from transactions at least 14 days old, so the move that comes
    with a call-up doesn't count,
  * parent club: pitchers placed on the MLB injured list in the last 30 days
    (relative to the other clubs) and winning percentage to date,
  * whether the pitcher has thrown in Triple-A in the last 21 days.

Only the date of a pitcher's MLB outcome is used, never his MLB results.

Outputs (data/processed/callup/):
  timeline.parquet   at-risk half-months with covariates and the event flag
  rows.parquet       one row per pitcher-season in the population, final covariates

Usage (from the repo root):
    python -m src.features.callup_timeline
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..data.common import INTERIM, PROCESSED, load_config
from ..models.arsenal import aaa_pitches, components, exposure, mlb_pitches, pitch_type_norms, score, study_pitchers
from .results_baseline import RESULTS_FEATURES, ages, asof_pa, summarize
from .results_context import OUT as RESULTS, load_context

OUT = PROCESSED / "callup"
SEASONS = range(2023, 2027)
LAST_YEAR = 2026
RATES = ("k", "bb", "whiff", "csw", "zone", "edge")
EDGES = ["03-15", "04-16", "05-01", "05-16", "06-01", "06-16", "07-01", "07-16", "08-01", "08-16", "09-01", "09-16", "10-06"]
# 40-man roster: transaction codes that put a pitcher on it or take him off it
ON_40 = {"SE", "OPT", "CU", "CLW", "R5"}
OFF_40 = {"OUT", "DES", "REL", "DFA", "RET"}


def grid(year: int) -> list[tuple]:
    e = [pd.Timestamp(f"{year}-{x}") for x in EDGES]
    return list(zip(e[:-1], e[1:]))


def season_days(start: pd.Timestamp, stop: pd.Timestamp) -> float:
    """Days of [start, stop) inside the MLB regular season."""
    lo, hi = pd.Timestamp(f"{start.year}-03-28"), pd.Timestamp(f"{start.year}-10-01")
    return max((min(stop, hi) - max(start, lo)).days, 0)


# ------------------------------------------------------------------ population
def population(cfg) -> pd.DataFrame:
    """Rows, entry dates and exits."""
    need = cfg["population"]["min_aaa_pitches"]
    pool = pd.read_parquet(PROCESSED / "scope_pool.parquet")
    entry = []
    for s in SEASONS:
        d = pd.read_parquet(PROCESSED / f"pitches_aaa_{s}.parquet", columns=["pitcher", "game_date", "usable"])
        g = d[d["usable"]].groupby(["pitcher", "game_date"]).size().rename("n").reset_index().sort_values(["pitcher", "game_date"])
        g["cum"] = g.groupby("pitcher")["n"].cumsum()
        first = g[g["cum"] >= need].drop_duplicates("pitcher")
        entry.append(pd.DataFrame({"season": s, "pitcher": first["pitcher"],
                                   "entry": pd.to_datetime(first["game_date"]) + pd.Timedelta(days=1)}))
    entry = pd.concat(entry, ignore_index=True)
    r = pool[pool["group"].isin(["pre_debut", "light_mlb"]) & (pool["aaa_pitches_asof"] >= need)]
    r = r.merge(entry, on=["season", "pitcher"], how="left")
    nxt = r[["season", "pitcher", "entry"]].assign(season=r["season"] - 1).rename(columns={"entry": "replaced"})
    r = r.merge(nxt, on=["season", "pitcher"], how="left")
    r["horizon"] = pd.to_datetime((r["season"] + 1).clip(upper=LAST_YEAR).astype(str) + "-10-06")
    r["end"] = r[["mlb_outcome_start", "replaced", "horizon"]].min(axis=1)
    r["selected"] = r["mlb_outcome_start"].notna() & (r["mlb_outcome_start"] == r["end"])
    r["was_replaced"] = ~r["selected"] & r["replaced"].notna() & (r["replaced"] == r["end"])
    return r.reset_index(drop=True)


def check_matches_study(rows: pd.DataFrame) -> None:
    s = pd.read_parquet(PROCESSED / "study_sample.parquet")
    s = s[s["split"].isin(["lock", "forward"])]
    a = set(zip(s["season"], s["pitcher"], s["mlb_outcome_start"]))
    sel = rows[rows["selected"]]
    b = set(zip(sel["season"], sel["pitcher"], sel["mlb_outcome_start"]))
    if a != b:
        raise SystemExit(f"timeline outcomes ({len(b)}) differ from the study sample ({len(a)}): "
                         f"{len(a - b)} missing, {len(b - a)} extra")
    print(f"timeline outcomes = study sample ({len(a)} outcomes)")


def half_months(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in rows.itertuples():
        for year in range(r.season, min(r.season + 1, LAST_YEAR) + 1):
            for i, (lo, hi) in enumerate(grid(year)):
                # an outcome on the first day of a half-month belongs to that half-month
                if hi <= r.entry or lo > r.end or (lo == r.end and not r.selected):
                    continue
                start, stop = max(lo, r.entry), min(hi, r.end)
                event = bool(r.selected and r.end < hi)
                full = min(hi, r.replaced) if pd.notna(r.replaced) else hi
                days = season_days(start, stop)
                if days == 0 and not event:
                    continue
                out.append((r.season, r.pitcher, int(year > r.season), i, lo, start, stop, event,
                            max(days, 0.5), max(season_days(start, full), 0.5),
                            bool(r.was_replaced and r.end <= hi)))
    return pd.DataFrame(out, columns=["season", "pitcher", "next_year", "half_month", "grid_start", "start", "stop", "event",
                                      "days", "full_days", "replaced_here"])


# ------------------------------------------------------------------ covariates
def performance(t: pd.DataFrame, rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Arsenal Score, stat line and role from pitches before each row's `start`."""
    version = json.loads((PROCESSED / "offset_decision.json").read_text())["aaa_version"]
    weights = pd.read_csv(PROCESSED / "arsenal" / "weights.csv")
    ctx, pool = load_context("aaa"), pd.read_parquet(PROCESSED / "scope_pool.parquet")
    out_study = study_pitchers()
    parts = []
    for s in SEASONS:
        mlb = {s: mlb_pitches(s)}
        norms, expo = pitch_type_norms(mlb, out_study), exposure(mlb, out_study)
        p, pa = aaa_pitches(s, version), asof_pa(s, pool)
        p["d"], pa["d"] = pd.to_datetime(p["game_date"]), pd.to_datetime(pa["game_date"])
        want = t[(t["season"] == s) & (t["next_year"] == 0)][["season", "pitcher", "start"]]
        # the final covariates of every row (all as-of pitches), also used for the following year
        final = rows.loc[rows["season"] == s, ["season", "pitcher"]].assign(start=pd.Timestamp("2100-01-01"))
        want = pd.concat([want, final], ignore_index=True).sort_values(["pitcher", "start"])
        want["j"] = want.groupby("pitcher").cumcount()
        for _, w in want.groupby("j"):
            cut = w.set_index("pitcher")["start"]
            a, b = p[p["d"] < p["pitcher"].map(cut)], pa[pa["d"] < pa["pitcher"].map(cut)]
            g = b.groupby(["pitcher", "game_pk"])["game_started"].any().groupby("pitcher").mean()
            res = summarize(b, ctx, metrics=RATES)[["season", "pitcher", "pa", "kbb_eb"] + RESULTS_FEATURES]
            c = components(a, ["season", "pitcher"], norms, expo, cfg["arsenal_score"])
            c["role"] = np.where(c["pitcher"].map(g).fillna(0) >= 0.5, "SP", "RP")
            sc = score(c, weights, s, c["role"])[["season", "pitcher", "role", "arsenal_score", "n_pitches"]]
            parts.append(w.drop(columns="j").merge(sc, on=["season", "pitcher"]).merge(res, on=["season", "pitcher"]))
        print(f"  {s}: covariates for {want['pitcher'].nunique():,} pitchers at {len(want):,} dates", flush=True)
    return pd.concat(parts, ignore_index=True)


def transactions() -> pd.DataFrame:
    t = pd.read_parquet(INTERIM / "statsapi_transactions.parquet")
    t = t[t["player_id"].notna()].copy()
    t["pitcher"], t["when"] = t["player_id"].astype("int64"), pd.to_datetime(t["date"], errors="coerce")
    t["description"] = t["description"].fillna("")
    return t.dropna(subset=["when"])


def on_40man(want: pd.DataFrame, tx: pd.DataFrame, lag: int) -> np.ndarray:
    """1 if the pitcher's last roster move at least `lag` days before `start` left him on a 40-man."""
    mlb = _mlb_teams()
    t = tx[tx["type_code"].isin(ON_40 | OFF_40 | {"SFA"})].copy()
    major_deal = t["type_code"].eq("SFA") & t["to_team_id"].isin(mlb) & ~t["description"].str.contains("minor league")
    t["on"] = (t["type_code"].isin(ON_40) | major_deal).astype(float)
    t = t.sort_values(["when", "transaction_id"])[["pitcher", "when", "on"]]
    q = want[["pitcher", "start"]].assign(when=want["start"] - pd.Timedelta(days=lag), i=np.arange(len(want))).sort_values("when")
    m = pd.merge_asof(q, t, on="when", by="pitcher", direction="backward")
    return m.sort_values("i")["on"].fillna(0.0).to_numpy()


def _mlb_teams() -> set:
    t = pd.read_parquet(INTERIM / "statsapi_teams.parquet")
    return set(t.loc[t["level"] == "mlb", "team_id"])


def triple_a_games() -> pd.DataFrame:
    """Each pitcher's Triple-A games with his parent club."""
    tm = pd.read_parquet(INTERIM / "statsapi_teams.parquet")
    parent = tm[tm["level"] == "aaa"].drop_duplicates(["season", "team_id"]).set_index(["season", "team_id"])["parent_org_id"]
    parts = []
    for s in SEASONS:
        d = pd.read_parquet(PROCESSED / f"pitches_aaa_{s}.parquet",
                            columns=["game_pk", "game_date", "pitcher", "inning_topbot", "home_team_id", "away_team_id", "p_throws"])
        d = d.drop_duplicates(["game_pk", "pitcher"])
        team = np.where(d["inning_topbot"].eq("Top"), d["home_team_id"], d["away_team_id"])
        parts.append(pd.DataFrame({"pitcher": d["pitcher"], "last_game": pd.to_datetime(d["game_date"]),
                                   "p_throws": d["p_throws"].astype(str),
                                   "parent": [parent.get((s, x), np.nan) for x in team]}))
    return pd.concat(parts, ignore_index=True).sort_values("last_game")


def parent_need(want: pd.DataFrame, tx: pd.DataFrame, days: int) -> np.ndarray:
    """Pitchers the parent club put on the MLB injured list in the last `days`, minus the average club."""
    mlb = _mlb_teams()
    il = tx[tx["to_team_id"].isin(mlb) & tx["description"].str.contains(r"placed [RL]HP .* on the .*injured list", regex=True)]
    out = {}
    for d in want["start"].unique():
        c = il[(il["when"] < d) & (il["when"] >= d - pd.Timedelta(days=days))].groupby("to_team_id").size()
        c = c.reindex(sorted(mlb), fill_value=0)
        out[d] = c - c.mean()
    return np.array([out[d].get(p, 0.0) for d, p in zip(want["start"], want["parent"])])


def parent_record(want: pd.DataFrame) -> np.ndarray:
    """Parent club's winning percentage this season to date, pulled toward .500 (30 games)."""
    sched = pd.read_parquet(INTERIM / "statsapi_schedule.parquet")
    sched = sched[(sched["level"] == "mlb") & (sched["game_type"] == "R")].drop_duplicates("game_pk", keep="last")
    parts = []
    for y in SEASONS:
        g = pd.read_parquet(INTERIM / f"savant_mlb_{y}.parquet", columns=["game_pk", "game_date", "post_home_score", "post_away_score"])
        g = g.groupby("game_pk").agg(d=("game_date", "first"), h=("post_home_score", "max"), a=("post_away_score", "max")).reset_index()
        g = g.merge(sched[["game_pk", "home_team_id", "away_team_id"]], on="game_pk")
        g["d"] = pd.to_datetime(g["d"])
        for side, win in [("home_team_id", g["h"] > g["a"]), ("away_team_id", g["a"] > g["h"])]:
            parts.append(pd.DataFrame({"team": g[side], "d": g["d"], "w": win.astype(int), "year": y}))
    g = pd.concat(parts).sort_values(["team", "d"])
    out = []
    by = {k: (v["d"].to_numpy(), v["w"].cumsum().to_numpy()) for k, v in g.groupby(["team", "year"])}
    for d, p in zip(want["start"], want["parent"]):
        ds, w = by.get((p, d.year), (np.array([], dtype="datetime64[ns]"), np.array([])))
        n = int(np.searchsorted(ds, np.datetime64(d)))
        out.append(((w[n - 1] if n else 0) + 15) / (n + 30))
    return np.array(out)


def add_context(x: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Roster status, parent club and activity at `start`."""
    sel, tx, games = cfg["selection"], transactions(), triple_a_games()
    x = x.reset_index(drop=True)
    x["on_40man"] = on_40man(x, tx, sel["roster_lag_days"])
    q = x[["pitcher", "start"]].assign(i=np.arange(len(x))).sort_values("start")
    m = pd.merge_asof(q, games, left_on="start", right_on="last_game", by="pitcher", allow_exact_matches=False).sort_values("i")
    x["parent"], x["is_lhp"] = m["parent"].to_numpy(), (m["p_throws"] == "L").astype(float).to_numpy()
    # in the opening stretch, "active" means he was still pitching when the last Triple-A season ended
    opening = x["half_month"].eq(0) & x["next_year"].eq(1)
    ref = x["start"].where(~opening, pd.to_datetime((x["start"].dt.year - 1).astype(str) + "-09-25"))
    x["active"] = ((ref - m["last_game"].to_numpy()).dt.days <= sel["active_days"]).astype(float)
    x["parent_need"] = parent_need(x, tx, sel["need_days"])
    x["parent_winpct"] = parent_record(x)
    return x


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = population(cfg)
    check_matches_study(rows)
    t = half_months(rows)
    perf = performance(t, rows, cfg)
    final = perf[perf["start"] == pd.Timestamp("2100-01-01")].drop(columns="start")
    y1 = t[t["next_year"] == 0].merge(perf, on=["season", "pitcher", "start"], how="left")
    y2 = t[t["next_year"] == 1].merge(final, on=["season", "pitcher"], how="left")
    x = pd.concat([y1, y2], ignore_index=True)
    static = rows[["season", "pitcher", "group"]].assign(age=ages(rows), is_light_mlb=rows["group"].eq("light_mlb").astype(float))
    x = add_context(x.merge(static, on=["season", "pitcher"]), cfg)
    x["is_sp"] = x["role"].eq("SP").astype(float)
    x = x.sort_values(["season", "pitcher", "start"]).reset_index(drop=True)
    if int(x["event"].sum()) != int(rows["selected"].sum()):
        raise SystemExit("some outcomes fell outside every half-month")
    x.to_parquet(OUT / "timeline.parquet", index=False)

    # final covariates: everything known at the outcome (or at the end of the row's Triple-A season)
    r = rows.merge(final, on=["season", "pitcher"], how="left").merge(static.drop(columns="group"), on=["season", "pitcher"])
    r["is_sp"] = r["role"].eq("SP").astype(float)
    last = x.drop_duplicates(["season", "pitcher"], keep="last")[["season", "pitcher", "is_lhp"]]
    r = r.merge(last, on=["season", "pitcher"], how="left")
    r["start"] = r["end"]
    r["on_40man"] = on_40man(r, transactions(), cfg["selection"]["roster_lag_days"])
    r.drop(columns="start").to_parquet(OUT / "rows.parquet", index=False)

    feats = ["arsenal_score", "kbb_eb", "age", "is_lhp", "on_40man", "active", "parent_need", "parent_winpct"] + RESULTS_FEATURES
    print(f"population: {len(rows):,} pitcher-seasons ({rows['pitcher'].nunique():,} pitchers), {int(rows['selected'].sum())} with an MLB outcome")
    print(f"timeline: {len(x):,} half-months, {int(x['event'].sum())} events, missing covariates: {int(x[feats].isna().sum().sum())}")


if __name__ == "__main__":
    main()
