"""Step 4d: checks on the results baseline -> docs/analysis/step4_report.md

Nothing here reads a study pitcher's MLB results, and nothing relates Triple-A
stuff to Triple-A results (that comparison stays unread until the locked test).

Usage (from the repo root):
    python -m src.evaluation.report_step4
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from ..data.common import DOCS, INTERIM, PROCESSED, get_snapshot, md_table
from ..features.results_baseline import (CONTACT_FEATURES, CONTEXT_FEATURES, RESULTS_FEATURES, asof_pa)
from ..features.results_context import METRICS, OUT, study_pitchers

LABEL = {"k": "K%", "bb": "BB%", "hr_bip": "HR per ball in play", "xwobacon": "xwOBA on contact", "xwoba": "xwOBA per PA",
         "whiff": "whiff per swing", "csw": "CSW per pitch", "zone": "zone rate", "edge": "edge rate"}
UNIT = {"k": "PA", "bb": "PA", "hr_bip": "balls in play", "xwobacon": "balls in play", "xwoba": "PA",
        "whiff": "swings", "csw": "pitches", "zone": "pitches", "edge": "pitches"}
MIN_BF = 150


def zone_systems() -> pd.DataFrame:
    a = pd.read_csv(OUT / "abs_games.csv")
    d = pd.to_datetime(a["game_date"])
    a["days"] = np.where(d.dt.dayofweek <= 3, "Mon-Thu", "Fri-Sun")
    a["period"] = np.select(
        [(a["season"] == 2023) & (d < "2023-04-25"), a["season"] == 2023, (a["season"] == 2024) & (d < "2024-06-25"), a["season"] == 2024],
        ["2023 before Apr 25", "2023 from Apr 25", "2024 before Jun 25", "2024 from Jun 25"], default=a["season"].astype(str))
    g = a.groupby(["period", "league", "days"]).agg(games=("full_abs", "size"), full_abs=("full_abs", "mean"),
                                                    match=("match", "sum"), takes=("takes", "sum")).reset_index()
    g["edge_calls_matching_zone"] = g["match"] / g["takes"]
    return g.drop(columns=["match", "takes"])


def variance_table() -> pd.DataFrame:
    v = pd.read_csv(OUT / "context_variance.csv")
    v = v[v["season"] == 2026]
    r = v.pivot(index="metric", columns="level", values=["k", "sd_pitcher", "sd_park"]).loc[list(METRICS)]
    t = pd.DataFrame({"rate": [LABEL[m] for m in r.index], "k unit": [UNIT[m] for m in r.index]})
    for lv, nm in [("aaa", "Triple-A"), ("mlb", "MLB")]:
        t[f"{nm} k"] = r[("k", lv)].round(0).astype(int).to_numpy()
        t[f"{nm} pitcher SD"] = r[("sd_pitcher", lv)].to_numpy()
        t[f"{nm} park SD"] = r[("sd_park", lv)].to_numpy()
    return t


def park_extremes(level: str, metric: str, n: int = 4) -> tuple[str, str]:
    p = pd.read_csv(OUT / "context_parks.csv")
    p = p[(p["level"] == level) & (p["metric"] == metric) & (p["cutoff"] == 2026) & p["in_season"]]
    p = p.assign(pct=100 * p["effect"] / p["league"]).sort_values("pct")
    f = lambda d: ", ".join(f"{v} {x:+.0f}%" for v, x in zip(d["venue"], d["pct"]))
    return f(p.tail(n)[::-1]), f(p.head(n))


def park_stability() -> pd.DataFrame:
    s = pd.read_csv(OUT / "park_single_season.csv")
    s = s[~((s["level"] == "mlb") & (s["season"] == 2020))]
    rows = []
    for m in METRICS:
        row = {"rate": LABEL[m]}
        for lv, nm in [("mlb", "MLB"), ("aaa", "Triple-A")]:
            a = s[(s["level"] == lv) & (s["metric"] == m)]
            b = a.merge(a.assign(season=a["season"] - 1), on=["season", "venue_id"], suffixes=("", "_next"))
            row[f"{nm} year-to-year r"] = b["raw"].corr(b["raw_next"])
        rows.append(row)
    return pd.DataFrame(rows)


def next_year() -> pd.DataFrame:
    """Does this year's K-BB% predict next year's better once adjusted? Non-study MLB pitchers."""
    b = pd.read_parquet(OUT / "baseline_mlb.parquet")
    team = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "team"])
    b = b.merge(team[team["level"] == "mlb"].drop(columns="level"), on=["season", "pitcher"])
    for c in ["k_raw", "bb_raw", "kbb_raw"]:
        lg = b.groupby("season").apply(lambda g: np.average(g[c], weights=g["pa"]), include_groups=False)
        b[c] -= b["season"].map(lg)
    nx = b[["season", "pitcher", "team", "pa", "kbb_raw"]].assign(season=b["season"] - 1)
    m = b[b["season"] >= 2021].merge(nx, on=["season", "pitcher"], suffixes=("", "_next"))
    m = m[m["pa_next"] >= MIN_BF]
    rows = []
    for nm, g in [(f"{MIN_BF}+ PA", m[m["pa"] >= MIN_BF]), (f"{MIN_BF}+ PA, changed teams", m[(m["pa"] >= MIN_BF) & (m["team"] != m["team_next"])]),
                  ("50-149 PA", m[m["pa"].between(50, MIN_BF - 1)])]:
        w = g["pa_next"]
        y = g["kbb_raw_next"]
        row = {"this year's sample": nm, "pitcher-seasons": len(g)}
        for v, lab in [("raw", "raw"), ("adj", "adjusted"), ("eb", "adjusted + shrunk")]:
            x = g[f"kbb_{v}"]
            row[f"error, {lab}"] = np.sqrt(np.average((y - x) ** 2, weights=w))
        for v, lab in [("raw", "raw"), ("adj", "adjusted"), ("eb", "adjusted + shrunk")]:
            x = g[f"kbb_{v}"]
            cx, cy = x - np.average(x, weights=w), y - np.average(y, weights=w)
            row[f"r, {lab}"] = np.average(cx * cy, weights=w) / np.sqrt(np.average(cx ** 2, weights=w) * np.average(cy ** 2, weights=w))
        rows.append(row)
    return pd.DataFrame(rows)


def leakage_checks(a: pd.DataFrame, m: pd.DataFrame) -> list[tuple[str, bool]]:
    study = study_pitchers()
    pool = pd.read_parquet(PROCESSED / "scope_pool.parquet")
    late = 0
    for s in sorted(pool["season"].unique()):
        pa = asof_pa(s, pool)
        cut = pa["pitcher"].map(pool[pool["season"] == s].set_index("pitcher")["mlb_outcome_start"])
        late += int((pd.to_datetime(pa["game_date"]) >= cut).sum())
    st = a[a["split"].isin(["lock", "forward"])]
    n_study = len(pd.read_parquet(PROCESSED / "study_sample.parquet"))
    feats = CONTEXT_FEATURES + RESULTS_FEATURES + CONTACT_FEATURES
    parks = pd.read_csv(OUT / "context_parks.csv")
    first = parks.groupby(["level", "venue_id"])["cutoff"].min()
    pa_first = {}
    for lv, ss in [("mlb", range(2020, 2027)), ("aaa", range(2023, 2027))]:
        for s in ss:
            for v in pd.read_parquet(OUT / f"pa_{lv}_{s}.parquet", columns=["venue_id"])["venue_id"].unique():
                pa_first.setdefault((lv, v), s)
    return [
        ("No Triple-A plate appearance on or after a pitcher's as-of date is in the table", late == 0),
        ("No study pitcher is in the MLB baseline table", not (set(m["pitcher"]) & study)),
        (f"Every study row has a baseline row ({len(st)} of {n_study})", len(st) == n_study),
        ("No missing model features in study rows", int(st[feats].isna().sum().sum()) == 0),
        ("Prior MLB stats of study pitchers not computed (locked)", not any(c.startswith("prior_") for c in a.columns)),
        ("No park has an effect before its first season in the data", all(first[k] >= s for k, s in pa_first.items() if k in first.index)),
    ]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    a = pd.read_parquet(OUT / "baseline_aaa.parquet")
    m = pd.read_parquet(OUT / "baseline_mlb.parquet")
    sr = pd.read_csv(OUT / "success_rule.csv")
    w = pd.read_csv(PROCESSED / "arsenal" / "weights.csv")
    checks = leakage_checks(a, m)
    names = pd.read_parquet(INTERIM / "statsapi_people.parquet").drop_duplicates("player_id").set_index("player_id")
    ncol = next(c for c in ["full_name", "name"] if c in names.columns)

    top = a[(a["season"] == 2026) & a["group"].isin(["pre_debut", "light_mlb"]) & (a["pitches"] >= 800)].nlargest(15, "kbb_eb").copy()
    top["name"] = top["pitcher"].map(names[ncol])
    top["PA"] = top["pa"].astype(int)
    top = top[["name", "role", "age", "PA", "k_raw", "bb_raw", "kbb_raw", "kbb_adj", "kbb_eb"]]

    st = a[a["split"].isin(["lock", "forward"])]
    desc = st.groupby(["split", "group"]).agg(rows=("pitcher", "size"), median_PA=("pa", "median"), median_age=("age", "median"),
                                              starters=("is_sp", "mean")).reset_index()
    desc["median_PA"] = desc["median_PA"].astype(int)
    ny = next_year()

    L = ["# Step 4: results-only baseline", "",
         f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}", "",
         "What stuff has to beat: a pitcher's Triple-A stat line, put on the same footing as the stuff grades "
         "(parks and context removed, as-of dates applied, small samples shrunk). No study pitcher's MLB results were read, and "
         "Triple-A stuff was not compared with Triple-A results.", "",
         "## 1. Which Triple-A games used full ABS", "",
         "Read from the calls: takes within 3 inches of the side edges match the rulebook zone about 99% of the time under full ABS and "
         "about 80% of the time with an umpire. Midweek games used full ABS; weekend games had umpires with challenges, until late June 2024.", "",
         md_table(zone_systems(), "{:.2f}"), "",
         "## 2. How much sample each rate needs", "",
         "`k` is the sample at which half of a pitcher's adjusted rate is signal. A rate is shrunk by n / (n + k). SDs are the true spread "
         "among pitchers and among parks, after removing noise.", "",
         md_table(variance_table(), "{:.4f}"), "",
         "## 3. Park effects", "",
         "Estimated only by comparing the same pitchers and batters across parks, using all seasons through 2026, then shrunk. Percent of the league rate.", ""]
    for lv, nm in [("mlb", "MLB"), ("aaa", "Triple-A")]:
        t = pd.DataFrame([{"rate": LABEL[x], "highest": park_extremes(lv, x)[0], "lowest": park_extremes(lv, x)[1]}
                          for x in ["k", "bb", "hr_bip", "whiff"]])
        L += [f"**{nm}**", "", md_table(t), ""]
    L += ["Stability: correlation between a park's unshrunk effect in one season and the next, each season estimated alone. "
          "Low values mean the effect is small relative to one season's noise, which is why effects are pooled and shrunk.", "",
          md_table(park_stability(), "{:.2f}"), "",
          "## 4. Does adjusting help?", "",
          f"Non-study MLB pitchers: this year's K-BB% against next year's **raw** K-BB% ({MIN_BF}+ PA next year), both relative to the league. "
          "Error is root mean squared error (lower is better).", "",
          md_table(ny, "{:.4f}"), "",
          "## 5. The baseline table", "",
          md_table(desc, "{:.2f}"), "",
          "Model features: " + ", ".join(f"`{f}`" for f in CONTEXT_FEATURES + RESULTS_FEATURES) + "; plus prior MLB K%, BB% and batters faced for "
          "light-MLB pitchers (built inside the locked test). The secondary outcome adds " + ", ".join(f"`{f}`" for f in CONTACT_FEATURES) + ".", "",
          "Best 2026 Triple-A stat lines, pre-debut and light-MLB pitchers with 800+ as-of pitches (`kbb_adj` and `kbb_eb` are relative to the Triple-A average):", "",
          md_table(top, "{:.3f}"), "",
          "## 6. Success rule", "",
          "Simulated locked tests (385 outcomes with their real numbers of MLB batters faced, cross-fit models). `true_gain` is the real reduction in squared error from adding stuff to results. "
          "The plan's rule is `pass_interval`; the earlier rule was `pass_interval_and_strong` (also at least 6.5%). "
          "The weighted columns assume call-up weights cost 25% of the sample.", "",
          md_table(sr, "{:.3f}"), "",
          "## 7. Arsenal Score update", "",
          "The Arsenal Score's K-BB% target is now context-adjusted, roles are as-of, and study pitchers are out of the pitch-type averages.", "",
          md_table(w[["cutoff", "role", "rows", "alpha", "cv_r2"]], "{:.3f}"), "",
          "## 8. Leakage checks", ""] + [f"- [{'x' if ok else ' '}] {t}" for t, ok in checks] + [""]
    path = DOCS / "analysis" / "step4_report.md"
    path.write_text("\n".join(L))
    for t, ok in checks:
        print("PASS" if ok else "FAIL", "-", t)
    print("wrote", path)
    if not all(ok for _, ok in checks):
        raise SystemExit("a leakage check failed")


if __name__ == "__main__":
    main()
