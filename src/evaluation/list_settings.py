"""Step 7a: numbers behind the 2026 scouting-list settings.

Prints and saves counts only, never names, so no pitcher's place on the list is
known before the locked test.

  * How precise the Arsenal Score is at each pitch count (from step 3).
  * How many 2026 pitchers have a clear gap between stuff and results, at
    different gap sizes, using a game-level bootstrap.
  * How many pitchers like them could be graded a year later: in 2023-25, how
    often a pitcher not yet called up faced MLB or Triple-A batters the next
    season (playing time only, no performance).

Outputs: docs/analysis/step7_list_settings.md and data/processed/callup/list_*.csv

Usage (from the repo root):
    python -m src.evaluation.list_settings
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from ..data.common import DOCS, PROCESSED, get_snapshot, load_config, md_table
from ..features.callup_timeline import OUT
from ..features.results_baseline import asof_pa
from ..features.results_context import adjusted_parts, load_context
from ..models.arsenal import aaa_pitches, components, exposure, mlb_pitches, pitch_type_norms, score, study_pitchers

BOOT = 200


def eligible(rows: pd.DataFrame, season: int = 2026) -> pd.DataFrame:
    """Pitchers in that season's population with no MLB outcome by the end of it."""
    r = rows[rows["season"] == season]
    return r[~(r["selected"] & (r["mlb_outcome_start"].dt.year == season))]


def gap_draws(rows: pd.DataFrame, cfg: dict, n_boot: int = BOOT, seed: int = 1, season: int = 2026) -> tuple[pd.Series, np.ndarray]:
    """Point gap and bootstrap gaps (pitchers x draws): stuff minus results, each in SDs
    among eligible pitchers of the same role. Whole games are resampled."""
    s, rng = season, np.random.default_rng(seed)
    ids = rows["pitcher"].to_numpy()
    version = json.loads((PROCESSED / "offset_decision.json").read_text())["aaa_version"]
    mlb, study = {s: mlb_pitches(s)}, study_pitchers()
    norms, expo = pitch_type_norms(mlb, study), exposure(mlb, study)
    weights, ctx = pd.read_csv(PROCESSED / "arsenal" / "weights.csv"), load_context("aaa")
    role = rows.set_index("pitcher")["role"]
    p = aaa_pitches(s, version)
    p = p[p["pitcher"].isin(ids)].reset_index(drop=True)
    pa = asof_pa(s, pd.read_parquet(PROCESSED / "scope_pool.parquet"))
    pa = adjusted_parts(pa[pa["pitcher"].isin(ids)], ctx, ("k", "bb"))
    k = ctx["var"][ctx["var"]["season"] == s].set_index("metric")["k"]
    g = pa.groupby(["pitcher", "game_pk"])[["pa", "k_adj", "bb_adj"]].sum().reset_index()
    where = p.groupby(["pitcher", "game_pk"]).indices

    def scores(games):
        a = score(c := components(p.iloc[np.concatenate([where[x] for x in zip(games["pitcher"], games["game_pk"]) if x in where])],
                                  ["season", "pitcher"], norms, expo, cfg["arsenal_score"]), weights, s, c["pitcher"].map(role))
        r = games.groupby("pitcher")[["pa", "k_adj", "bb_adj"]].sum()
        kbb = r["k_adj"] / (r["pa"] + k["k"]) - r["bb_adj"] / (r["pa"] + k["bb"])
        return a.set_index("pitcher")["arsenal_score"].reindex(ids), kbb.reindex(ids)

    a0, r0 = scores(g)
    rl = role.reindex(ids)
    ms = {n: (v.groupby(rl).transform("mean"), v.groupby(rl).transform("std")) for n, v in [("a", a0), ("r", r0)]}
    gap = lambda a, r: (a - ms["a"][0]) / ms["a"][1] - (r - ms["r"][0]) / ms["r"][1]
    by = g.groupby("pitcher").indices
    draws = np.empty((len(ids), n_boot))
    for b in range(n_boot):
        pick = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in by.values()])
        draws[:, b] = gap(*scores(g.iloc[pick])).to_numpy()
    return gap(a0, r0), draws


def gradable(rows: pd.DataFrame, g: dict) -> pd.DataFrame:
    app = pd.read_parquet(PROCESSED / "appearances.parquet", columns=["level", "season", "pitcher", "bf", "neutral_site", "rehab", "game_date"])
    app = app[~app["neutral_site"] & ~app["rehab"].astype(bool)]
    bf = app.groupby(["level", "season", "pitcher"])["bf"].sum()
    out = []
    for s in (2023, 2024, 2025):
        r = rows[rows["season"] == s]
        w = r[~(r["selected"] & (r["mlb_outcome_start"].dt.year == s))]  # not called up by season's end
        m = bf["mlb"].get(s + 1, pd.Series(dtype=float)).reindex(w["pitcher"]).fillna(0)
        a = bf["aaa"].get(s + 1, pd.Series(dtype=float)).reindex(w["pitcher"]).fillna(0)
        out.append({"season": s, "not_called_up": len(w), "mlb_next_year": (m > 0).mean(), "mlb_50bf_next_year": (m >= 50).mean(),
                    "aaa_100bf_next_year": (a >= 100).mean(), "gradable": ((m >= g["grade_min_mlb_bf"]) | (a >= g["grade_min_aaa_bf"])).mean()})
    return pd.DataFrame(out)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    rows = pd.read_parquet(OUT / "rows.parquet")
    e = eligible(rows)
    point, d = gap_draws(e, cfg)
    print(f"eligible 2026 pitchers: {len(e)} (typical bootstrap SD of the gap: {np.median(d.std(1)):.2f})")
    out = []
    for m in (0.5, 0.75, 1.0, 1.25, 1.5):
        up, down = (d > m).mean(1), (d < -m).mean(1)
        out.append({"gap_sd": m, **{f"stuff_better_{int(q * 100)}": int((up >= q).sum()) for q in (0.5, 0.8, 0.9)},
                    **{f"results_better_{int(q * 100)}": int((down >= q).sum()) for q in (0.5, 0.8, 0.9)}})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "list_gap_counts.csv", index=False)
    print(out.to_string(index=False))
    g = gradable(rows, cfg["scouting_list"])
    g.to_csv(OUT / "list_gradable.csv", index=False)
    print(g.round(2).to_string(index=False))
    st = pd.read_csv(PROCESSED / "arsenal" / "stabilization.csv")[["pitches_per_half", "pitcher_seasons", "arsenal_score", "kbb_pct"]]
    c = cfg["scouting_list"]
    label = {q: f"at least {q}% sure" for q in (50, 80, 90)}
    show = pd.DataFrame({"gap": out["gap_sd"].map("{:g} SD".format),
                         **{f"stuff better, {label[q]}": out[f"stuff_better_{q}"] for q in label},
                         **{f"results better, {label[q]}": out[f"results_better_{q}"] for q in label}})
    L = ["# Step 7: settings for the 2026 list", "", f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}", "",
         "Counts only. No names were printed or saved, so no pitcher's place on the list was known when the plan was frozen.", "",
         "## 1. Minimum pitches", "", f"Split-half reliability by pitch count (step 3). The list uses **{c['min_pitches']}**.", "", md_table(st, "{:.2f}"), "",
         "## 2. How big a gap", "", f"{len(e)} eligible 2026 pitchers. The typical uncertainty in one pitcher's gap is {np.median(d.std(1)):.2f} SD ({BOOT} game-level resamples). "
         f"The list uses **{c['gap_sd']:g} SD, at least {c['min_probability']:.0%} sure**.", "", md_table(show), "",
         "## 3. How many could be graded", "", "Pitchers in the same position in past years (300+ Triple-A pitches, not called up by season's end) and their playing time the next season. "
         f"Gradable = {c['grade_min_mlb_bf']}+ MLB batters or {c['grade_min_aaa_bf']}+ Triple-A batters.", "", md_table(g, "{:.2f}"), ""]
    (DOCS / "analysis" / "step7_list_settings.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
