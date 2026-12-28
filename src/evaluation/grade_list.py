"""Grading a list one season later, and a dress rehearsal on past lists.

One grade per listed pitcher (analysis plan, section 12):
  50+ MLB batters next season   -> MLB K-BB% over the first 150, vs the MLB results-only projection
  else 100+ Triple-A batters    -> Triple-A K-BB%, vs the Triple-A results-only projection
  else                          -> not graded, counted but never scored
Grade = (actual - projection) / SD of that projection's errors.
List result = average grade of "stuff better" minus "results better", with a 95%
bootstrap interval over pitchers.

The dress rehearsal builds the 2023 and 2024 lists by the same rules and grades
them on 2024 and 2025. It is exploratory: it was run after the locked test, it
overlaps with it, and its projections leave out each pitcher's own fold. The 2025
list is not graded, because its 2026 MLB results belong to the forward test and
stay unread until after 2027.

Outputs: docs/analysis/step8_past_lists.md, data/processed/locked/past_lists.csv

Usage (from the repo root):
    python -m src.evaluation.grade_list
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from ..data.common import DOCS, PROCESSED, get_snapshot, load_config, md_table
from .outcomes import shrink, windows
from .projections import fit_frozen, predict, rows_with_priors, training_tables, triple_a_kbb
from .comparison import feature_sets
from .scouting_list import make_list
from ..features.results_baseline import CONTEXT_FEATURES, RESULTS_FEATURES

DRAWS = 10000


def next_season(e: pd.DataFrame, season: int, c: dict) -> pd.DataFrame:
    """Actual K-BB% next season at the level that counts. Refuses 2026+ MLB results until 2027 is in."""
    r = e[["season", "pitcher"]].assign(start=pd.Timestamp(f"{season + 1}-01-01"), end=pd.Timestamp(f"{season + 1}-12-31"))
    fwd = pd.read_parquet(PROCESSED / "study_sample.parquet")
    fwd = fwd[fwd["split"] == "forward"]
    if (fwd["mlb_outcome_start"].dt.year.min() if len(fwd) else 9999) <= season + 1:
        raise PermissionError("next season's MLB results belong to the forward test")
    m = shrink(windows(r, unlock_study=True))
    m = m[m["bf"] >= c["grade_min_mlb_bf"]][["pitcher", "bf", "y"]].assign(level="mlb")
    a = triple_a_kbb(season + 1, c["grade_min_aaa_bf"]).rename(columns={"aaa_bf": "bf"}).assign(level="aaa")
    a = a[a["pitcher"].isin(e["pitcher"]) & ~a["pitcher"].isin(m["pitcher"])]
    return e.merge(pd.concat([m, a], ignore_index=True), on="pitcher", how="left")


def grade(d: pd.DataFrame, rng) -> dict:
    """d: listed pitchers with list, level, y, projection, error_sd (level missing = ungraded)."""
    g = d[d["level"].notna()].copy()
    g["grade"] = (g["y"] - g["projection"]) / g["error_sd"]
    a, b = (g.loc[g["list"] == n, "grade"].to_numpy() for n in ["stuff_better", "results_better"])
    draw = lambda v: v[rng.integers(0, len(v), (DRAWS, len(v)))].mean(1)
    boot = draw(a) - draw(b)
    return {"listed": len(d), "graded": len(g), "stuff_better_n": len(a), "results_better_n": len(b), "stuff_better": a.mean(), "results_better": b.mean(),
            "difference": a.mean() - b.mean(), "lo95": np.percentile(boot, 2.5), "hi95": np.percentile(boot, 97.5),
            "stuff_beat_projection": (a > 0).mean(), "results_beat_projection": (b > 0).mean()}


def past_lists(cfg: dict, seasons=(2023, 2024), n_boot: int = 300) -> pd.DataFrame:
    c, al = cfg["scouting_list"], cfg["comparison"]["ridge_alphas"]
    rows = rows_with_priors()
    t, pairs = training_tables(rows, cfg)
    out = []
    for s in seasons:
        e = next_season(make_list(rows, cfg, s, n_boot), s, c)
        e["projection"], e["error_sd"] = np.nan, np.nan
        for lv, tab, cols in [("mlb", t, feature_sets("kbb")["results"]), ("aaa", pairs, CONTEXT_FEATURES + RESULTS_FEATURES)]:
            for k in sorted(e["fold"].unique()):  # projections never see the pitcher they are for
                i = e["level"].eq(lv) & e["fold"].eq(k)
                if i.any():
                    m = fit_frozen(tab[tab["fold"] != k], cols, al)
                    e.loc[i, "projection"], e.loc[i, "error_sd"] = predict(m, e[i]), m["error_sd"]
        out.append(e)
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    rng = np.random.default_rng(cfg["folds"]["seed"])
    e = past_lists(cfg)
    e.to_csv(PROCESSED / "locked" / "past_lists.csv", index=False)
    d = e[e["list"] != ""]
    res = {"2023 and 2024 lists": grade(d, rng), "2023 list": grade(d[d["season"] == 2023], rng), "2024 list": grade(d[d["season"] == 2024], rng),
           "graded in MLB": grade(d[d["level"].ne("aaa")], rng), "graded in Triple-A": grade(d[d["level"].ne("mlb")], rng)}
    tab = pd.DataFrame([{"lists": n, "graded": f"{r['stuff_better_n']} + {r['results_better_n']}", "stuff better: avg grade": r["stuff_better"],
                         "results better: avg grade": r["results_better"], "difference": r["difference"], "lo95": r["lo95"], "hi95": r["hi95"],
                         "stuff better: beat projection": r["stuff_beat_projection"], "results better: beat projection": r["results_beat_projection"]} for n, r in res.items()])
    # everyone gradable, listed or not: does a bigger gap go with a better grade?
    g = e[e["level"].notna()].copy()
    g["grade"] = (g["y"] - g["projection"]) / g["error_sd"]
    codes, ids = pd.factorize(g["pitcher"])
    slope = lambda w: np.polyfit(g["gap"], g["grade"], 1, w=np.sqrt(w))[0]
    boot = [slope(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[codes].astype(float) + 1e-12) for _ in range(2000)]
    n = d.groupby(["season", "list"]).agg(listed=("pitcher", "size"), graded=("level", "count")).reset_index()
    L = ["# Step 8: how past lists would have done", "", f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}", "",
         "**Exploratory.** Run after the locked test, on pitchers that overlap with it, so it is a check on the grading method and not independent evidence. "
         "The 2023 and 2024 lists are built by the same rules as the 2026 list and graded on the following season. The 2025 list is left out because its 2026 MLB results belong to the forward test.", "",
         "Grades are in SDs of the projection's usual error: 0 = did what his stat line projected, positive = better.", "",
         md_table(tab, "{:.2f}"), "", "Listed and graded:", "", md_table(n), "",
         f"All {len(g)} gradable pitchers, listed or not: each extra SD of gap goes with {slope(np.ones(len(g))):+.3f} in grade, 95% interval [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}].", ""]
    (DOCS / "analysis" / "step8_past_lists.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
