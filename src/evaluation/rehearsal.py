"""Step 6b: MLB-only rehearsal of the locked test.

Runs the locked test's own code on MLB pitchers outside the study: this season's
stuff and results -> K-BB% over the first 150 batters of next season, for
2021-25 (analysis plan, section 2). Study pitchers are excluded everywhere.

  * Pitchers with 1-130 prior MLB batters and a 2020+ debut play the part of
    light-MLB pitchers, with their prior MLB stats.
  * Weights = 1 / chance of pitching in MLB again next season (cross-fit
    logistic regression), trimmed as in the plan.

Differences from the real test: these are MLB pitchers, most of them
established, and the four Arsenal Score weights were fit on pitchers like these,
so the result says the machinery works, not what the Triple-A answer will be.

Outputs: data/processed/rehearsal/table.parquet, docs/analysis/step6_rehearsal.md

Usage (from the repo root):
    python -m src.evaluation.rehearsal
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..data.common import DOCS, INTERIM, PROCESSED, get_snapshot, load_config, md_table
from ..features.callup_timeline import OUT as CALLUP
from ..features.results_baseline import CONTEXT_FEATURES, PRIOR_MLB_FEATURES, RESULTS_FEATURES, prior_mlb
from ..features.results_context import OUT as RESULTS, study_pitchers
from .comparison import STUFF, Comparison, feature_sets, trim_weights
from .outcomes import same_period_table, shrink, windows
from .run_comparison import render, run

OUT = PROCESSED / "rehearsal"
DRAWS, SHORT_PA = 300, 300


def build(cfg) -> pd.DataFrame:
    """Every non-study MLB pitcher-season with 300+ pitches, 2021-25."""
    b = pd.read_parquet(RESULTS / "baseline_mlb.parquet")
    s = pd.read_parquet(PROCESSED / "arsenal" / "scores_mlb.parquet", columns=["season", "pitcher", "arsenal_score", "n_pitches"])
    t = b.merge(s, on=["season", "pitcher"])
    t = t[t["season"].isin(cfg["rehearsal"]["seasons"]) & (t["n_pitches"] >= cfg["population"]["min_aaa_pitches"])].reset_index(drop=True)
    assert not set(t["pitcher"]) & study_pitchers()
    # light-MLB stand-ins and their prior MLB stats
    bf = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "bf"])
    bf = bf[bf["level"] == "mlb"].sort_values("season")
    before = t[["season", "pitcher"]].merge(bf.drop(columns="level"), on="pitcher", suffixes=("", "_h"))
    before = before[before["season_h"] < before["season"]].groupby(["season", "pitcher"])["bf"].sum()
    prior = before.reindex(pd.MultiIndex.from_frame(t[["season", "pitcher"]])).fillna(0).to_numpy()
    ppl = pd.read_parquet(INTERIM / "statsapi_people.parquet").drop_duplicates("player_id").set_index("player_id")["mlb_debut_date"]
    debut = pd.to_datetime(t["pitcher"].map(ppl), errors="coerce")
    pop = cfg["population"]
    t["is_light_mlb"] = ((prior > 0) & (prior <= pop["light_mlb_max_bf"]) & (debut >= pop["light_mlb_min_debut"])).astype(float)
    t = t.merge(prior_mlb(t[["season", "pitcher"]]), on=["season", "pitcher"])
    for c in PRIOR_MLB_FEATURES:
        t[c] = t[c] * t["is_light_mlb"]
    t["fold"] = t["pitcher"].map(pd.read_parquet(PROCESSED / "pitcher_folds.parquet").set_index("pitcher")["fold"])
    # outcomes and the chance of having one
    t["start"], t["end"] = pd.to_datetime((t["season"] + 1).astype(str) + "-01-01"), pd.to_datetime((t["season"] + 1).astype(str) + "-12-31")
    y = shrink(windows(t[["season", "pitcher", "start", "end"]]))
    t = t.merge(y, on=["season", "pitcher"], how="left")
    t["back"] = t["y"].notna()
    X = t[CONTEXT_FEATURES + RESULTS_FEATURES + STUFF].assign(age2=(t["age"] - 28) ** 2).to_numpy(float)
    X, p = (X - X.mean(0)) / X.std(0), np.empty(len(t))
    for k in t["fold"].unique():
        te = (t["fold"] == k).to_numpy()
        p[te] = LogisticRegression(C=1.0, max_iter=1000).fit(X[~te], t["back"][~te]).predict_proba(X[te])[:, 1]
    t["p_back"], t["ipw"] = p, 1 / p
    return t


def small_samples(t: pd.DataFrame, cfg: dict, n: int) -> pd.DataFrame:
    """What the locked test's sample size would show if Triple-A behaved like this."""
    rng, sets, rows = np.random.default_rng(5), feature_sets("kbb"), []
    ids = t["pitcher"].unique()
    size = t.groupby("pitcher").size()
    for _ in range(DRAWS):
        order = rng.permutation(ids)
        take = order[: int(np.searchsorted(size.loc[order].cumsum().to_numpy(), n)) + 1]
        d = t[t["pitcher"].isin(take)].copy()
        d["weight"] = trim_weights(d["ipw"], cfg["selection"]["ipw_trim_percentile"])
        c = Comparison(d, sets, cfg["comparison"]["ridge_alphas"]).bootstrap(300, rng)
        rows.append((c.gain(), c.gain_interval(cfg["comparison"]["interval"])[0] > 0, c.stuff_coefficient()["lo98"] > 0 and c.gain() > 0))
    return pd.DataFrame(rows, columns=["gain", "interval", "passed"])


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    full = build(cfg)
    full.to_parquet(OUT / "table.parquet", index=False)
    t = full[full["back"]].reset_index(drop=True)
    print(f"rehearsal: {len(full):,} pitcher-seasons, {len(t):,} pitched in MLB again the next year", flush=True)
    r = run(t, same_period_table("mlb"), cfg)
    sm = small_samples(t, cfg, 385)
    # Triple-A stat lines are short (median about 170 PA), which leaves more room for stuff
    short = t[t["pa"] <= SHORT_PA].copy()
    short["weight"] = trim_weights(short["ipw"], cfg["selection"]["ipw_trim_percentile"])
    sc = Comparison(short, feature_sets("kbb"), cfg["comparison"]["ridge_alphas"]).bootstrap(cfg["comparison"]["bootstrap"], np.random.default_rng(6))
    sg, si, ss = sc.gain(), sc.gain_interval(cfg["comparison"]["interval"]), sc.stuff_coefficient()
    ic, tc = pd.read_csv(CALLUP / "interval_check.csv"), pd.read_csv(CALLUP / "test_check.csv")
    intro = [f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}", "",
             "The locked test's own code, run on MLB pitchers **outside** the study: this season's stuff and results predicting K-BB% over the first 150 "
             "batters of next season (2021-25). It checks the machinery. It is not a preview of the Triple-A answer: these are mostly established MLB pitchers, "
             "and the Arsenal Score's four weights were fit on pitchers like them.", "",
             f"{len(full):,} pitcher-seasons, of which {t.shape[0]:,} pitched in MLB again the next season ({int(t['is_light_mlb'].sum())} standing in for light-MLB pitchers)."]
    L = render(r, "Step 6: MLB-only rehearsal", intro)
    L += ["## With short stat lines, like Triple-A's", "",
          f"Only pitcher-seasons with {SHORT_PA} or fewer batters faced ({len(short):,}, median {short['pa'].median():.0f}; the locked sample's median is about 170): "
          f"gain {sg:.1%} [{si[0]:.1%}, {si[1]:.1%}], weight on stuff {100 * ss['estimate']:+.2f} points per SD, 98% interval [{100 * ss['lo98']:+.2f}, {100 * ss['hi98']:+.2f}].", "",
          "## At the locked test's size", "",
          f"{DRAWS} random subsamples of about 385 outcomes: the middle 95% of measured gains runs from {sm['gain'].quantile(.025):.1%} to {sm['gain'].quantile(.975):.1%}. "
          f"The success rule would pass {sm['passed'].mean():.0%} of them. (The rule it replaced, an interval on the gain above zero, would pass {sm['interval'].mean():.0%}.)", "",
          "## Choosing the interval and the test", "",
          "Simulated worlds with a known truth (real Triple-A population and call-up odds, invented MLB talent, realistic batters faced). "
          "`coverage` is how often a 95% interval contains the world's average estimate.", "",
          md_table(ic[["world", "interval", "true_gain", "mean_estimate", "coverage", "pass_rate", "width"]], "{:.3f}"), "",
          f"Chosen by the rule in the plan: **version {cfg['comparison']['interval']}**.", "",
          "How often each test says stuff adds something. In the two \"nothing\" worlds that is a false alarm (2,000 simulated tests for the stuff-weight and Clark-West columns); elsewhere it is a correct detection.", "",
          md_table(tc, "{:.3f}"), ""]
    path = DOCS / "analysis" / "step6_rehearsal.md"
    path.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
