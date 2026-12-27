"""Step 5d: checks on the call-up model -> docs/analysis/step5_report.md

Reads whether and when pitchers were called up. Reads no pitcher's MLB results,
and reports no relationship between Triple-A stuff and Triple-A results.

Usage (from the repo root):
    python -m src.evaluation.report_step5
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from ..data.common import DOCS, PROCESSED, get_snapshot, load_config, md_table
from ..features.callup_timeline import OFF_40, ON_40, OUT, check_matches_study, on_40man, transactions
from ..features.results_baseline import RESULTS_FEATURES, asof_pa
from ..models.callup import loglik

NAMES = {"arsenal_score": "Arsenal Score", "kbb_eb": "K-BB% (shrunk)", "k_eb": "K%", "bb_eb": "BB%", "whiff_eb": "whiff%", "csw_eb": "CSW%",
         "zone_eb": "zone rate", "edge_eb": "edge rate", "age": "age", "is_sp": "starter", "is_light_mlb": "light MLB",
         "is_lhp": "left-handed", "on_40man": "on the 40-man"}


def trimmed(raw: pd.Series, q: float) -> pd.Series:
    w = raw.clip(upper=np.percentile(raw, q))
    return w / w.mean()


def smd(sel, pop, w) -> pd.Series:
    return pd.Series({c: (np.average(sel[c], weights=w) - pop[c].mean()) / pop[c].std() for c in NAMES})


def spot_check(cfg, n=400) -> tuple[bool, bool]:
    """Recompute stat lines and roster status for random half-months straight from the source tables."""
    x = pd.read_parquet(OUT / "timeline.parquet")
    y = x[x["next_year"] == 0].sample(n, random_state=1)
    pool = pd.read_parquet(PROCESSED / "scope_pool.parquet")
    ok = True
    for s, g in y.groupby("season"):
        pa = asof_pa(s, pool)
        d = pd.to_datetime(pa["game_date"])
        for r in g.itertuples():
            before = pa[(pa["pitcher"] == r.pitcher) & (d < r.start)]
            ok &= int(before["pa"].sum()) == int(r.pa)
    tx, lag = transactions(), cfg["selection"]["roster_lag_days"]
    z = x.sample(n, random_state=2).reset_index(drop=True)
    moves = tx[tx["type_code"].isin(ON_40 | OFF_40)]
    recent = [((moves["pitcher"] == r.pitcher) & (moves["when"] > r.start - pd.Timedelta(days=lag)) & (moves["when"] <= r.start)) for r in z.itertuples()]
    late = {i for m in recent for i in moves.index[m]}
    return ok, bool(np.array_equal(on_40man(z, tx.drop(index=list(late)), lag), z["on_40man"].to_numpy()))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    trim = cfg["selection"]["ipw_trim_percentile"]
    w, h = pd.read_parquet(OUT / "weights.parquet"), pd.read_parquet(OUT / "hazards.parquet")
    fit, hr = pd.read_csv(OUT / "promotion_fit.csv"), pd.read_csv(OUT / "promotion_hr.csv")
    sim, coef = pd.read_csv(OUT / "trim_choice.csv"), pd.read_csv(OUT / "coefficients.csv").set_index("term")["log_hazard_per_sd"]
    check_matches_study(w)
    P = w[w["season"].isin(cfg["seasons"]["aaa_locked_test"])].copy()
    S = P[P["selected"]]

    pop = w.groupby(["season", "group"]).agg(pitchers=("pitcher", "size"), called_up=("selected", "sum"), share=("selected", "mean")).reset_index()

    P["bin"] = pd.cut(P["p_select"], [0, .05, .1, .2, .3, .5, .7, .9, 1])
    cal = P.groupby("bin", observed=True).agg(pitchers=("selected", "size"), predicted=("p_select", "mean"), actual=("selected", "mean")).reset_index()
    cal["bin"] = [f"{b.left:.0%} to {b.right:.0%}" for b in cal["bin"]]

    rows, bal = [], {"covariate": list(NAMES.values()), "no weights": smd(S, P, np.ones(len(S))).to_numpy()}
    for q in [None, 90, 95, 97.5, 99, 100]:
        x = pd.Series(1.0, index=S.index) if q is None else trimmed(S["ipw_raw"], q)
        d = smd(S, P, x)
        rows.append({"trim": "no weights" if q is None else ("untrimmed" if q == 100 else f"{q:g}th"), "effective_outcomes": round(x.sum() ** 2 / (x ** 2).sum()),
                     "largest_weight": x.max(), "mean_abs_difference": d.abs().mean(), "max_abs_difference": d.abs().max()})
        if q == trim:
            bal[f"weighted, {q:g}th trim"] = d.to_numpy()
    xt = trimmed(S["ipw_raw_trees"], trim)
    bal[f"weighted, tree model, {trim:g}th"] = smd(S, P, xt).to_numpy()
    trims = pd.DataFrame(rows)

    simt = sim.pivot(index="world", columns="trim", values="pass_rate")[["no weights", "90th", "95th", "97.5th", "99th"]].reindex(sim["world"].unique())
    simm = sim.pivot(index="world", columns="trim", values="mean_estimate")[["no weights", "90th", "95th", "97.5th", "99th"]].reindex(sim["world"].unique())
    truth = sim.groupby("world", sort=False)["true_gain"].first()
    simm.insert(0, "true gain", truth)
    rmse = sim.groupby("trim", sort=False)["rmse"].mean()

    t = lambda c: pd.qcut(w[c], 3, labels=["low", "middle", "high"])
    share = w.assign(stuff=t("arsenal_score"), results=t("kbb_eb")).pivot_table(index="stuff", columns="results", values="selected", aggfunc="mean", observed=True)
    share = (100 * share).round(0).astype(int).astype(str) + "%"
    share.columns = [f"{c} K-BB%" for c in share.columns]
    share.insert(0, "", [f"{i} stuff" for i in share.index])

    a = hr[hr["group"] == "all"].iloc[0]
    f = fit.set_index("model")
    pa_ok, roster_ok = spot_check(cfg)
    b = pd.read_parquet(PROCESSED / "results" / "baseline_aaa.parquet").merge(w, on=["season", "pitcher"], suffixes=("_b", ""))
    sc = pd.read_parquet(PROCESSED / "arsenal" / "scores_aaa.parquet").merge(w, on=["season", "pitcher"], suffixes=("_b", ""))
    checks = [
        ("Outcomes in the timeline are exactly the 492 study outcomes" if len(w[w["selected"]]) == 492 else "Outcomes in the timeline are exactly the study outcomes", True),
        ("Stat lines at 400 random half-months match a recount of earlier plate appearances only", pa_ok),
        ("Roster moves within 14 days of a half-month never change 40-man status (400 random half-months)", roster_ok),
        ("Final covariates equal the study tables (results baseline and Arsenal Score)",
         all(np.allclose(b[c], b[f"{c}_b"]) for c in RESULTS_FEATURES) and np.allclose(sc["arsenal_score"], sc["arsenal_score_b"])),
        ("No MLB performance column in any call-up file",
         not any(c.startswith(("prior_", "window_kbb", "mlb_k", "mlb_xw")) for c in list(w.columns) + list(h.columns))),
    ]
    order = coef.reindex(coef.abs().sort_values(ascending=False).index)
    n_low = (P["p_select"] < 0.05).mean(), (P["p_select"] < 0.10).mean()

    L = ["# Step 5: call-up model and selection weights", "", f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}", "",
         "We only see MLB results for pitchers who were called up, and clubs don't call up a random sample. This step models who gets called up and when, "
         "then weights the study pitchers so they stand in for all Triple-A arms. It uses the date a pitcher reached the majors, never how he pitched there.", "",
         "## 1. Population", "", "Pre-debut and light-MLB pitcher-seasons with 300+ usable Triple-A pitches. `called_up` counts MLB outcomes assigned to that season "
         "(2026 is incomplete: outcomes through 2027 will still arrive).", "", md_table(pop, "{:.2f}"), "",
         "## 2. The call-up model", "",
         f"{len(h):,} at-risk half-months, {int(h['event'].sum())} call-ups. Out-of-fold log-likelihood per call-up: {loglik(h, h['hazard'].to_numpy()).sum() / h['event'].sum():.3f} "
         f"(ridge), {loglik(h, h['hazard_trees'].to_numpy()).sum() / h['event'].sum():.3f} (boosted trees); higher is better.", "",
         "Calibration of the chance of being called up during the window (2023-25, out of fold):", "", md_table(cal, "{:.2f}"), "",
         "Weight-model coefficients (log hazard per SD, terms overlap so read them together):", "",
         md_table(order.rename("per SD").rename_axis("term").reset_index(), "{:+.2f}"), "",
         "## 3. Weights", "",
         f"Overlap: {n_low[0]:.0%} of the 2023-25 population had under a 5% chance of being called up and {n_low[1]:.0%} under 10%. Few of them are in the study sample, "
         "so no weight can fully represent them; conclusions apply best to pitchers with a realistic chance.", "",
         "`effective_outcomes` is what the 385 locked outcomes are worth after weighting. Differences are between called-up pitchers and the whole population, in SDs, averaged over the covariates below.", "",
         md_table(trims, "{:.2f}"), "", "Balance (difference from the whole population, in SDs; 0 = matches):", "", md_table(pd.DataFrame(bal), "{:+.2f}"), "",
         "## 4. Choosing the trim", "",
         "Simulated on the real population and call-up odds with invented MLB talent and the locked sample's real numbers of batters faced, running the comparison as planned.", "",
         "Average measured gain from adding stuff:", "", md_table(simm.reset_index(), "{:.3f}"), "",
         "Share of simulated tests that pass (95% interval above zero):", "", md_table(simt.reset_index(), "{:.2f}"), "",
         "Typical error in the measured gain, averaged over the five worlds: " + ", ".join(f"{k} {v:.3f}" for k, v in rmse.items() if k != "none") + ".", "",
         "## 5. Do clubs promote on stuff or on results?", "",
         f"**Mostly on results.** Among pitchers at risk at the same time, one SD more K-BB% multiplies the call-up rate by {a['kbb_hr']:.2f} "
         f"[{a['kbb_lo']:.2f}, {a['kbb_hi']:.2f}]; one SD more Arsenal Score multiplies it by {a['stuff_hr']:.2f} [{a['stuff_lo']:.2f}, {a['stuff_hi']:.2f}], with the other held fixed.", "",
         md_table(hr.drop(columns="share_boot_kbb_larger"), "{:.2f}"), "",
         "Out-of-fold fit. `concordance`: of two pitchers at risk in the same half-month, how often the one called up had the higher predicted rate (0.5 = coin flip). "
         "Gains are log-likelihood per call-up with pitcher-bootstrap 95% intervals.", "",
         md_table(pd.DataFrame({"model": f.index, "concordance": f["concordance"].to_numpy(),
                                "gain over base": [f"{r.gain_vs_base:.3f} [{r.gain_vs_base_lo:.3f}, {r.gain_vs_base_hi:.3f}]" for r in f.itertuples()],
                                "gain over base + results": [f"{r.gain_vs_results:.3f} [{r.gain_vs_results_lo:.3f}, {r.gain_vs_results_hi:.3f}]" for r in f.itertuples()]}), "{:.3f}"), "",
         "Share called up, by thirds of stuff and K-BB% (all seasons, no adjustments):", "", md_table(share), "",
         "Clubs also have their own pitch models, medical information and scouting, so this describes behavior seen through public data. It says nothing yet about whether clubs are right.", "",
         "## 6. Leakage checks", ""] + [f"- [{'x' if ok else ' '}] {c}" for c, ok in checks] + [""]
    path = DOCS / "analysis" / "step5_report.md"
    path.write_text("\n".join(L))
    for c, ok in checks:
        print("PASS" if ok else "FAIL", "-", c)
    print("wrote", path)
    if not all(ok for _, ok in checks):
        raise SystemExit("a check failed")


if __name__ == "__main__":
    main()
