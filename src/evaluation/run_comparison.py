"""The full set of comparisons, written once and used by the rehearsal, the dry
run and the locked test (analysis plan, section 10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.common import md_table
from ..features.results_baseline import CONTEXT_FEATURES, RESULTS_FEATURES
from .comparison import STUFF, Comparison, feature_sets, trim_weights


def _row(name, c: Comparison, method, mask=None, **more):
    lo, hi = c.gain_interval(method, mask=mask)
    n = len(c.y) if mask is None else int(np.sum(mask))
    return {"comparison": name, "outcomes": n, "gain": c.gain(mask=mask), "lo95": lo, "hi95": hi, **more}


def run(t: pd.DataFrame, same: pd.DataFrame, cfg: dict) -> dict:
    """t: one row per outcome with predictors, y, y_xwoba, bf, fold, ipw (raw) and optionally
    ipw_trees. same: the same-period split table (its own y, weight 1)."""
    m, trim = cfg["comparison"], cfg["selection"]["ipw_trim_percentile"]
    alphas, B, method = m["ridge_alphas"], m["bootstrap"], m["interval"]
    rng = np.random.default_rng(cfg["folds"]["seed"])
    t = t.reset_index(drop=True).copy()
    t["weight"], t["one"], t["precision"] = trim_weights(t["ipw"], trim), 1.0, t["bf"] / (t["bf"] + 92)
    sets = feature_sets("kbb")
    main = Comparison(t, sets, alphas).bootstrap(B, rng)
    out = {"n": len(t), "pitchers": t["pitcher"].nunique(), "effective_n": t["weight"].sum() ** 2 / (t["weight"] ** 2).sum(),
           "gain": main.gain(), "interval": main.gain_interval(method), "clark_west": main.clark_west(),
           "stuff": main.stuff_coefficient(), "r2": {k: main.r2(k) for k in sets}, "alpha": main.alpha,
           "stuff_vs_results": (main.gain("stuff", "results"), *main.gain_interval(method, "stuff", "results"))}
    rows = [_row("Main (call-up weights)", main, method)]
    for name, col in [("Unweighted", "one"), ("Weighted by batters faced", "precision")] + ([("Boosted-tree call-up weights", "tree")] if "ipw_trees" in t else []):
        if col == "tree":
            t["tree"] = trim_weights(t["ipw_trees"], trim)
        rows.append(_row(name, Comparison(t, sets, alphas, weight=col).bootstrap(B, rng), method))
    for s in sorted(t["season"].unique()):
        rows.append(_row(f"Season {s}", main, method, mask=t["season"].eq(s)))
    rows.append(_row("Not light MLB" if t["is_light_mlb"].any() else "All", main, method, mask=t["is_light_mlb"].eq(0)))
    xw = Comparison(t, feature_sets("xwoba"), alphas, outcome="y_xwoba").bootstrap(B, rng)
    rows.append(_row("Secondary outcome: xwOBA allowed", xw, method))
    ss = {"results": CONTEXT_FEATURES + RESULTS_FEATURES, "stuff": CONTEXT_FEATURES + STUFF, "both": CONTEXT_FEATURES + RESULTS_FEATURES + STUFF}
    sp = Comparison(same, ss, alphas).bootstrap(B, rng)
    rows.append(_row("Same-period split (odd games to even games)", sp, method))
    out["table"], out["same_stuff"], out["xw_stuff"] = pd.DataFrame(rows), sp.stuff_coefficient(), xw.stuff_coefficient()
    # other fold assignments
    ids = t["pitcher"].unique()
    alt = []
    for i in range(m["other_fold_seeds"]):
        r = np.random.default_rng(1000 + i)
        t["alt"] = t["pitcher"].map(dict(zip(r.permutation(ids), np.arange(len(ids)) % cfg["folds"]["n_folds"])))
        alt.append(Comparison(t, sets, alphas, fold="alt").gain())
    out["alt_folds"] = np.array(alt)
    # success, under the rule in force and the proposed one
    strong = out["gain"] >= cfg["success"]["strong_improvement"]
    out["pass_current"] = out["interval"][0] > 0
    out["pass_proposed"] = out["stuff"]["lo98"] > 0 and out["gain"] > 0
    out["strong"] = strong
    dirs = out["table"].loc[1:, "gain"]
    out["fragile"] = [n for n, g in zip(out["table"].loc[1:, "comparison"], dirs) if np.sign(g) != np.sign(out["gain"])]
    return out


def render(r: dict, title: str, intro: list[str]) -> list[str]:
    s, lo, hi = r["stuff"], *r["interval"]
    pp = lambda x: f"{100 * x:+.2f}"
    return [f"# {title}", "", *intro, "",
            f"{r['n']} outcomes from {r['pitchers']} pitchers, worth about {r['effective_n']:.0f} after weighting.", "",
            f"- **Gain from adding stuff to results:** {r['gain']:.1%} [{lo:.1%}, {hi:.1%}] lower squared error.",
            f"- **Weight on stuff in the combined model:** {pp(s['estimate'])} points of K-BB% per SD of Arsenal Score, 98% interval [{pp(s['lo98'])}, {pp(s['hi98'])}].",
            f"- **Rule in force** (interval on the gain above zero): {'PASS' if r['pass_current'] else 'no pass'}. "
            f"**Proposed rule** (weight on stuff above zero at the 98% level, gain positive): {'PASS' if r['pass_proposed'] else 'no pass'}. "
            f"Gain of 6.5% or more (strong): {'yes' if r['strong'] else 'no'}.",
            f"- **Stuff alone vs results alone:** {r['stuff_vs_results'][0]:.1%} [{r['stuff_vs_results'][1]:.1%}, {r['stuff_vs_results'][2]:.1%}] (positive = stuff alone predicts better).",
            "- **Share of outcome variance explained, out of fold:** " + ", ".join(f"{k} {v:.1%}" for k, v in r["r2"].items()) + ".", "",
            md_table(r["table"], "{:.3f}"), "",
            f"Same-period split, weight on stuff: {pp(r['same_stuff']['estimate'])} points per SD, 98% interval [{pp(r['same_stuff']['lo98'])}, {pp(r['same_stuff']['hi98'])}].", "",
            f"20 other fold assignments: gain between {r['alt_folds'].min():.1%} and {r['alt_folds'].max():.1%} (median {np.median(r['alt_folds']):.1%}).", "",
            "Comparisons pointing the other way: " + (", ".join(r["fragile"]) or "none") + ".", ""]
