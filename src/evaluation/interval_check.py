"""Step 6a: which confidence interval can we trust?

Runs the planned comparison on simulated call-up histories where the true gain
is known (the worlds of trim_choice.py: real Triple-A covariates and call-up
odds, invented MLB talent, realistic batters faced) and checks three bootstrap
intervals:
  A  resample pitchers, keep their out-of-fold predictions
  B  resample pitchers and refit everything, percentile interval
  C  refit as in B, estimate +/- 1.96 bootstrap SDs

Rule (analysis plan, section 10): among versions with a false-alarm rate of at
most 2.5% when stuff adds nothing, use the one whose coverage is closest to 95%.
It also compares ways to test WHETHER stuff adds anything (test_check.csv): each
gain interval above zero, the stuff coefficient's bootstrap interval above zero
at three levels, and the Clark-West test. Worlds where stuff adds nothing give
the false-alarm rate; the others give the chance of detecting a real effect.
Coverage is judged against each world's average estimate, so it tests the width
of the interval; bias from imperfect weights is reported by trim_choice.

Outputs: data/processed/callup/interval_check.csv and test_check.csv; the choice is written to
config/project.yaml (comparison: interval)

Usage (from the repo root):
    python -m src.evaluation.interval_check
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from ..data.common import CONFIG_PATH, load_config
from ..features.callup_timeline import OUT
from .comparison import Comparison, trim_weights
from .trim_choice import design, observe, outcome_noise, true_gain, worlds

REPS, NULL_REPS, BOOT = 500, 2000, 400


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    windows, k_bf = outcome_noise(cfg)
    trim, alphas = cfg["selection"]["ipw_trim_percentile"], cfg["comparison"]["ridge_alphas"]
    d, base, both = design(pd.read_parquet(OUT / "weights.parquet"), cfg)
    p = d["p_select"].to_numpy()
    small = [f"x{i}" for i in range(1, base.shape[1])]
    sets = {"results": small, "both": small + ["arsenal_score"]}
    table = pd.DataFrame(both[:, 1:], columns=sets["both"])
    table["pitcher"], table["fold"], table["ipw"] = d["pitcher"], d["fold"], 1 / p
    rng = np.random.default_rng(cfg["folds"]["seed"] + 1)
    rows, tests = [], []
    for name, (signal, hidden) in worlds(d).items():
        signal = np.asarray(signal, float)
        sd = np.sqrt(max(1 - signal.var(), 0.05))
        got, test = [], []
        null = name.startswith(("stuff adds nothing", "nothing"))
        for rep in range(NULL_REPS if null else REPS):  # extra worlds without an effect pin down false alarms
            u = rng.standard_normal(len(d))
            sel = rng.random(len(d)) < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + hidden * u)))
            t = table[sel].copy()
            t["y"] = observe(signal[sel] + sd * u[sel], rng.choice(windows, sel.sum()), k_bf, rng)
            t["weight"] = trim_weights(t["ipw"], trim)
            c = Comparison(t, sets, alphas).bootstrap(BOOT, rng, refit=rep < REPS)
            if rep < REPS:
                got.append([c.gain(), *[v for m in "ABC" for v in c.gain_interval(m)]])
            s = c.stuff_coefficient()
            test.append([s["lo95"], s["lo98"], s["lo99"], c.clark_west(), c.gain()])
        g, truth = np.array(got), true_gain(base, both, signal, sd ** 2, windows, k_bf)
        s = np.array(test)
        tests.append({"world": name, "true_gain": truth, "gain interval A": np.mean(g[:, 1] > 0), "gain interval B": np.mean(g[:, 3] > 0),
                      "gain interval C": np.mean(g[:, 5] > 0), "stuff weight, 95%": np.mean(s[:, 0] > 0), "stuff weight, 98%": np.mean(s[:, 1] > 0),
                      "stuff weight, 99%": np.mean(s[:, 2] > 0), "SUCCESS RULE: weight 98%, gain > 0": np.mean((s[:, 1] > 0) & (s[:, 4] > 0)),
                      "Clark-West, z > 2.33": np.mean(s[:, 3] > 2.33)})
        print(name, "done", flush=True)
        for i, m in enumerate("ABC"):
            lo, hi = g[:, 1 + 2 * i], g[:, 2 + 2 * i]
            rows.append({"world": name, "interval": m, "true_gain": truth,
                         "mean_estimate": g[:, 0].mean(), "coverage": np.mean((lo <= g[:, 0].mean()) & (hi >= g[:, 0].mean())),
                         "coverage_true_gain": np.mean((lo <= truth) & (hi >= truth)),
                         "pass_rate": np.mean(lo > 0), "width": np.mean(hi - lo)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interval_check.csv", index=False)
    print(out.round(3).to_string(index=False))
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "test_check.csv", index=False)
    print(tests.round(3).to_string(index=False))
    s = out.groupby("interval").agg(coverage=("coverage", "mean"))
    s["false_alarms"] = out[out["world"] == "stuff adds nothing"].set_index("interval")["pass_rate"]
    ok = s[s["false_alarms"] <= 0.025]
    choice = (ok["coverage"] - 0.95).abs().idxmin()
    print(s.round(3).to_string(), f"\nchosen by the rule: {choice}")
    text = CONFIG_PATH.read_text()
    CONFIG_PATH.write_text(re.sub(r"(\n  interval: )\S+( +#[^\n]*)?", rf"\g<1>{choice}                  # set by src.evaluation.interval_check (rule in the plan, section 10)", text, count=1))


if __name__ == "__main__":
    main()
