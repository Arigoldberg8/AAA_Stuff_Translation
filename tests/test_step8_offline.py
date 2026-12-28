"""Offline checks for step 8 (no data files needed).

1. Frozen models reproduce known coefficients and predict from raw predictors.
2. Grading ignores ungraded pitchers and finds a planted difference.

Run from the repo root:  python tests/test_step8_offline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.grade_list import grade  # noqa: E402
from src.evaluation.projections import fit_frozen, predict  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    n = 4000
    d = pd.DataFrame({"a": rng.normal(5, 2, n), "b": rng.normal(0, 0.1, n), "weight": rng.gamma(4, 1, n), "fold": rng.integers(0, 5, n)})
    d["y"] = 1 + 0.5 * d["a"] - 3 * d["b"] + rng.normal(0, 0.4, n)
    m = fit_frozen(d, ["a", "b"], [1, 10])
    print("coefficients", np.round(m["coefficients"], 2), "error SD", round(m["error_sd"], 3))
    assert abs(m["coefficients"][0] - 0.5) < 0.02 and abs(m["coefficients"][1] + 3) < 0.25 and abs(m["error_sd"] - 0.4) < 0.02
    assert np.corrcoef(predict(m, d), d["y"])[0, 1] > 0.9

    k = 400
    g = pd.DataFrame({"list": ["stuff_better"] * k + ["results_better"] * k, "level": "aaa", "projection": 0.1, "error_sd": 0.05})
    g["y"] = 0.1 + 0.05 * (rng.normal(0, 1, 2 * k) + np.where(g["list"] == "stuff_better", 0.3, -0.3))
    g.loc[::4, ["level", "y"]] = [None, np.nan]
    r = grade(g, rng)
    print(f"planted difference 0.60, found {r['difference']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}], graded {r['graded']} of {r['listed']}")
    assert r["graded"] == 600 and r["lo95"] < 0.6 < r["hi95"] and r["lo95"] > 0
    print("all step 8 checks passed")


if __name__ == "__main__":
    main()
