"""Offline checks for step 5 (no data files needed).

1. The hazard model recovers known effects.
2. The selection probability matches a brute-force simulation, including the
   competing event (becoming a new row next season).
3. Inverse-probability weights undo a known selection.

Run from the repo root:  python tests/test_step5_offline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import callup as C  # noqa: E402


def main():
    rng = np.random.default_rng(3)
    n = 6000
    stuff, res = rng.standard_normal(n), rng.standard_normal(n)
    steps = [(0, h) for h in range(4, 12)] + [(1, h) for h in range(0, 6)]
    base = {p: v for p, v in zip(C.PERIODS, np.linspace(-6.3, -5.7, len(C.PERIODS)))}
    repl_rate = 0.10
    alive, chosen, rec = np.ones(n, bool), np.zeros(n, bool), []
    for ny, hm in steps:
        per = C.period([ny], [hm])[0]
        rate = np.exp(base[per] + 0.3 * stuff + 0.7 * res)
        when = rng.exponential(1 / rate)
        event = alive & (when < 15)
        gone = alive & ~event & (ny == 1) & (rng.random(n) < repl_rate)
        i = np.flatnonzero(alive)
        rec.append(pd.DataFrame({"pitcher": i, "season": 2023, "next_year": ny, "half_month": hm, "period": per, "event": event[i],
                                 "days": np.where(event[i], np.maximum(when[i], 0.01), 15.0), "s": stuff[i], "r": res[i], "is_sp": 0.0,
                                 "replaced_here": gone[i]}))
        chosen |= event
        alive &= ~event & ~gone
    x = pd.concat(rec, ignore_index=True)
    m = C.Hazard(["s", "r"], 1.0).fit(x)
    b = m.coef / m.s
    print(f"hazard effects: stuff {b['s']:.2f} (true 0.30), results {b['r']:.2f} (true 0.70)")
    assert abs(b["s"] - 0.3) < 0.06 and abs(b["r"] - 0.7) < 0.06

    paths = pd.concat([pd.DataFrame({"pitcher": np.arange(n), "season": 2023, "next_year": ny, "half_month": hm,
                                     "period": C.period([ny], [hm])[0], "days": 15.0, "s": stuff, "r": res, "is_sp": 0.0}) for ny, hm in steps])
    paths = paths.sort_values(["season", "pitcher", "next_year", "half_month"]).reset_index(drop=True)
    p = C.selection_probability(paths, m.rate(paths), C.replacement_rates(x)).set_index("pitcher")["p_select"].to_numpy()
    q = pd.qcut(p, 8, labels=False)
    gap = np.abs(np.bincount(q, p) - np.bincount(q, chosen)) / np.bincount(q)
    print(f"selection probability vs simulated share, largest gap over 8 bins: {gap.max():.3f}")
    assert gap.max() < 0.05

    before, after = res[chosen].mean(), np.average(res[chosen], weights=1 / p[chosen])
    print(f"mean results of called-up pitchers: {before:.2f} unweighted, {after:.2f} weighted (population {res.mean():.2f})")
    assert abs(after - res.mean()) < 0.12 < before
    print("all step 5 checks passed")


if __name__ == "__main__":
    main()
