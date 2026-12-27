"""Offline checks for step 4 (no data files needed).

1. The context model recovers known park effects when good staffs sit in
   high-strikeout parks (the case that fools a plain random-effects model).
2. Adjusted rates recover pitcher talent better than raw rates.
3. Prior MLB stats refuse study pitchers until unlocked.

Run from the repo root:  python tests/test_step4_offline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import results_baseline as rb  # noqa: E402
from src.features import results_context as rc  # noqa: E402


def fake_season(season, park, rng, n_parks=20, staff=20, lineup=14, games=160):
    """Every team pitches half its games at home; staff talent follows the home park."""
    pit_t = np.repeat(park * 1.0, staff) + rng.normal(0, 0.035, n_parks * staff)
    bat_t = rng.normal(0, 0.04, n_parks * lineup)
    rows = []
    for g in range(games * n_parks // 2):
        h, a = rng.choice(n_parks, 2, replace=False)
        for home, (f, o) in enumerate([(a, h), (h, a)]):
            ps = rng.choice(staff, 4, replace=False) + f * staff
            bs = np.tile(np.arange(lineup)[:9] if g % 2 else rng.choice(lineup, 9, replace=False), 4) + o * lineup
            rows.append(pd.DataFrame({"game_pk": g, "pitcher": np.repeat(ps, 9), "batter": bs, "venue_id": h, "home": float(home)}))
    d = pd.concat(rows, ignore_index=True)
    p = 0.22 + park[d["venue_id"]] + pit_t[d["pitcher"]] + bat_t[d["batter"]] + 0.005 * d["home"]
    d["k_n"], d["pa"] = (rng.random(len(d)) < p).astype(float), 1.0
    d["season"], d["cell"], d["same_hand"] = season, np.where(d["game_pk"] % 2 == 0, "4", "5"), rng.choice([-0.5, 0.5], len(d))
    for w in ["pitcher", "batter"]:
        d[f"{w}_even"] = d["game_pk"] % 4 >= 2
    return d, pit_t


def main():
    rng = np.random.default_rng(7)
    park = rng.normal(0, 0.02, 20)
    park -= park.mean()
    data = [fake_season(s, park, rng) for s in (2021, 2022, 2023)]
    S = [rc.Season(d, list(range(20))) for d, _ in data]
    var = {s.season: rc.variance_components(s, "k", 20, 3) for s in S}
    f = rc.fit(S, "k", var, 20)
    r = np.corrcoef(f["park"], park)[0, 1]
    slope = np.polyfit(park, f["park_raw"], 1)[0]
    print(f"park effects: r = {r:.3f}, slope of raw on truth = {slope:.2f} (1 = no leakage from staffs)")
    assert r > 0.9 and 0.8 < slope < 1.2

    d, talent = data[-1]
    zeta, _, b = f["sols"][2023]
    ctx = S[-1].Z @ zeta + b[S[-1].bat]
    g = pd.DataFrame({"p": d["pitcher"], "raw": d["k_n"], "adj": d["k_n"] - ctx}).groupby("p").mean()
    e = {c: np.std((g[c] - g[c].mean()) - (talent[g.index] - talent[g.index].mean())) for c in ["raw", "adj"]}
    print(f"error vs true talent: raw {e['raw']:.4f}, adjusted {e['adj']:.4f}")
    assert e["adj"] < e["raw"]

    rb.study_pitchers = lambda: {1, 2, 3}
    try:
        rb.prior_mlb(pd.DataFrame({"season": [2024], "pitcher": [2]}))
    except PermissionError:
        print("prior MLB stats: study pitcher refused")
    else:
        raise AssertionError("study pitcher was not refused")
    print("all step 4 checks passed")


if __name__ == "__main__":
    main()
