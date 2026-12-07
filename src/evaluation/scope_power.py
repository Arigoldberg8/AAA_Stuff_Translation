"""Step 1d: build the study sample and check how big an improvement it can detect.

1. Pool. Every Triple-A pitcher-season is put in one group as of the first day
   of that Triple-A season:
     pre_debut    no MLB debut yet
     light_mlb    debuted on/after light_mlb_min_debut with at most
                  light_mlb_max_bf MLB batters faced before the season
     established  everyone else (excluded)
   The MLB outcome is the pitcher's debut (pre_debut) or his first MLB game
   after the Triple-A season starts (light_mlb), through the end of the next
   season. Triple-A pitches count only before that outcome (the as-of rule).
2. Study sample (config/project.yaml). Pitchers with at least min_aaa_pitches
   as-of pitches and an MLB outcome. Each outcome counts once, assigned to the
   pitcher's last Triple-A season before it. Pitchers in the locked test are
   removed from development. Written to data/processed/study_sample.parquet.
3. Outcome reliability: split-half reliability of K-BB% over a debut's first
   50/100/150 MLB batters (odd vs even PA, Spearman-Brown), using only debuts
   outside the Triple-A pool, so no study pitcher's MLB performance is read.
4. Power: smallest reduction in squared error (stuff + results vs results
   only) detectable with 80% power, one-sided paired test at 5%, for the
   chosen design and the alternatives that were considered.

Outputs (data/processed/): scope_pool.parquet, scope_counts.csv,
study_sample.parquet, outcome_reliability.csv, power_designs.csv

Usage (from the repo root):
    python -m src.evaluation.scope_power
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import PROCESSED, load_config
from ..features.clean import K_EVENTS, NON_PA_EVENTS

THRESHOLDS = [200, 300, 500]
REPS = 1000
SEED = 20261205


# ------------------------------------------------------------------ pool
def build_pool(cfg) -> pd.DataFrame:
    pop = cfg["population"]
    aaa_seasons = cfg["seasons"]["aaa_all"]
    window = cfg["outcomes"]["mlb_window_bf"]
    light_min_debut = pd.Timestamp(pop["light_mlb_min_debut"])

    ps = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet")
    debut = pd.to_datetime(ps.drop_duplicates("pitcher").set_index("pitcher")["mlb_debut_date"], errors="coerce")
    app = pd.read_parquet(PROCESSED / "appearances.parquet")
    mlb = app[(app["level"] == "mlb") & ~app["neutral_site"]].copy()
    mlb["d"] = pd.to_datetime(mlb["game_date"])
    mlb_by_p = {p: g.sort_values("d") for p, g in mlb.groupby("pitcher")}
    empty = mlb.iloc[0:0]

    parts = []
    for s in aaa_seasons:
        d = pd.read_parquet(PROCESSED / f"pitches_aaa_{s}.parquet", columns=["pitcher", "season", "game_date", "usable"])
        parts.append(d[d["usable"]])
    pitches = pd.concat(parts, ignore_index=True)
    pitches["d"] = pd.to_datetime(pitches["game_date"])
    season_start = pitches.groupby("season")["d"].min()

    rows = []
    for (season, pid), g in pitches.groupby(["season", "pitcher"]):
        start = season_start[season]
        window_end = pd.Timestamp(f"{season + 1}-12-31")
        deb = debut.get(pid, pd.NaT)
        m = mlb_by_p.get(pid, empty)
        if pd.isna(deb) or deb >= start:
            group = "pre_debut"
            bf_before = 0
            after = m[(m["d"] >= start) & (m["d"] <= window_end)]
            if pd.notna(deb):
                after = after[after["d"] >= deb]
        else:
            bf_before = int(m.loc[m["d"] < start, "bf"].sum())
            group = "light_mlb" if (deb >= light_min_debut and bf_before <= pop["light_mlb_max_bf"]) else "established"
            after = m[(m["d"] >= start) & (m["d"] <= window_end)]
        outcome_start = after["d"].min() if len(after) else pd.NaT
        asof = g if pd.isna(outcome_start) else g[g["d"] < outcome_start]
        rows.append({
            "season": season, "pitcher": pid, "group": group, "debut": deb, "mlb_bf_before": bf_before,
            "aaa_pitches_season": len(g), "aaa_pitches_asof": len(asof),
            "mlb_outcome_start": outcome_start, "has_outcome": pd.notna(outcome_start),
            "window_bf": int(min(after["bf"].sum(), window)) if len(after) else 0,
        })
    return pd.DataFrame(rows)


def per_season_counts(pool: pd.DataFrame) -> pd.DataFrame:
    """Raw per-season counts (an outcome can appear under two seasons here)."""
    out = []
    for season in sorted(pool["season"].unique()):
        for grp in ["pre_debut", "light_mlb"]:
            for th in THRESHOLDS:
                p = pool[(pool["season"] == season) & (pool["group"] == grp) & (pool["aaa_pitches_asof"] >= th)]
                o = p[p["has_outcome"]]
                out.append({"season": season, "group": grp, "min_aaa_pitches": th, "pool": len(p),
                            "with_mlb_outcome": len(o), "outcome_rate": len(o) / len(p) if len(p) else np.nan,
                            "median_window_bf": o["window_bf"].median() if len(o) else np.nan,
                            "share_window_150": (o["window_bf"] >= 150).mean() if len(o) else np.nan})
        out.append({"season": season, "group": "established (excluded)", "min_aaa_pitches": 0,
                    "pool": int(((pool["season"] == season) & (pool["group"] == "established")).sum())})
    return pd.DataFrame(out)


def study_sample(pool, groups, min_pitches, dev, lock, forward) -> pd.DataFrame:
    p = pool[pool["group"].isin(groups) & (pool["aaa_pitches_asof"] >= min_pitches) & pool["has_outcome"]]
    # one row per MLB outcome: the pitcher's last Triple-A season before it
    p = p.sort_values("season").drop_duplicates(["pitcher", "mlb_outcome_start"], keep="last").copy()
    p["split"] = np.select([p["season"].isin(lock), p["season"].eq(forward), p["season"].isin(dev)],
                           ["lock", "forward", "dev"], default="unused")
    lock_pitchers = set(p.loc[p["split"] == "lock", "pitcher"])
    p.loc[(p["split"] == "dev") & p["pitcher"].isin(lock_pitchers), "split"] = "dev_removed_in_lock"
    return p


# ------------------------------------------------------------------ reliability
def outcome_reliability(debut_from: str, exclude: set) -> pd.DataFrame:
    """Uses MLB debuts since debut_from, excluding study-sample pitchers (their MLB
    performance stays unread until the locked test)."""
    ps = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["pitcher", "mlb_debut_date"])
    deb = pd.to_datetime(ps.drop_duplicates("pitcher").set_index("pitcher")["mlb_debut_date"], errors="coerce")
    ids = set(deb[deb >= pd.Timestamp(debut_from)].index) - set(exclude)
    parts = []
    for f in sorted(PROCESSED.glob("pitches_mlb_*.parquet")):
        d = pd.read_parquet(f, columns=["pitcher", "game_date", "game_pk", "at_bat_number", "events", "neutral_site"])
        ev = d["events"].fillna("")
        parts.append(d[d["pitcher"].isin(ids) & ev.ne("") & ~ev.isin(NON_PA_EVENTS) & ~d["neutral_site"]])
    pa = pd.concat(parts).sort_values(["pitcher", "game_date", "game_pk", "at_bat_number"])
    pa["kbb"] = pa["events"].isin(K_EVENTS).astype(float) - pa["events"].eq("walk").astype(float)
    pa["idx"] = pa.groupby("pitcher").cumcount()
    rows = []
    for n in [50, 100, 150]:
        w = pa[pa["idx"] < n]
        counts = w.groupby("pitcher")["idx"].size()
        w = w[w["pitcher"].isin(counts[counts == n].index)]
        halves = w.assign(half=w["idx"] % 2).groupby(["pitcher", "half"])["kbb"].mean().unstack()
        r_half = halves[0].corr(halves[1])
        tot = w.groupby("pitcher")["kbb"].mean()
        rows.append({"window_bf": n, "pitchers": len(halves), "split_half_r": r_half,
                     "reliability": 2 * r_half / (1 + r_half), "sd_kbb": tot.std(), "mean_kbb": tot.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ power
def _power_at(a, c, reliability, n, reps, rng):
    """Talent T ~ N(0,1); outcome Y = T + noise (given reliability); results-only
    predictor correlates a with T, stuff correlates c (independent errors)."""
    N = 200_000
    noise_sd = np.sqrt((1 - reliability) / reliability)
    T = rng.standard_normal(N)
    r0 = a * T + np.sqrt(1 - a**2) * rng.standard_normal(N)
    st = c * T + np.sqrt(1 - c**2) * rng.standard_normal(N)
    y = T + noise_sd * rng.standard_normal(N)
    b0 = np.polyfit(r0, y, 1)
    X = np.column_stack([r0, st, np.ones(N)])
    b1 = np.linalg.lstsq(X, y, rcond=None)[0]
    red = 1 - np.mean((y - X @ b1) ** 2) / np.mean((y - np.polyval(b0, r0)) ** 2)
    hits = 0
    for _ in range(reps):
        T = rng.standard_normal(n)
        r0 = a * T + np.sqrt(1 - a**2) * rng.standard_normal(n)
        st = c * T + np.sqrt(1 - c**2) * rng.standard_normal(n)
        y = T + noise_sd * rng.standard_normal(n)
        dd = (y - np.polyval(b0, r0)) ** 2 - (y - np.column_stack([r0, st, np.ones(n)]) @ b1) ** 2
        hits += dd.mean() / (dd.std(ddof=1) / np.sqrt(n)) > 1.645
    return red, hits / reps


def min_detectable(reliability: float, n: int, a: float = 0.55) -> float:
    """Smallest squared-error reduction detected with 80% power at sample size n."""
    if n < 10:
        return np.nan
    rng = np.random.default_rng(SEED + n)
    prev = None
    for c in np.arange(0.20, 0.86, 0.05):
        red, pw = _power_at(a, c, reliability, n, REPS, rng)
        if pw >= 0.8:
            if prev is None:
                return red
            r0, p0 = prev
            return r0 + (0.8 - p0) * (red - r0) / (pw - p0)
        prev = (red, pw)
    return np.nan


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    seasons, pop = cfg["seasons"], cfg["population"]
    dev, lock, fwd = seasons["aaa_development"], seasons["aaa_locked_test"], seasons["aaa_forward_test"]
    dev = dev if isinstance(dev, list) else [dev]
    lock = lock if isinstance(lock, list) else [lock]
    groups = ["pre_debut", "light_mlb"] if pop["include_light_mlb"] else ["pre_debut"]

    pool = build_pool(cfg)
    pool.to_parquet(PROCESSED / "scope_pool.parquet", index=False)
    per_season_counts(pool).to_csv(PROCESSED / "scope_counts.csv", index=False)

    sample = study_sample(pool, groups, pop["min_aaa_pitches"], dev, lock, fwd)
    sample.to_parquet(PROCESSED / "study_sample.parquet", index=False)
    print("study sample (MLB outcomes):\n", sample.groupby(["split", "group"]).size().unstack(fill_value=0))

    rel = outcome_reliability(pop["light_mlb_min_debut"], exclude=set(pool.loc[pool["has_outcome"], "pitcher"]))
    rel.to_csv(PROCESSED / "outcome_reliability.csv", index=False)
    print(rel.round(3).to_string(index=False))
    r = float(rel.loc[rel["window_bf"] == cfg["outcomes"]["mlb_window_bf"], "reliability"].iat[0])

    designs = [
        ("A", [2025], [2023, 2024], ["pre_debut"]),
        ("B", [2025], [2023, 2024], ["pre_debut", "light_mlb"]),
        ("C", [2024, 2025], [2023], ["pre_debut"]),
        ("D", [2024, 2025], [2023], ["pre_debut", "light_mlb"]),
        ("E", [2023, 2024, 2025], [], ["pre_debut", "light_mlb"]),
    ]
    rows = []
    for name, lk, dv, grp in designs:
        s = study_sample(pool, grp, pop["min_aaa_pitches"], dv, lk, fwd)
        n_lock, n_dev = int((s["split"] == "lock").sum()), int((s["split"] == "dev").sum())
        rows.append({"design": name,
                     "chosen": sorted(lk) == sorted(lock) and sorted(dv) == sorted(dev) and sorted(grp) == sorted(groups),
                     "locked_test": "-".join(map(str, lk)), "development": "-".join(map(str, dv)) or "none",
                     "groups": " + ".join(grp), "n_lock": n_lock, "mde_lock": min_detectable(r, n_lock),
                     "n_dev": n_dev, "mde_dev": min_detectable(r, n_dev)})
    pw = pd.DataFrame(rows)
    pw.insert(0, "outcome_reliability", r)
    pw.to_csv(PROCESSED / "power_designs.csv", index=False)
    print(pw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
