"""Step 2a: park-neutral pitch features for the stuff model.

For each level (MLB, Triple-A) and pitch family, every trait is modeled as
    trait = pitcher x pitch type x season effect + park x season effect + month effect + noise
and fit by backfitting (alternating group means). The same pitcher's pitches at
home and on the road identify the park effect. Park effects are shrunk toward
zero by sample size. The park-neutral trait is the raw trait minus the park
and month effects (month is a temperature proxy; effects are centered so the
average park and month are zero). No outcomes are used.

Also adds
  spin_axis_dev   observed spin axis minus the axis implied by the movement
                  (arm-side mirrored; negative ~ seam-shifted wake on sinkers,
                  changeups, sweepers)
  vaa_adj         vertical approach angle relative to what is typical at that
                  plate height (linear fit on MLB, by family)
  *_diff_fb       differences from the pitcher's primary fastball that season
                  (FF or SI, else FC), from park-neutral traits. For Triple-A
                  pitchers, the reference uses only pitches before their MLB
                  outcome (the as-of rule) when there are any (`fbref_asof`);
                  otherwise the full season, flagged. The study sample only
                  uses as-of references.

Outputs (data/processed/):
  features_<level>_<season>.parquet   usable pitches with raw and neutral traits
  park_effects.csv                    park x season effects by level/family/trait
  month_effects.csv

Usage (from the repo root):
    python -m src.features.build_features
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import PROCESSED

LEVEL_SEASONS = {"mlb": range(2020, 2027), "aaa": range(2023, 2027)}
TRAITS = ["release_speed", "hb_arm", "ivb", "release_spin_rate", "spin_axis_dev",
          "release_extension", "release_pos_z", "rel_side_arm", "arm_angle", "vaa_adj"]
FB_DIFF_TRAITS = {"release_speed": "velo", "hb_arm": "hb", "ivb": "ivb",
                  "release_spin_rate": "spin", "spin_axis_dev": "axis_dev"}
SHRINK_K = 300          # park-season effect shrinkage: n / (n + K)
ITERS = 15
LOAD = ["level", "season", "game_pk", "game_date", "at_bat_number", "pitch_number", "pitcher", "batter",
        "p_throws", "stand", "balls", "strikes", "outs_when_up", "inning", "venue_id", "venue",
        "pitch_type_clean", "family", "game_started", "description", "events", "type",
        "plate_x", "plate_z", "sz_top", "sz_bot", "launch_speed", "launch_angle",
        "estimated_woba_using_speedangle", "delta_run_exp", "vaa", "haa_arm", "spin_axis_arm",
        "release_speed", "hb_arm", "ivb", "release_spin_rate", "release_extension", "release_pos_z",
        "rel_side_arm", "arm_angle", "usable"]


def load_level(level: str) -> pd.DataFrame:
    parts = []
    for s in LEVEL_SEASONS[level]:
        f = PROCESSED / f"pitches_{level}_{s}.parquet"
        if f.exists():
            d = pd.read_parquet(f, columns=LOAD)
            parts.append(d[d["usable"]].drop(columns="usable"))
    d = pd.concat(parts, ignore_index=True)
    d = d.rename(columns={"game_started": "role_game_started"})
    for c in ["level", "p_throws", "stand", "pitch_type_clean", "family", "venue"]:
        d[c] = d[c].astype("category")
    return d


def add_shape_features(d: pd.DataFrame, vaa_fit: dict | None) -> tuple[pd.DataFrame, dict]:
    inferred = (180 + np.degrees(np.arctan2(d["hb_arm"], d["ivb"]))) % 360
    d["spin_axis_dev"] = (d["spin_axis_arm"] - inferred + 180) % 360 - 180
    if vaa_fit is None:  # fit on MLB, reuse for Triple-A
        vaa_fit = {}
        for fam, g in d.groupby("family", observed=True):
            vaa_fit[fam] = np.polyfit(g["plate_z"], g["vaa"], 1)
    d["vaa_adj"] = np.nan
    for fam, coef in vaa_fit.items():
        m = d["family"] == fam
        d.loc[m, "vaa_adj"] = d.loc[m, "vaa"] - np.polyval(coef, d.loc[m, "plate_z"])
    return d, vaa_fit


def _codes(*cols) -> np.ndarray:
    return pd.MultiIndex.from_arrays(cols).factorize()[0] if len(cols) > 1 else pd.factorize(cols[0])[0]


def backfit(y: np.ndarray, g: np.ndarray, p: np.ndarray, m: np.ndarray):
    """y = a[g] + b[p] + c[m] + e, b shrunk toward 0 by count. Returns b, c, counts."""
    ng, npk, nm = g.max() + 1, p.max() + 1, m.max() + 1
    cnt_g = np.bincount(g, minlength=ng)
    cnt_p = np.bincount(p, minlength=npk).astype(float)
    cnt_m = np.bincount(m, minlength=nm).astype(float)
    b, c = np.zeros(npk), np.zeros(nm)
    for _ in range(ITERS):
        a = np.bincount(g, y - b[p] - c[m], minlength=ng) / np.maximum(cnt_g, 1)
        r = y - a[g] - c[m]
        b = np.bincount(p, r, minlength=npk) / (cnt_p + SHRINK_K)  # shrunk mean
        b -= np.average(b, weights=cnt_p)
        r = y - a[g] - b[p]
        c = np.bincount(m, r, minlength=nm) / np.maximum(cnt_m, 1)
        c -= np.average(c, weights=cnt_m)
    return b, c, cnt_p, cnt_m


def neutralize(d: pd.DataFrame, level: str):
    park_rows, month_rows = [], []
    d["month"] = d["game_date"].str[5:7].astype(int)
    for t in TRAITS:
        d[f"{t}_n"] = np.nan
    for fam, idx in d.groupby("family", observed=True).groups.items():
        sub = d.loc[idx]
        g = _codes(sub["pitcher"].to_numpy(), sub["pitch_type_clean"].astype(str).to_numpy(), sub["season"].to_numpy())
        pk_key = sub["venue_id"].astype("int64").astype(str) + "_" + sub["season"].astype(str)
        p, p_uni = pd.factorize(pk_key)
        m, m_uni = pd.factorize(sub["month"])
        for t in TRAITS:
            y = sub[t].to_numpy(dtype=float)
            ok = np.isfinite(y)
            if ok.sum() == 0:
                continue
            gg, pp, mm = pd.factorize(g[ok])[0], p[ok], m[ok]
            pp_codes, pp_uni = pd.factorize(pp)
            mm_codes, mm_uni = pd.factorize(mm)
            b, c, cnt_p, cnt_m = backfit(y[ok], gg, pp_codes, mm_codes)
            adj = np.full(len(sub), np.nan)
            adj[ok] = y[ok] - b[pp_codes] - c[mm_codes]
            d.loc[idx, f"{t}_n"] = adj
            for k, code in enumerate(pp_uni):
                vid, season = p_uni[code].split("_")
                park_rows.append({"level": level, "family": fam, "trait": t, "venue_id": int(vid),
                                  "season": int(season), "effect": b[k], "pitches": int(cnt_p[k])})
            for k, code in enumerate(mm_uni):
                month_rows.append({"level": level, "family": fam, "trait": t, "month": int(m_uni[code]),
                                   "effect": c[k], "pitches": int(cnt_m[k])})
    return d, park_rows, month_rows


def _fastball_ref(pitches: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    fb = pitches[pitches["pitch_type_clean"].isin(["FF", "SI", "FC"])]
    keys = ["season", "pitcher", "pitch_type_clean"]
    agg = fb.groupby(keys, observed=True)[cols].mean()
    agg["n"] = fb.groupby(keys, observed=True).size()
    agg = agg.reset_index()
    agg["pri"] = agg["pitch_type_clean"].isin(["FF", "SI"]).astype(int)
    agg = agg.sort_values(["pri", "n"], ascending=False).drop_duplicates(["season", "pitcher"])
    return agg[["season", "pitcher"] + cols].rename(columns={c: f"fbref_{c}" for c in cols})


def add_fastball_diffs(d: pd.DataFrame, level: str) -> pd.DataFrame:
    cols = [f"{t}_n" for t in FB_DIFF_TRAITS]
    ref = _fastball_ref(d, cols)
    ref["fbref_asof"] = level == "mlb"
    if level == "aaa":
        pool = pd.read_parquet(PROCESSED / "scope_pool.parquet", columns=["season", "pitcher", "mlb_outcome_start"])
        d = d.merge(pool, on=["season", "pitcher"], how="left")
        cut = d["mlb_outcome_start"]
        d["pre_outcome"] = cut.isna() | (pd.to_datetime(d["game_date"]) < cut)
        d = d.drop(columns="mlb_outcome_start")
        # as-of reference where it exists; full-season reference otherwise (flagged)
        asof = _fastball_ref(d[d["pre_outcome"]], cols)
        asof["fbref_asof"] = True
        ref = pd.concat([asof, ref]).drop_duplicates(["season", "pitcher"], keep="first")
    d = d.merge(ref, on=["season", "pitcher"], how="left")
    for t, short in FB_DIFF_TRAITS.items():
        d[f"{short}_diff_fb"] = d[f"{t}_n"] - d[f"fbref_{t}_n"]
    d["has_fastball_ref"] = d["fbref_release_speed_n"].notna()
    d["fbref_asof"] = d["fbref_asof"].fillna(False).astype(bool)
    return d.drop(columns=[f"fbref_{c}" for c in cols])


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    vaa_fit = None
    parks, months = [], []
    for level in ["mlb", "aaa"]:
        d = load_level(level)
        d, vaa_fit = add_shape_features(d, vaa_fit)
        d, pr, mr = neutralize(d, level)
        parks += pr
        months += mr
        d = add_fastball_diffs(d, level)
        for season, g in d.groupby("season"):
            out = PROCESSED / f"features_{level}_{season}.parquet"
            g.to_parquet(out, index=False)
            print(f"[{level} {season}] {len(g):,} pitches -> {out.name}")
    pe = pd.DataFrame(parks)
    sched = pd.read_parquet(PROCESSED.parent / "interim" / "statsapi_schedule.parquet", columns=["venue_id", "venue"])
    names = sched.dropna().drop_duplicates("venue_id").set_index("venue_id")["venue"]
    pe["venue"] = pe["venue_id"].map(names)
    pe.to_csv(PROCESSED / "park_effects.csv", index=False)
    pd.DataFrame(months).to_csv(PROCESSED / "month_effects.csv", index=False)
    print(f"wrote park_effects.csv ({len(pe):,} rows), month_effects.csv")


if __name__ == "__main__":
    main()
