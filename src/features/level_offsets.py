"""Step 1c: how much does a pitch's measured shape shift between Triple-A and MLB?

Cells = same pitcher, same (cleaned) pitch type, same calendar month, at least
MIN_CELL usable pitches at each level. Rehab outings and neutral sites are
already excluded by `usable`. For each trait the offset is the median of
cell-level differences (MLB minus Triple-A), with a 95% interval from a
bootstrap that resamples pitchers, by pitch family and by the pitcher's
Triple-A role that season.

Study-sample pitchers (locked and forward tests) are left out, since their MLB
pitches come after their call-up and belong to their outcomes.

These offsets are descriptive here. Whether to add them to Triple-A traits
before grading is decided in the modeling step, by checking which version
predicts better on the development cohorts.

Output: data/processed/level_offsets.csv

Usage (from the repo root):
    python -m src.features.level_offsets
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import PROCESSED

TRAITS = ["release_speed", "release_spin_rate", "release_extension", "release_pos_z",
          "rel_side_arm", "hb_arm", "ivb", "arm_angle", "spin_axis_arm"]
SEASONS = range(2023, 2027)
MIN_CELL = 15
N_BOOT = 400
SEED = 20261205


def load_cells() -> pd.DataFrame:
    cols = ["pitcher", "season", "level", "game_date", "pitch_type_clean", "family", "usable"] + TRAITS
    parts = []
    for level in ["aaa", "mlb"]:
        for s in SEASONS:
            f = PROCESSED / f"pitches_{level}_{s}.parquet"
            if f.exists():
                d = pd.read_parquet(f, columns=cols)
                parts.append(d[d["usable"]])
    d = pd.concat(parts, ignore_index=True)
    # study-sample pitchers' MLB pitches belong to their outcomes; keep them out
    study = PROCESSED / "study_sample.parquet"
    if study.exists():
        s = pd.read_parquet(study, columns=["pitcher", "split"])
        d = d[~d["pitcher"].isin(s.loc[s["split"].isin(["lock", "forward"]), "pitcher"])]
    d["month"] = d["game_date"].str[:7]
    keys = ["pitcher", "season", "month", "pitch_type_clean"]
    means = d.groupby(keys + ["family", "level"])[TRAITS].mean()
    counts = d.groupby(keys + ["family", "level"]).size().rename("n")
    m = means.join(counts).reset_index()
    a = m[m["level"] == "aaa"].drop(columns="level")
    b = m[m["level"] == "mlb"].drop(columns="level")
    c = a.merge(b, on=keys + ["family"], suffixes=("_aaa", "_mlb"))
    c = c[(c["n_aaa"] >= MIN_CELL) & (c["n_mlb"] >= MIN_CELL)]
    for t in TRAITS:
        c[t] = c[f"{t}_mlb"] - c[f"{t}_aaa"]
    roles = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "role"])
    roles = roles[roles["level"] == "aaa"].drop(columns="level").rename(columns={"role": "aaa_role"})
    c = c.merge(roles, on=["season", "pitcher"], how="left")
    return c[keys + ["family", "aaa_role", "n_aaa", "n_mlb"] + TRAITS]


def boot_median(df: pd.DataFrame, trait: str, rng) -> tuple[float, float]:
    by_p = {p: g[trait].dropna().to_numpy() for p, g in df.groupby("pitcher")}
    pitchers = np.array(list(by_p))
    meds = []
    for _ in range(N_BOOT):
        pick = rng.choice(pitchers, size=len(pitchers), replace=True)
        meds.append(np.median(np.concatenate([by_p[p] for p in pick])))
    return tuple(np.percentile(meds, [2.5, 97.5]))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    c = load_cells()
    print(f"{len(c):,} cells, {c['pitcher'].nunique():,} pitchers")
    rng = np.random.default_rng(SEED)
    rows = []
    groups = [("all", "all", c)]
    groups += [(fam, "all", g) for fam, g in c.groupby("family")]
    groups += [(fam, role, g) for (fam, role), g in c.groupby(["family", "aaa_role"])]
    for fam, role, g in groups:
        for t in TRAITS:
            x = g[t].dropna()
            lo, hi = boot_median(g, t, rng)
            rows.append({"family": fam, "aaa_role": role, "trait": t, "cells": len(x),
                         "pitchers": g.loc[x.index, "pitcher"].nunique(), "median": x.median(),
                         "ci_lo": lo, "ci_hi": hi, "share_positive": (x > 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "level_offsets.csv", index=False)
    show = out[out["trait"].isin(["release_speed", "release_spin_rate", "release_extension",
                                  "release_pos_z", "hb_arm", "ivb"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
