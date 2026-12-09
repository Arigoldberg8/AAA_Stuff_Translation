"""Step 3c: how many Triple-A pitches until each measure can be trusted?

For N = 100, 200, 300, 400, 600, 800: take Triple-A pitcher-seasons (2023-26,
pre-outcome usable pitches) with at least N pitches in both odd- and
even-numbered appearances, use the first N pitches of each half, and correlate
the two halves across pitchers. The correlation is the reliability of a measure
taken on N pitches.

Measures: Arsenal Score, usage-weighted Stuff+, whiff rate per swing, K-BB%
(plate appearances ending on those pitches). Triple-A outcomes only; nothing
from MLB.

Output: data/processed/arsenal/stabilization.csv

Usage (from the repo root):
    python -m src.evaluation.stabilization
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..data.common import PROCESSED, load_config
from ..features.clean import K_EVENTS, NON_PA_EVENTS
from ..models.arsenal import (AAA_SEASONS, KEYS, OUT, add_halves, aaa_pitches, components, exposure,
                              mlb_pitches, pitch_type_norms, score)
from ..models.stuff_model import WHIFF, FOUL, BUNTS

NS = [100, 200, 300, 400, 600, 800]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()["arsenal_score"]
    version = json.loads((PROCESSED / "offset_decision.json").read_text())["aaa_version"]
    weights = pd.read_csv(OUT / "weights.csv")
    mlb = {s: mlb_pitches(s) for s in AAA_SEASONS}
    norms, expo = pitch_type_norms(mlb), exposure(mlb)
    roles = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "role"])
    roles = roles[roles["level"] == "aaa"].drop(columns="level")

    rows = []
    for t in AAA_SEASONS:
        p = aaa_pitches(t, version)
        f = pd.read_parquet(PROCESSED / f"features_aaa_{t}.parquet", columns=KEYS + ["description", "events"])
        p = add_halves(p.merge(f, on=KEYS, how="left"))
        p = p.sort_values(["season", "pitcher", "half", "game_date", "game_pk", "at_bat_number", "pitch_number"])
        p["k"] = p.groupby(["season", "pitcher", "half"]).cumcount()
        desc = p["description"].astype(str)
        p["swing"] = desc.isin(WHIFF | FOUL | {"hit_into_play"}) & ~desc.isin(BUNTS)
        p["whiff"] = desc.isin(WHIFF)
        ev = p["events"].fillna("").astype(str)
        p["pa"] = ev.ne("") & ~ev.isin(NON_PA_EVENTS)
        p["kbb"] = ev.isin(K_EVENTS).astype(int) - ev.eq("walk").astype(int)
        counts = p.groupby(["season", "pitcher", "half"]).size().unstack()
        for n in NS:
            ok = counts[(counts.get("odd", 0) >= n) & (counts.get("even", 0) >= n)].index
            if len(ok) < 20:
                continue
            sub = p[p.set_index(["season", "pitcher"]).index.isin(ok) & (p["k"] < n)]
            comp = components(sub, ["season", "pitcher", "half"], norms, expo, cfg)
            comp = comp.merge(roles, on=["season", "pitcher"], how="left")
            comp["role"] = comp["role"].fillna("RP")
            sc = score(comp, weights, t, comp["role"])
            agg = sub.groupby(["season", "pitcher", "half"]).agg(
                swings=("swing", "sum"), whiffs=("whiff", "sum"), pa=("pa", "sum"), kbb=("kbb", "sum")).reset_index()
            agg["whiff_rate"] = agg["whiffs"] / agg["swings"].replace(0, np.nan)
            agg["kbb_pct"] = agg["kbb"] / agg["pa"].replace(0, np.nan)
            m = sc[["season", "pitcher", "half", "arsenal_score", "usage_mean"]].merge(agg, on=["season", "pitcher", "half"])
            m["n"] = n
            rows.append(m)
    d = pd.concat(rows, ignore_index=True)
    out = []
    for n, g in d.groupby("n"):
        w = g.pivot_table(index=["season", "pitcher"], columns="half",
                          values=["arsenal_score", "usage_mean", "whiff_rate", "kbb_pct"])
        row = {"pitches_per_half": n, "pitcher_seasons": len(w)}
        for mname in ["arsenal_score", "usage_mean", "whiff_rate", "kbb_pct"]:
            row[mname] = w[(mname, "odd")].corr(w[(mname, "even")])
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(OUT / "stabilization.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
