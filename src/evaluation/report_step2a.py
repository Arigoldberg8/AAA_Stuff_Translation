"""Write docs/analysis/step2a_features.md from the park and month effects.

Usage (from the repo root):
    python -m src.evaluation.report_step2a
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..data.common import DOCS, PROCESSED, get_snapshot, md_table

MIN_PITCHES = 2000
SHOW_TRAITS = ["ivb", "hb_arm", "release_speed", "release_spin_rate", "release_extension", "release_pos_z"]


def main():
    pe = pd.read_csv(PROCESSED / "park_effects.csv")
    mo = pd.read_csv(PROCESSED / "month_effects.csv")
    md = ["# Step 2a: park-neutral pitch features\n",
          f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}\n",
          "Each trait is fit as pitcher x pitch type x season + park x season + month, by level and pitch family, "
          "with park effects shrunk toward zero by sample size. Park-neutral traits subtract the park and month "
          "effects. Horizontal break is arm-side positive; movement in inches, velocity in mph, spin in rpm, "
          "release in feet.\n"]

    # 1. extreme parks for fastballs
    fb = pe[(pe["family"] == "fastball") & (pe["pitches"] >= MIN_PITCHES)]
    rows = []
    for (lvl, t), g in fb[fb["trait"].isin(SHOW_TRAITS)].groupby(["level", "trait"]):
        v = g.groupby("venue").apply(lambda x: np.average(x["effect"], weights=x["pitches"]), include_groups=False)
        v = v.sort_values()
        rows.append({"level": lvl, "trait": t, "park SD": g["effect"].std(),
                     "lowest": ", ".join(f"{k} {x:+.2f}" for k, x in v.head(3).items()),
                     "highest": ", ".join(f"{k} {x:+.2f}" for k, x in v.tail(2).items())})
    md += ["## 1. Largest park effects (fastballs, averaged over seasons)\n", md_table(pd.DataFrame(rows), "{:.2f}"), ""]

    # 2. stability
    rows = []
    for (lvl, fam, t), g in pe[pe["pitches"] >= MIN_PITCHES].groupby(["level", "family", "trait"]):
        w = g.pivot_table(index="venue_id", columns="season", values="effect")
        cs = [w[s].corr(w[s + 1]) for s in w.columns if s + 1 in w.columns]
        rows.append({"level": lvl, "family": fam, "trait": t, "yoy_corr": np.nanmean(cs) if cs else np.nan})
    st = pd.DataFrame(rows).pivot_table(index=["family", "trait"], columns="level", values="yoy_corr").reset_index()
    md += ["## 2. Year-to-year stability of park effects\n",
           "Correlation of the same park's effect in consecutive seasons (parks with 2,000+ pitches). "
           "High values mean the effect is a real, persistent property of the park (air, altitude, camera setup).\n",
           md_table(st, "{:.2f}"), ""]

    # 3. month
    m = mo[(mo["family"] == "fastball") & mo["trait"].isin(["ivb", "hb_arm", "release_speed"])]
    mt = m.pivot_table(index="month", columns=["level", "trait"], values="effect").reset_index()
    mt.columns = ["month"] + [f"{a} {b}" for a, b in mt.columns[1:]]
    md += ["## 3. Month effects (fastballs)\n",
           "Cold months carry more movement (denser air) and slightly lower velocity (early-season ramp-up).\n",
           md_table(mt, "{:+.2f}"), "",
           "Full tables: `data/processed/park_effects.csv`, `data/processed/month_effects.csv`\n"]

    out = DOCS / "analysis" / "step2a_features.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
