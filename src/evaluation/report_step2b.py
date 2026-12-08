"""Write docs/analysis/step2b_stuff_model.md from the stuff model outputs.

Only MLB pitchers outside the study sample and Triple-A grades (predictions from
pitch traits) appear here. Nothing about study pitchers' MLB results is read.

Usage (from the repo root):
    python -m src.evaluation.report_step2b
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from ..data.common import DOCS, INTERIM, PROCESSED, get_snapshot, md_table

MIN_PT = 300      # pitches for the leaderboard
MIN_STAB = 100    # pitches in both seasons for stability


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="stuff")
    a = p.parse_args(argv)
    d = PROCESSED / a.dir
    cutoffs = sorted(int(f.stem.split("_")[-1]) for f in d.glob("grades_mlb_*.parquet"))
    if not cutoffs:
        raise SystemExit(f"no grades in {d}")
    md = ["# Step 2b: stuff model\n", f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}\n",
          "Trained on MLB pitches only, with study-sample pitchers left out. Grades for season t come from models "
          "trained on MLB seasons through t, and every MLB grade is out of fold (by pitcher). Stuff+: 100 = average "
          "MLB pitcher-pitch type that season, 10 = one SD, higher = better for the pitcher.\n"]

    # 1. model fit
    diag = pd.read_csv(d / "diagnostics.csv").drop_duplicates(["cutoff", "fold", "family"], keep="last")
    diag["whiff_ll_gain"] = 1 - diag["whiff_logloss"] / diag["whiff_logloss_base"]
    diag["foul_ll_gain"] = 1 - diag["foul_logloss"] / diag["foul_logloss_base"]
    fit = diag.groupby(["cutoff", "family"])[["whiff_auc", "whiff_ll_gain", "foul_auc", "foul_ll_gain", "xw_r2"]].mean().reset_index()
    md += ["## 1. Out-of-fold fit on each cutoff season (MLB)\n",
           "AUC for whiff and foul, log-loss improvement over a constant rate, and R² for xwOBA on contact. "
           "Pitch-level outcomes are mostly noise, so modest numbers are expected; what matters is how well grades "
           "hold up when averaged over many pitches (section 4).\n",
           md_table(fit, "{:.3f}"), ""]

    # 2. run values
    rows = []
    for t in cutoffs:
        rv = json.loads((d / f"run_values_{t}.json").read_text())
        rows.append({"cutoff": t, **{k: v for k, v in rv.items() if k != "count_weights"}})
    md += ["## 2. Run values used to combine the three predictions (batting-team runs per swing)\n",
           md_table(pd.DataFrame(rows), "{:.4f}"), ""]

    # 3. by pitch type + leaderboard
    last = cutoffs[-1]
    g = pd.read_parquet(d / f"grades_mlb_{last}.parquet")
    bt = g.groupby("pitch_type_clean", observed=True)["stuff_plus"].agg(["mean", "std", "size"]).reset_index()
    names = pd.read_parquet(INTERIM / "statsapi_people.parquet").set_index("player_id")["name"]
    pt = g.groupby(["pitcher", "pitch_type_clean"], observed=True).agg(
        stuff_plus=("stuff_plus", "mean"), pitches=("stuff_plus", "size")).reset_index()
    pt = pt[pt["pitches"] >= MIN_PT]
    pt["name"] = pt["pitcher"].map(names)
    top = pt.sort_values("stuff_plus", ascending=False).head(15)[["name", "pitch_type_clean", "stuff_plus", "pitches"]]
    md += [f"## 3. MLB {last}: Stuff+ by pitch type, and the top pitches ({MIN_PT}+ thrown)\n",
           md_table(bt, "{:.1f}"), "", md_table(top, "{:.1f}"), ""]

    # 4. stability
    rows = []
    for t in cutoffs:
        if t + 1 not in cutoffs:
            continue
        a_ = pd.read_parquet(d / f"grades_mlb_{t}.parquet")
        b_ = pd.read_parquet(d / f"grades_mlb_{t + 1}.parquet")
        A = a_.groupby(["pitcher", "pitch_type_clean"], observed=True)["stuff_plus"].agg(["mean", "size"])
        B = b_.groupby(["pitcher", "pitch_type_clean"], observed=True)["stuff_plus"].agg(["mean", "size"])
        j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j["size_a"] >= MIN_STAB) & (j["size_b"] >= MIN_STAB)]
        rows.append({"seasons": f"{t}->{t + 1}", "pitcher_pitch_types": len(j),
                     "correlation": j["mean_a"].corr(j["mean_b"])})
    if rows:
        md += ["## 4. Year-to-year stability (MLB pitcher-pitch types, 100+ pitches both seasons)\n",
               md_table(pd.DataFrame(rows), "{:.3f}"), ""]

    # 5. Triple-A grades
    rows = []
    for f in sorted(d.glob("grades_aaa_*.parquet")):
        x = pd.read_parquet(f, columns=["season", "version", "stuff_plus", "pre_outcome"])
        for v, gg in x.groupby("version"):
            rows.append({"season": int(gg["season"].iat[0]), "version": v, "pitches": len(gg),
                         "mean": gg["stuff_plus"].mean(), "sd": gg["stuff_plus"].std(),
                         "share_pre_outcome": gg["pre_outcome"].mean()})
    if rows:
        md += ["## 5. Triple-A grades (pitch level)\n",
               "`raw` = park-neutral Triple-A traits as measured; `offset` = with MLB-minus-Triple-A level offsets "
               "added. Which one the study uses is decided from the same-period Triple-A split.\n",
               md_table(pd.DataFrame(rows), "{:.2f}"), ""]

    out = DOCS / "analysis" / "step2b_stuff_model.md"
    out.write_text("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
