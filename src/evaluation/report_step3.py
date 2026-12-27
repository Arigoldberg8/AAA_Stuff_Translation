"""Write docs/analysis/step3_report.md: offset decision, Arsenal Score, stabilization.

Usage (from the repo root):
    python -m src.evaluation.report_step3
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from ..data.common import DOCS, INTERIM, PROCESSED, get_snapshot, md_table
from ..models.arsenal import COMPS, OUT


def main():
    names = pd.read_parquet(INTERIM / "statsapi_people.parquet").set_index("player_id")["name"]
    md = ["# Step 3: offset decision, Arsenal Score, stabilization\n",
          f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}\n"]

    # 1. offsets
    od = json.loads((PROCESSED / "offset_decision.json").read_text())
    t = pd.DataFrame([{"version": v, **m} for v, m in od["metrics"].items()])
    md += ["## 1. Offset decision\n",
           f"Rule (pre-registered): {od['rule']}. Cells: {od['cells']:,} pitcher-month-pitch types from "
           f"{od['pitchers']:,} non-study pitchers who threw at both levels. Values compare each cell's MLB Stuff+ "
           "to its Triple-A Stuff+ (MLB minus Triple-A), cross-fitted by fold.\n",
           md_table(t, "{:.3f}"), "",
           f"MSE(raw) − MSE(offset) = {od['mse_raw_minus_offset']:.2f}, pitcher-bootstrap 95% interval "
           f"[{od['mse_diff_ci95'][0]:.2f}, {od['mse_diff_ci95'][1]:.2f}]. **Decision: `{od['aaa_version']}`.**\n"]

    # 2. weights
    w = pd.read_csv(OUT / "weights.csv")
    cols = ["cutoff", "role", "pooled_roles", "alpha", "rows", "cv_r2"] + [f"coef_{c}" for c in COMPS]
    md += ["## 2. Arsenal Score weights (MLB, non-study pitchers)\n",
           "Ridge regression of even-game K-BB% (context-adjusted, relative to league) on standardized odd-game components, by role. "
           "Coefficients are K-BB% per SD of each component. `cv_r2` is pitcher-grouped cross-validated R².\n",
           md_table(w[cols], "{:.4f}"), ""]

    # 3. leaderboards
    a = pd.read_parquet(OUT / "scores_aaa.parquet")
    a["name"] = a["pitcher"].map(names)
    show = ["name", "role", "n_pitches", "arsenal_score", "usage_mean", "best", "second", "depth", "platoon_gap"]
    last = int(a["season"].max())
    top = a[(a["season"] == last) & (a["n_pitches"] >= 800)].sort_values("arsenal_score", ascending=False).head(15)
    m = pd.read_parquet(OUT / "scores_mlb.parquet")
    m["name"] = m["pitcher"].map(names)
    mt = m[(m["season"] == last) & (m["n_pitches"] >= 1500)].sort_values("arsenal_score", ascending=False).head(10)
    dist = a.groupby("season")["arsenal_score"].describe()[["count", "mean", "std", "25%", "50%", "75%"]].reset_index()
    md += ["## 3. Scores\n",
           "Triple-A distribution (pre-outcome pitches; MLB pitcher-season average = 100):\n",
           md_table(dist, "{:.1f}"), "",
           f"Triple-A {last}, top 15 (800+ pre-outcome pitches):\n", md_table(top[show], "{:.1f}"), "",
           f"MLB {last} sanity check, top 10 (1,500+ pitches, non-study pitchers):\n", md_table(mt[show], "{:.1f}"), "",
           "Correlation of the Arsenal Score with its components (Triple-A):\n",
           md_table(a[["arsenal_score"] + COMPS].corr().reset_index().rename(columns={"index": ""}), "{:.2f}"), ""]

    # 4. stabilization
    st = pd.read_csv(OUT / "stabilization.csv")
    md += ["## 4. Stabilization (Triple-A)\n",
           "Correlation between a pitcher's odd- and even-game halves when each half has N pitches. Stuff measures "
           "are partly stable because pitch mix is stable; high reliability says the measure is consistent, not "
           "that it predicts MLB results (that is the locked test).\n",
           md_table(st, "{:.3f}"), ""]

    out = DOCS / "analysis" / "step3_report.md"
    out.write_text("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
