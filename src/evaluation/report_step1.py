"""Write docs/analysis/step1_report.md from the step 1 outputs in data/processed/.

Usage (from the repo root):
    python -m src.evaluation.report_step1
"""
from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from ..data.common import DOCS, PROCESSED, get_snapshot, md_table


def _ints(df: pd.DataFrame) -> pd.DataFrame:
    """Show whole-number columns without decimals."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]) and df[c].dropna().mod(1).eq(0).all() and df[c].notna().any():
            df[c] = df[c].astype("Int64")
    return df


def _read_reclass():
    text = (PROCESSED / "reclassify_report.csv").read_text().strip().split("\n\n")
    return [pd.read_csv(io.StringIO(t)) for t in text]


def main():
    snap = get_snapshot()
    md = [f"# Step 1 report: cleaning, pitch labels, level offsets, sample size\n",
          f"Snapshot `{snap}` · generated {dt.date.today().isoformat()}\n"]

    # 1. cleaning
    c = pd.read_csv(PROCESSED / "cleaning_counts.csv")
    c["usable_share"] = c["usable"] / c["regular_season_rows"]
    cols = ["level", "season", "regular_season_rows", "usable", "usable_share"] + \
           [x for x in c.columns if x.startswith("excl_")] + ["arm_angle_filled"]
    md += ["## 1. Cleaning\n",
           "Excluded pitches stay in the files with an `exclude_reason`; `usable` marks pitches for the stuff model. "
           "Neutral sites = venues with fewer than 10 games that season. Rehab = Triple-A pitches within an MLB "
           "rehab assignment (from transactions, capped at 30 days).\n",
           md_table(_ints(c[cols].fillna(0)), "{:.3f}"), ""]

    # 2. reclassification
    cv, shares, changed = _read_reclass()
    md += ["## 2. Pitch-type labels\n",
           "Knuckle curves and slow curves are merged into curveballs. Slider vs sweeper is relabeled at both levels "
           "with a classifier trained on MLB 2023-26 labels (pitcher-grouped cross-validation), using the majority "
           "prediction for each pitcher-level-season pitch. Changeup vs splitter was tested but not applied: the "
           "classifier misses too many splitters, and both pitches sit in the offspeed family anyway.\n",
           md_table(cv, "{:.3f}"), "",
           "Sweeper share of slider + sweeper (usable pitches), Savant labels vs cleaned labels:\n",
           md_table(shares, "{:.3f}"), "", md_table(changed, "{:,.0f}"), ""]

    # 3. level offsets
    lo = pd.read_csv(PROCESSED / "level_offsets.csv")
    keep = ["release_speed", "release_spin_rate", "release_extension", "release_pos_z", "hb_arm", "ivb", "arm_angle"]
    t = lo[(lo["aaa_role"] == "all") & lo["trait"].isin(keep)].copy()
    t["estimate"] = t.apply(lambda r: f"{r['median']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", axis=1)
    wide = t.pivot(index="trait", columns="family", values="estimate").reindex(keep).reset_index()
    units = {"release_speed": "mph", "release_spin_rate": "rpm", "release_extension": "ft", "release_pos_z": "ft",
             "hb_arm": "in", "ivb": "in", "arm_angle": "deg"}
    wide.insert(1, "unit", wide["trait"].map(units))
    r = lo[(lo["aaa_role"] != "all") & lo["trait"].isin(["release_speed", "release_spin_rate", "ivb", "hb_arm"])].copy()
    r["estimate"] = r.apply(lambda x: f"{x['median']:+.2f} [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}]", axis=1)
    rw = r.pivot_table(index=["family", "aaa_role"], columns="trait", values="estimate", aggfunc="first").reset_index()
    md += ["## 3. Level offsets (MLB minus Triple-A)\n",
           "Same pitcher, same cleaned pitch type, same month, at least 15 usable pitches at each level. "
           "Median of cell differences with a 95% pitcher-bootstrap interval. Horizontal break is arm-side positive.\n",
           md_table(wide), "", "By pitch family and Triple-A role:\n", md_table(rw), ""]

    # 4. scope
    sc = pd.read_csv(PROCESSED / "scope_counts.csv")
    main_t = sc[sc["min_aaa_pitches"].isin([0, 300])]
    md += ["## 4. Sample size by season\n",
           "As of the first day of each Triple-A season. `pre_debut`: no MLB debut yet. `light_mlb`: debuted 2020 or "
           "later with at most 130 MLB batters faced before the season. Outcome = MLB debut (pre-debut) or first MLB "
           "game after the Triple-A season starts (light MLB), through the end of the next season. Only Triple-A "
           "pitches before the outcome count (the as-of rule). Window = batters faced in that stint, capped at 150. "
           "These per-season counts can list the same outcome under two seasons; section 6 counts each once. "
           "2026 outcomes are incomplete.\n",
           "At least 300 usable Triple-A pitches before the outcome:\n",
           md_table(_ints(main_t), "{:.3f}"), "",
           "All thresholds: `data/processed/scope_counts.csv`\n"]

    # 5. reliability
    rel = pd.read_csv(PROCESSED / "outcome_reliability.csv")
    md += ["## 5. Outcome reliability\n",
           "Split-half reliability of K-BB% over a debut's first MLB batters (odd vs even PA, Spearman-Brown):\n",
           md_table(_ints(rel), "{:.3f}"), ""]

    # 6. design + power
    pw = pd.read_csv(PROCESSED / "power_designs.csv")
    ss = pd.read_parquet(PROCESSED / "study_sample.parquet")
    split_t = ss.groupby(["split", "group"]).size().unstack(fill_value=0).reset_index()
    md += ["## 6. Study design and power\n",
           "Each MLB outcome counts once, assigned to the pitcher's last Triple-A season before it; pitchers in the "
           "locked test are removed from development. Power = smallest reduction in out-of-sample squared error "
           "(stuff + results vs results only) detectable with 80% power, one-sided paired test at 5%, at the "
           "150-batter outcome reliability. `chosen` marks the design in `config/project.yaml`.\n",
           md_table(_ints(pw), "{:.3f}"), "",
           "Study sample under the chosen design (MLB outcomes):\n",
           md_table(_ints(split_t)), "",
           "Rows: `data/processed/study_sample.parquet`\n"]

    out = DOCS / "analysis" / "step1_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
