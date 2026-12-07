"""Step 0 audit: is the raw data complete and comparable across levels?

Reads the interim tables and writes
    docs/audit/step0_audit.md          (summary, tracked in git)
    data/processed/audit/*.csv         (full detail, local only)

Sections
  1. Overview by level-season
  2. Coverage vs the schedule (overall and by park)
  3. Key-field availability (columns present, % non-null)
  4. Pitch-type label mix by level
  5. Pitcher IDs: Triple-A pitchers seen in MLB, people-endpoint coverage
  6. Level calibration, first pass: same pitcher, same pitch type, same month,
     MLB minus Triple-A trait differences

Usage (from the repo root):
    python -m src.data.audit_step0
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from .common import DOCS, INTERIM, PROCESSED, get_snapshot, md_table

KEY_FIELDS = [
    "pitch_type", "release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z",
    "release_extension", "release_pos_x", "release_pos_y", "release_pos_z", "arm_angle",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z", "sz_top", "sz_bot",
    "effective_speed", "description", "events", "launch_speed", "launch_angle",
    "estimated_woba_using_speedangle", "delta_run_exp", "balls", "strikes",
    "stand", "p_throws", "home_team", "bat_speed", "swing_length",
]
CALIB_TRAITS = [
    "release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z",
    "release_extension", "release_pos_x", "release_pos_z", "arm_angle",
]
SPIN_FIELDS = ["release_spin_rate", "release_extension", "arm_angle", "pfx_x"]
MIN_CELL_PITCHES = 15  # per level, per pitcher-month-pitch type, for calibration
COVERAGE_FLAG = 0.90
MISSING_FLAG = 0.05


def _tables():
    out = []
    for f in sorted(INTERIM.glob("savant_*_*.parquet")):
        _, level, season = f.stem.split("_")
        out.append((level, int(season), f))
    return out


def _read(f, cols):
    import pyarrow.parquet as pq

    have = set(pq.read_schema(f).names)
    return pd.read_parquet(f, columns=[c for c in cols if c in have]), have


def overview(tables):
    rows = []
    for level, season, f in tables:
        df, _ = _read(f, ["game_pk", "pitcher", "game_date"])
        rows.append({
            "level": level, "season": season, "pitches": len(df),
            "games": df["game_pk"].nunique(), "pitchers": df["pitcher"].nunique(),
            "first_date": df["game_date"].min(), "last_date": df["game_date"].max(),
        })
    return pd.DataFrame(rows)


def coverage(tables):
    sched_path = INTERIM / "statsapi_schedule.parquet"
    if not sched_path.exists():
        return None, None
    sched = pd.read_parquet(sched_path)
    today = dt.date.today().isoformat()
    sched = sched[~sched["status"].isin(["Cancelled", "Postponed"]) & (sched["official_date"] <= today)]
    # made-up and suspended games can appear more than once under the same game_pk
    sched = sched.sort_values("official_date").drop_duplicates("game_pk", keep="last")
    by_season, by_venue = [], []
    for level, season, f in tables:
        df, have = _read(f, ["game_pk"] + SPIN_FIELDS)
        s = sched[(sched["level"] == level) & (sched["season"] == season)]
        per_game = df.groupby("game_pk").size().rename("pitches")
        miss = df.assign(**{f"miss_{c}": df[c].isna() for c in SPIN_FIELDS if c in have})
        miss_cols = [c for c in miss.columns if c.startswith("miss_")]
        game_miss = miss.groupby("game_pk")[miss_cols].mean()
        g = s.merge(per_game, left_on="game_pk", right_index=True, how="left")
        g = g.merge(game_miss, left_on="game_pk", right_index=True, how="left")
        g["tracked"] = g["pitches"].notna()
        by_season.append({
            "level": level, "season": season, "scheduled_games": len(g),
            "tracked_games": int(g["tracked"].sum()),
            "coverage": g["tracked"].mean() if len(g) else np.nan,
            "savant_games_not_in_schedule": int((~per_game.index.isin(s["game_pk"])).sum()),
        })
        agg = {"scheduled_games": ("game_pk", "size"), "tracked_games": ("tracked", "sum"),
               "pitches_per_game": ("pitches", "mean")}
        agg.update({c: (c, "mean") for c in miss_cols})
        v = g.groupby(["venue_id", "venue"], dropna=False).agg(**agg).reset_index()
        v.insert(0, "season", season)
        v.insert(0, "level", level)
        v["coverage"] = v["tracked_games"] / v["scheduled_games"]
        by_venue.append(v)
    return pd.DataFrame(by_season), pd.concat(by_venue, ignore_index=True)


def field_availability(tables):
    rows = []
    for level, season, f in tables:
        df, have = _read(f, KEY_FIELDS)
        row = {"level": level, "season": season}
        for c in KEY_FIELDS:
            row[c] = df[c].notna().mean() if c in have else np.nan
        rows.append(row)
    wide = pd.DataFrame(rows)
    long = wide.melt(id_vars=["level", "season"], var_name="field", value_name="pct_non_null")
    return wide, long


def pitch_mix(tables):
    rows = []
    for level, season, f in tables:
        df, _ = _read(f, ["pitch_type"])
        vc = df["pitch_type"].fillna("NA").value_counts(normalize=True)
        for k, v in vc.items():
            rows.append({"level": level, "season": season, "pitch_type": k, "share": v})
    mix = pd.DataFrame(rows)
    pivot = mix.pivot_table(index="pitch_type", columns=["level", "season"], values="share", fill_value=0)
    return pivot


def id_overlap(tables):
    mlb_first = {}
    aaa_by_season = {}
    for level, season, f in tables:
        df, _ = _read(f, ["pitcher", "game_date"])
        firsts = df.groupby("pitcher")["game_date"].min()
        if level == "mlb":
            for pid, d in firsts.items():
                if pid not in mlb_first or d < mlb_first[pid]:
                    mlb_first[pid] = d
        else:
            aaa_by_season[season] = set(firsts.index)
    people = None
    if (INTERIM / "statsapi_people.parquet").exists():
        people = pd.read_parquet(INTERIM / "statsapi_people.parquet").set_index("player_id")
    rows = []
    for season, ids in sorted(aaa_by_season.items()):
        in_mlb = [i for i in ids if i in mlb_first]
        row = {"aaa_season": season, "aaa_pitchers": len(ids),
               "seen_in_mlb_data_any_time": len(in_mlb)}
        if people is not None:
            p = people.reindex(list(ids))
            row["in_people_endpoint"] = int(p["name"].notna().sum())
            debut = pd.to_datetime(p["mlb_debut_date"], errors="coerce")
            row["debuted_before_season"] = int((debut.dt.year < season).sum())
            row["debuted_this_or_next_season"] = int(debut.dt.year.between(season, season + 1).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def level_calibration(tables):
    cols = ["pitcher", "game_date", "pitch_type"] + CALIB_TRAITS
    parts = []
    for level, season, f in tables:
        df, _ = _read(f, cols)
        df["level"], df["season"] = level, season
        df["month"] = df["game_date"].str[:7]
        parts.append(df)
    if not parts:
        return None, None
    d = pd.concat(parts, ignore_index=True)
    d = d[d["pitch_type"].notna()]
    traits = [t for t in CALIB_TRAITS if t in d.columns]
    keys = ["pitcher", "season", "month", "pitch_type"]
    cnt = d.groupby(keys + ["level"]).size().unstack("level")
    if not {"mlb", "aaa"} <= set(cnt.columns):
        return None, None
    ok = cnt[(cnt["mlb"] >= MIN_CELL_PITCHES) & (cnt["aaa"] >= MIN_CELL_PITCHES)].index
    if len(ok) == 0:
        return None, None
    means = d.set_index(keys).loc[lambda x: x.index.isin(ok)].groupby(keys + ["level"])[traits].mean()
    diff = (means.xs("mlb", level="level") - means.xs("aaa", level="level")).reset_index()
    summary = []
    for t in traits:
        for season, grp in [("all", diff)] + list(diff.groupby("season")):
            x = grp[t].dropna()
            if x.empty:
                continue
            summary.append({
                "trait": t, "season": season, "cells": len(x), "pitchers": grp.loc[x.index, "pitcher"].nunique(),
                "median_mlb_minus_aaa": x.median(), "mean": x.mean(),
                "p25": x.quantile(0.25), "p75": x.quantile(0.75),
            })
    return pd.DataFrame(summary), diff


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    snapshot = get_snapshot()
    tables = _tables()
    if not tables:
        raise SystemExit("No Savant tables in data/interim. Run build_tables first.")
    out_dir = PROCESSED / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (DOCS / "audit").mkdir(parents=True, exist_ok=True)

    md = [f"# Step 0 audit\n\nSnapshot: `{snapshot}` · generated {dt.date.today().isoformat()}\n"]

    ov = overview(tables)
    ov.to_csv(out_dir / "overview.csv", index=False)
    md += ["## 1. Overview\n", md_table(ov, "{:,.0f}"), ""]

    cov_s, cov_v = coverage(tables)
    if cov_s is not None:
        cov_s.to_csv(out_dir / "coverage_by_season.csv", index=False)
        cov_v.to_csv(out_dir / "coverage_by_venue.csv", index=False)
        md += ["## 2. Coverage vs schedule\n", md_table(cov_s), ""]
        miss_cols = [c for c in cov_v.columns if c.startswith("miss_")]
        flag = (cov_v["coverage"] < COVERAGE_FLAG)
        # Compare each park to the typical park at its level-season, so a field that is
        # missing everywhere at a level (reported in section 3) doesn't flag every park.
        for c in miss_cols:
            baseline = cov_v.groupby(["level", "season"])[c].transform("median")
            flag |= cov_v[c] > baseline + MISSING_FLAG
        flagged = cov_v[flag].sort_values(["level", "season", "coverage"])
        md += [f"### Parks flagged (coverage < {COVERAGE_FLAG:.0%}, or a key field missing "
               f"{MISSING_FLAG:.0%}+ more often than the typical park at that level)\n",
               md_table(flagged) if len(flagged) else "_None._",
               "\nFull table: `data/processed/audit/coverage_by_venue.csv`\n"]
    else:
        md += ["## 2. Coverage vs schedule\n", "_Schedule not pulled yet; run `pull_statsapi schedule`._\n"]

    wide, long = field_availability(tables)
    long.to_csv(out_dir / "field_availability.csv", index=False)
    t = wide.set_index(["level", "season"]).T.reset_index().rename(columns={"index": "field"})
    t.columns = ["field"] + [f"{lv} {s}" for lv, s in wide[["level", "season"]].itertuples(index=False)]
    md += ["## 3. Key-field availability (share non-null; blank = column absent)\n", md_table(t, "{:.2f}"), ""]

    mix = pitch_mix(tables)
    mix.to_csv(out_dir / "pitch_mix.csv")
    mix_t = mix.copy()
    mix_t.columns = [f"{lv} {s}" for lv, s in mix_t.columns]
    md += ["## 4. Pitch-type label mix (share of pitches)\n", md_table(mix_t.reset_index(), "{:.3f}"), ""]

    ids = id_overlap(tables)
    ids.to_csv(out_dir / "id_overlap.csv", index=False)
    md += ["## 5. Triple-A pitcher IDs\n", md_table(ids, "{:,.0f}"),
           "\n`seen_in_mlb_data_any_time` counts MLB pitches before or after the Triple-A season. "
           "The people-endpoint columns appear once `pull_statsapi people` has run.\n"]

    cal, cal_detail = level_calibration(tables)
    md += ["## 6. Level calibration (first pass)\n",
           f"Cells = same pitcher, same pitch type, same calendar month, at least {MIN_CELL_PITCHES} pitches at each level. "
           "Values are MLB minus Triple-A. Velocity can move for real reasons (adrenaline, role); "
           "spin, movement and release offsets that are consistent across pitchers point to measurement differences.\n"]
    if cal is not None:
        cal.to_csv(out_dir / "level_calibration_summary.csv", index=False)
        cal_detail.to_csv(out_dir / "level_calibration_cells.csv", index=False)
        md += [md_table(cal[cal["season"] == "all"], "{:.3f}"), "\nBy season: `data/processed/audit/level_calibration_summary.csv`\n"]
    else:
        md += ["_Not enough pitchers with pitches at both levels in the same month (or one level missing)._\n"]

    path = DOCS / "audit" / "step0_audit.md"
    path.write_text("\n".join(md))
    print(f"wrote {path}")
    print(f"details in {out_dir}")


if __name__ == "__main__":
    main()
