"""Step 3a: should Triple-A pitches be graded with the level offsets added?

Pre-registered rule (analysis plan, section 5): pick the version whose Triple-A
grades best match the grades the same pitches get in MLB, cross-fitted so the
offsets used for a pitcher never came from him.

  Cells   non-study pitchers, same season, month and cleaned pitch type,
          at least 15 usable pitches at each level (src/features/level_offsets.py)
  Fold k  offsets re-estimated from cells of pitchers outside fold k; fold-k
          pitchers' Triple-A pitches re-graded with them by the same fold-k
          models (cutoff = season) that graded their MLB pitches
  Metric  weighted mean squared difference between a cell's MLB Stuff+ and its
          Triple-A Stuff+, weight = 1 / (1/n_aaa + 1/n_mlb)
  Rule    offset version if its cross-fitted error is lower than raw; else raw

No outcomes are used. Writes data/processed/offset_decision.json and
data/processed/offset_decision_cells.parquet.

Usage (from the repo root):
    python -m src.evaluation.offset_decision
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from ..data.common import PROCESSED, ROOT, load_config
from ..features.level_offsets import TRAITS, load_cells
from ..models.stuff_model import FAMILIES, FEATURES, offset_frame, predict, rv_from

SEASONS = range(2023, 2027)
N_BOOT = 1000
SEED = 20261205
STUFF = PROCESSED / "stuff"
KEYS = ["game_pk", "at_bat_number", "pitch_number", "pitcher"]


def load_models(t: int, k: int, fam: str) -> dict:
    out = {}
    for name in ["whiff", "foul", "xw"]:
        m = xgb.XGBRegressor() if name == "xw" else xgb.XGBClassifier()
        m.load_model(STUFF / "models" / f"{t}_f{k}_{fam}_{name}.ubj")
        out[name] = m
    return out


def offsets_from(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam, g in cells.groupby("family"):
        for t in TRAITS:
            rows.append({"family": fam, "aaa_role": "all", "trait": t, "median": g[t].median()})
    return pd.DataFrame(rows)


def stuff_plus(pred: pd.DataFrame, t: int, scaling: pd.DataFrame) -> np.ndarray:
    rv = json.loads((STUFF / f"run_values_{t}.json").read_text())
    s = scaling.set_index("cutoff").loc[t]
    r = rv_from(pred["p_whiff"], pred["p_foul"], pred["xw"], rv)
    return (100 - 10 * (r - s["rv_mean"]) / s["rv_sd"]).to_numpy()


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    folds = pd.read_parquet(ROOT / cfg["folds"]["assignment_file"]).set_index("pitcher")["fold"]
    scaling = pd.read_csv(STUFF / "scaling.csv")
    cells = load_cells()
    cells["fold"] = cells["pitcher"].map(folds)
    ckey = ["pitcher", "season", "month", "pitch_type_clean"]
    print(f"{len(cells):,} cells, {cells['pitcher'].nunique():,} non-study pitchers")

    out = []
    for t in SEASONS:
        c_t = cells[cells["season"] == t]
        if c_t.empty:
            continue
        fa = pd.read_parquet(PROCESSED / f"features_aaa_{t}.parquet",
                             columns=KEYS + ["game_date", "pitch_type_clean", "family", "stand", "p_throws"] + FEATURES[:-1])
        fa["month"] = fa["game_date"].str[:7]
        fa = fa.merge(c_t[ckey], on=["pitcher", "month", "pitch_type_clean"], how="inner")
        fa["same_hand"] = (fa["stand"].astype(str) == fa["p_throws"].astype(str)).astype(np.int8)
        ga = pd.read_parquet(STUFF / f"grades_aaa_{t}.parquet", columns=KEYS + ["version", "stuff_plus"])
        ga = ga[ga["version"] == "raw"].drop(columns="version").rename(columns={"stuff_plus": "sp_raw"})
        fa = fa.merge(ga, on=KEYS, how="left")
        fm = pd.read_parquet(PROCESSED / f"features_mlb_{t}.parquet", columns=KEYS + ["game_date", "pitch_type_clean"])
        fm["month"] = fm["game_date"].str[:7]
        fm = fm.merge(c_t[ckey], on=["pitcher", "month", "pitch_type_clean"], how="inner")
        gm = pd.read_parquet(STUFF / f"grades_mlb_{t}.parquet", columns=KEYS + ["stuff_plus"])
        fm = fm.merge(gm, on=KEYS, how="inner")

        fa["sp_offset_cf"] = np.nan
        for k in sorted(c_t["fold"].unique()):
            off_k = offsets_from(cells[cells["fold"] != k])
            sel = fa["pitcher"].map(folds).eq(k)
            if not sel.any():
                continue
            adj = offset_frame(fa[sel], off_k)
            for fam in FAMILIES:
                m = adj["family"].astype(str).eq(fam)
                if not m.any():
                    continue
                pred = predict(load_models(t, int(k), fam), adj[m])
                fa.loc[adj.index[m], "sp_offset_cf"] = stuff_plus(pred, t, scaling)

        a = fa.groupby(ckey, observed=True).agg(aaa_raw=("sp_raw", "mean"), aaa_offset=("sp_offset_cf", "mean"),
                                                n_aaa=("sp_raw", "size")).reset_index()
        b = fm.groupby(ckey, observed=True).agg(mlb=("stuff_plus", "mean"), n_mlb=("stuff_plus", "size")).reset_index()
        out.append(a.merge(b, on=ckey))
        print(f"season {t}: {len(out[-1]):,} cells re-graded")

    c = pd.concat(out, ignore_index=True).dropna()
    c["w"] = 1 / (1 / c["n_aaa"] + 1 / c["n_mlb"])
    c.to_parquet(PROCESSED / "offset_decision_cells.parquet", index=False)

    def metrics(df):
        w = df["w"]
        res = {}
        for v in ["aaa_raw", "aaa_offset"]:
            d = df["mlb"] - df[v]
            res[v] = {"bias": float(np.average(d, weights=w)), "mse": float(np.average(d ** 2, weights=w)),
                      "corr": float(df["mlb"].corr(df[v]))}
        return res

    m = metrics(c)
    rng = np.random.default_rng(SEED)
    by_p = {p: g for p, g in c.groupby("pitcher")}
    ids = np.array(list(by_p))
    diffs = []
    for _ in range(N_BOOT):
        s = pd.concat([by_p[p] for p in rng.choice(ids, len(ids), replace=True)])
        mm = metrics(s)
        diffs.append(mm["aaa_raw"]["mse"] - mm["aaa_offset"]["mse"])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    choice = "offset" if m["aaa_offset"]["mse"] < m["aaa_raw"]["mse"] else "raw"
    result = {"aaa_version": choice, "cells": len(c), "pitchers": int(c["pitcher"].nunique()),
              "metrics": m, "mse_raw_minus_offset": m["aaa_raw"]["mse"] - m["aaa_offset"]["mse"],
              "mse_diff_ci95": [float(lo), float(hi)],
              "rule": "offset if cross-fitted MSE(offset) < MSE(raw), else raw"}
    (PROCESSED / "offset_decision.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
