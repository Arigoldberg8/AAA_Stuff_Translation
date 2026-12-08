"""Step 2b: time-ordered stuff model.

What it learns: from MLB pitches only, how a pitch's park-neutral physical traits
relate to what happens when the batter swings:
    whiff   P(swing and miss | swing)
    foul    P(foul | contact)
    xw      expected wOBA on balls in play (Statcast xwOBA)
The three combine into one expected run value per swing, averaged over the MLB
count mix (so a pitch's grade doesn't depend on the count it was thrown in),
then scaled like Stuff+: 100 = average MLB pitcher-pitch type, 10 = one SD,
higher = better for the pitcher.

Leakage rules (analysis plan, sections 5 and 11)
  * Study-sample pitchers (locked and forward tests) never appear in training,
    run values or scaling.
  * Time rule, at both levels: anything graded for season t comes from models
    trained only on MLB seasons through t.
  * Every pitcher has one fold (src/models/folds.py). For cutoff t and fold k,
    models train on MLB seasons <= t minus fold k, and grade season-t pitches of
    fold-k pitchers at both levels. So every MLB grade is out of fold.
  * Hyperparameters are fixed; the number of trees is set by early stopping on
    a pitcher-grouped slice of the training data only.

Triple-A pitches are graded twice: with their park-neutral traits as measured
("raw") and with the MLB-minus-Triple-A level offsets added ("offset"). Which
version is used is decided later from the same-period Triple-A split.

Outputs (data/processed/stuff/):
  grades_mlb_<t>.parquet, grades_aaa_<t>.parquet, diagnostics.csv,
  run_values_<t>.json, scaling.csv, parts/ (resumable pieces),
  models/ (fold models for the Triple-A cutoffs, used later to explain grades)

Usage (from the repo root):
    python -m src.models.stuff_model                 # full run (hours; resumable)
    python -m src.models.stuff_model --quick         # small smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score

from ..data.common import PROCESSED, ROOT, load_config

FAMILIES = ["fastball", "cutter", "breaking", "offspeed"]
FEATURES = [
    "release_speed_n", "ivb_n", "hb_arm_n", "release_spin_rate_n", "spin_axis_dev_n",
    "release_extension_n", "release_pos_z_n", "rel_side_arm_n", "arm_angle_n", "vaa_adj_n",
    "velo_diff_fb", "hb_diff_fb", "ivb_diff_fb", "spin_diff_fb", "axis_dev_diff_fb", "same_hand",
]
KEYS = ["level", "season", "game_pk", "at_bat_number", "pitch_number", "pitcher", "pitch_type_clean", "family"]
WHIFF = {"swinging_strike", "swinging_strike_blocked"}
FOUL = {"foul", "foul_tip"}
BUNTS = {"foul_bunt", "missed_bunt", "bunt_foul_tip"}
BUNT_EVENTS = {"sac_bunt", "sac_bunt_double_play"}
LOAD = list(dict.fromkeys(KEYS + FEATURES[:-1] + [
    "p_throws", "stand", "balls", "strikes", "description", "events",
    "estimated_woba_using_speedangle", "delta_run_exp"]))
OFFSET_TRAITS = {
    "release_speed": "release_speed_n", "release_spin_rate": "release_spin_rate_n",
    "release_extension": "release_extension_n", "release_pos_z": "release_pos_z_n",
    "rel_side_arm": "rel_side_arm_n", "hb_arm": "hb_arm_n", "ivb": "ivb_n", "arm_angle": "arm_angle_n",
}
DIFF_FROM = {"velo_diff_fb": "release_speed", "hb_diff_fb": "hb_arm", "ivb_diff_fb": "ivb",
             "spin_diff_fb": "release_spin_rate"}
MIN_SCALE_PITCHES = 100
OUT = PROCESSED / "stuff"


# ------------------------------------------------------------------ data
def _label(d: pd.DataFrame) -> pd.DataFrame:
    desc = d["description"].astype(str)
    bunt = desc.isin(BUNTS) | d["events"].isin(BUNT_EVENTS)
    d["swing"] = (desc.isin(WHIFF) | desc.isin(FOUL) | desc.eq("hit_into_play")) & ~bunt
    d["is_whiff"] = desc.isin(WHIFF)
    d["contact"] = d["swing"] & ~d["is_whiff"]
    d["is_foul"] = desc.isin(FOUL)
    d["bip"] = d["swing"] & desc.eq("hit_into_play") & d["estimated_woba_using_speedangle"].notna()
    d["same_hand"] = (d["stand"].astype(str) == d["p_throws"].astype(str)).astype(np.int8)
    return d


def load(level: str, seasons, exclude: set, folds: pd.Series) -> pd.DataFrame:
    parts = []
    for s in seasons:
        f = PROCESSED / f"features_{level}_{s}.parquet"
        if not f.exists():
            continue
        cols = LOAD + (["pre_outcome", "fbref_asof"] if level == "aaa" else [])
        d = pd.read_parquet(f, columns=cols)
        if level == "mlb":
            d = d[~d["pitcher"].isin(exclude)]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["fold"] = d["pitcher"].map(folds).astype("int8")
    for c in ["level", "family", "pitch_type_clean", "p_throws", "stand", "description", "events"]:
        d[c] = d[c].astype("category")
    return _label(d)


def study_pitchers() -> set:
    s = pd.read_parquet(PROCESSED / "study_sample.parquet", columns=["pitcher", "split"])
    return set(s.loc[s["split"].isin(["lock", "forward"]), "pitcher"])


# ------------------------------------------------------------------ run values
def run_values(mlb: pd.DataFrame) -> dict:
    """Count-averaged run values (batting-team perspective) from MLB seasons <= cutoff."""
    sw = mlb[mlb["swing"]]
    count = sw["balls"].astype(int).astype(str) + "-" + sw["strikes"].astype(int).astype(str)
    w = count.value_counts(normalize=True)
    rvw = sw[sw["is_whiff"]].groupby(count[sw["is_whiff"]])["delta_run_exp"].mean()
    rvf = sw[sw["is_foul"]].groupby(count[sw["is_foul"]])["delta_run_exp"].mean()
    b = sw[sw["bip"]]
    bc = count[sw["bip"]]
    X = pd.get_dummies(bc).astype(float)
    X["xw"] = b["estimated_woba_using_speedangle"].to_numpy()
    coef, *_ = np.linalg.lstsq(X.to_numpy(), b["delta_run_exp"].to_numpy(), rcond=None)
    a = pd.Series(coef[:-1], index=X.columns[:-1])
    return {
        "k_whiff": float((w * rvw.reindex(w.index)).sum()),
        "k_foul": float((w * rvf.reindex(w.index)).sum()),
        "k_bip_intercept": float((w * a.reindex(w.index)).sum()),
        "bip_slope": float(coef[-1]),
        "count_weights": w.to_dict(),
    }


def rv_from(p_whiff, p_foul, xw, rv: dict):
    return (p_whiff * rv["k_whiff"]
            + (1 - p_whiff) * p_foul * rv["k_foul"]
            + (1 - p_whiff) * (1 - p_foul) * (rv["k_bip_intercept"] + rv["bip_slope"] * xw))


# ------------------------------------------------------------------ models
def _inner_split(pitchers: np.ndarray, seed: int) -> np.ndarray:
    """~10% of training pitchers held out for early stopping (pitcher-grouped)."""
    h = np.array([int(hashlib.md5(f"{seed}:{p}".encode()).hexdigest(), 16) % 10 for p in pitchers])
    return h == 0


def _fit(kind, X, y, groups, params, seed, max_rows):
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y, groups = X.iloc[idx], y.iloc[idx], groups[idx]
    ev = _inner_split(groups, seed)
    Model = xgb.XGBClassifier if kind == "clf" else xgb.XGBRegressor
    extra = {"objective": "binary:logistic", "eval_metric": "logloss"} if kind == "clf" else \
            {"objective": "reg:squarederror", "eval_metric": "rmse"}
    m = Model(**params, **extra, random_state=seed)
    m.fit(X[~ev], y[~ev], eval_set=[(X[ev], y[ev])], verbose=False)
    return m


def train_family(train: pd.DataFrame, params, seed, max_rows):
    out = {}
    sw = train[train["swing"]]
    out["whiff"] = _fit("clf", sw[FEATURES], sw["is_whiff"].astype(int), sw["pitcher"].to_numpy(), params, seed, max_rows)
    ct = train[train["contact"]]
    out["foul"] = _fit("clf", ct[FEATURES], ct["is_foul"].astype(int), ct["pitcher"].to_numpy(), params, seed + 1, max_rows)
    bp = train[train["bip"]]
    out["xw"] = _fit("reg", bp[FEATURES], bp["estimated_woba_using_speedangle"], bp["pitcher"].to_numpy(), params, seed + 2, max_rows)
    return out


def predict(models, d: pd.DataFrame) -> pd.DataFrame:
    X = d[FEATURES]
    return pd.DataFrame({
        "p_whiff": models["whiff"].predict_proba(X)[:, 1],
        "p_foul": models["foul"].predict_proba(X)[:, 1],
        "xw": models["xw"].predict(X),
    }, index=d.index)


def diagnostics(models, d: pd.DataFrame) -> dict:
    """Out-of-fold fit on MLB season-t pitches of the held-out fold."""
    out = {}
    pr = predict(models, d)
    for target, mask, ycol, pcol in [("whiff", d["swing"], "is_whiff", "p_whiff"),
                                     ("foul", d["contact"], "is_foul", "p_foul")]:
        y = d.loc[mask, ycol].astype(int).to_numpy()
        p = pr.loc[mask, pcol].to_numpy()
        if len(y) > 50 and 0 < y.mean() < 1:
            out[f"{target}_n"] = len(y)
            out[f"{target}_logloss"] = log_loss(y, p)
            out[f"{target}_logloss_base"] = log_loss(y, np.full_like(p, y.mean(), dtype=float))
            out[f"{target}_auc"] = roc_auc_score(y, p)
    m = d["bip"]
    y = d.loc[m, "estimated_woba_using_speedangle"].to_numpy()
    p = pr.loc[m, "xw"].to_numpy()
    if len(y) > 50:
        out["xw_n"] = len(y)
        out["xw_rmse"] = float(np.sqrt(np.mean((y - p) ** 2)))
        out["xw_r2"] = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    return out


# ------------------------------------------------------------------ offsets for Triple-A
def offset_frame(d: pd.DataFrame, offsets: pd.DataFrame) -> pd.DataFrame:
    """Add MLB-minus-Triple-A level offsets (family medians, all roles) to Triple-A traits."""
    o = offsets[offsets["aaa_role"] == "all"].pivot(index="family", columns="trait", values="median")
    d = d.copy()
    fam = d["family"].astype(str)
    for trait, col in OFFSET_TRAITS.items():
        if trait in o.columns:
            d[col] = d[col] + fam.map(o[trait]).fillna(0).to_numpy()
    fb = o.loc["fastball"] if "fastball" in o.index else None
    for dcol, trait in DIFF_FROM.items():
        if fb is not None and trait in o.columns:
            d[dcol] = d[dcol] + (fam.map(o[trait]).fillna(0) - fb[trait]).to_numpy()
    return d


# ------------------------------------------------------------------ main loop
def run(cutoffs, n_folds, max_rows, params, seed, save_models, quick=False):
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    folds = pd.read_parquet(ROOT / cfg["folds"]["assignment_file"]).set_index("pitcher")["fold"]
    if quick:
        folds = folds % n_folds
    exclude = study_pitchers()
    aaa_seasons = set(cfg["seasons"]["aaa_all"])
    offsets = pd.read_csv(PROCESSED / "level_offsets.csv")
    mlb_all = load("mlb", range(2020, max(cutoffs) + 1), exclude, folds)
    print(f"MLB training pool: {len(mlb_all):,} pitches, {mlb_all['pitcher'].nunique():,} pitchers "
          f"({len(exclude)} study pitchers excluded)")
    diag_path = OUT / "diagnostics.csv"

    for t in cutoffs:
        hist = mlb_all[mlb_all["season"] <= t]
        rv = run_values(hist)
        (OUT / f"run_values_{t}.json").write_text(json.dumps(rv, indent=2, default=str))
        aaa = None
        if t in aaa_seasons and (PROCESSED / f"features_aaa_{t}.parquet").exists():
            aaa = load("aaa", [t], set(), folds)
            aaa_off = offset_frame(aaa, offsets)
        for k in range(n_folds):
            for fam in FAMILIES:
                part = OUT / "parts" / f"{t}_f{k}_{fam}.parquet"
                if part.exists():
                    continue
                train = hist[(hist["fold"] != k) & (hist["family"] == fam)]
                models = train_family(train, params, seed + 1000 * t + 10 * k, max_rows)
                if save_models and t in aaa_seasons:  # kept for explaining Triple-A grades later
                    md = OUT / "models"
                    md.mkdir(exist_ok=True)
                    for name, m in models.items():
                        m.save_model(md / f"{t}_f{k}_{fam}_{name}.ubj")
                held = hist[(hist["season"] == t) & (hist["fold"] == k) & (hist["family"] == fam)]
                pieces = []
                if len(held):
                    p = predict(models, held)
                    pieces.append(pd.concat([held[KEYS].reset_index(drop=True), p.reset_index(drop=True)], axis=1)
                                  .assign(version="mlb"))
                    diag = {"cutoff": t, "fold": k, "family": fam, "n_train": len(train), **diagnostics(models, held)}
                    pd.DataFrame([diag]).to_csv(diag_path, mode="a", header=not diag_path.exists(), index=False)
                if aaa is not None:
                    for version, frame in [("raw", aaa), ("offset", aaa_off)]:
                        sel = frame[(frame["fold"] == k) & (frame["family"] == fam)]
                        if len(sel):
                            p = predict(models, sel)
                            extra = sel[["pre_outcome", "fbref_asof"]].reset_index(drop=True)
                            pieces.append(pd.concat([sel[KEYS].reset_index(drop=True), extra, p.reset_index(drop=True)],
                                                    axis=1).assign(version=version))
                pd.concat(pieces, ignore_index=True).to_parquet(part, index=False)
                print(f"  cutoff {t} fold {k} {fam}: trained on {len(train):,}, graded {sum(len(x) for x in pieces):,}")
        finalize(t, n_folds, rv)


def finalize(t, n_folds, rv):
    parts = [OUT / "parts" / f"{t}_f{k}_{fam}.parquet" for k in range(n_folds) for fam in FAMILIES]
    if not all(p.exists() for p in parts):
        print(f"cutoff {t}: not all parts present yet; rerun to finish")
        return
    g = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    g["rv"] = rv_from(g["p_whiff"], g["p_foul"], g["xw"], rv)
    m = g[g["version"] == "mlb"]
    pt = m.groupby(["pitcher", "pitch_type_clean"], observed=True)["rv"].agg(["mean", "size"])
    pt = pt[pt["size"] >= MIN_SCALE_PITCHES]
    mu, sd = pt["mean"].mean(), pt["mean"].std()
    g["stuff_plus"] = 100 - 10 * (g["rv"] - mu) / sd
    scale = pd.DataFrame([{"cutoff": t, "rv_mean": mu, "rv_sd": sd, "pitch_types": len(pt)}])
    sp = OUT / "scaling.csv"
    old = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    pd.concat([old[old.get("cutoff", pd.Series(dtype=int)) != t] if len(old) else old, scale]).to_csv(sp, index=False)
    g[g["version"] == "mlb"].drop(columns=["pre_outcome", "fbref_asof"], errors="ignore").to_parquet(
        OUT / f"grades_mlb_{t}.parquet", index=False)
    a = g[g["version"] != "mlb"]
    if len(a):
        a.to_parquet(OUT / f"grades_aaa_{t}.parquet", index=False)
    print(f"cutoff {t}: wrote grades (MLB {len(m):,} pitches; Triple-A {len(a):,} rows); "
          f"Stuff+ scale mean {mu:.4f} sd {sd:.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cutoffs", default="2020-2026")
    p.add_argument("--max-rows", type=int, default=600_000, help="cap on training rows per model")
    p.add_argument("--no-save-models", action="store_true")
    p.add_argument("--quick", action="store_true", help="smoke test: cutoff 2023, 2 folds, small models")
    a = p.parse_args(argv)
    cfg = load_config()
    params = dict(n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", early_stopping_rounds=30, n_jobs=-1)
    seed = cfg["folds"]["seed"]
    from ..data.common import parse_seasons

    if a.quick:
        global OUT
        OUT = PROCESSED / "stuff_quick"
        params.update(n_estimators=80, learning_rate=0.15)
        run([2023], 2, 60_000, params, seed, save_models=False, quick=True)
    else:
        run(parse_seasons(a.cutoffs), cfg["folds"]["n_folds"], a.max_rows, params, seed,
            save_models=not a.no_save_models)


if __name__ == "__main__":
    main()
