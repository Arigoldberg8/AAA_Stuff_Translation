"""Step 3b: Arsenal Score.

Turns pitch-level Stuff+ into one number per pitcher-season (analysis plan,
section 6):

  1. Pitch grades by batter side. Mean Stuff+ of the pitches a pitcher threw to
     right- and to left-handed batters, by pitch type. The overall grade for a
     pitch is shrunk toward the MLB average for that pitch type that season;
     each side's grade is shrunk toward the pitcher's overall grade for it.
  2. Components per side: usage-weighted mean grade; best and second-best grade
     among pitches thrown at least 8% of the time; depth = number of such pitches
     graded above their pitch type's MLB average. Overall components weight the
     two sides by the MLB share of pitches to each side for the pitcher's hand.
  3. Weights: ridge regression by role (SP/RP) on non-study MLB pitcher-seasons:
     components from odd-numbered games -> K-BB% in even-numbered games, adjusted
     for context (parks, batters, month) and relative to the league rate (step 4a).
     Time rule: weights for season t use MLB seasons through t.
  4. Scale: 100 + 10 x (prediction - mean) / SD over that cutoff's MLB rows.

Triple-A uses only pre-outcome pitches, graded with the version chosen in
data/processed/offset_decision.json, and the pitcher's role over those same
pre-outcome games. Pitch-type averages and platoon exposure leave out study
pitchers. Needs src.features.results_context to have run.

Outputs (data/processed/arsenal/):
  weights.csv           coefficients, ridge strength, CV fit, scale, by cutoff and role
  scores_aaa.parquet    Triple-A pitcher-seasons: components, Arsenal Score, side scores
  scores_mlb.parquet    MLB pitcher-seasons (full season, for the rehearsal)
  pitch_grades.parquet  pitcher-season-pitch type grades (overall and pitch-type relative)

Usage (from the repo root):
    python -m src.models.arsenal
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from ..data.common import PROCESSED, load_config
from ..features.results_baseline import asof_roles
from ..features.results_context import OUT as RESULTS, adjusted_parts, load_context

STUFF = PROCESSED / "stuff"
OUT = PROCESSED / "arsenal"
MLB_SEASONS = range(2020, 2027)
AAA_SEASONS = range(2023, 2027)
COMPS = ["usage_mean", "best", "second", "depth"]
KEYS = ["game_pk", "at_bat_number", "pitch_number", "pitcher"]


# ------------------------------------------------------------------ inputs
def study_pitchers() -> set:
    s = pd.read_parquet(PROCESSED / "study_sample.parquet", columns=["pitcher", "split"])
    return set(s.loc[s["split"].isin(["lock", "forward"]), "pitcher"])


def mlb_pitches(season: int) -> pd.DataFrame:
    g = pd.read_parquet(STUFF / f"grades_mlb_{season}.parquet", columns=KEYS + ["pitch_type_clean", "stuff_plus"])
    f = pd.read_parquet(PROCESSED / f"features_mlb_{season}.parquet", columns=KEYS + ["game_date", "stand", "p_throws"])
    d = g.merge(f, on=KEYS, how="inner")
    d["season"] = season
    return d


def aaa_pitches(season: int, version: str) -> pd.DataFrame:
    g = pd.read_parquet(STUFF / f"grades_aaa_{season}.parquet",
                        columns=KEYS + ["pitch_type_clean", "stuff_plus", "version", "pre_outcome"])
    g = g[(g["version"] == version) & g["pre_outcome"].astype(bool)].drop(columns=["version", "pre_outcome"])
    f = pd.read_parquet(PROCESSED / f"features_aaa_{season}.parquet", columns=KEYS + ["game_date", "stand", "p_throws"])
    d = g.merge(f, on=KEYS, how="inner")
    d["season"] = season
    return d


def pitch_type_norms(mlb: dict, exclude: set) -> pd.DataFrame:
    """MLB mean pitch-level Stuff+ by pitch type and season, and SD of pitcher-pitch type means."""
    rows = []
    for s, d in mlb.items():
        d = d[~d["pitcher"].isin(exclude)]
        for pt, g in d.groupby("pitch_type_clean", observed=True):
            ptm = g.groupby("pitcher")["stuff_plus"].agg(["mean", "size"])
            ptm = ptm[ptm["size"] >= 100]
            rows.append({"season": s, "pitch_type_clean": pt, "mu": g["stuff_plus"].mean(),
                         "sd_pt": ptm["mean"].std() if len(ptm) > 5 else np.nan})
    return pd.DataFrame(rows)


def exposure(mlb: dict, exclude: set) -> pd.DataFrame:
    rows = []
    for s, d in mlb.items():
        d = d[~d["pitcher"].isin(exclude)]
        for hand, g in d.groupby("p_throws", observed=True):
            rows.append({"season": s, "p_throws": str(hand), "w_R": (g["stand"].astype(str) == "R").mean()})
    return pd.DataFrame(rows)


def add_halves(d: pd.DataFrame) -> pd.DataFrame:
    """Odd/even appearance number within each pitcher-season (chronological)."""
    games = d[["season", "pitcher", "game_date", "game_pk"]].drop_duplicates().sort_values(["season", "pitcher", "game_date", "game_pk"])
    games["app"] = games.groupby(["season", "pitcher"]).cumcount() + 1
    games["half"] = np.where(games["app"] % 2 == 1, "odd", "even")
    return d.merge(games[["season", "pitcher", "game_pk", "app", "half"]], on=["season", "pitcher", "game_pk"])


# ------------------------------------------------------------------ components
def components(p: pd.DataFrame, group: list, norms: pd.DataFrame, expo: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    K, min_use, floor = cfg["shrink_pitches"], cfg["depth_min_usage"], cfg["second_best_floor"]
    p = p.assign(stand=p["stand"].astype(str), pitch_type_clean=p["pitch_type_clean"].astype(str))
    mu = norms.set_index(["season", "pitch_type_clean"])["mu"]
    pt = p.groupby(group + ["pitch_type_clean"]).agg(n=("stuff_plus", "size"), m=("stuff_plus", "mean")).reset_index()
    pt["mu"] = [mu.get((s, t), 100.0) for s, t in zip(pt["season"], pt["pitch_type_clean"])]
    pt["g_all"] = (pt["n"] * pt["m"] + K * pt["mu"]) / (pt["n"] + K)
    sd = p.groupby(group + ["stand", "pitch_type_clean"]).agg(n_s=("stuff_plus", "size"), m_s=("stuff_plus", "mean")).reset_index()
    sd = sd.merge(pt[group + ["pitch_type_clean", "g_all", "mu"]], on=group + ["pitch_type_clean"])
    sd["g"] = (sd["n_s"] * sd["m_s"] + K * sd["g_all"]) / (sd["n_s"] + K)
    sd["usage"] = sd["n_s"] / sd.groupby(group + ["stand"])["n_s"].transform("sum")
    sd["wg"] = sd["usage"] * sd["g"]
    sd["qual"] = sd["usage"] >= min_use
    sd["above"] = sd["qual"] & (sd["g"] > sd["mu"])
    side = sd.groupby(group + ["stand"]).agg(usage_mean=("wg", "sum"), depth=("above", "sum"), n=("n_s", "sum")).reset_index()
    q = sd[sd["qual"]].sort_values("g", ascending=False)
    q["rank"] = q.groupby(group + ["stand"]).cumcount()
    best = q[q["rank"] == 0].set_index(group + ["stand"])["g"].rename("best")
    second = q[q["rank"] == 1].set_index(group + ["stand"])["g"].rename("second")
    side = side.join(best, on=group + ["stand"]).join(second, on=group + ["stand"])
    side["second"] = side["second"].fillna(floor)
    side["best"] = side["best"].fillna(side["usage_mean"])

    wide = side.pivot_table(index=group, columns="stand", values=COMPS + ["n"], aggfunc="first")
    wide.columns = [f"{c}_{s}" for c, s in wide.columns]
    wide = wide.reset_index()
    for c in COMPS + ["n"]:
        for s, o in [("R", "L"), ("L", "R")]:
            col = f"{c}_{s}"
            if col not in wide.columns:
                wide[col] = np.nan
            if c != "n":
                wide[col] = wide[col].fillna(wide.get(f"{c}_{o}"))
    hand = p.groupby(group)["p_throws"].agg(lambda x: str(x.mode().iat[0])).rename("p_throws").reset_index()
    wide = wide.merge(hand, on=group).merge(expo, on=["season", "p_throws"], how="left")
    wide["w_R"] = wide["w_R"].fillna(0.5)
    for c in COMPS:
        wide[c] = wide["w_R"] * wide[f"{c}_R"] + (1 - wide["w_R"]) * wide[f"{c}_L"]
    wide["n_pitches"] = wide[["n_R", "n_L"]].fillna(0).sum(axis=1)
    return wide


def pitch_grades(p: pd.DataFrame, level: str, norms: pd.DataFrame, K: int) -> pd.DataFrame:
    p = p.assign(pitch_type_clean=p["pitch_type_clean"].astype(str))
    g = p.groupby(["season", "pitcher", "pitch_type_clean"]).agg(n=("stuff_plus", "size"), m=("stuff_plus", "mean")).reset_index()
    g = g.merge(norms, on=["season", "pitch_type_clean"], how="left")
    g["mu"] = g["mu"].fillna(100.0)
    g["usage"] = g["n"] / g.groupby(["season", "pitcher"])["n"].transform("sum")
    g["stuff_plus"] = (g["n"] * g["m"] + K * g["mu"]) / (g["n"] + K)
    g["stuff_plus_pt"] = 100 + 10 * (g["stuff_plus"] - g["mu"]) / g["sd_pt"]
    g.insert(0, "level", level)
    return g.drop(columns=["m"])


# ------------------------------------------------------------------ weights
def mlb_training_rows(mlb: dict, norms, expo, cfg, exclude: set) -> pd.DataFrame:
    ctx = load_context("mlb")
    roles = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "role"])
    roles = roles[roles["level"] == "mlb"].drop(columns="level")
    rows = []
    for s, d in mlb.items():
        d = add_halves(d[~d["pitcher"].isin(exclude)])
        odd = components(d[d["half"] == "odd"], ["season", "pitcher"], norms, expo, cfg)
        games = d.loc[d["half"] == "even", ["pitcher", "game_pk"]].drop_duplicates()
        pa = pd.read_parquet(RESULTS / f"pa_mlb_{s}.parquet").merge(games, on=["pitcher", "game_pk"])
        pa = adjusted_parts(pa, ctx, ("k", "bb"))
        tgt = pa.groupby("pitcher").agg(bf=("pa", "sum"), k=("k_adj", "sum"), bb=("bb_adj", "sum")).reset_index()
        tgt["target"] = (tgt["k"] - tgt["bb"]) / tgt["bf"]
        r = odd.merge(tgt[["pitcher", "bf", "target"]], on="pitcher")
        r = r[(r["n_pitches"] >= cfg["min_odd_pitches"]) & (r["bf"] >= cfg["min_even_bf"])]
        rows.append(r)
    rows = pd.concat(rows, ignore_index=True).merge(roles, on=["season", "pitcher"], how="left")
    rows["role"] = rows["role"].fillna("RP")
    return rows


MIN_ROLE_ROWS = 100


def fit_weights(rows: pd.DataFrame, cutoff: int, alphas, seed: int) -> list[dict]:
    out = []
    tr_all = rows[rows["season"] <= cutoff]
    for role in ["SP", "RP"]:
        tr = tr_all[tr_all["role"] == role]
        pooled = len(tr) < MIN_ROLE_ROWS  # e.g. 2020 relievers: too few rows, use both roles
        if pooled:
            tr = tr_all
        X = tr[COMPS].to_numpy(float)
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        Z = (X - mu) / sd
        y, grp = tr["target"].to_numpy(), tr["pitcher"].to_numpy()
        w = tr["bf"].to_numpy(float)
        w = w / w.mean()  # normalized so the ridge strength is on a per-row scale
        best = None
        for a in alphas:
            pred = np.zeros(len(y))
            for itr, ite in GroupKFold(n_splits=5).split(Z, y, grp):
                m = Ridge(alpha=a).fit(Z[itr], y[itr], sample_weight=w[itr])
                pred[ite] = m.predict(Z[ite])
            mse = np.average((y - pred) ** 2, weights=w)
            if best is None or mse < best[1]:
                best = (a, mse, pred)
        a, mse, cvpred = best
        r2 = 1 - mse / np.average((y - np.average(y, weights=w)) ** 2, weights=w)
        m = Ridge(alpha=a).fit(Z, y, sample_weight=w)
        out.append({"cutoff": cutoff, "role": role, "pooled_roles": pooled, "alpha": a, "rows": len(tr), "cv_r2": r2,
                    "intercept": m.intercept_, **{f"coef_{c}": v for c, v in zip(COMPS, m.coef_)},
                    **{f"mean_{c}": v for c, v in zip(COMPS, mu)}, **{f"sd_{c}": v for c, v in zip(COMPS, sd)}})
    # scale over all training rows of this cutoff
    preds = predict_raw(tr_all, pd.DataFrame(out), cutoff, tr_all["role"])
    for o in out:
        o["scale_mean"], o["scale_sd"] = float(np.mean(preds)), float(np.std(preds))
    return out


def predict_raw(df: pd.DataFrame, weights: pd.DataFrame, cutoff: int, roles: pd.Series, suffix: str = "") -> np.ndarray:
    pred = np.full(len(df), np.nan)
    for i, role in enumerate(["SP", "RP"]):
        w = weights[(weights["cutoff"] == cutoff) & (weights["role"] == role)]
        if w.empty:
            continue
        w = w.iloc[0]
        m = (roles.to_numpy() == role)
        z = sum(w[f"coef_{c}"] * (df[f"{c}{suffix}"].to_numpy(float) - w[f"mean_{c}"]) / w[f"sd_{c}"] for c in COMPS)
        pred[m] = (w["intercept"] + z)[m]
    return pred


def score(df: pd.DataFrame, weights: pd.DataFrame, cutoff: int, roles: pd.Series) -> pd.DataFrame:
    w = weights[weights["cutoff"] == cutoff].iloc[0]
    out = df.copy()
    for suffix, name in [("", "arsenal_score"), ("_R", "arsenal_vs_R"), ("_L", "arsenal_vs_L")]:
        raw = predict_raw(df, weights, cutoff, roles, suffix)
        out[name] = 100 + 10 * (raw - w["scale_mean"]) / w["scale_sd"]
        if suffix == "":
            out["pred_kbb_rel"] = raw
    out["platoon_gap"] = out["arsenal_vs_R"] - out["arsenal_vs_L"]
    out["weaker_side"] = out[["arsenal_vs_R", "arsenal_vs_L"]].min(axis=1)
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg_all = load_config()
    cfg = cfg_all["arsenal_score"]
    seed = cfg_all["folds"]["seed"]
    version = json.loads((PROCESSED / "offset_decision.json").read_text())["aaa_version"]
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = study_pitchers()

    mlb = {s: mlb_pitches(s) for s in MLB_SEASONS if (STUFF / f"grades_mlb_{s}.parquet").exists()}
    norms = pitch_type_norms(mlb, exclude)
    expo = exposure(mlb, exclude)
    rows = mlb_training_rows(mlb, norms, expo, cfg, exclude)
    print(f"MLB training rows (pitcher-seasons): {len(rows):,}")

    weights = []
    for t in sorted(mlb):
        weights += fit_weights(rows, t, cfg["ridge_alphas"], seed)
    weights = pd.DataFrame(weights)
    weights.to_csv(OUT / "weights.csv", index=False)
    print(weights[["cutoff", "role", "alpha", "rows", "cv_r2"] + [f"coef_{c}" for c in COMPS]].round(4).to_string(index=False))

    roles = pd.read_parquet(PROCESSED / "pitcher_seasons.parquet", columns=["level", "season", "pitcher", "role"])
    aaa_roles = asof_roles()[["season", "pitcher", "role"]]
    grades = []
    aaa_scores = []
    for t in AAA_SEASONS:
        p = aaa_pitches(t, version)
        c = components(p, ["season", "pitcher"], norms, expo, cfg)
        c = c.merge(aaa_roles, on=["season", "pitcher"], how="left")
        c["role"] = c["role"].fillna("RP")
        aaa_scores.append(score(c, weights, t, c["role"]).assign(level="aaa", version=version))
        grades.append(pitch_grades(p, "aaa", norms, cfg["shrink_pitches"]))
    aaa = pd.concat(aaa_scores, ignore_index=True)
    aaa.to_parquet(OUT / "scores_aaa.parquet", index=False)

    mlb_scores = []
    for s, p in mlb.items():
        c = components(p, ["season", "pitcher"], norms, expo, cfg)
        c = c.merge(roles[roles["level"] == "mlb"].drop(columns="level"), on=["season", "pitcher"], how="left")
        c["role"] = c["role"].fillna("RP")
        mlb_scores.append(score(c, weights, s, c["role"]).assign(level="mlb"))
        grades.append(pitch_grades(p, "mlb", norms, cfg["shrink_pitches"]))
    pd.concat(mlb_scores, ignore_index=True).to_parquet(OUT / "scores_mlb.parquet", index=False)
    pd.concat(grades, ignore_index=True).to_parquet(OUT / "pitch_grades.parquet", index=False)
    norms.to_csv(OUT / "pitch_type_norms.csv", index=False)
    print(f"Triple-A ({version}) pitcher-seasons scored: {len(aaa):,}")
    print(aaa.groupby("season")["arsenal_score"].describe().round(1))


if __name__ == "__main__":
    main()
