"""Step 1b: relabel pitch types with one method at both levels.

Savant's Triple-A labels are automated, and the audit showed they split pitches
differently from MLB (far fewer sweepers in 2023, fewer splitters). Knuckle
curves and slow curves are already merged into curveballs in step 1a. Here we
train two classifiers on MLB 2023-2026 labels (reviewed by MLB):
    slider (SL) vs sweeper (ST)
    changeup (CH) vs splitter (FS)
using shape features relative to the pitcher's primary fastball, then apply them
to every SL/ST and CH/FS pitch at both levels and in every season. Each
pitcher-level-season-label group gets the majority prediction, so a pitcher's
pitch can't flip labels pitch by pitch.

Outputs:
  data/processed/pitch_type_map.parquet  group-level labels and probabilities
  data/processed/reclassify_report.csv   cross-validated accuracy, label shares
  pitch_type_clean column added to every data/processed/pitches_*.parquet

Usage (from the repo root):
    python -m src.features.reclassify
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from ..data.common import PROCESSED

PAIRS = {"breaking": ("SL", "ST"), "offspeed": ("CH", "FS")}
# Only pairs the classifier separates reliably are relabeled. CH/FS is graded for the
# record but not applied: splitters and changeups overlap in shape (the difference is
# the grip), and both sit in the offspeed family, so the stuff model doesn't need it.
APPLY = {"SL/ST"}
TRAIN_SEASONS = range(2023, 2027)
SHAPE = ["release_speed", "hb_arm", "ivb", "release_spin_rate", "spin_axis_arm", "arm_angle",
         "rel_side_arm", "release_pos_z", "release_extension"]
REL = ["velo_diff_fb", "hb_diff_fb", "ivb_diff_fb"]
FEATURES = SHAPE + REL
MAX_TRAIN = 400_000
SEED = 20261205
LOAD_COLS = ["pitcher", "level", "season", "usable", "pitch_type_base"] + SHAPE


def _files():
    return sorted(PROCESSED.glob("pitches_*_*.parquet"))


def _with_fastball_ref(df: pd.DataFrame) -> pd.DataFrame:
    """Add velocity/movement differences from the pitcher's primary fastball."""
    fb = df[df["usable"] & df["pitch_type_base"].isin(["FF", "SI", "FC"])]
    agg = fb.groupby(["level", "season", "pitcher", "pitch_type_base"]).agg(
        n=("release_speed", "size"), v=("release_speed", "mean"), hb=("hb_arm", "mean"), ivb=("ivb", "mean"))
    agg = agg.reset_index()
    agg["pri"] = np.where(agg["pitch_type_base"].isin(["FF", "SI"]), 1, 0)  # prefer FF/SI over FC
    agg = agg.sort_values(["pri", "n"], ascending=False).drop_duplicates(["level", "season", "pitcher"])
    df = df.merge(agg[["level", "season", "pitcher", "v", "hb", "ivb"]].rename(
        columns={"v": "fb_v", "hb": "fb_hb", "ivb": "fb_ivb"}), on=["level", "season", "pitcher"], how="left")
    df["velo_diff_fb"] = df["release_speed"] - df["fb_v"]
    df["hb_diff_fb"] = df["hb_arm"] - df["fb_hb"]
    df["ivb_diff_fb"] = df["ivb"] - df["fb_ivb"]
    return df.drop(columns=["fb_v", "fb_hb", "fb_ivb"])


def load_candidates() -> pd.DataFrame:
    keep = {"SL", "ST", "CH", "FS", "FF", "SI", "FC"}
    parts = []
    for f in _files():
        d = pd.read_parquet(f, columns=LOAD_COLS)
        parts.append(d[d["pitch_type_base"].isin(keep)])
    d = pd.concat(parts, ignore_index=True)
    d = _with_fastball_ref(d)
    return d[d["usable"] & d["pitch_type_base"].isin({"SL", "ST", "CH", "FS"})].reset_index(drop=True)


def fit_pair(d: pd.DataFrame, a: str, b: str):
    train = d[(d["level"] == "mlb") & d["season"].isin(TRAIN_SEASONS) & d["pitch_type_base"].isin([a, b])]
    if len(train) > MAX_TRAIN:
        train = train.sample(MAX_TRAIN, random_state=SEED)
    X, y, groups = train[FEATURES], (train["pitch_type_base"] == b).astype(int), train["pitcher"]
    accs, recalls_a, recalls_b = [], [], []
    for tr, te in GroupKFold(n_splits=3).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        yt = y.iloc[te].to_numpy()
        accs.append((p == yt).mean())
        recalls_a.append((p[yt == 0] == 0).mean())
        recalls_b.append((p[yt == 1] == 1).mean())
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED).fit(X, y)
    cv = {"pair": f"{a}/{b}", "train_pitches": len(train), "cv_accuracy": np.mean(accs),
          f"cv_recall_{a}": np.mean(recalls_a), f"cv_recall_{b}": np.mean(recalls_b)}
    return model, cv


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    d = load_candidates()
    print(f"{len(d):,} SL/ST/CH/FS pitches loaded")
    maps, report = [], []
    for fam, (a, b) in PAIRS.items():
        model, cv = fit_pair(d, a, b)
        print(f"{a}/{b}: pitcher-grouped CV accuracy {cv['cv_accuracy']:.3f} on {cv['train_pitches']:,} MLB pitches")
        cv["applied"] = f"{a}/{b}" in APPLY
        report.append(cv)
        if not cv["applied"]:
            continue
        sub = d[d["pitch_type_base"].isin([a, b])].copy()
        sub["p_b"] = model.predict_proba(sub[FEATURES])[:, 1]
        g = sub.groupby(["level", "season", "pitcher", "pitch_type_base"]).agg(
            n=("p_b", "size"), prob_second=("p_b", "mean")).reset_index()
        g["pitch_type_clean"] = np.where(g["prob_second"] >= 0.5, b, a)
        g["pair"] = f"{a}/{b}"
        recent = g[(g["level"] == "mlb") & g["season"].isin(TRAIN_SEASONS)]
        cv["mlb_group_agreement"] = (recent["pitch_type_clean"] == recent["pitch_type_base"]).mean()
        cv["mlb_group_agreement_pitch_weighted"] = np.average(
            recent["pitch_type_clean"] == recent["pitch_type_base"], weights=recent["n"])
        maps.append(g)
    mp = pd.concat(maps, ignore_index=True)
    mp.to_parquet(PROCESSED / "pitch_type_map.parquet", index=False)

    key = ["level", "season", "pitcher", "pitch_type_base"]
    shares = []
    for f in _files():
        df = pd.read_parquet(f)
        df = df.drop(columns=[c for c in ["pitch_type_clean"] if c in df.columns])
        df = df.merge(mp[key + ["pitch_type_clean"]], on=key, how="left")
        df["pitch_type_clean"] = df["pitch_type_clean"].fillna(df["pitch_type_base"])
        df.to_parquet(f, index=False)
        u = df[df["usable"]]
        for a, b in [PAIRS[f] for f in PAIRS if f"{PAIRS[f][0]}/{PAIRS[f][1]}" in APPLY]:
            for col in ["pitch_type_base", "pitch_type_clean"]:
                pair = u[col].isin([a, b])
                shares.append({"level": df["level"].iat[0], "season": int(df["season"].iat[0]),
                               "pair": f"{a}/{b}", "labels": "savant" if col == "pitch_type_base" else "clean",
                               f"share_second": (u.loc[pair, col] == b).mean()})
        print(f"updated {f.name}")
    sh = pd.DataFrame(shares).pivot_table(index=["pair", "level", "season"], columns="labels",
                                          values="share_second").reset_index()
    changed = mp.assign(changed=mp["pitch_type_clean"] != mp["pitch_type_base"]).groupby(
        ["pair", "level"]).agg(groups=("n", "size"), groups_changed=("changed", "sum"),
                               pitches=("n", "sum")).reset_index()
    with open(PROCESSED / "reclassify_report.csv", "w") as fh:
        pd.DataFrame(report).to_csv(fh, index=False)
        fh.write("\n")
        sh.to_csv(fh, index=False)
        fh.write("\n")
        changed.to_csv(fh, index=False)
    print(pd.DataFrame(report).round(3).to_string(index=False))
    print(sh.round(3).to_string(index=False))
    print(changed.to_string(index=False))


if __name__ == "__main__":
    main()
