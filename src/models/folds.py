"""One pitcher-level fold assignment, shared by every model (analysis plan, leakage rule 1).

Folds are a deterministic hash of the pitcher ID and the project seed, so the
assignment never changes when data is re-pulled or rows are added.

Output: data/processed/pitcher_folds.parquet  (pitcher, fold)

Usage (from the repo root):
    python -m src.models.folds
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd

from ..data.common import PROCESSED, ROOT, load_config


def fold_of(pitcher: int, seed: int, n_folds: int) -> int:
    h = hashlib.sha256(f"{seed}:{int(pitcher)}".encode()).hexdigest()
    return int(h, 16) % n_folds


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()["folds"]
    ids: set[int] = set()
    for f in sorted(PROCESSED.glob("pitches_*_*.parquet")):
        ids.update(int(x) for x in pd.read_parquet(f, columns=["pitcher"])["pitcher"].unique())
    out = pd.DataFrame({"pitcher": sorted(ids)})
    out["fold"] = [fold_of(p, cfg["seed"], cfg["n_folds"]) for p in out["pitcher"]]
    path = ROOT / cfg["assignment_file"]
    out.to_parquet(path, index=False)
    print(f"wrote {path}: {len(out):,} pitchers, fold sizes {out['fold'].value_counts().sort_index().tolist()}")


if __name__ == "__main__":
    main()
