"""Combine the raw daily Savant CSVs into one Parquet table per level-season.

Two passes per season, so every day gets exactly the same schema:
  1. scan every day file and decide each column's type once
     (text, integer, or float) from all the data in that season;
  2. stream the days into data/interim/savant_<level>_<season>.parquet.

Raw files are never modified. Each table carries `level`, `season`,
`snapshot` and `source_day` columns so every row traces back to its raw file.

Usage (from the repo root):
    python -m src.data.build_tables --level aaa --seasons 2023-2026
    python -m src.data.build_tables --level mlb --seasons 2020-2026
"""
from __future__ import annotations

import argparse
import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import INTERIM, RAW, get_snapshot, parse_seasons, read_gz

# Always text, even if a given day happens to look numeric or empty.
ALWAYS_TEXT = {
    "pitch_type", "game_date", "player_name", "events", "description", "des",
    "game_type", "stand", "p_throws", "home_team", "away_team", "type", "bb_type",
    "inning_topbot", "pitch_name", "if_fielding_alignment", "of_fielding_alignment",
    "sv_id", "spin_dir", "umpire", "level", "team_name", "home_team_name",
    "away_team_name", "batter_name", "pitcher_name",
}
EXTRA_COLS = {"level": "text", "season": "int", "snapshot": "text", "source_day": "text"}


def _read_day(path) -> pd.DataFrame:
    content = read_gz(path)
    if not content.strip():
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(content), low_memory=False, encoding="utf-8-sig")


def _scan_types(files) -> tuple[list[str], dict[str, str]]:
    """Pass 1: union of columns (first-seen order) and one type per column."""
    order: list[str] = []
    seen: set[str] = set()
    is_text: dict[str, bool] = {}
    is_int: dict[str, bool] = {}
    for f in files:
        df = _read_day(f)
        for c in df.columns:
            if c not in seen:
                seen.add(c)
                order.append(c)
                is_text[c] = c in ALWAYS_TEXT
                is_int[c] = True
            if is_text[c]:
                continue
            s = df[c].dropna()
            if s.empty:
                continue
            num = pd.to_numeric(s, errors="coerce")
            if num.isna().any():
                is_text[c] = True
                continue
            if is_int[c]:
                vals = num.to_numpy(dtype="float64")
                if not np.all(np.isfinite(vals)) or not np.all(np.mod(vals, 1) == 0):
                    is_int[c] = False
    types = {}
    for c in order:
        types[c] = "text" if is_text[c] else ("int" if is_int[c] else "float")
    return order, types


def _arrow_schema(order, types) -> pa.Schema:
    to_pa = {"text": pa.string(), "int": pa.int64(), "float": pa.float64()}
    fields = [pa.field(c, to_pa[types[c]]) for c in order]
    fields += [pa.field(c, to_pa[t]) for c, t in EXTRA_COLS.items() if c not in types]
    return pa.schema(fields)


def _coerce(df: pd.DataFrame, order, types) -> pd.DataFrame:
    df = df.reindex(columns=order)
    for c in order:
        t = types[c]
        if t == "text":
            df[c] = df[c].astype("string")
        elif t == "int":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def build(level: str, season: int, snapshot: str) -> int:
    day_dir = RAW / f"savant_{level}" / snapshot / str(season)
    files = sorted(day_dir.glob("*.csv.gz"))
    if not files:
        print(f"[{level} {season}] no raw files in {day_dir}")
        return 0
    order, types = _scan_types(files)
    if not order:
        print(f"[{level} {season}] all files empty")
        return 0
    # extra provenance columns override anything with the same name in the CSV
    order = [c for c in order if c not in EXTRA_COLS]
    types = {c: types[c] for c in order}
    schema = _arrow_schema(order, types)

    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / f"savant_{level}_{season}.parquet"
    tmp = out.with_name(out.name + ".tmp")
    n = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for f in files:
            df = _read_day(f)
            if df.empty:
                continue
            df = _coerce(df, order, types)
            df["level"] = level
            df["season"] = season
            df["snapshot"] = snapshot
            df["source_day"] = f.name.replace(".csv.gz", "")
            table = pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)
            writer.write_table(table)
            n += len(df)
    tmp.replace(out)
    n_text = sum(t == "text" for t in types.values())
    print(f"[{level} {season}] {len(files)} days -> {out.name}: {n:,} pitches, "
          f"{len(order)} columns ({n_text} text)")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=["mlb", "aaa"], required=True)
    p.add_argument("--seasons", required=True)
    p.add_argument("--snapshot", default=None)
    a = p.parse_args(argv)
    snapshot = get_snapshot(a.snapshot)
    for season in parse_seasons(a.seasons):
        build(a.level, season, snapshot)


if __name__ == "__main__":
    main()
