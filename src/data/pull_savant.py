"""Pull pitch-level Statcast data from Baseball Savant, one game date per request.

MLB uses the regular Statcast search; Triple-A uses Savant's Minor League search
(tracked pitches only). Each day's CSV is saved untouched (gzipped) under
    data/raw/savant_<level>/<snapshot>/<season>/<YYYY-MM-DD>.csv.gz
with one manifest line per file (URL, row count, sha256).

Reruns skip days that are already saved, so an interrupted pull can simply be
restarted. Game dates come from the Stats API schedule.

Usage (from the repo root):
    python -m src.data.pull_savant --level aaa --seasons 2023-2026
    python -m src.data.pull_savant --level mlb --seasons 2020-2026
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import (
    RAW,
    append_manifest,
    get_snapshot,
    make_session,
    parse_seasons,
    sha256_bytes,
    thread_session,
    write_gz,
)
from .pull_statsapi import game_dates

ENDPOINTS = {
    "mlb": "https://baseballsavant.mlb.com/statcast_search/csv",
    "aaa": "https://baseballsavant.mlb.com/statcast-search-minors/csv",
}
# Savant caps rows per query. One game date is far below this, but we check anyway.
ROW_CAP = 25_000


def build_params(level: str, season: int, day: str) -> dict:
    params = {
        "all": "true",
        "player_type": "pitcher",
        "hfSea": str(season),
        "hfGT": "R|",
        "game_date_gt": day,
        "game_date_lt": day,
        "type": "details",
    }
    if level == "aaa":
        params.update(
            {
                "minors": "true",
                "hfLevel": "AAA|",
                "hfFlag": r"is\.\.tracked|",
                "chk_is..tracked": "on",
            }
        )
    return params


def count_rows(content: bytes) -> int:
    text = content.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # header
    return sum(1 for row in reader if row)


def validate(content: bytes) -> None:
    head = content[:400].decode("utf-8-sig", errors="replace").lstrip().lower()
    if head.startswith("<") or "<html" in head:
        raise ValueError("got HTML instead of CSV (Savant error page)")
    first_line = head.split("\n", 1)[0]
    if content.strip() and not any(k in first_line for k in ("pitch_type", "game_pk", "pitcher")):
        raise ValueError(f"unexpected CSV header: {head[:120]!r}")


def fetch_day(level: str, season: int, day: str, out_dir, manifest) -> tuple[str, int, str]:
    path = out_dir / f"{day}.csv.gz"
    if path.exists():
        return day, -1, "skipped"
    params = build_params(level, season, day)
    session = thread_session()
    last_err = None
    for attempt in range(4):
        try:
            r = session.get(ENDPOINTS[level], params=params, timeout=300)
            r.raise_for_status()
            content = r.content
            validate(content)
            rows = count_rows(content) if content.strip() else 0
            write_gz(path, content)
            append_manifest(
                manifest,
                {
                    "level": level,
                    "season": season,
                    "day": day,
                    "url": r.url,
                    "rows": rows,
                    "bytes": len(content),
                    "sha256": sha256_bytes(content),
                    "possible_truncation": rows >= ROW_CAP,
                },
            )
            time.sleep(random.uniform(0.5, 1.5))  # be polite
            status = "ok" if rows < ROW_CAP else "ROW CAP HIT"
            return day, rows, status
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(5 * (attempt + 1))
    return day, 0, f"FAILED: {last_err}"


def pull(level: str, seasons: list[int], snapshot: str, workers: int = 3) -> list[tuple]:
    failures = []
    sched_session = make_session()
    for season in seasons:
        days = game_dates(level, season, snapshot, sched_session)
        if not days:
            print(f"[{level} {season}] no game dates found in schedule; skipping")
            continue
        days = [d for d in days if d <= dt.date.today().isoformat()]
        out_dir = RAW / f"savant_{level}" / snapshot / str(season)
        manifest = RAW / f"savant_{level}" / snapshot / "manifest.jsonl"
        todo = [d for d in days if not (out_dir / f"{d}.csv.gz").exists()]
        print(f"[{level} {season}] {len(days)} game dates, {len(todo)} to pull")
        total = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_day, level, season, d, out_dir, manifest) for d in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                day, rows, status = fut.result()
                if rows > 0:
                    total += rows
                if status != "ok":
                    print(f"  {day}: {status}")
                    if status.startswith("FAILED") or status == "ROW CAP HIT":
                        failures.append((level, season, day, status))
                if i % 20 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} days done, {total:,} pitches this run")
    return failures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=["mlb", "aaa"], required=True)
    p.add_argument("--seasons", required=True, help="e.g. 2023-2026 or 2023,2025")
    p.add_argument("--workers", type=int, default=3, help="parallel requests (keep it small)")
    p.add_argument("--snapshot", default=None, help="YYYY-MM-DD; default = current snapshot")
    a = p.parse_args(argv)

    snapshot = get_snapshot(a.snapshot)
    print(f"snapshot {snapshot}")
    failures = pull(a.level, parse_seasons(a.seasons), snapshot, workers=min(a.workers, 4))
    if failures:
        print(f"\n{len(failures)} day(s) need attention. Rerun the same command to retry failed days:")
        for f in failures:
            print("  ", *f)
    else:
        print("\nAll requested days saved.")


if __name__ == "__main__":
    main()
