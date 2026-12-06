"""Pull schedule, teams, transactions and player info from the MLB Stats API.

Raw JSON responses are saved gzipped under
    data/raw/statsapi/<snapshot>/<endpoint>/...
and parsed tables are written to data/interim/statsapi_<endpoint>.parquet.

Usage (from the repo root):
    python -m src.data.pull_statsapi schedule --levels mlb,aaa --seasons 2020-2026
    python -m src.data.pull_statsapi teams    --levels mlb,aaa --seasons 2020-2026
    python -m src.data.pull_statsapi transactions --start 2022-01-01 --end 2026-12-31
    python -m src.data.pull_statsapi people   # after build_tables (needs pitcher IDs)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time

import pandas as pd

from .common import (
    INTERIM,
    RAW,
    append_manifest,
    get_snapshot,
    make_session,
    parse_seasons,
    read_gz,
    sha256_bytes,
    write_gz,
)

STATSAPI = "https://statsapi.mlb.com/api/v1"
SPORT_IDS = {"mlb": 1, "aaa": 11}
SKIP_STATUSES = {"Cancelled", "Postponed"}


def _g(d, *keys, default=None):
    """Safe nested get: _g(x, 'teams', 'home', 'team', 'id')."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _raw_dir(snapshot: str, endpoint: str):
    return RAW / "statsapi" / snapshot / endpoint


def fetch_json(session, path: str, params: dict, raw_path, manifest) -> dict:
    """GET once and cache the raw response; reuse the cached file on reruns."""
    if raw_path.exists():
        return json.loads(read_gz(raw_path))
    r = session.get(f"{STATSAPI}/{path}", params=params, timeout=120)
    r.raise_for_status()
    content = r.content
    json.loads(content)  # validate before saving
    write_gz(raw_path, content)
    append_manifest(
        manifest,
        {
            "endpoint": path,
            "params": params,
            "url": r.url,
            "file": str(raw_path.name),
            "bytes": len(content),
            "sha256": sha256_bytes(content),
        },
    )
    time.sleep(0.3)
    return json.loads(content)


# ---------------------------------------------------------------- schedule
def schedule(session, level: str, season: int, snapshot: str) -> pd.DataFrame:
    raw_path = _raw_dir(snapshot, "schedule") / f"{level}_{season}.json.gz"
    data = fetch_json(
        session,
        "schedule",
        {"sportId": SPORT_IDS[level], "season": season, "gameType": "R"},
        raw_path,
        _raw_dir(snapshot, "schedule") / "manifest.jsonl",
    )
    rows = []
    for d in data.get("dates", []):
        for g in d.get("games", []):
            rows.append(
                {
                    "level": level,
                    "season": season,
                    "game_pk": g.get("gamePk"),
                    "official_date": g.get("officialDate") or d.get("date"),
                    "game_datetime_utc": g.get("gameDate"),
                    "game_type": g.get("gameType"),
                    "status": _g(g, "status", "detailedState"),
                    "status_code": _g(g, "status", "codedGameState"),
                    "home_team_id": _g(g, "teams", "home", "team", "id"),
                    "home_team": _g(g, "teams", "home", "team", "name"),
                    "away_team_id": _g(g, "teams", "away", "team", "id"),
                    "away_team": _g(g, "teams", "away", "team", "name"),
                    "venue_id": _g(g, "venue", "id"),
                    "venue": _g(g, "venue", "name"),
                    "double_header": g.get("doubleHeader"),
                    "game_number": g.get("gameNumber"),
                    "scheduled_innings": g.get("scheduledInnings"),
                }
            )
    return pd.DataFrame(rows)


def game_dates(level: str, season: int, snapshot: str, session=None) -> list[str]:
    """Dates with at least one regular-season game that was not cancelled/postponed."""
    session = session or make_session()
    sched = schedule(session, level, season, snapshot)
    if sched.empty:
        return []
    keep = sched[~sched["status"].isin(SKIP_STATUSES)]
    return sorted(keep["official_date"].dropna().unique().tolist())


def run_schedule(levels, seasons, snapshot):
    session = make_session()
    frames = []
    for level in levels:
        for season in seasons:
            df = schedule(session, level, season, snapshot)
            print(f"schedule {level} {season}: {len(df):,} games")
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / "statsapi_schedule.parquet", index=False)
    print(f"wrote {INTERIM / 'statsapi_schedule.parquet'} ({len(out):,} rows)")


# ---------------------------------------------------------------- teams
def run_teams(levels, seasons, snapshot):
    session = make_session()
    rows = []
    for level in levels:
        for season in seasons:
            raw_path = _raw_dir(snapshot, "teams") / f"{level}_{season}.json.gz"
            data = fetch_json(
                session,
                "teams",
                {"sportId": SPORT_IDS[level], "season": season},
                raw_path,
                _raw_dir(snapshot, "teams") / "manifest.jsonl",
            )
            for t in data.get("teams", []):
                team_id = t.get("id")
                rows.append(
                    {
                        "level": level,
                        "season": season,
                        "team_id": team_id,
                        "team": t.get("name"),
                        "abbreviation": t.get("abbreviation"),
                        # MLB clubs have no parent; they are their own org
                        "parent_org_id": t.get("parentOrgId", team_id if level == "mlb" else None),
                        "parent_org": t.get("parentOrgName", t.get("name") if level == "mlb" else None),
                        "league_id": _g(t, "league", "id"),
                        "league": _g(t, "league", "name"),
                        "venue_id": _g(t, "venue", "id"),
                        "venue": _g(t, "venue", "name"),
                        "location": t.get("locationName"),
                    }
                )
    out = pd.DataFrame(rows)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / "statsapi_teams.parquet", index=False)
    print(f"wrote {INTERIM / 'statsapi_teams.parquet'} ({len(out):,} rows)")


# ---------------------------------------------------------------- transactions
def _month_windows(start: dt.date, end: dt.date):
    cur = start.replace(day=1)
    while cur <= end:
        nxt = (cur.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield max(cur, start), min(nxt - dt.timedelta(days=1), end)
        cur = nxt


def run_transactions(start: str, end: str, snapshot: str):
    session = make_session()
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    e = min(e, dt.date.today())
    rows = []
    for a, b in _month_windows(s, e):
        raw_path = _raw_dir(snapshot, "transactions") / f"{a.isoformat()}_{b.isoformat()}.json.gz"
        data = fetch_json(
            session,
            "transactions",
            {"startDate": a.isoformat(), "endDate": b.isoformat()},
            raw_path,
            _raw_dir(snapshot, "transactions") / "manifest.jsonl",
        )
        n = 0
        for t in data.get("transactions", []):
            n += 1
            rows.append(
                {
                    "transaction_id": t.get("id"),
                    "player_id": _g(t, "person", "id"),
                    "player": _g(t, "person", "fullName"),
                    "from_team_id": _g(t, "fromTeam", "id"),
                    "from_team": _g(t, "fromTeam", "name"),
                    "to_team_id": _g(t, "toTeam", "id"),
                    "to_team": _g(t, "toTeam", "name"),
                    "date": t.get("date"),
                    "effective_date": t.get("effectiveDate"),
                    "resolution_date": t.get("resolutionDate"),
                    "type_code": t.get("typeCode"),
                    "type_desc": t.get("typeDesc"),
                    "description": t.get("description"),
                }
            )
        print(f"transactions {a} to {b}: {n:,}")
    out = pd.DataFrame(rows).drop_duplicates(subset=["transaction_id", "player_id", "date", "type_code"])
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / "statsapi_transactions.parquet", index=False)
    print(f"wrote {INTERIM / 'statsapi_transactions.parquet'} ({len(out):,} rows)")


# ---------------------------------------------------------------- people
def _pitcher_ids_from_savant() -> list[int]:
    ids: set[int] = set()
    files = sorted(INTERIM.glob("savant_*_*.parquet"))
    if not files:
        sys.exit("No Savant tables found in data/interim. Run build_tables first.")
    for f in files:
        col = pd.read_parquet(f, columns=["pitcher"])["pitcher"].dropna()
        ids.update(int(x) for x in col.unique())
    return sorted(ids)


def run_people(snapshot: str, batch: int = 150):
    session = make_session()
    ids = _pitcher_ids_from_savant()
    print(f"people: {len(ids):,} pitcher IDs")
    rows = []
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        raw_path = _raw_dir(snapshot, "people") / f"batch_{i // batch:04d}.json.gz"
        data = fetch_json(
            session,
            "people",
            {"personIds": ",".join(map(str, chunk))},
            raw_path,
            _raw_dir(snapshot, "people") / "manifest.jsonl",
        )
        for p in data.get("people", []):
            rows.append(
                {
                    "player_id": p.get("id"),
                    "name": p.get("fullName"),
                    "birth_date": p.get("birthDate"),
                    "mlb_debut_date": p.get("mlbDebutDate"),
                    "throws": _g(p, "pitchHand", "code"),
                    "bats": _g(p, "batSide", "code"),
                    "height": p.get("height"),
                    "weight": p.get("weight"),
                    "primary_position": _g(p, "primaryPosition", "abbreviation"),
                    "draft_year": p.get("draftYear"),
                    "active": p.get("active"),
                }
            )
    out = pd.DataFrame(rows)
    missing = set(ids) - set(out["player_id"].dropna().astype(int)) if len(out) else set(ids)
    if missing:
        print(f"WARNING: {len(missing):,} pitcher IDs not returned by the people endpoint")
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / "statsapi_people.parquet", index=False)
    print(f"wrote {INTERIM / 'statsapi_people.parquet'} ({len(out):,} rows)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["schedule", "teams", "transactions", "people"])
    p.add_argument("--levels", default="mlb,aaa")
    p.add_argument("--seasons", default="2020-2026")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default=dt.date.today().isoformat())
    p.add_argument("--snapshot", default=None, help="YYYY-MM-DD; default = current snapshot")
    a = p.parse_args(argv)

    snapshot = get_snapshot(a.snapshot)
    levels = [x.strip() for x in a.levels.split(",") if x.strip()]
    seasons = parse_seasons(a.seasons)
    print(f"snapshot {snapshot}")

    if a.what == "schedule":
        run_schedule(levels, seasons, snapshot)
    elif a.what == "teams":
        run_teams(levels, seasons, snapshot)
    elif a.what == "transactions":
        run_transactions(a.start, a.end, snapshot)
    elif a.what == "people":
        run_people(snapshot)


if __name__ == "__main__":
    main()
