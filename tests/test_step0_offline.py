"""Offline smoke test for the step 0 pipeline.

Runs every step 0 script end to end against fake Stats API and Savant
responses, inside a temporary copy of the repo. No network needed.

    python tests/test_step0_offline.py
"""
from __future__ import annotations

import csv
import importlib
import io
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

REPO = Path(__file__).resolve().parents[1]
SEASONS = {"mlb": [2024, 2025], "aaa": [2024, 2025]}
DAYS = ["04-02", "04-03", "04-10", "05-01", "05-02"]
VENUES = {"mlb": [(1, "Big Park"), (2, "Coors-ish Field")], "aaa": [(101, "AAA Park One"), (102, "High Altitude Park")]}
TEAMS = {"mlb": [(10, "MLB A"), (11, "MLB B")], "aaa": [(110, "AAA A"), (111, "AAA B")]}
SHARED_PITCHERS = [500001, 500002, 500003]
COLS = [
    "pitch_type", "game_date", "release_speed", "release_pos_x", "release_pos_z", "player_name",
    "batter", "pitcher", "events", "description", "spin_dir", "zone", "des", "game_type", "stand",
    "p_throws", "home_team", "away_team", "type", "balls", "strikes", "pfx_x", "pfx_z", "plate_x",
    "plate_z", "vx0", "vy0", "vz0", "ax", "ay", "az", "sz_top", "sz_bot", "launch_speed",
    "launch_angle", "effective_speed", "release_spin_rate", "release_extension", "game_pk",
    "release_pos_y", "estimated_woba_using_speedangle", "spin_axis", "delta_run_exp", "arm_angle",
    "bat_speed",
]


class FakeResponse:
    def __init__(self, url, content: bytes, status=200):
        self.url, self.content, self.status_code = url, content, status
        self.text = content.decode()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


def _game_pk(level, season, day, i):
    return (1 if level == "mlb" else 2) * 10_000_000 + season * 1000 + DAYS.index(day[5:]) * 10 + i


def fake_schedule(level, season):
    dates = []
    for d in DAYS:
        day = f"{season}-{d}"
        games = []
        for i, (vid, vname) in enumerate(VENUES[level]):
            status = "Postponed" if (d == "04-10" and i == 1) else "Final"
            games.append({
                "gamePk": _game_pk(level, season, day, i), "officialDate": day,
                "gameDate": day + "T23:05:00Z", "gameType": "R",
                "status": {"detailedState": status, "codedGameState": "F"},
                "teams": {"home": {"team": {"id": TEAMS[level][0][0], "name": TEAMS[level][0][1]}},
                          "away": {"team": {"id": TEAMS[level][1][0], "name": TEAMS[level][1][1]}}},
                "venue": {"id": vid, "name": vname}, "doubleHeader": "N", "gameNumber": 1,
            })
        dates.append({"date": day, "games": games})
    return {"dates": dates}


def fake_savant(level, season, day):
    rng = random.Random(f"{level}{season}{day}")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(COLS)
    if day.endswith("05-02") and level == "aaa":
        return buf.getvalue().encode()  # header only: tracked data missing that day
    for i, (vid, _) in enumerate(VENUES[level]):
        if day.endswith("04-10") and i == 1:
            continue  # postponed
        if level == "aaa" and vid == 102 and day.endswith("04-03"):
            continue  # untracked game -> coverage gap at one park
        pk = _game_pk(level, season, day, i)
        pitchers = SHARED_PITCHERS + [600000 + rng.randint(0, 50) for _ in range(3)]
        for p in pitchers:
            for _ in range(20):
                pt = rng.choice(["FF", "SL", "CH"])
                velo = {"FF": 94, "SL": 85, "CH": 86}[pt] + rng.gauss(0, 1) + (0.5 if level == "mlb" else 0)
                spin = None if (level == "aaa" and vid == 102 and rng.random() < 0.2) else 2300 + rng.gauss(0, 80)
                row = {
                    "pitch_type": pt, "game_date": day, "release_speed": round(velo, 1),
                    "release_pos_x": -1.8, "release_pos_z": 5.9, "player_name": f"Pitcher {p}",
                    "batter": 700000 + rng.randint(0, 99), "pitcher": p,
                    "events": rng.choice(["", "", "", "strikeout", "single"]),
                    "description": rng.choice(["ball", "called_strike", "swinging_strike", "foul", "hit_into_play"]),
                    "spin_dir": "", "zone": rng.randint(1, 14), "des": "", "game_type": "R",
                    "stand": rng.choice("LR"), "p_throws": "R", "home_team": "HOM", "away_team": "AWY",
                    "type": rng.choice("SBX"), "balls": rng.randint(0, 3), "strikes": rng.randint(0, 2),
                    "pfx_x": round(rng.gauss(-0.6, 0.2), 2), "pfx_z": round(rng.gauss(1.3, 0.2), 2),
                    "plate_x": round(rng.gauss(0, 0.8), 2), "plate_z": round(rng.gauss(2.5, 0.8), 2),
                    "vx0": 6.1, "vy0": -136.0, "vz0": -6.0, "ax": -10.0, "ay": 30.0, "az": -15.0,
                    "sz_top": 3.4, "sz_bot": 1.6, "launch_speed": "", "launch_angle": "",
                    "effective_speed": round(velo, 1), "release_spin_rate": "" if spin is None else round(spin),
                    "release_extension": 6.4, "game_pk": pk, "release_pos_y": 54.1,
                    "estimated_woba_using_speedangle": "", "spin_axis": 210,
                    "delta_run_exp": round(rng.gauss(0, 0.05), 3),
                    "arm_angle": round(rng.gauss(40, 3), 1) if level == "mlb" else "",  # AAA lacks it
                    "bat_speed": "",
                }
                w.writerow([row[c] for c in COLS])
    return buf.getvalue().encode()


def fake_get(self, url, params=None, timeout=None, **kw):
    params = params or {}
    full = requests.Request("GET", url, params=params).prepare().url
    path = urlparse(url).path
    if "statsapi" in url:
        if path.endswith("/schedule"):
            level = "mlb" if params["sportId"] == 1 else "aaa"
            body = fake_schedule(level, int(params["season"]))
        elif path.endswith("/teams"):
            level = "mlb" if params["sportId"] == 1 else "aaa"
            body = {"teams": [
                {"id": tid, "name": n, "abbreviation": n[:3], "league": {"id": 1, "name": "L"},
                 "venue": {"id": VENUES[level][j][0], "name": VENUES[level][j][1]},
                 **({"parentOrgId": TEAMS["mlb"][j][0], "parentOrgName": TEAMS["mlb"][j][1]} if level == "aaa" else {})}
                for j, (tid, n) in enumerate(TEAMS[level])]}
        elif path.endswith("/transactions"):
            body = {"transactions": [
                {"id": 1, "person": {"id": 500001, "fullName": "Pitcher 500001"}, "toTeam": {"id": 10, "name": "MLB A"},
                 "date": params["startDate"], "typeCode": "CU", "typeDesc": "Recalled", "description": "recalled"}]}
        elif path.endswith("/people"):
            ids = [int(x) for x in params["personIds"].split(",")]
            body = {"people": [
                {"id": i, "fullName": f"Pitcher {i}", "birthDate": "2000-01-01",
                 **({"mlbDebutDate": "2024-04-02"} if i in SHARED_PITCHERS else {}),
                 "pitchHand": {"code": "R"}, "batSide": {"code": "R"}, "primaryPosition": {"abbreviation": "P"}}
                for i in ids if i != 600007]}  # one ID missing on purpose
        else:
            raise AssertionError(f"unexpected statsapi path {path}")
        return FakeResponse(full, json.dumps(body).encode())
    if "baseballsavant" in url:
        level = "aaa" if "minors" in path else "mlb"
        if level == "aaa":
            assert params.get("hfLevel") == "AAA|" and params.get("minors") == "true"
        day = params["game_date_gt"]
        assert day == params["game_date_lt"]
        return FakeResponse(full, fake_savant(level, int(params["hfSea"].rstrip("|")), day))
    raise AssertionError(f"unexpected URL {url}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="step0_test_"))
    try:
        for d in ["src", "config"]:
            shutil.copytree(REPO / d, tmp / d)
        (tmp / "docs").mkdir()
        sys.path.insert(0, str(tmp))
        requests.Session.get = fake_get  # patch every session the scripts create

        import src.data.pull_savant as ps
        ps.time.sleep = lambda *_: None  # no politeness delay in the test

        statsapi = importlib.import_module("src.data.pull_statsapi")
        build = importlib.import_module("src.data.build_tables")
        audit = importlib.import_module("src.data.audit_step0")

        statsapi.main(["schedule", "--levels", "mlb,aaa", "--seasons", "2024-2025", "--snapshot", "2026-12-05"])
        statsapi.main(["teams", "--levels", "mlb,aaa", "--seasons", "2024-2025"])
        ps.main(["--level", "aaa", "--seasons", "2024-2025"])
        ps.main(["--level", "mlb", "--seasons", "2024-2025"])
        ps.main(["--level", "mlb", "--seasons", "2024-2025"])  # rerun: everything skipped
        build.main(["--level", "aaa", "--seasons", "2024-2025"])
        build.main(["--level", "mlb", "--seasons", "2024-2025"])
        statsapi.main(["people"])
        statsapi.main(["transactions", "--start", "2024-01-01", "--end", "2024-03-31"])
        audit.main([])

        import pandas as pd
        a = pd.read_parquet(tmp / "data/interim/savant_aaa_2024.parquet")
        m = pd.read_parquet(tmp / "data/interim/savant_mlb_2024.parquet")
        assert a["arm_angle"].isna().all() and m["arm_angle"].notna().all()
        assert str(a["pitch_type"].dtype) in ("string", "object", "str")
        assert str(a["pitcher"].dtype) in ("Int64", "int64"), a["pitcher"].dtype
        assert str(a["release_speed"].dtype) == "float64", a["release_speed"].dtype
        assert set(a["source_day"]) and (a["snapshot"] == "2026-12-05").all()
        report = (tmp / "docs/audit/step0_audit.md").read_text()
        for section in ["## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."]:
            assert section in report, section
        assert "High Altitude Park" in report, "flagged park should appear"
        print("\n" + "=" * 60)
        print(report)
        print("=" * 60)
        print("OFFLINE SMOKE TEST PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
