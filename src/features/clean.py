"""Step 1a: clean the pitch-level tables and build appearance and pitcher-season tables.

For every level-season this script
  * dedupes the schedule (postponed games are listed twice) and flags neutral-site
    special events (venues with fewer than NEUTRAL_MAX_GAMES games that season),
  * flags position players pitching (people endpoint) and Triple-A rehab outings
    (MLB rehab assignments from the transactions feed, capped at 30 days),
  * maps pitch types to a base label (knuckle curve and slow curve -> curveball)
    and a family (fastball / cutter / breaking / offspeed); pitchouts, eephus,
    knuckleballs, screwballs and unlabeled pitches are dropped from modeling,
  * adds handedness-mirrored traits (arm-side break, release side, spin axis)
    and vertical/horizontal approach angles,
  * fills missing arm angles from the same pitcher's other pitches that season,
  * marks each pitch `usable` (for the stuff model) or gives an `exclude_reason`.

Nothing is deleted: excluded pitches stay in the file with a reason, so outcome
work (batters faced, strikeouts) still sees every plate appearance.

Outputs (data/processed/):
  pitches_<level>_<season>.parquet   cleaned pitches
  appearances.parquet                one row per pitcher-game
  pitcher_seasons.parquet            one row per pitcher-level-season (incl. role)
  cleaning_counts.csv                rows excluded, by reason

Usage (from the repo root):
    python -m src.features.clean
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data.common import INTERIM, PROCESSED, get_snapshot

LEVEL_SEASONS = {"aaa": range(2023, 2027), "mlb": range(2020, 2027)}
NEUTRAL_MAX_GAMES = 10
REHAB_MAX_DAYS = 30
DROP_TYPES = {"PO", "EP", "KN", "FA", "UN", "SC", "IN", "AB"}
BASE_MAP = {"KC": "CU", "CS": "CU"}
FAMILY = {
    "FF": "fastball", "SI": "fastball", "FC": "cutter",
    "SL": "breaking", "ST": "breaking", "SV": "breaking", "CU": "breaking",
    "CH": "offspeed", "FS": "offspeed", "FO": "offspeed",
}
PITCHER_POSITIONS = {"P", "TWP"}
CORE_TRAITS = [
    "release_speed", "hb_arm", "ivb", "rel_side_arm", "release_pos_z", "release_extension",
    "release_spin_rate", "spin_axis_arm", "arm_angle", "vaa", "plate_x", "plate_z",
]
# Events that do not end a batter's plate appearance
NON_PA_EVENTS = {
    "caught_stealing_2b", "caught_stealing_3b", "caught_stealing_home", "pickoff_1b",
    "pickoff_2b", "pickoff_3b", "pickoff_caught_stealing_2b", "pickoff_caught_stealing_3b",
    "pickoff_caught_stealing_home", "stolen_base_2b", "stolen_base_3b", "stolen_base_home",
    "wild_pitch", "passed_ball", "other_advance", "runner_double_play", "game_advisory",
    "pickoff_error_1b", "pickoff_error_2b", "pickoff_error_3b", "balk", "other_out",
    "caught_stealing", "pickoff", "truncated_pa",
}
K_EVENTS = {"strikeout", "strikeout_double_play"}
SRC_COLS = [
    "game_pk", "game_date", "game_type", "pitcher", "batter", "player_name", "p_throws", "stand",
    "at_bat_number", "pitch_number", "inning", "inning_topbot", "outs_when_up", "balls", "strikes",
    "on_1b", "on_2b", "on_3b", "home_team", "away_team", "pitch_type", "release_speed",
    "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "release_extension", "release_pos_x",
    "release_pos_y", "release_pos_z", "arm_angle", "vx0", "vy0", "vz0", "ax", "ay", "az",
    "effective_speed", "plate_x", "plate_z", "sz_top", "sz_bot", "zone", "type", "description",
    "events", "launch_speed", "launch_angle", "estimated_woba_using_speedangle", "woba_value",
    "woba_denom", "delta_run_exp", "delta_pitcher_run_exp", "n_thruorder_pitcher",
    "pitcher_days_since_prev_game", "age_pit", "snapshot",
]


# ------------------------------------------------------------------ lookups
def load_schedule() -> pd.DataFrame:
    s = pd.read_parquet(INTERIM / "statsapi_schedule.parquet")
    played = s[~s["status"].isin(["Postponed", "Cancelled"])]
    # a postponed game reappears under the same game_pk once it is made up
    s = played.sort_values("official_date").drop_duplicates("game_pk", keep="last")
    vc = s.groupby(["level", "season", "venue_id"])["game_pk"].transform("size")
    s = s.assign(venue_games=vc, neutral_site=vc < NEUTRAL_MAX_GAMES)
    return s[["game_pk", "level", "season", "venue_id", "venue", "home_team_id",
              "away_team_id", "venue_games", "neutral_site"]]


def load_people() -> pd.DataFrame:
    p = pd.read_parquet(INTERIM / "statsapi_people.parquet")
    return p[["player_id", "primary_position", "birth_date", "mlb_debut_date", "height"]]


def rehab_windows() -> pd.DataFrame:
    t = pd.read_parquet(INTERIM / "statsapi_transactions.parquet")
    t = t[t["player_id"].notna()].copy()
    t["player_id"] = t["player_id"].astype("int64")
    t["when"] = pd.to_datetime(t["effective_date"].fillna(t["date"]), errors="coerce")
    desc = t["description"].fillna("")
    starts = t[desc.str.contains("rehab assignment", case=False)][["player_id", "when"]]
    acts = t[desc.str.contains("activated", case=False)][["player_id", "when"]]
    starts = starts.dropna().drop_duplicates().sort_values("when")
    acts = acts.dropna().drop_duplicates().sort_values("when").rename(columns={"when": "activated"})
    w = pd.merge_asof(starts, acts, left_on="when", right_on="activated", by="player_id",
                      direction="forward")
    cap = w["when"] + pd.Timedelta(days=REHAB_MAX_DAYS)
    w["end"] = w["activated"].where(w["activated"].notna() & (w["activated"] < cap), cap)
    return w.rename(columns={"when": "start"})[["player_id", "start", "end"]]


def flag_rehab(df: pd.DataFrame, windows: pd.DataFrame) -> pd.Series:
    pairs = df[["pitcher", "game_date"]].drop_duplicates()
    pairs = pairs.assign(d=pd.to_datetime(pairs["game_date"]))
    m = pairs.merge(windows, left_on="pitcher", right_on="player_id", how="inner")
    m = m[(m["d"] >= m["start"]) & (m["d"] <= m["end"])]
    hit = set(zip(m["pitcher"], m["game_date"]))
    return pd.Series([(p, d) in hit for p, d in zip(df["pitcher"], df["game_date"])], index=df.index)


# ------------------------------------------------------------------ derived traits
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    righty = df["p_throws"].eq("R")
    sign = np.where(righty, -1.0, 1.0)  # Statcast x is catcher's view; RHP arm side is negative
    df["hb_arm"] = df["pfx_x"] * 12 * sign          # inches, + = arm side
    df["ivb"] = df["pfx_z"] * 12                    # inches, induced vertical break
    df["rel_side_arm"] = df["release_pos_x"] * sign  # feet, + = toward arm side
    df["spin_axis_arm"] = np.where(righty, df["spin_axis"], 360 - df["spin_axis"])
    # approach angles at the front of the plate (y = 17/12 ft), from the 9-parameter fit at y = 50 ft
    yf = 17 / 12
    vy_f = -np.sqrt(np.clip(df["vy0"] ** 2 - 2 * df["ay"] * (50 - yf), 0, None))
    t = (vy_f - df["vy0"]) / df["ay"]
    vz_f = df["vz0"] + df["az"] * t
    vx_f = df["vx0"] + df["ax"] * t
    df["vaa"] = -np.degrees(np.arctan(vz_f / vy_f))
    df["haa_arm"] = -np.degrees(np.arctan(vx_f / vy_f)) * sign
    return df


def fill_arm_angle(df: pd.DataFrame) -> pd.DataFrame:
    missing = df["arm_angle"].isna()
    by_type = df.groupby(["pitcher", "pitch_type_base"])["arm_angle"].transform("median")
    by_pitcher = df.groupby("pitcher")["arm_angle"].transform("median")
    df["arm_angle_filled"] = missing & (by_type.notna() | by_pitcher.notna())
    df["arm_angle"] = df["arm_angle"].fillna(by_type).fillna(by_pitcher)
    return df


# ------------------------------------------------------------------ appearances
def appearances(df: pd.DataFrame) -> pd.DataFrame:
    order = df.sort_values(["game_pk", "inning_topbot", "inning", "at_bat_number", "pitch_number"])
    first = order.drop_duplicates(["game_pk", "inning_topbot"])[["game_pk", "inning_topbot", "pitcher"]]
    starters = set(zip(first["game_pk"], first["pitcher"]))
    ev = df["events"].fillna("")
    pa_end = ev.ne("") & ~ev.isin(NON_PA_EVENTS)
    g = df.assign(
        pa=pa_end,
        k=ev.isin(K_EVENTS),
        bb=ev.eq("walk"),
        ibb=ev.eq("intent_walk"),
        hbp=ev.eq("hit_by_pitch"),
        fielding_team=np.where(df["inning_topbot"].eq("Top"), df["home_team"], df["away_team"]),
    ).groupby(["game_pk", "pitcher"]).agg(
        level=("level", "first"), season=("season", "first"), game_date=("game_date", "first"),
        team=("fielding_team", "first"), pitches=("pitch_number", "size"), bf=("pa", "sum"),
        k=("k", "sum"), bb=("bb", "sum"), ibb=("ibb", "sum"), hbp=("hbp", "sum"),
        rehab=("rehab", "any"), neutral_site=("neutral_site", "any"),
    ).reset_index()
    g["started"] = [(gp, p) in starters for gp, p in zip(g["game_pk"], g["pitcher"])]
    return g


# ------------------------------------------------------------------ main step
def clean_level_season(level, season, sched, people, windows):
    src = INTERIM / f"savant_{level}_{season}.parquet"
    import pyarrow.parquet as pq

    have = set(pq.read_schema(src).names)
    df = pd.read_parquet(src, columns=[c for c in SRC_COLS if c in have])
    n0 = len(df)
    df = df[df["game_type"].eq("R")].copy()
    df["level"], df["season"] = level, season

    s = sched[(sched["level"] == level) & (sched["season"] == season)].drop(columns=["level", "season"])
    df = df.merge(s, on="game_pk", how="left")
    df["neutral_site"] = df["neutral_site"].fillna(False).astype(bool)

    df = df.merge(people[["player_id", "primary_position"]], left_on="pitcher", right_on="player_id",
                  how="left").drop(columns="player_id")
    df["position_player"] = df["primary_position"].notna() & ~df["primary_position"].isin(PITCHER_POSITIONS)
    df["rehab"] = flag_rehab(df, windows) if level == "aaa" else False

    pt = df["pitch_type"].astype("string")
    base = pt.replace(BASE_MAP)
    df["pitch_type_base"] = base.where(~base.isin(DROP_TYPES) & base.notna())
    df["family"] = df["pitch_type_base"].map(FAMILY)

    df = add_derived(df)
    df = fill_arm_angle(df)

    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for col, label in [("missing_traits", "missing_traits"), ("family_na", "dropped_pitch_type"),
                       ("rehab", "rehab"), ("position_player", "position_player"),
                       ("neutral_site", "neutral_site")]:
        if col == "missing_traits":
            cond = df[CORE_TRAITS].isna().any(axis=1)
        elif col == "family_na":
            cond = df["family"].isna()
        else:
            cond = df[col]
        reason = reason.mask(cond, label)  # later labels take precedence
    df["exclude_reason"] = reason
    df["usable"] = reason.isna()

    app = appearances(df)
    started = set(zip(app.loc[app["started"], "game_pk"], app.loc[app["started"], "pitcher"]))
    df["game_started"] = [(g, p) in started for g, p in zip(df["game_pk"], df["pitcher"])]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / f"pitches_{level}_{season}.parquet"
    df.drop(columns=["primary_position"]).to_parquet(out, index=False)

    counts = {"level": level, "season": season, "raw_rows": n0, "regular_season_rows": len(df),
              "usable": int(df["usable"].sum()),
              "arm_angle_filled": int(df["arm_angle_filled"].sum())}
    counts.update({f"excl_{k}": int(v) for k, v in df["exclude_reason"].value_counts().items()})
    print(f"[{level} {season}] {len(df):,} pitches, {counts['usable']:,} usable "
          f"({counts['usable'] / len(df):.1%}) -> {out.name}")
    return app, counts


def pitcher_seasons(app: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    a = app[~app["neutral_site"]]
    ps = a.groupby(["level", "season", "pitcher"]).agg(
        games=("game_pk", "size"), starts=("started", "sum"), pitches=("pitches", "sum"),
        bf=("bf", "sum"), k=("k", "sum"), bb=("bb", "sum"), ibb=("ibb", "sum"), hbp=("hbp", "sum"),
        rehab_games=("rehab", "sum"), first_date=("game_date", "min"), last_date=("game_date", "max"),
        team=("team", lambda x: x.mode().iat[0] if len(x.mode()) else None),
    ).reset_index()
    ps["start_share"] = ps["starts"] / ps["games"]
    ps["role"] = np.where(ps["start_share"] >= 0.5, "SP", "RP")
    ps = ps.merge(people, left_on="pitcher", right_on="player_id", how="left").drop(columns="player_id")
    return ps


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    get_snapshot()
    sched, people, windows = load_schedule(), load_people(), rehab_windows()
    print(f"schedule {len(sched):,} games after dedupe; {sched['neutral_site'].sum()} neutral-site; "
          f"{len(windows):,} rehab windows")
    apps, counts = [], []
    for level, seasons in LEVEL_SEASONS.items():
        for season in seasons:
            if not (INTERIM / f"savant_{level}_{season}.parquet").exists():
                print(f"[{level} {season}] missing interim table, skipped")
                continue
            app, c = clean_level_season(level, season, sched, people, windows)
            apps.append(app)
            counts.append(c)
    app = pd.concat(apps, ignore_index=True)
    app.to_parquet(PROCESSED / "appearances.parquet", index=False)
    ps = pitcher_seasons(app, people)
    ps.to_parquet(PROCESSED / "pitcher_seasons.parquet", index=False)
    pd.DataFrame(counts).fillna(0).to_csv(PROCESSED / "cleaning_counts.csv", index=False)
    print(f"wrote appearances ({len(app):,}), pitcher_seasons ({len(ps):,}), cleaning_counts.csv")


if __name__ == "__main__":
    main()
