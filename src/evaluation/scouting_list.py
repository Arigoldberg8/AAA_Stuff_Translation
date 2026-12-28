"""The 2026 list: Triple-A arms whose stuff and stat line disagree (plan, section 12).

Eligible: pre-debut and light-MLB pitchers with 300+ as-of Triple-A pitches in
2026 and no MLB outcome by the end of 2026. Gap = Arsenal Score minus shrunken
K-BB%, each in SDs among eligible pitchers of the same role. Whole games are
resampled 1,000 times; a pitcher is listed if his gap is beyond 1 SD in at least
80% of them.

The projections for every 2026 pitcher and the models behind them are saved with
the list, so the grading after 2027 has nothing left to choose.

Outputs (docs/scouting/, committed and tagged before 2027 Opening Day):
  2026_list.md            the two lists
  2026_predictions.csv    all 383 pitchers in the 2026 population: gap, probabilities, projections
  frozen_models.json      coefficients and error SDs

Usage (from the repo root):
    python -m src.evaluation.scouting_list
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..data.common import DOCS, INTERIM, PROCESSED, get_snapshot, load_config, md_table
from ..features.callup_timeline import triple_a_games
from .list_settings import eligible, gap_draws
from .projections import frozen_models, predict, rows_with_priors, training_tables

OUT = DOCS / "scouting"
PITCH = {"FF": "4-seam", "SI": "sinker", "FC": "cutter", "SL": "slider", "ST": "sweeper", "CU": "curveball", "CH": "changeup",
         "FS": "splitter", "SV": "slurve", "KN": "knuckleball"}


def make_list(rows: pd.DataFrame, cfg: dict, season: int, n_boot: int) -> pd.DataFrame:
    """Eligible pitchers with gap, probabilities, percentiles within role and list membership."""
    c, e = cfg["scouting_list"], eligible(rows, season).reset_index(drop=True)
    gap, d = gap_draws(e, cfg, n_boot=n_boot, seed=cfg["folds"]["seed"], season=season)
    e["gap"] = gap.to_numpy()
    e["p_stuff_better"], e["p_results_better"] = (d > c["gap_sd"]).mean(1), (d < -c["gap_sd"]).mean(1)
    e["gap_lo90"], e["gap_hi90"] = np.percentile(d, [5, 95], axis=1)
    for v, n in [("arsenal_score", "stuff_pct"), ("kbb_eb", "results_pct")]:
        e[n] = (100 * e.groupby("role")[v].rank(pct=True)).round().astype(int)
    e["list"] = np.select([e["p_stuff_better"] >= c["min_probability"], e["p_results_better"] >= c["min_probability"]],
                          ["stuff_better", "results_better"], default="")
    return e


def describe(e: pd.DataFrame, season: int) -> pd.DataFrame:
    """Name, club, raw stat line and best pitch, for display only."""
    ppl = pd.read_parquet(INTERIM / "statsapi_people.parquet").drop_duplicates("player_id").set_index("player_id")["name"]
    tm = pd.read_parquet(INTERIM / "statsapi_teams.parquet")
    club = tm[(tm["level"] == "mlb") & (tm["season"] == season)].set_index("team_id")["abbreviation"]
    g = triple_a_games()
    g = g[g["last_game"].dt.year == season].drop_duplicates("pitcher", keep="last").set_index("pitcher")["parent"]
    b = pd.read_parquet(PROCESSED / "results" / "baseline_aaa.parquet", columns=["season", "pitcher", "k_raw", "bb_raw"])
    e = e.merge(b, on=["season", "pitcher"], how="left")
    e["name"], e["org"] = e["pitcher"].map(ppl), e["pitcher"].map(g).map(club)
    q = pd.read_parquet(PROCESSED / "arsenal" / "pitch_grades.parquet")
    q = q[(q["level"] == "aaa") & (q["season"] == season) & (q["usage"] >= 0.08)].sort_values("stuff_plus", ascending=False).drop_duplicates("pitcher")
    q["best_pitch"] = q["pitch_type_clean"].astype(str).map(PITCH).fillna(q["pitch_type_clean"].astype(str)) + " (" + q["stuff_plus"].round().astype(int).astype(str) + ")"
    return e.merge(q[["pitcher", "best_pitch"]], on="pitcher", how="left")


def show(e: pd.DataFrame, which: str) -> str:
    p = "p_stuff_better" if which == "stuff_better" else "p_results_better"
    d = e[e["list"] == which].copy()
    d["size"] = d["gap"].abs()
    d = d.sort_values([p, "size"], ascending=False).reset_index(drop=True)
    return md_table(pd.DataFrame({
        "#": d.index + 1, "pitcher": d["name"], "org": d["org"], "role": d["role"], "age": d["age"].map("{:.1f}".format), "PA": d["pa"].astype(int),
        "K%": (100 * d["k_raw"]).map("{:.1f}".format), "BB%": (100 * d["bb_raw"]).map("{:.1f}".format),
        "stuff pctile": d["stuff_pct"], "results pctile": d["results_pct"], "Arsenal": d["arsenal_score"].map("{:.0f}".format), "best pitch (Stuff+)": d["best_pitch"],
        "gap (SD)": d["gap"].map("{:+.1f}".format), "sure": d[p].map("{:.0%}".format)}))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()
    c = cfg["scouting_list"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_with_priors()
    t, pairs = training_tables(rows, cfg)
    models = frozen_models(t, pairs, cfg)
    test = json.loads((PROCESSED / "locked" / "result.json").read_text())
    e = describe(make_list(rows, cfg, 2026, c["bootstrap"]), 2026)

    # projections for the whole 2026 population, listed or not (also the forward test's predictions)
    pop = rows[rows["season"] == 2026].copy()
    for n, m in models.items():
        pop[f"proj_{n}"] = predict(m, pop)
    ppl = pd.read_parquet(INTERIM / "statsapi_people.parquet").drop_duplicates("player_id").set_index("player_id")["name"]
    pop["name"] = pop["pitcher"].map(ppl)
    pop["status"] = np.where(pop["selected"], "reached MLB in 2026", "eligible for the list")
    pop = pop.merge(e[["pitcher", "org", "gap", "gap_lo90", "gap_hi90", "p_stuff_better", "p_results_better", "stuff_pct", "results_pct", "list"]], on="pitcher", how="left")
    keep = ["season", "pitcher", "name", "org", "group", "role", "age", "status", "list", "gap", "gap_lo90", "gap_hi90", "p_stuff_better", "p_results_better",
            "arsenal_score", "kbb_eb", "stuff_pct", "results_pct", "proj_mlb_results", "proj_mlb_both", "proj_aaa_results"]
    pop[keep].sort_values(["status", "pitcher"]).round(5).to_csv(OUT / "2026_predictions.csv", index=False)
    (OUT / "frozen_models.json").write_text(json.dumps({"snapshot": get_snapshot(), "locked_test_plan_commit": test["plan_commit"], "models": models}, indent=2))

    n = e["list"].value_counts()
    up, down = e[e["list"] == "stuff_better"], e[e["list"] == "results_better"]
    pr = pop.set_index("pitcher")
    move = lambda d: 100 * (pr.loc[d["pitcher"], "proj_mlb_both"] - pr.loc[d["pitcher"], "proj_mlb_results"]).mean()
    w, lo, hi = (100 * test["stuff"][k] for k in ["estimate", "lo98", "hi98"])
    L = ["# The 2026 list: when stuff and the stat line disagree", "", f"Triple-A 2026, data through snapshot `{get_snapshot()}`.", "",
         ("> **Read this first.** The locked test on 2023-25 did **not** confirm that stuff adds to Triple-A results when predicting MLB K-BB% "
          f"(weight on stuff {w:+.2f} per SD, 98% interval {lo:+.2f} to {hi:+.2f}). This list was promised in advance whatever the test said. "
          "Treat it as a set of predictions to be graded after 2027, not as proven advice." if not test["passed"] else
          "> The locked test on 2023-25 found that stuff adds to Triple-A results. This list applies that to 2026."), "",
         f"{len(e)} pitchers were eligible: no MLB debut yet, or at most 130 MLB batters before 2026, with 300+ Triple-A pitches in 2026 and no MLB outcome in 2026 (neutral-site games are not counted). "
         f"A pitcher is listed when the gap between his stuff and his stat line is at least {c['gap_sd']:g} SD, and stays that large in at least {c['min_probability']:.0%} of 1,000 resamples of his games.", "",
         "Percentiles compare him with eligible pitchers in the same role. K% and BB% are raw; the results percentile uses K-BB% adjusted for parks and opponents and pulled toward average for small samples. "
         "Arsenal Score and Stuff+: 100 = MLB average, 10 = one SD. `sure` is the share of resamples with a gap over 1 SD.", "",
         f"## Stuff better than the stat line ({n.get('stuff_better', 0)})", "", "The prediction: these pitchers beat what their stat lines alone project for them in 2027.", "", show(e, "stuff_better"), "",
         f"## Stat line better than the stuff ({n.get('results_better', 0)})", "", "The prediction: these pitchers fall short of what their stat lines alone project.", "", show(e, "results_better"), "",
         "## What the lists have in common", "",
         f"- **The first list is mostly pitchers with good stuff who can't throw strikes yet.** Their median walk rate is {100 * up['bb_raw'].median():.0f}%, against {100 * e['bb_raw'].median():.0f}% for all eligible pitchers, "
         f"and {int((up['bb_raw'] >= 0.13).sum())} of {len(up)} walked 13% or more. Stuff grades say nothing about command, so the bet is that the walks come down.",
         f"- **The second list is mostly strike-throwers with below-average stuff:** median walk rate {100 * down['bb_raw'].median():.0f}%.",
         f"- **Stuff moves the projections only a little.** Adding it changes the average projected MLB K-BB% by {move(up):+.2f} points for the first list and {move(down):+.2f} for the second, "
         "measured on results pulled toward average. That matches the small effect in the locked test.", "",
         "## How this gets graded", "",
         f"After the 2027 season, each pitcher gets one grade: MLB K-BB% if he faces {c['grade_min_mlb_bf']}+ MLB batters, otherwise Triple-A K-BB% if he faces {c['grade_min_aaa_bf']}+ there, compared with the projection from his 2026 stat line alone. "
         "Pitchers with less playing time are reported as ungraded. The list succeeds if the first group beats its projections by more than the second group, with a 95% interval above zero. "
         "Projections for all 383 pitchers are in `2026_predictions.csv` and the models behind them in `frozen_models.json`, both saved with this list.", "",
         "Organizations are as of the pitcher's last 2026 Triple-A game. Trades, releases and signings since then are not reflected.", ""]
    (OUT / "2026_list.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
