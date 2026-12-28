"""The locked test: Triple-A 2023-25, opened once.

    python -m src.evaluation.locked_test --dry-run   invented outcomes, any time
    python -m src.evaluation.locked_test --run       the real thing, once

--run refuses unless
  * the git tag `plan-frozen` exists,
  * docs/analysis_plan.md, config/ and src/ are exactly as they were at that tag,
  * no result from an earlier run exists.

--dry-run builds every real predictor, then invents the outcomes and the prior
MLB stats, so the whole script can be tested without reading a study pitcher's
MLB results or the Triple-A same-period split.

Outputs: docs/analysis/locked_test.md and data/processed/locked/ (real run), or
data/processed/rehearsal/dry_run_*.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.common import DOCS, PROCESSED, ROOT, get_snapshot, load_config
from ..features.callup_timeline import OUT as CALLUP
from ..features.results_baseline import CONTACT_FEATURES, PRIOR_MLB_FEATURES, prior_mlb
from ..features.results_context import OUT as RESULTS
from .outcomes import same_period_table, shrink, windows
from .run_comparison import render, run
from .trim_choice import observe, outcome_noise, z

TAG, GUARDED = "plan-frozen", ["docs/analysis_plan.md", "config", "src"]
REPORT, RESULT = DOCS / "analysis" / "locked_test.md", PROCESSED / "locked" / "result.json"


def check_guards(root: Path = ROOT, done: tuple = (REPORT, RESULT)) -> str:
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    commit = git("rev-list", "-n", "1", TAG)
    if commit.returncode:
        raise SystemExit(f"refused: there is no `{TAG}` tag yet")
    # tracked files must match the tag, and no new files may have been added
    if git("diff", "--quiet", TAG, "--", *GUARDED).returncode or git("ls-files", "--others", "--exclude-standard", "--", *GUARDED).stdout.strip():
        raise SystemExit(f"refused: the plan, config or code changed since `{TAG}`")
    if any(p.exists() for p in done):
        raise SystemExit("refused: the locked test has already been run")
    return commit.stdout.strip()


def predictors(cfg) -> pd.DataFrame:
    """Study rows with every Triple-A predictor and the raw call-up weights."""
    w = pd.read_parquet(CALLUP / "weights.parquet")
    t = w[w["season"].isin(cfg["seasons"]["aaa_locked_test"]) & w["selected"]].copy()
    s = pd.read_parquet(PROCESSED / "study_sample.parquet")
    want = s[s["split"] == "lock"]
    if set(zip(t["season"], t["pitcher"])) != set(zip(want["season"], want["pitcher"])):
        raise SystemExit("the rows don't match the locked sample")
    b = pd.read_parquet(RESULTS / "baseline_aaa.parquet", columns=["season", "pitcher"] + CONTACT_FEATURES)
    t = t.merge(b, on=["season", "pitcher"]).rename(columns={"ipw_raw": "ipw", "ipw_raw_trees": "ipw_trees"})
    t["start"], t["end"] = t["mlb_outcome_start"], pd.to_datetime((t["season"] + 1).astype(str) + "-12-31")
    return t.reset_index(drop=True)


def playing_time_check(t: pd.DataFrame) -> None:
    """Batter counts only: the outcome windows and prior MLB batters must match the ones
    counted independently in step 1. Reads no strikeouts, walks or contact."""
    s = pd.read_parquet(PROCESSED / "study_sample.parquet").set_index(["season", "pitcher"])
    want = s.reindex(pd.MultiIndex.from_frame(t[["season", "pitcher"]]))
    w = windows(t[["season", "pitcher", "start", "end"]], count_only=True).set_index(["season", "pitcher"])["bf"]
    got = w.reindex(want.index).fillna(0)
    if not np.array_equal(got.to_numpy(float), want["window_bf"].to_numpy(float)):
        raise SystemExit(f"outcome windows disagree with step 1 for {(got != want['window_bf']).sum()} rows")
    print(f"playing-time check: all {len(t)} outcome windows match step 1 ({int(got.sum()):,} MLB batters)")


def invent(t: pd.DataFrame, cfg: dict, effect: float, rng) -> pd.DataFrame:
    """Made-up outcomes (stuff matters by `effect`) and made-up prior MLB stats."""
    bf, k = outcome_noise(cfg)
    t = t.copy()
    sig = 0.40 * z(t["kbb_eb"]) + effect * z(t["arsenal_score"])
    t["bf"] = rng.choice(bf, len(t))
    t["y"] = 0.05 * observe(np.asarray(sig + np.sqrt(1 - sig.var()) * rng.standard_normal(len(t))), t["bf"].to_numpy(float), k, rng)
    t["y_xwoba"] = -0.5 * t["y"] + rng.normal(0, 0.01, len(t))
    for c, s in zip(PRIOR_MLB_FEATURES, [0.02, 0.01, 1.0]):
        t[c] = rng.normal(0, s, len(t)) * t["is_light_mlb"]
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    stamp = f"Snapshot `{get_snapshot()}` · generated {dt.date.today().isoformat()}"

    if a.dry_run:
        out = PROCESSED / "rehearsal"
        out.mkdir(parents=True, exist_ok=True)
        base, lines = predictors(cfg), []
        playing_time_check(base)
        for name, effect in [("effect", 0.36), ("none", 0.0)]:
            rng = np.random.default_rng(11)
            r = run(invent(base, cfg, effect, rng), same_period_table("aaa", invent=rng), cfg)
            text = "\n".join(render(r, f"DRY RUN: invented outcomes ({name})", [stamp, "", "Every outcome here is made up. These numbers mean nothing."]))
            (out / f"dry_run_{name}.md").write_text(text)
            lines.append({"invented": name, "outcomes": r["n"], "effective_n": round(r["effective_n"]), "gain": r["gain"],
                          "weight_lo98": r["stuff"]["lo98"], "passed": bool(r["passed"])})
        d = pd.DataFrame(lines)
        d.to_csv(out / "dry_run.csv", index=False)
        print("dry run finished; every outcome was invented\n", d.round(4).to_string(index=False))
        return

    commit = check_guards()
    t = predictors(cfg)
    playing_time_check(t)
    t = t.merge(prior_mlb(t[["season", "pitcher"]], unlock_study=True), on=["season", "pitcher"])
    for c in PRIOR_MLB_FEATURES:
        t[c] = t[c] * t["is_light_mlb"]
    y = shrink(windows(t[["season", "pitcher", "start", "end"]], unlock_study=True))
    n = len(t)
    t = t.merge(y, on=["season", "pitcher"])
    if len(t) != n:
        raise SystemExit(f"{n - len(t)} locked rows have no MLB outcome")
    r = run(t, same_period_table("aaa", unlock=True), cfg)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(RESULT.parent / "table.parquet", index=False)
    r["table"].to_csv(RESULT.parent / "comparisons.csv", index=False)
    text = "\n".join(render(r, "Locked test: Triple-A 2023-25", [stamp, "", f"Plan frozen at commit `{commit[:10]}`. Run once."]))
    REPORT.write_text(text)
    RESULT.write_text(json.dumps({"plan_commit": commit, "gain": r["gain"], "interval": list(map(float, r["interval"])),
                                  "stuff": r["stuff"], "passed": bool(r["passed"]), "strong": bool(r["strong"])}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
