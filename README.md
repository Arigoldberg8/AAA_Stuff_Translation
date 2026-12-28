# AAA Stuff Translation

How much of a Triple-A pitcher's MLB future can you read from his pitch characteristics, compared with his stat line?

This project grades Triple-A arsenals with a stuff model trained on MLB pitches, tests whether those grades predict MLB performance beyond Triple-A results (after correcting for who gets called up), and flags current Triple-A arms whose stat lines misread their stuff.

## Status

- [x] Repository set up
- [x] Step 0: data pull and audits
- [x] Steps 1-3: cleaning, level offsets, stuff model, Arsenal Score, stabilization
- [x] Step 4: results-only baseline (context-adjusted Triple-A stat lines)
- [x] Step 5: call-up model and selection weights
- [x] Step 6: MLB-only rehearsal
- [x] Step 7: settings for the 2026 list; analysis plan final (`docs/analysis_plan.md`, in force once tagged `plan-frozen`)
- [x] v1 locked test: Triple-A 2023-25, opened once on 2026-12-27. **Did not pass** (`docs/analysis/locked_test.md`)
- [x] 2026 list and predictions saved for grading after 2027 (`docs/scouting/`)
- [ ] v2: call-up hazard model, "stuck" outcome, command model, failure analysis
- [ ] v3: grade the 2026 list and run the forward test after the 2027 season

## Structure

```
config/          Frozen project settings (seasons, folds, thresholds)
data/            Local only, not tracked. Dated raw snapshots + processed files
docs/            Analysis plan and write-ups
notebooks/       Exploration and figures
src/
  data/          Pulls from Baseball Savant and the MLB Stats API
  features/      Park/level adjustments, pitch features, arsenal rollups
  models/        Stuff model, Arsenal Score, call-up model
  evaluation/    Validation, stabilization, bootstrap
tests/           Offline smoke tests (fake responses, no network)
```

## Data sources

- **Baseball Savant**: pitch-level Statcast for MLB (2020–2026) and Triple-A (2023–2026)
- **MLB Stats API**: transactions (call-ups, options, outrights, IL, rehab), player info (birthdates, debut dates), game feeds

Raw pulls are saved as dated snapshots and never overwritten. Savant revises pitch labels and values over time, so every result traces back to a specific snapshot.

## Pre-registration

The analysis plan is committed and tagged before any validation is run. The 2023-25 Triple-A cohorts are held out until the end of v1, and the 2026 list is committed before the 2027 season starts.

## Setup

```bash
conda create -n aaa python=3.11 -y
conda activate aaa
pip install -r requirements.txt
python tests/test_step0_offline.py   # offline smoke test, no network
```

## Step 0: pull and audit the data

Run from the repo root, in this order. Every pull is resumable: if one stops, run the same command again and it picks up where it left off. All pulls share one dated snapshot (`data/raw/CURRENT_SNAPSHOT`).

```bash
# 1. Schedules and teams (seconds)
python -m src.data.pull_statsapi schedule --levels mlb,aaa --seasons 2020-2026
python -m src.data.pull_statsapi teams    --levels mlb,aaa --seasons 2020-2026

# 2. Savant pitch data, one request per game date (the long part)
python -m src.data.pull_savant --level aaa --seasons 2023-2026
python -m src.data.pull_savant --level mlb --seasons 2020-2026

# 3. Combine daily files into one Parquet table per level-season
python -m src.data.build_tables --level aaa --seasons 2023-2026
python -m src.data.build_tables --level mlb --seasons 2020-2026

# 4. Player info (needs step 3) and transactions
python -m src.data.pull_statsapi people
python -m src.data.pull_statsapi transactions --start 2022-01-01

# 5. Audit -> docs/audit/step0_audit.md
python -m src.data.audit_step0
```

Expect roughly 2,000 Savant requests in total and about 1 GB of raw files. Run time depends on Savant's response speed; budget a few hours and leave it running.

## Step 1: clean, relabel, level offsets, sample size

Takes a few minutes. Writes `data/processed/` (local only) and `docs/analysis/step1_report.md`.

```bash
python -m src.features.clean            # exclusions, rehab flags, derived traits, roles
python -m src.features.reclassify       # slider/sweeper relabel at both levels
python -m src.features.level_offsets    # MLB minus Triple-A shape shifts
python -m src.evaluation.scope_power    # sample sizes, outcome reliability, power
python -m src.evaluation.report_step1   # -> docs/analysis/step1_report.md
```

## Step 2a: park-neutral pitch features

About two minutes. Writes `data/processed/features_<level>_<season>.parquet` and `docs/analysis/step2a_features.md`.

```bash
python -m src.features.build_features
python -m src.evaluation.report_step2a
```

## Step 2b: stuff model

Re-run the level offsets first (they now leave out study pitchers), then the stuff model. The full run trains about 420 models (7 cutoff seasons x 5 folds x 4 pitch families x 3 targets); budget about an hour. It is resumable: rerun the same command and it skips finished pieces.

```bash
python -m src.features.level_offsets
python -m src.evaluation.report_step1          # refresh offsets in the step 1 report
python -m src.models.folds
caffeinate -i python -m src.models.stuff_model
python -m src.evaluation.report_step2b         # -> docs/analysis/step2b_stuff_model.md
```

## Step 3 and 4: offset decision, results baseline, Arsenal Score

About five minutes in total. Run in this order: the Arsenal Score's target uses the context adjustment. Writes `data/processed/offset_decision.json`, `data/processed/results/`, `data/processed/arsenal/` and the step 3 and step 4 reports in `docs/analysis/`.

```bash
python tests/test_step4_offline.py         # known park effects recovered, study pitchers refused
python -m src.evaluation.offset_decision   # raw vs offset Triple-A grades (pre-registered rule)
python -m src.features.results_context     # park factors and context for results (the slow one)
python -m src.features.results_baseline    # adjusted, shrunk stat lines, as-of dates applied
python -m src.models.arsenal               # Arsenal Score weights and scores
python -m src.evaluation.stabilization     # reliability by pitch count
python -m src.evaluation.success_rule      # simulated pass rates for the success rule
python -m src.evaluation.report_step3
python -m src.evaluation.report_step4
```

## Step 5: call-up model and selection weights

About three minutes. Uses the date each pitcher reached the majors, never how he pitched there. Writes `data/processed/callup/` and `docs/analysis/step5_report.md`.

```bash
python tests/test_step5_offline.py         # known effects recovered, weights undo a known selection
python -m src.features.callup_timeline     # who was at risk of a call-up when, and what was known
python -m src.models.callup                # call-up hazard, selection weights, stuff vs results
python -m src.evaluation.trim_choice       # simulated effect of trimming the weights
python -m src.evaluation.report_step5
```

## Step 6: rehearsal

About ten minutes, most of it the interval simulations. Writes `data/processed/rehearsal/` and `docs/analysis/step6_rehearsal.md`.

```bash
python tests/test_step6_offline.py                  # math, locks and guards
python -m src.evaluation.interval_check             # which interval and test to trust (known truth)
python -m src.evaluation.rehearsal                  # the locked test's code on MLB pitchers outside the study
python -m src.evaluation.locked_test --dry-run      # real predictors, invented outcomes
```

## Step 7: list settings and the freeze

```bash
python -m src.evaluation.list_settings     # counts behind the 2026 list settings, no names
```

Then commit and tag the plan:

```bash
git tag -a plan-frozen -m "Analysis plan frozen before the locked test"
git push && git push origin plan-frozen
```

## The locked test

`python -m src.evaluation.locked_test --run` is the real test. It refuses to run until the plan is tagged `plan-frozen`, if the plan, config or code changed since the tag, or if it has already been run.

## Step 8: the 2026 list

About six minutes. Needs the locked test's output. Writes `docs/scouting/` and `docs/analysis/step8_past_lists.md`.

```bash
python tests/test_step8_offline.py
python -m src.evaluation.scouting_list     # the list, every 2026 projection, the frozen models
python -m src.evaluation.grade_list        # exploratory: how the 2023 and 2024 lists would have done
```

The list is tagged `list-2026` before 2027 Opening Day and graded after the season by the rules in Section 12 of the plan.
