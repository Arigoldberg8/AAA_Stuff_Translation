# AAA Stuff Translation

How much of a Triple-A pitcher's MLB future can you read from his pitch characteristics, compared with his stat line?

This project grades Triple-A arsenals with a stuff model trained on MLB pitches, tests whether those grades predict MLB performance beyond Triple-A results (after correcting for who gets called up), and flags current Triple-A arms whose stat lines misread their stuff.

## Status

- [x] Repository set up
- [ ] Analysis plan frozen (`docs/analysis_plan.md`, tagged `plan-frozen`)
- [ ] Step 0: data pull and audits
- [ ] v1: stuff model, Arsenal Score, stabilization, validation
- [ ] v2: call-up hazard model, "stuck" outcome, command model, failure analysis
- [ ] v3: 2026 Triple-A list committed before 2027 Opening Day, graded after 2027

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
```

## Data sources

- **Baseball Savant**: pitch-level Statcast for MLB (2020–2026) and Triple-A (2023–2026)
- **MLB Stats API**: transactions (call-ups, options, outrights, IL, rehab), player info (birthdates, debut dates), game feeds

Raw pulls are saved as dated snapshots and never overwritten. Savant revises pitch labels and values over time, so every result traces back to a specific snapshot.

## Pre-registration

The analysis plan is committed and tagged before any validation is run. The 2025 Triple-A cohort is held out until the end of v1, and the 2026 list is committed before the 2027 season starts.

## Setup

```bash
pip install -r requirements.txt
```
