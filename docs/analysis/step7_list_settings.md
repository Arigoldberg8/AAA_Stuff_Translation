# Step 7: settings for the 2026 list

Snapshot `2026-12-05` · generated 2026-12-26

Counts only. No names were printed or saved, so no pitcher's place on the list was known when the plan was frozen.

## 1. Minimum pitches

Split-half reliability by pitch count (step 3). The list uses **300**.

| pitches_per_half | pitcher_seasons | arsenal_score | kbb_pct |
|---|---|---|---|
| 100 | 2323 | 0.79 | 0.13 |
| 200 | 1662 | 0.88 | 0.21 |
| 300 | 1138 | 0.92 | 0.23 |
| 400 | 761 | 0.94 | 0.28 |
| 600 | 291 | 0.95 | 0.34 |
| 800 | 129 | 0.96 | 0.38 |

## 2. How big a gap

276 eligible 2026 pitchers. The typical uncertainty in one pitcher's gap is 0.70 SD (200 game-level resamples). The list uses **1 SD, at least 80% sure**.

| gap | stuff better, at least 50% sure | stuff better, at least 80% sure | stuff better, at least 90% sure | results better, at least 50% sure | results better, at least 80% sure | results better, at least 90% sure |
|---|---|---|---|---|---|---|
| 0.5 SD | 89 | 54 | 38 | 94 | 55 | 39 |
| 0.75 SD | 74 | 39 | 22 | 74 | 43 | 26 |
| 1 SD | 60 | 26 | 14 | 55 | 28 | 19 |
| 1.25 SD | 42 | 15 | 11 | 44 | 18 | 14 |
| 1.5 SD | 34 | 12 | 7 | 30 | 13 | 9 |

## 3. How many could be graded

Pitchers in the same position in past years (300+ Triple-A pitches, not called up by season's end) and their playing time the next season. Gradable = 50+ MLB batters or 100+ Triple-A batters.

| season | not_called_up | mlb_next_year | mlb_50bf_next_year | aaa_100bf_next_year | gradable |
|---|---|---|---|---|---|
| 2023 | 275 | 0.24 | 0.16 | 0.44 | 0.50 |
| 2024 | 266 | 0.28 | 0.17 | 0.52 | 0.56 |
| 2025 | 288 | 0.27 | 0.16 | 0.48 | 0.51 |
