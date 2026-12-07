# Step 1 report: cleaning, pitch labels, level offsets, sample size

Snapshot `2026-12-05` · generated 2026-12-07

## 1. Cleaning

Excluded pitches stay in the files with an `exclude_reason`; `usable` marks pitches for the stuff model. Neutral sites = venues with fewer than 10 games that season. Rehab = Triple-A pitches within an MLB rehab assignment (from transactions, capped at 30 days).

| level | season | regular_season_rows | usable | usable_share | excl_rehab | excl_missing_traits | excl_position_player | excl_dropped_pitch_type | excl_neutral_site | arm_angle_filled |
|---|---|---|---|---|---|---|---|---|---|---|
| aaa | 2023 | 688843 | 650603 | 0.944 | 25034 | 10820 | 2001 | 385 | 0 | 33482 |
| aaa | 2024 | 673661 | 636307 | 0.945 | 27967 | 6895 | 2011 | 481 | 0 | 19837 |
| aaa | 2025 | 669262 | 627430 | 0.937 | 27486 | 8302 | 1911 | 4133 | 0 | 2066 |
| aaa | 2026 | 669243 | 628911 | 0.940 | 27621 | 9120 | 2527 | 811 | 253 | 6617 |
| mlb | 2020 | 264262 | 260863 | 0.987 | 0 | 2098 | 468 | 833 | 0 | 65130 |
| mlb | 2021 | 712320 | 705366 | 0.990 | 0 | 2629 | 1137 | 2617 | 571 | 25075 |
| mlb | 2022 | 710210 | 703782 | 0.991 | 0 | 2029 | 1931 | 1855 | 613 | 6265 |
| mlb | 2023 | 720684 | 710273 | 0.986 | 0 | 3745 | 1813 | 3307 | 1546 | 9550 |
| mlb | 2024 | 711899 | 701327 | 0.985 | 0 | 2907 | 1362 | 3789 | 2514 | 5675 |
| mlb | 2025 | 712528 | 704488 | 0.989 | 0 | 1886 | 2187 | 2725 | 1242 | 3730 |
| mlb | 2026 | 716792 | 707228 | 0.987 | 0 | 1389 | 2138 | 2832 | 3205 | 4697 |

## 2. Pitch-type labels

Knuckle curves and slow curves are merged into curveballs. Slider vs sweeper is relabeled at both levels with a classifier trained on MLB 2023-26 labels (pitcher-grouped cross-validation), using the majority prediction for each pitcher-level-season pitch. Changeup vs splitter was tested but not applied: the classifier misses too many splitters, and both pitches sit in the offspeed family anyway.

| pair | train_pitches | cv_accuracy | cv_recall_SL | cv_recall_ST | applied | mlb_group_agreement | mlb_group_agreement_pitch_weighted | cv_recall_CH | cv_recall_FS |
|---|---|---|---|---|---|---|---|---|---|
| SL/ST | 400000 | 0.896 | 0.905 | 0.878 | True | 0.953 | 0.986 |  |  |
| CH/FS | 385263 | 0.838 |  |  | False |  |  | 0.936 | 0.484 |

Sweeper share of slider + sweeper (usable pitches), Savant labels vs cleaned labels:

| pair | level | season | clean | savant |
|---|---|---|---|---|
| SL/ST | aaa | 2023 | 0.412 | 0.205 |
| SL/ST | aaa | 2024 | 0.383 | 0.273 |
| SL/ST | aaa | 2025 | 0.363 | 0.298 |
| SL/ST | aaa | 2026 | 0.369 | 0.306 |
| SL/ST | mlb | 2020 | 0.166 | 0.076 |
| SL/ST | mlb | 2021 | 0.209 | 0.124 |
| SL/ST | mlb | 2022 | 0.268 | 0.217 |
| SL/ST | mlb | 2023 | 0.311 | 0.294 |
| SL/ST | mlb | 2024 | 0.344 | 0.335 |
| SL/ST | mlb | 2025 | 0.353 | 0.350 |
| SL/ST | mlb | 2026 | 0.389 | 0.390 |

| pair | level | groups | groups_changed | pitches |
|---|---|---|---|---|
| SL/ST | aaa | 4513 | 669 | 600059 |
| SL/ST | mlb | 5736 | 464 | 948865 |

## 3. Level offsets (MLB minus Triple-A)

Same pitcher, same cleaned pitch type, same month, at least 15 usable pitches at each level. Median of cell differences with a 95% pitcher-bootstrap interval. Horizontal break is arm-side positive.

| trait | unit | all | breaking | cutter | fastball | offspeed |
|---|---|---|---|---|---|---|
| release_speed | mph | +0.25 [+0.22, +0.29] | +0.28 [+0.22, +0.32] | +0.22 [+0.12, +0.37] | +0.20 [+0.16, +0.25] | +0.44 [+0.37, +0.51] |
| release_spin_rate | rpm | +17.75 [+15.63, +20.18] | +19.20 [+14.69, +23.03] | +25.69 [+18.22, +31.53] | +16.20 [+13.31, +19.12] | +15.64 [+7.60, +21.89] |
| release_extension | ft | +0.11 [+0.10, +0.11] | +0.11 [+0.10, +0.11] | +0.11 [+0.09, +0.12] | +0.10 [+0.10, +0.11] | +0.10 [+0.09, +0.12] |
| release_pos_z | ft | -0.05 [-0.06, -0.05] | -0.05 [-0.06, -0.04] | -0.06 [-0.07, -0.04] | -0.06 [-0.06, -0.05] | -0.05 [-0.06, -0.04] |
| hb_arm | in | +0.11 [+0.05, +0.15] | -0.22 [-0.32, -0.13] | -0.14 [-0.25, +0.06] | +0.22 [+0.14, +0.32] | +0.62 [+0.44, +0.76] |
| ivb | in | +0.15 [+0.11, +0.21] | -0.11 [-0.24, -0.03] | +0.10 [-0.04, +0.27] | +0.29 [+0.23, +0.35] | +0.01 [-0.13, +0.15] |
| arm_angle | deg | +0.46 [+0.39, +0.55] | +0.49 [+0.39, +0.58] | +0.40 [+0.22, +0.60] | +0.47 [+0.38, +0.57] | +0.43 [+0.26, +0.61] |

By pitch family and Triple-A role:

| family | aaa_role | hb_arm | ivb | release_speed | release_spin_rate |
|---|---|---|---|---|---|
| breaking | RP | -0.28 [-0.40, -0.15] | -0.11 [-0.26, +0.04] | +0.23 [+0.18, +0.30] | +23.97 [+17.95, +28.21] |
| breaking | SP | -0.14 [-0.30, +0.00] | -0.12 [-0.28, -0.02] | +0.33 [+0.23, +0.41] | +12.71 [+7.85, +19.75] |
| cutter | RP | -0.13 [-0.38, +0.08] | +0.08 [-0.19, +0.32] | +0.17 [+0.06, +0.37] | +21.91 [+13.63, +30.13] |
| cutter | SP | -0.14 [-0.26, +0.13] | +0.12 [-0.08, +0.34] | +0.28 [+0.11, +0.46] | +30.22 [+18.43, +37.24] |
| fastball | RP | +0.15 [+0.07, +0.23] | +0.24 [+0.18, +0.31] | +0.13 [+0.09, +0.18] | +19.42 [+15.71, +23.83] |
| fastball | SP | +0.35 [+0.21, +0.45] | +0.37 [+0.26, +0.48] | +0.28 [+0.23, +0.35] | +13.14 [+8.96, +17.17] |
| offspeed | RP | +0.45 [+0.17, +0.66] | +0.08 [-0.20, +0.30] | +0.48 [+0.33, +0.55] | +15.31 [+2.31, +30.38] |
| offspeed | SP | +0.70 [+0.46, +0.86] | -0.02 [-0.17, +0.12] | +0.42 [+0.33, +0.52] | +15.64 [+3.82, +22.76] |

## 4. Sample size by season

As of the first day of each Triple-A season. `pre_debut`: no MLB debut yet. `light_mlb`: debuted 2020 or later with at most 130 MLB batters faced before the season. Outcome = MLB debut (pre-debut) or first MLB game after the Triple-A season starts (light MLB), through the end of the next season. Only Triple-A pitches before the outcome count (the as-of rule). Window = batters faced in that stint, capped at 150. These per-season counts can list the same outcome under two seasons; section 6 counts each once. 2026 outcomes are incomplete.

At least 300 usable Triple-A pitches before the outcome:

| season | group | min_aaa_pitches | pool | with_mlb_outcome | outcome_rate | median_window_bf | share_window_150 |
|---|---|---|---|---|---|---|---|
| 2023 | pre_debut | 300 | 312 | 137 | 0.439 | 138.000 | 0.474 |
| 2023 | light_mlb | 300 | 58 | 25 | 0.431 | 103.000 | 0.320 |
| 2023 | established (excluded) | 0 | 362 |  |  |  |  |
| 2024 | pre_debut | 300 | 306 | 140 | 0.458 | 109.000 | 0.414 |
| 2024 | light_mlb | 300 | 61 | 36 | 0.590 | 111.500 | 0.444 |
| 2024 | established (excluded) | 0 | 352 |  |  |  |  |
| 2025 | pre_debut | 300 | 317 | 139 | 0.438 | 99.000 | 0.360 |
| 2025 | light_mlb | 300 | 61 | 30 | 0.492 | 87.000 | 0.367 |
| 2025 | established (excluded) | 0 | 358 |  |  |  |  |
| 2026 | pre_debut | 300 | 328 | 88 | 0.268 | 57.500 | 0.136 |
| 2026 | light_mlb | 300 | 55 | 19 | 0.345 | 56.000 | 0.158 |
| 2026 | established (excluded) | 0 | 335 |  |  |  |  |

All thresholds: `data/processed/scope_counts.csv`

## 5. Outcome reliability

Split-half reliability of K-BB% over a debut's first MLB batters (odd vs even PA, Spearman-Brown):

| window_bf | pitchers | split_half_r | reliability | sd_kbb | mean_kbb |
|---|---|---|---|---|---|
| 50.000 | 132.000 | 0.093 | 0.171 | 0.085 | 0.126 |
| 100.000 | 110.000 | 0.322 | 0.487 | 0.072 | 0.129 |
| 150.000 | 94.000 | 0.448 | 0.619 | 0.063 | 0.136 |

## 6. Study design and power

Each MLB outcome counts once, assigned to the pitcher's last Triple-A season before it; pitchers in the locked test are removed from development. Power = smallest reduction in out-of-sample squared error (stuff + results vs results only) detectable with 80% power, one-sided paired test at 5%, at the 150-batter outcome reliability. `chosen` marks the design in `config/project.yaml`.

| outcome_reliability | design | chosen | locked_test | development | groups | n_lock | mde_lock | n_dev | mde_dev |
|---|---|---|---|---|---|---|---|---|---|
| 0.619 | A | False | 2025 | 2023-2024 | pre_debut | 95 | 0.214 | 207 | 0.110 |
| 0.619 | B | False | 2025 | 2023-2024 | pre_debut + light_mlb | 123 | 0.173 | 244 | 0.095 |
| 0.619 | C | False | 2024-2025 | 2023 | pre_debut | 198 | 0.109 | 104 | 0.196 |
| 0.619 | D | False | 2024-2025 | 2023 | pre_debut + light_mlb | 258 | 0.093 | 107 | 0.192 |
| 0.619 | E | True | 2023-2024-2025 | none | pre_debut + light_mlb | 385 | 0.061 | 0 |  |

Study sample under the chosen design (MLB outcomes):

| split | light_mlb | pre_debut |
|---|---|---|
| forward | 19 | 88 |
| lock | 83 | 302 |

Rows: `data/processed/study_sample.parquet`
