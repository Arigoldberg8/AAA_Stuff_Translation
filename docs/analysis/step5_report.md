# Step 5: call-up model and selection weights

Snapshot `2026-12-05` · generated 2026-12-26

We only see MLB results for pitchers who were called up, and clubs don't call up a random sample. This step models who gets called up and when, then weights the study pitchers so they stand in for all Triple-A arms. It uses the date a pitcher reached the majors, never how he pitched there.

## 1. Population

Pre-debut and light-MLB pitcher-seasons with 300+ usable Triple-A pitches. `called_up` counts MLB outcomes assigned to that season (2026 is incomplete: outcomes through 2027 will still arrive).

| season | group | pitchers | called_up | share |
|---|---|---|---|---|
| 2023 | light_mlb | 58 | 23 | 0.40 |
| 2023 | pre_debut | 312 | 104 | 0.33 |
| 2024 | light_mlb | 61 | 32 | 0.52 |
| 2024 | pre_debut | 306 | 103 | 0.34 |
| 2025 | light_mlb | 61 | 28 | 0.46 |
| 2025 | pre_debut | 317 | 95 | 0.30 |
| 2026 | light_mlb | 55 | 19 | 0.35 |
| 2026 | pre_debut | 328 | 88 | 0.27 |

## 2. The call-up model

15,611 at-risk half-months, 492 call-ups. Out-of-fold log-likelihood per call-up: -6.250 (ridge), -6.314 (boosted trees); higher is better.

Calibration of the chance of being called up during the window (2023-25, out of fold):

| bin | pitchers | predicted | actual |
|---|---|---|---|
| 0% to 5% | 137 | 0.03 | 0.04 |
| 5% to 10% | 140 | 0.08 | 0.06 |
| 10% to 20% | 189 | 0.15 | 0.13 |
| 20% to 30% | 122 | 0.25 | 0.21 |
| 30% to 50% | 174 | 0.38 | 0.40 |
| 50% to 70% | 139 | 0.60 | 0.55 |
| 70% to 90% | 120 | 0.81 | 0.78 |
| 90% to 100% | 94 | 0.96 | 0.86 |

Weight-model coefficients (log hazard per SD, terms overlap so read them together):

| term | per SD |
|---|---|
| k_eb | +0.83 |
| bb_eb | -0.58 |
| on_40man | +0.55 |
| arsenal_score | +0.22 |
| is_sp | +0.20 |
| zone_eb | +0.18 |
| kbb_40 | -0.13 |
| is_lhp | +0.10 |
| kbb2 | -0.10 |
| whiff_eb | +0.09 |
| is_light_mlb | +0.07 |
| open_40 | +0.06 |
| stuff_40 | -0.04 |
| edge_eb | +0.03 |
| age_c | -0.03 |
| stuff2 | -0.02 |
| csw_eb | +0.01 |
| kbb_sp | -0.01 |
| stuff_sp | +0.00 |
| age_c2 | -0.00 |

## 3. Weights

Overlap: 12% of the 2023-25 population had under a 5% chance of being called up and 25% under 10%. Few of them are in the study sample, so no weight can fully represent them; conclusions apply best to pitchers with a realistic chance.

`effective_outcomes` is what the 385 locked outcomes are worth after weighting. Differences are between called-up pitchers and the whole population, in SDs, averaged over the covariates below.

| trim | effective_outcomes | largest_weight | mean_abs_difference | max_abs_difference |
|---|---|---|---|---|
| no weights | 385 | 1.00 | 0.32 | 0.64 |
| 90th | 281 | 2.36 | 0.17 | 0.36 |
| 95th | 245 | 3.21 | 0.15 | 0.29 |
| 97.5th | 199 | 5.01 | 0.11 | 0.20 |
| 99th | 145 | 8.96 | 0.06 | 0.13 |
| untrimmed | 39 | 44.67 | 0.14 | 0.26 |

Balance (difference from the whole population, in SDs; 0 = matches):

| covariate | no weights | weighted, 95th trim | weighted, tree model, 95th |
|---|---|---|---|
| Arsenal Score | +0.35 | +0.14 | +0.17 |
| K-BB% (shrunk) | +0.64 | +0.29 | +0.33 |
| K% | +0.53 | +0.21 | +0.25 |
| BB% | -0.35 | -0.20 | -0.21 |
| whiff% | +0.33 | +0.10 | +0.12 |
| CSW% | +0.47 | +0.19 | +0.20 |
| zone rate | +0.23 | +0.13 | +0.14 |
| edge rate | +0.11 | +0.12 | +0.11 |
| age | -0.16 | -0.13 | -0.12 |
| starter | +0.19 | +0.10 | +0.14 |
| light MLB | +0.15 | -0.02 | +0.02 |
| left-handed | +0.04 | +0.10 | +0.11 |
| on the 40-man | +0.59 | +0.17 | +0.24 |

## 4. Choosing the trim

Simulated on the real population and call-up odds with invented MLB talent and the locked sample's real numbers of batters faced, running the comparison as planned.

Average measured gain from adding stuff:

| world | true gain | no weights | 90th | 95th | 97.5th | 99th |
|---|---|---|---|---|---|---|
| stuff adds nothing | 0.000 | -0.002 | -0.003 | -0.004 | -0.004 | -0.004 |
| stuff adds | 0.052 | 0.054 | 0.051 | 0.050 | 0.049 | 0.048 |
| stuff matters more for likely call-ups | 0.038 | 0.075 | 0.049 | 0.044 | 0.041 | 0.037 |
| clubs know more than us | 0.052 | 0.047 | 0.043 | 0.043 | 0.042 | 0.041 |
| nothing, and clubs know more | 0.000 | -0.002 | -0.003 | -0.003 | -0.003 | -0.004 |

Share of simulated tests that pass (95% interval above zero):

| world | no weights | 90th | 95th | 97.5th | 99th |
|---|---|---|---|---|---|
| stuff adds nothing | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stuff adds | 0.81 | 0.60 | 0.51 | 0.44 | 0.39 |
| stuff matters more for likely call-ups | 0.95 | 0.56 | 0.42 | 0.33 | 0.28 |
| clubs know more than us | 0.72 | 0.49 | 0.41 | 0.35 | 0.32 |
| nothing, and clubs know more | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Typical error in the measured gain, averaged over the five worlds: no weights 0.020, 90th 0.019, 95th 0.020, 97.5th 0.022, 99th 0.025.

## 5. Do clubs promote on stuff or on results?

**Mostly on results.** Among pitchers at risk at the same time, one SD more K-BB% multiplies the call-up rate by 2.11 [1.92, 2.39]; one SD more Arsenal Score multiplies it by 1.26 [1.13, 1.41], with the other held fixed.

| group | callups | stuff_hr | stuff_lo | stuff_hi | kbb_hr | kbb_lo | kbb_hi |
|---|---|---|---|---|---|---|---|
| all | 492 | 1.26 | 1.13 | 1.41 | 2.11 | 1.92 | 2.39 |
| starters | 229 | 1.29 | 1.11 | 1.48 | 2.03 | 1.77 | 2.41 |
| relievers | 263 | 1.23 | 1.05 | 1.46 | 2.17 | 1.94 | 2.50 |
| 2023-24 | 262 | 1.19 | 1.04 | 1.39 | 1.94 | 1.72 | 2.25 |
| 2025-26 | 230 | 1.29 | 1.12 | 1.53 | 2.46 | 2.15 | 2.98 |
| on the 40-man | 203 | 1.14 | 0.94 | 1.40 | 1.57 | 1.34 | 1.90 |
| not on the 40-man | 289 | 1.20 | 1.05 | 1.36 | 2.53 | 2.26 | 2.91 |

Out-of-fold fit. `concordance`: of two pitchers at risk in the same half-month, how often the one called up had the higher predicted rate (0.5 = coin flip). Gains are log-likelihood per call-up with pitcher-bootstrap 95% intervals.

| model | concordance | gain over base | gain over base + results |
|---|---|---|---|
| base | 0.733 | 0.000 [0.000, 0.000] | -0.295 [-0.368, -0.223] |
| base + results | 0.828 | 0.295 [0.223, 0.368] | 0.000 [0.000, 0.000] |
| base + stuff | 0.773 | 0.089 [0.049, 0.127] | -0.206 [-0.273, -0.134] |
| base + both | 0.833 | 0.310 [0.236, 0.387] | 0.015 [-0.001, 0.033] |

Share called up, by thirds of stuff and K-BB% (all seasons, no adjustments):

|  | low K-BB% | middle K-BB% | high K-BB% |
|---|---|---|---|
| low stuff | 7% | 25% | 51% |
| middle stuff | 10% | 24% | 58% |
| high stuff | 13% | 39% | 66% |

Clubs also have their own pitch models, medical information and scouting, so this describes behavior seen through public data. It says nothing yet about whether clubs are right.

## 6. Leakage checks

- [x] Outcomes in the timeline are exactly the 492 study outcomes
- [x] Stat lines at 400 random half-months match a recount of earlier plate appearances only
- [x] Roster moves within 14 days of a half-month never change 40-man status (400 random half-months)
- [x] Final covariates equal the study tables (results baseline and Arsenal Score)
- [x] No MLB performance column in any call-up file
