# Step 3: offset decision, Arsenal Score, stabilization

Snapshot `2026-12-05` · generated 2026-12-26

## 1. Offset decision

Rule (pre-registered): offset if cross-fitted MSE(offset) < MSE(raw), else raw. Cells: 2,658 pitcher-month-pitch types from 527 non-study pitchers who threw at both levels. Values compare each cell's MLB Stuff+ to its Triple-A Stuff+ (MLB minus Triple-A), cross-fitted by fold.

| version | bias | mse | corr |
|---|---|---|---|
| aaa_raw | 1.936 | 25.327 | 0.914 |
| aaa_offset | 0.049 | 19.296 | 0.913 |

MSE(raw) − MSE(offset) = 6.03, pitcher-bootstrap 95% interval [4.56, 7.62]. **Decision: `offset`.**

## 2. Arsenal Score weights (MLB, non-study pitchers)

Ridge regression of even-game K-BB% (context-adjusted, relative to league) on standardized odd-game components, by role. Coefficients are K-BB% per SD of each component. `cv_r2` is pitcher-grouped cross-validated R².

| cutoff | role | pooled_roles | alpha | rows | cv_r2 | coef_usage_mean | coef_best | coef_second | coef_depth |
|---|---|---|---|---|---|---|---|---|---|
| 2020 | SP | False | 1 | 127 | 0.1926 | 0.0368 | -0.0053 | -0.0064 | 0.0030 |
| 2020 | RP | True | 1 | 135 | 0.1606 | 0.0352 | -0.0054 | -0.0058 | 0.0044 |
| 2021 | SP | False | 10 | 324 | 0.2353 | 0.0295 | -0.0045 | 0.0026 | 0.0045 |
| 2021 | RP | False | 100 | 256 | 0.1080 | 0.0151 | 0.0071 | -0.0034 | 0.0024 |
| 2022 | SP | False | 10 | 524 | 0.2353 | 0.0280 | -0.0006 | -0.0021 | 0.0041 |
| 2022 | RP | False | 100 | 506 | 0.1257 | 0.0223 | 0.0058 | -0.0074 | 0.0016 |
| 2023 | SP | False | 10 | 711 | 0.2002 | 0.0257 | -0.0010 | 0.0004 | 0.0040 |
| 2023 | RP | False | 10 | 741 | 0.1426 | 0.0283 | 0.0007 | -0.0102 | 0.0037 |
| 2024 | SP | False | 10 | 872 | 0.2185 | 0.0256 | -0.0005 | -0.0024 | 0.0053 |
| 2024 | RP | False | 10 | 955 | 0.1332 | 0.0283 | 0.0022 | -0.0082 | 0.0004 |
| 2025 | SP | False | 10 | 1030 | 0.2099 | 0.0270 | -0.0000 | -0.0037 | 0.0046 |
| 2025 | RP | False | 10 | 1129 | 0.1273 | 0.0263 | 0.0024 | -0.0076 | 0.0014 |
| 2026 | SP | False | 10 | 1158 | 0.2111 | 0.0272 | -0.0006 | -0.0044 | 0.0048 |
| 2026 | RP | False | 10 | 1297 | 0.1333 | 0.0275 | 0.0028 | -0.0087 | 0.0007 |

## 3. Scores

Triple-A distribution (pre-outcome pitches; MLB pitcher-season average = 100):

| season | count | mean | std | 25% | 50% | 75% |
|---|---|---|---|---|---|---|
| 2023 | 911.0 | 95.5 | 8.4 | 89.7 | 95.5 | 101.0 |
| 2024 | 911.0 | 95.3 | 8.6 | 89.7 | 95.0 | 101.3 |
| 2025 | 931.0 | 96.1 | 8.6 | 90.4 | 96.4 | 101.9 |
| 2026 | 917.0 | 97.3 | 7.5 | 92.4 | 97.4 | 102.4 |

Triple-A 2026, top 15 (800+ pre-outcome pitches):

| name | role | n_pitches | arsenal_score | usage_mean | best | second | depth | platoon_gap |
|---|---|---|---|---|---|---|---|---|
| Carlos Lagrange | SP | 1147.0 | 118.9 | 107.4 | 114.2 | 111.8 | 3.4 | 4.5 |
| Brody Hopkins | SP | 1759.0 | 118.7 | 106.9 | 119.9 | 108.1 | 3.6 | 3.2 |
| Blake Holub | RP | 919.0 | 118.6 | 106.3 | 121.1 | 96.0 | 1.0 | 4.8 |
| Wyatt Olds | RP | 895.0 | 115.1 | 107.5 | 117.9 | 108.5 | 3.6 | -2.4 |
| Luis Perales | SP | 1586.0 | 113.2 | 104.7 | 114.1 | 112.3 | 4.0 | -0.4 |
| Carlos Duran | RP | 841.0 | 110.6 | 104.6 | 115.3 | 103.4 | 3.0 | 13.9 |
| Alexis Díaz | RP | 852.0 | 110.6 | 103.7 | 111.7 | 97.8 | 2.0 | 7.8 |
| Brandon White | SP | 1184.0 | 110.0 | 103.6 | 110.5 | 109.2 | 2.9 | 5.2 |
| Hagen Smith | SP | 1090.0 | 109.3 | 102.2 | 109.6 | 99.5 | 2.7 | -7.5 |
| Beau Burrows | RP | 1045.0 | 108.9 | 103.4 | 113.2 | 100.1 | 2.0 | 11.5 |
| Yosver Zulueta | RP | 813.0 | 108.7 | 100.8 | 118.3 | 91.4 | 1.4 | 14.6 |
| Antwone Kelly | SP | 898.0 | 108.0 | 102.5 | 110.6 | 107.9 | 2.9 | 7.2 |
| Karson Milbrandt | SP | 1174.0 | 107.8 | 103.4 | 112.3 | 110.8 | 2.0 | 3.2 |
| Angel Bastardo | RP | 922.0 | 107.7 | 105.0 | 112.5 | 109.7 | 2.4 | -4.7 |
| Trent Baker | RP | 1361.0 | 106.0 | 103.6 | 113.5 | 107.2 | 2.6 | 10.2 |

MLB 2026 sanity check, top 10 (1,500+ pitches, non-study pitchers):

| name | role | n_pitches | arsenal_score | usage_mean | best | second | depth | platoon_gap |
|---|---|---|---|---|---|---|---|---|
| Chase Burns | SP | 2569.0 | 122.3 | 109.2 | 115.5 | 109.4 | 2.6 | 3.5 |
| Max Meyer | SP | 1789.0 | 121.4 | 110.2 | 124.9 | 121.4 | 3.0 | 4.0 |
| Dylan Cease | SP | 2890.0 | 118.8 | 106.7 | 113.9 | 107.3 | 3.6 | 3.2 |
| Eury Pérez | SP | 2672.0 | 117.9 | 106.9 | 116.7 | 113.4 | 4.0 | 4.1 |
| Griffin Jax | SP | 1724.0 | 116.6 | 106.2 | 120.0 | 112.1 | 4.0 | 10.2 |
| Jacob deGrom | SP | 2735.0 | 115.3 | 105.6 | 112.8 | 105.3 | 2.6 | 6.6 |
| Roki Sasaki | SP | 2100.0 | 114.3 | 106.0 | 118.4 | 107.4 | 2.0 | -2.9 |
| Dustin May | SP | 2398.0 | 113.2 | 104.4 | 120.2 | 112.3 | 4.6 | 7.7 |
| Logan Gilbert | SP | 2957.0 | 112.6 | 105.1 | 116.0 | 115.1 | 3.6 | -0.4 |
| Chris Sale | SP | 2544.0 | 112.6 | 104.4 | 113.1 | 104.0 | 2.3 | -4.0 |

Correlation of the Arsenal Score with its components (Triple-A):

|  | arsenal_score | usage_mean | best | second | depth |
|---|---|---|---|---|---|
| arsenal_score | 1.00 | 0.96 | 0.66 | 0.26 | 0.65 |
| usage_mean | 0.96 | 1.00 | 0.67 | 0.46 | 0.64 |
| best | 0.66 | 0.67 | 1.00 | 0.44 | 0.59 |
| second | 0.26 | 0.46 | 0.44 | 1.00 | 0.45 |
| depth | 0.65 | 0.64 | 0.59 | 0.45 | 1.00 |

## 4. Stabilization (Triple-A)

Correlation between a pitcher's odd- and even-game halves when each half has N pitches. Stuff measures are partly stable because pitch mix is stable; high reliability says the measure is consistent, not that it predicts MLB results (that is the locked test).

| pitches_per_half | pitcher_seasons | arsenal_score | usage_mean | whiff_rate | kbb_pct |
|---|---|---|---|---|---|
| 100 | 2323 | 0.794 | 0.805 | 0.284 | 0.130 |
| 200 | 1662 | 0.881 | 0.893 | 0.426 | 0.214 |
| 300 | 1138 | 0.920 | 0.928 | 0.507 | 0.226 |
| 400 | 761 | 0.938 | 0.942 | 0.563 | 0.276 |
| 600 | 291 | 0.953 | 0.952 | 0.573 | 0.338 |
| 800 | 129 | 0.962 | 0.964 | 0.607 | 0.378 |
