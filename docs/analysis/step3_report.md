# Step 3: offset decision, Arsenal Score, stabilization

Snapshot `2026-12-05` · generated 2026-12-08

## 1. Offset decision

Rule (pre-registered): offset if cross-fitted MSE(offset) < MSE(raw), else raw. Cells: 2,658 pitcher-month-pitch types from 527 non-study pitchers who threw at both levels. Values compare each cell's MLB Stuff+ to its Triple-A Stuff+ (MLB minus Triple-A), cross-fitted by fold.

| version | bias | mse | corr |
|---|---|---|---|
| aaa_raw | 1.936 | 25.327 | 0.914 |
| aaa_offset | 0.049 | 19.296 | 0.913 |

MSE(raw) − MSE(offset) = 6.03, pitcher-bootstrap 95% interval [4.56, 7.62]. **Decision: `offset`.**

## 2. Arsenal Score weights (MLB, non-study pitchers)

Ridge regression of even-game K-BB% (minus league) on standardized odd-game components, by role. Coefficients are K-BB% per SD of each component. `cv_r2` is pitcher-grouped cross-validated R².

| cutoff | role | pooled_roles | alpha | rows | cv_r2 | coef_usage_mean | coef_best | coef_second | coef_depth |
|---|---|---|---|---|---|---|---|---|---|
| 2020 | SP | False | 1 | 127 | 0.1982 | 0.0386 | -0.0025 | -0.0075 | 0.0012 |
| 2020 | RP | True | 1 | 135 | 0.1719 | 0.0369 | -0.0026 | -0.0070 | 0.0027 |
| 2021 | SP | False | 10 | 324 | 0.2454 | 0.0306 | -0.0035 | 0.0022 | 0.0036 |
| 2021 | RP | False | 10 | 256 | 0.1108 | 0.0255 | 0.0051 | -0.0066 | -0.0011 |
| 2022 | SP | False | 1 | 524 | 0.2377 | 0.0306 | -0.0006 | -0.0029 | 0.0029 |
| 2022 | RP | False | 10 | 506 | 0.1313 | 0.0332 | 0.0021 | -0.0122 | -0.0002 |
| 2023 | SP | False | 10 | 711 | 0.2031 | 0.0270 | -0.0012 | 0.0003 | 0.0034 |
| 2023 | RP | False | 10 | 741 | 0.1483 | 0.0300 | 0.0003 | -0.0111 | 0.0035 |
| 2024 | SP | False | 10 | 872 | 0.2233 | 0.0266 | -0.0011 | -0.0024 | 0.0057 |
| 2024 | RP | False | 10 | 955 | 0.1383 | 0.0299 | 0.0016 | -0.0088 | 0.0002 |
| 2025 | SP | False | 10 | 1030 | 0.2159 | 0.0284 | -0.0008 | -0.0040 | 0.0050 |
| 2025 | RP | False | 10 | 1129 | 0.1302 | 0.0277 | 0.0018 | -0.0081 | 0.0012 |
| 2026 | SP | False | 10 | 1158 | 0.2181 | 0.0286 | -0.0012 | -0.0047 | 0.0051 |
| 2026 | RP | False | 10 | 1297 | 0.1364 | 0.0287 | 0.0023 | -0.0093 | 0.0006 |

## 3. Scores

Triple-A distribution (pre-outcome pitches; MLB pitcher-season average = 100):

| season | count | mean | std | 25% | 50% | 75% |
|---|---|---|---|---|---|---|
| 2023 | 911.0 | 95.7 | 8.4 | 90.0 | 95.9 | 101.1 |
| 2024 | 911.0 | 95.5 | 8.7 | 89.8 | 95.4 | 101.5 |
| 2025 | 931.0 | 96.4 | 8.6 | 90.7 | 96.7 | 102.2 |
| 2026 | 917.0 | 97.6 | 7.5 | 92.7 | 97.5 | 102.6 |

Triple-A 2026, top 15 (800+ pre-outcome pitches):

| name | role | n_pitches | arsenal_score | usage_mean | best | second | depth | platoon_gap |
|---|---|---|---|---|---|---|---|---|
| Blake Holub | RP | 919.0 | 118.7 | 106.3 | 121.1 | 96.0 | 1.0 | 4.8 |
| Carlos Lagrange | SP | 1147.0 | 118.2 | 107.4 | 114.2 | 111.8 | 3.4 | 4.6 |
| Brody Hopkins | SP | 1759.0 | 117.7 | 106.9 | 119.9 | 108.1 | 3.6 | 3.2 |
| Wyatt Olds | RP | 895.0 | 115.1 | 107.5 | 117.9 | 108.5 | 3.6 | -2.2 |
| Luis Perales | SP | 1586.0 | 112.5 | 104.7 | 114.1 | 112.3 | 4.0 | -0.3 |
| Alexis Díaz | RP | 852.0 | 111.1 | 103.7 | 111.7 | 97.8 | 2.0 | 7.6 |
| Carlos Duran | RP | 841.0 | 110.8 | 104.6 | 115.3 | 103.4 | 3.0 | 13.8 |
| Brandon White | SP | 1184.0 | 109.5 | 103.6 | 110.5 | 109.2 | 2.9 | 5.2 |
| Beau Burrows | RP | 1045.0 | 109.3 | 103.4 | 113.2 | 100.1 | 2.0 | 11.4 |
| Yosver Zulueta | RP | 813.0 | 108.9 | 100.8 | 118.3 | 91.4 | 1.4 | 14.3 |
| Hagen Smith | SP | 1090.0 | 108.8 | 102.2 | 109.6 | 99.5 | 2.7 | -7.4 |
| Angel Bastardo | RP | 922.0 | 108.0 | 105.0 | 112.5 | 109.7 | 2.4 | -4.8 |
| Antwone Kelly | SP | 898.0 | 107.5 | 102.5 | 110.6 | 107.9 | 2.9 | 7.2 |
| Karson Milbrandt | SP | 1174.0 | 107.1 | 103.4 | 112.3 | 110.8 | 2.0 | 2.9 |
| Trent Baker | RP | 1361.0 | 106.2 | 103.6 | 113.5 | 107.2 | 2.6 | 10.1 |

MLB 2026 sanity check, top 10 (1,500+ pitches, non-study pitchers):

| name | role | n_pitches | arsenal_score | usage_mean | best | second | depth | platoon_gap |
|---|---|---|---|---|---|---|---|---|
| Chase Burns | SP | 2569.0 | 121.6 | 109.2 | 115.5 | 109.4 | 2.6 | 3.5 |
| Max Meyer | SP | 1789.0 | 120.1 | 110.2 | 124.9 | 121.4 | 3.0 | 3.8 |
| Dylan Cease | SP | 2890.0 | 118.2 | 106.7 | 113.9 | 107.3 | 3.6 | 3.2 |
| Eury Pérez | SP | 2672.0 | 117.1 | 106.9 | 116.7 | 113.4 | 4.0 | 3.6 |
| Griffin Jax | SP | 1724.0 | 115.6 | 106.2 | 120.0 | 112.1 | 4.0 | 10.1 |
| Jacob deGrom | SP | 2735.0 | 114.7 | 105.6 | 112.8 | 105.3 | 2.6 | 6.5 |
| Roki Sasaki | SP | 2100.0 | 113.4 | 106.0 | 118.4 | 107.4 | 2.0 | -3.0 |
| Dustin May | SP | 2398.0 | 112.2 | 104.4 | 120.2 | 112.3 | 4.6 | 7.6 |
| Chris Sale | SP | 2544.0 | 112.0 | 104.4 | 113.1 | 104.0 | 2.3 | -3.9 |
| Logan Gilbert | SP | 2957.0 | 111.8 | 105.1 | 116.0 | 115.1 | 3.6 | -0.6 |

Correlation of the Arsenal Score with its components (Triple-A):

|  | arsenal_score | usage_mean | best | second | depth |
|---|---|---|---|---|---|
| arsenal_score | 1.00 | 0.96 | 0.64 | 0.23 | 0.63 |
| usage_mean | 0.96 | 1.00 | 0.67 | 0.46 | 0.64 |
| best | 0.64 | 0.67 | 1.00 | 0.44 | 0.59 |
| second | 0.23 | 0.46 | 0.44 | 1.00 | 0.45 |
| depth | 0.63 | 0.64 | 0.59 | 0.45 | 1.00 |

## 4. Stabilization (Triple-A)

Correlation between a pitcher's odd- and even-game halves when each half has N pitches. Stuff measures are partly stable because pitch mix is stable; high reliability says the measure is consistent, not that it predicts MLB results (that is the locked test).

| pitches_per_half | pitcher_seasons | arsenal_score | usage_mean | whiff_rate | kbb_pct |
|---|---|---|---|---|---|
| 100 | 2323 | 0.796 | 0.805 | 0.284 | 0.130 |
| 200 | 1662 | 0.882 | 0.893 | 0.426 | 0.214 |
| 300 | 1138 | 0.920 | 0.928 | 0.507 | 0.226 |
| 400 | 761 | 0.938 | 0.942 | 0.563 | 0.276 |
| 600 | 291 | 0.952 | 0.952 | 0.573 | 0.338 |
| 800 | 129 | 0.961 | 0.964 | 0.607 | 0.378 |
