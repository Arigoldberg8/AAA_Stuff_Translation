# Step 4: results-only baseline

Snapshot `2026-12-05` · generated 2026-12-26

What stuff has to beat: a pitcher's Triple-A stat line, put on the same footing as the stuff grades (parks and context removed, as-of dates applied, small samples shrunk). No study pitcher's MLB results were read, and Triple-A stuff was not compared with Triple-A results.

## 1. Which Triple-A games used full ABS

Read from the calls: takes within 3 inches of the side edges match the rulebook zone about 99% of the time under full ABS and about 80% of the time with an umpire. Midweek games used full ABS; weekend games had umpires with challenges, until late June 2024.

| period | league | days | games | full_abs | edge_calls_matching_zone |
|---|---|---|---|---|---|
| 2023 before Apr 25 | IL | Fri-Sun | 117 | 0.00 | 0.73 |
| 2023 before Apr 25 | IL | Mon-Thu | 84 | 0.00 | 0.74 |
| 2023 before Apr 25 | PCL | Fri-Sun | 60 | 0.25 | 0.81 |
| 2023 before Apr 25 | PCL | Mon-Thu | 43 | 1.00 | 0.98 |
| 2023 from Apr 25 | IL | Fri-Sun | 656 | 0.02 | 0.84 |
| 2023 from Apr 25 | IL | Mon-Thu | 620 | 0.98 | 0.99 |
| 2023 from Apr 25 | PCL | Fri-Sun | 330 | 0.02 | 0.83 |
| 2023 from Apr 25 | PCL | Mon-Thu | 314 | 0.98 | 1.00 |
| 2024 before Jun 25 | IL | Fri-Sun | 392 | 0.00 | 0.83 |
| 2024 before Jun 25 | IL | Mon-Thu | 350 | 1.00 | 1.00 |
| 2024 before Jun 25 | PCL | Fri-Sun | 195 | 0.00 | 0.83 |
| 2024 before Jun 25 | PCL | Mon-Thu | 179 | 1.00 | 1.00 |
| 2024 from Jun 25 | IL | Fri-Sun | 382 | 0.00 | 0.83 |
| 2024 from Jun 25 | IL | Mon-Thu | 361 | 0.00 | 0.84 |
| 2024 from Jun 25 | PCL | Fri-Sun | 191 | 0.00 | 0.85 |
| 2024 from Jun 25 | PCL | Mon-Thu | 182 | 0.00 | 0.85 |
| 2025 | IL | Fri-Sun | 778 | 0.00 | 0.84 |
| 2025 | IL | Mon-Thu | 706 | 0.00 | 0.84 |
| 2025 | PCL | Fri-Sun | 387 | 0.00 | 0.84 |
| 2025 | PCL | Mon-Thu | 360 | 0.00 | 0.84 |
| 2026 | IL | Fri-Sun | 779 | 0.00 | 0.85 |
| 2026 | IL | Mon-Thu | 698 | 0.00 | 0.85 |
| 2026 | PCL | Fri-Sun | 390 | 0.00 | 0.85 |
| 2026 | PCL | Mon-Thu | 355 | 0.00 | 0.85 |

## 2. How much sample each rate needs

`k` is the sample at which half of a pitcher's adjusted rate is signal. A rate is shrunk by n / (n + k). SDs are the true spread among pitchers and among parks, after removing noise.

| rate | k unit | Triple-A k | Triple-A pitcher SD | Triple-A park SD | MLB k | MLB pitcher SD | MLB park SD |
|---|---|---|---|---|---|---|---|
| K% | PA | 85 | 0.0445 | 0.0136 | 77 | 0.0470 | 0.0110 |
| BB% | PA | 94 | 0.0321 | 0.0028 | 166 | 0.0211 | 0.0018 |
| HR per ball in play | balls in play | 518 | 0.0092 | 0.0085 | 482 | 0.0094 | 0.0054 |
| xwOBA on contact | balls in play | 590 | 0.0143 | 0.0061 | 641 | 0.0149 | 0.0043 |
| xwOBA per PA | PA | 238 | 0.0225 | 0.0069 | 224 | 0.0246 | 0.0066 |
| whiff per swing | swings | 93 | 0.0425 | 0.0125 | 87 | 0.0431 | 0.0087 |
| CSW per pitch | pitches | 357 | 0.0222 | 0.0070 | 359 | 0.0219 | 0.0051 |
| zone rate | pitches | 333 | 0.0262 | 0.0033 | 277 | 0.0285 | 0.0025 |
| edge rate | pitches | 904 | 0.0161 | 0.0015 | 1087 | 0.0148 | 0.0012 |

## 3. Park effects

Estimated only by comparing the same pitchers and batters across parks, using all seasons through 2026, then shrunk. Percent of the league rate.

**MLB**

| rate | highest | lowest |
|---|---|---|
| K% | T-Mobile Park +12%, Tropicana Field +8%, Daikin Park +7%, Angel Stadium +5% | Coors Field -10%, Kauffman Stadium -9%, PNC Park -7%, Busch Stadium -7% |
| BB% | Great American Ball Park +3%, American Family Field +2%, Citi Field +2%, Petco Park +2% | Coors Field -2%, Oriole Park at Camden Yards -2%, Oracle Park -2%, Nationals Park -1% |
| HR per ball in play | Great American Ball Park +25%, UNIQLO Field at Dodger Stadium +21%, Sutter Health Park +14%, Yankee Stadium +14% | Oracle Park -17%, Chase Field -16%, Kauffman Stadium -16%, PNC Park -15% |
| whiff per swing | T-Mobile Park +8%, Angel Stadium +7%, Daikin Park +6%, Tropicana Field +5% | Kauffman Stadium -7%, Busch Stadium -6%, PNC Park -6%, Nationals Park -5% |

**Triple-A**

| rate | highest | lowest |
|---|---|---|
| K% | Durham Bulls Athletic Park +13%, Fifth Third Field +13%, Vystar Ballpark +8%, Sutter Health Park +6% | Greater Nevada Field -12%, Southwest University Park -8%, Isotopes Park -8%, AutoZone Park -5% |
| BB% | Coca-Cola Park +3%, Chickasaw Bricktown Ballpark +3%, Sahlen Field +3%, Cheney Stadium +3% | Truist Field -2%, Isotopes Park -2%, Harbor Park -2%, The Ballpark at America First Square -2% |
| HR per ball in play | Las Vegas Ballpark +36%, Truist Field +34%, CHS Field +28%, Cheney Stadium +22% | Fifth Third Field -32%, First Horizon Park -24%, Harbor Park -23%, Sahlen Field -23% |
| whiff per swing | Durham Bulls Athletic Park +14%, Fifth Third Field +11%, Victory Field +7%, Huntington Park +4% | Greater Nevada Field -10%, Gwinnett Field -8%, Chickasaw Bricktown Ballpark -7%, AutoZone Park -6% |

Stability: correlation between a park's unshrunk effect in one season and the next, each season estimated alone. Low values mean the effect is small relative to one season's noise, which is why effects are pooled and shrunk.

| rate | MLB year-to-year r | Triple-A year-to-year r |
|---|---|---|
| K% | 0.59 | 0.56 |
| BB% | 0.25 | 0.43 |
| HR per ball in play | 0.43 | 0.68 |
| xwOBA on contact | 0.22 | 0.28 |
| xwOBA per PA | 0.51 | 0.47 |
| whiff per swing | 0.60 | 0.82 |
| CSW per pitch | 0.55 | 0.73 |
| zone rate | 0.23 | 0.46 |
| edge rate | -0.03 | 0.17 |

## 4. Does adjusting help?

Non-study MLB pitchers: this year's K-BB% against next year's **raw** K-BB% (150+ PA next year), both relative to the league. Error is root mean squared error (lower is better).

| this year's sample | pitcher-seasons | error, raw | error, adjusted | error, adjusted + shrunk | r, raw | r, adjusted | r, adjusted + shrunk |
|---|---|---|---|---|---|---|---|
| 150+ PA | 1344 | 0.0492 | 0.0489 | 0.0443 | 0.6081 | 0.6076 | 0.6227 |
| 150+ PA, changed teams | 419 | 0.0506 | 0.0501 | 0.0454 | 0.5740 | 0.5824 | 0.5983 |
| 50-149 PA | 217 | 0.0843 | 0.0833 | 0.0613 | 0.2440 | 0.2293 | 0.2639 |

## 5. The baseline table

| split | group | rows | median_PA | median_age | starters |
|---|---|---|---|---|---|
| forward | light_mlb | 19 | 128 | 26.36 | 0.53 |
| forward | pre_debut | 88 | 163 | 25.82 | 0.49 |
| lock | light_mlb | 83 | 139 | 26.72 | 0.39 |
| lock | pre_debut | 302 | 174 | 25.51 | 0.48 |

Model features: `age`, `is_sp`, `is_light_mlb`, `k_eb`, `bb_eb`, `whiff_eb`, `csw_eb`, `zone_eb`, `edge_eb`; plus prior MLB K%, BB% and batters faced for light-MLB pitchers (built inside the locked test). The secondary outcome adds `hr_bip_eb`, `xwobacon_eb`, `xwoba_eb`.

Best 2026 Triple-A stat lines, pre-debut and light-MLB pitchers with 800+ as-of pitches (`kbb_adj` and `kbb_eb` are relative to the Triple-A average):

| name | role | age | PA | k_raw | bb_raw | kbb_raw | kbb_adj | kbb_eb |
|---|---|---|---|---|---|---|---|---|
| Pat Gallagher | RP | 26.001 | 226 | 0.314 | 0.084 | 0.230 | 0.117 | 0.084 |
| Ty Johnson | RP | 24.764 | 241 | 0.340 | 0.095 | 0.245 | 0.111 | 0.082 |
| Zach Franklin | RP | 27.677 | 247 | 0.304 | 0.081 | 0.223 | 0.094 | 0.070 |
| Houston Roth | RP | 28.312 | 242 | 0.289 | 0.095 | 0.194 | 0.093 | 0.068 |
| Hancel Rincon | RP | 24.175 | 297 | 0.296 | 0.101 | 0.195 | 0.083 | 0.064 |
| Nick Garcia | RP | 27.198 | 233 | 0.283 | 0.099 | 0.185 | 0.083 | 0.061 |
| Wyatt Olds | RP | 26.905 | 226 | 0.323 | 0.124 | 0.199 | 0.083 | 0.061 |
| Blake Holub | RP | 27.688 | 234 | 0.282 | 0.085 | 0.197 | 0.079 | 0.058 |
| Carlos Duran | RP | 24.920 | 206 | 0.311 | 0.131 | 0.180 | 0.078 | 0.056 |
| Josh Hendrickson | SP | 28.783 | 483 | 0.219 | 0.056 | 0.164 | 0.065 | 0.055 |
| Owen Murphy | SP | 22.760 | 241 | 0.270 | 0.083 | 0.187 | 0.073 | 0.054 |
| Tyson Hardin | SP | 24.613 | 376 | 0.255 | 0.066 | 0.189 | 0.066 | 0.053 |
| Spencer Giesting | RP | 24.997 | 233 | 0.279 | 0.116 | 0.163 | 0.072 | 0.052 |
| Carlos Lagrange | SP | 23.102 | 284 | 0.296 | 0.116 | 0.180 | 0.068 | 0.052 |
| Jackson Kent | SP | 23.387 | 267 | 0.251 | 0.079 | 0.172 | 0.066 | 0.049 |

## 6. Success rule

Simulated locked tests (385 outcomes with their real numbers of MLB batters faced, cross-fit models). `true_gain` is the real reduction in squared error from adding stuff to results. The plan's rule is `pass_interval`; the earlier rule was `pass_interval_and_strong` (also at least 6.5%). The weighted columns assume call-up weights cost 25% of the sample.

| true_gain | mean_measured_gain | pass_interval | pass_interval_and_strong | pass_interval_weighted | pass_interval_and_strong_weighted |
|---|---|---|---|---|---|
| 0.026 | 0.024 | 0.223 | 0.024 | 0.131 | 0.037 |
| 0.035 | 0.033 | 0.379 | 0.065 | 0.234 | 0.087 |
| 0.047 | 0.042 | 0.515 | 0.160 | 0.381 | 0.190 |
| 0.060 | 0.056 | 0.745 | 0.333 | 0.551 | 0.336 |
| 0.075 | 0.071 | 0.877 | 0.553 | 0.730 | 0.520 |
| 0.092 | 0.090 | 0.968 | 0.800 | 0.874 | 0.735 |
| 0.112 | 0.112 | 0.993 | 0.936 | 0.952 | 0.900 |

## 7. Arsenal Score update

The Arsenal Score's K-BB% target is now context-adjusted, roles are as-of, and study pitchers are out of the pitch-type averages.

| cutoff | role | rows | alpha | cv_r2 |
|---|---|---|---|---|
| 2020 | SP | 127 | 1 | 0.193 |
| 2020 | RP | 135 | 1 | 0.161 |
| 2021 | SP | 324 | 10 | 0.235 |
| 2021 | RP | 256 | 100 | 0.108 |
| 2022 | SP | 524 | 10 | 0.235 |
| 2022 | RP | 506 | 100 | 0.126 |
| 2023 | SP | 711 | 10 | 0.200 |
| 2023 | RP | 741 | 10 | 0.143 |
| 2024 | SP | 872 | 10 | 0.219 |
| 2024 | RP | 955 | 10 | 0.133 |
| 2025 | SP | 1030 | 10 | 0.210 |
| 2025 | RP | 1129 | 10 | 0.127 |
| 2026 | SP | 1158 | 10 | 0.211 |
| 2026 | RP | 1297 | 10 | 0.133 |

## 8. Leakage checks

- [x] No Triple-A plate appearance on or after a pitcher's as-of date is in the table
- [x] No study pitcher is in the MLB baseline table
- [x] Every study row has a baseline row (492 of 492)
- [x] No missing model features in study rows
- [x] Prior MLB stats of study pitchers not computed (locked)
- [x] No park has an effect before its first season in the data
