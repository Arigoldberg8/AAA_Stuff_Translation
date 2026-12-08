# Step 2b: stuff model

Snapshot `2026-12-05` · generated 2026-12-07

Trained on MLB pitches only, with study-sample pitchers left out. Grades for season t come from models trained on MLB seasons through t, and every MLB grade is out of fold (by pitcher). Stuff+: 100 = average MLB pitcher-pitch type that season, 10 = one SD, higher = better for the pitcher.

## 1. Out-of-fold fit on each cutoff season (MLB)

AUC for whiff and foul, log-loss improvement over a constant rate, and R² for xwOBA on contact. Pitch-level outcomes are mostly noise, so modest numbers are expected; what matters is how well grades hold up when averaged over many pitches (section 4).

| cutoff | family | whiff_auc | whiff_ll_gain | foul_auc | foul_ll_gain | xw_r2 |
|---|---|---|---|---|---|---|
| 2020 | breaking | 0.596 | 0.019 | 0.542 | 0.003 | -0.001 |
| 2020 | cutter | 0.556 | 0.003 | 0.524 | 0.001 | -0.002 |
| 2020 | fastball | 0.610 | 0.025 | 0.577 | 0.013 | 0.002 |
| 2020 | offspeed | 0.564 | 0.008 | 0.565 | 0.009 | -0.001 |
| 2021 | breaking | 0.587 | 0.015 | 0.555 | 0.006 | 0.001 |
| 2021 | cutter | 0.584 | 0.015 | 0.555 | 0.006 | -0.001 |
| 2021 | fastball | 0.617 | 0.027 | 0.592 | 0.018 | 0.006 |
| 2021 | offspeed | 0.571 | 0.009 | 0.562 | 0.010 | -0.000 |
| 2022 | breaking | 0.589 | 0.016 | 0.555 | 0.007 | 0.002 |
| 2022 | cutter | 0.583 | 0.013 | 0.557 | 0.007 | -0.002 |
| 2022 | fastball | 0.626 | 0.032 | 0.591 | 0.019 | 0.007 |
| 2022 | offspeed | 0.578 | 0.012 | 0.567 | 0.012 | 0.003 |
| 2023 | breaking | 0.587 | 0.015 | 0.550 | 0.005 | 0.002 |
| 2023 | cutter | 0.580 | 0.012 | 0.549 | 0.005 | 0.001 |
| 2023 | fastball | 0.639 | 0.038 | 0.597 | 0.021 | 0.008 |
| 2023 | offspeed | 0.574 | 0.012 | 0.565 | 0.011 | 0.001 |
| 2024 | breaking | 0.587 | 0.014 | 0.555 | 0.007 | 0.003 |
| 2024 | cutter | 0.582 | 0.012 | 0.552 | 0.006 | -0.003 |
| 2024 | fastball | 0.643 | 0.040 | 0.597 | 0.021 | 0.005 |
| 2024 | offspeed | 0.571 | 0.010 | 0.564 | 0.010 | 0.002 |
| 2025 | breaking | 0.593 | 0.017 | 0.558 | 0.007 | 0.004 |
| 2025 | cutter | 0.561 | 0.005 | 0.550 | 0.006 | 0.003 |
| 2025 | fastball | 0.636 | 0.035 | 0.596 | 0.021 | 0.006 |
| 2025 | offspeed | 0.574 | 0.011 | 0.566 | 0.010 | -0.000 |
| 2026 | breaking | 0.594 | 0.014 | 0.555 | 0.006 | 0.004 |
| 2026 | cutter | 0.592 | 0.016 | 0.555 | 0.007 | -0.000 |
| 2026 | fastball | 0.645 | 0.041 | 0.598 | 0.021 | 0.004 |
| 2026 | offspeed | 0.569 | 0.009 | 0.556 | 0.008 | 0.002 |

## 2. Run values used to combine the three predictions (batting-team runs per swing)

| cutoff | k_whiff | k_foul | k_bip_intercept | bip_slope |
|---|---|---|---|---|
| 2020 | -0.1259 | -0.0428 | -0.2734 | 0.8760 |
| 2021 | -0.1219 | -0.0415 | -0.2706 | 0.8774 |
| 2022 | -0.1182 | -0.0403 | -0.2636 | 0.8614 |
| 2023 | -0.1188 | -0.0406 | -0.2650 | 0.8640 |
| 2024 | -0.1179 | -0.0403 | -0.2640 | 0.8594 |
| 2025 | -0.1177 | -0.0402 | -0.2635 | 0.8585 |
| 2026 | -0.1175 | -0.0402 | -0.2617 | 0.8547 |

## 3. MLB 2026: Stuff+ by pitch type, and the top pitches (300+ thrown)

| pitch_type_clean | mean | std | size |
|---|---|---|---|
| CH | 107.4 | 7.5 | 57023 |
| CU | 106.4 | 8.6 | 36618 |
| FC | 97.4 | 6.0 | 37243 |
| FF | 92.3 | 11.4 | 140188 |
| FO | 113.9 | 5.3 | 449 |
| FS | 108.8 | 7.4 | 17696 |
| SI | 88.8 | 11.5 | 85790 |
| SL | 108.6 | 7.8 | 64396 |
| ST | 109.9 | 8.3 | 38605 |
| SV | 105.7 | 7.8 | 2153 |

| name | pitch_type_clean | stuff_plus | pitches |
|---|---|---|---|
| Trevor Megill | CU | 128.0 | 305 |
| Grant Taylor | CU | 126.4 | 361 |
| Max Meyer | ST | 124.9 | 533 |
| Mason Miller | SL | 121.9 | 564 |
| Max Meyer | SL | 121.8 | 470 |
| Louis Varland | CU | 120.7 | 375 |
| Dustin May | ST | 120.4 | 425 |
| Drew Anderson | CH | 120.2 | 550 |
| Eury Pérez | ST | 119.7 | 351 |
| Griffin Jax | ST | 119.4 | 432 |
| George Kirby | ST | 119.0 | 780 |
| Adrian Morejon | CH | 119.0 | 302 |
| Roki Sasaki | FS | 118.4 | 618 |
| George Soriano | SL | 118.3 | 370 |
| Abner Uribe | SL | 117.9 | 345 |

## 4. Year-to-year stability (MLB pitcher-pitch types, 100+ pitches both seasons)

| seasons | pitcher_pitch_types | correlation |
|---|---|---|
| 2020->2021 | 782 | 0.905 |
| 2021->2022 | 1128 | 0.921 |
| 2022->2023 | 1143 | 0.929 |
| 2023->2024 | 1077 | 0.934 |
| 2024->2025 | 991 | 0.939 |
| 2025->2026 | 931 | 0.942 |

## 5. Triple-A grades (pitch level)

`raw` = park-neutral Triple-A traits as measured; `offset` = with MLB-minus-Triple-A level offsets added. Which one the study uses is decided from the same-period Triple-A split.

| season | version | pitches | mean | sd | share_pre_outcome |
|---|---|---|---|---|---|
| 2023 | offset | 650603 | 96.65 | 13.44 | 0.75 |
| 2023 | raw | 650603 | 95.03 | 13.75 | 0.75 |
| 2024 | offset | 636307 | 96.72 | 13.59 | 0.75 |
| 2024 | raw | 636307 | 95.09 | 14.03 | 0.75 |
| 2025 | offset | 627430 | 97.28 | 13.82 | 0.74 |
| 2025 | raw | 627430 | 95.56 | 14.29 | 0.74 |
| 2026 | offset | 628911 | 97.98 | 12.37 | 0.74 |
| 2026 | raw | 628911 | 96.34 | 12.83 | 0.74 |
