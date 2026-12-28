# Step 6: MLB-only rehearsal

Snapshot `2026-12-05` · generated 2026-12-26

The locked test's own code, run on MLB pitchers **outside** the study: this season's stuff and results predicting K-BB% over the first 150 batters of next season (2021-25). It checks the machinery. It is not a preview of the Triple-A answer: these are mostly established MLB pitchers, and the Arsenal Score's four weights were fit on pitchers like them.

2,551 pitcher-seasons, of which 2,084 pitched in MLB again the next season (152 standing in for light-MLB pitchers).

2084 outcomes from 788 pitchers, worth about 2045 after weighting.

- **How much stuff adds to results:** 0.8% lower squared error, 95% interval [-0.3%, 2.0%].
- **Weight on stuff in the combined model:** +0.44 points of K-BB% per SD of Arsenal Score, 98% interval [+0.20, +0.69].
- **Success rule** (weight on stuff above zero at the 98% level, and a positive gain): **PASS**. Strong (gain of 6.5% or more): no.
- **Stuff alone vs results alone:** -20.1% [-26.4%, -13.8%] (positive = stuff alone predicts better).
- **Share of outcome variance explained, out of fold:** results 27.1%, stuff 12.4%, both 27.7%.

| comparison | outcomes | gain | lo95 | hi95 |
|---|---|---|---|---|
| Main (call-up weights) | 2084 | 0.008 | -0.003 | 0.020 |
| Unweighted | 2084 | 0.009 | -0.003 | 0.020 |
| Weighted by batters faced | 2084 | 0.010 | -0.003 | 0.022 |
| Season 2021 | 476 | 0.005 | -0.014 | 0.023 |
| Season 2022 | 470 | 0.006 | -0.014 | 0.026 |
| Season 2023 | 430 | 0.021 | -0.005 | 0.048 |
| Season 2024 | 378 | -0.006 | -0.029 | 0.017 |
| Season 2025 | 330 | 0.019 | -0.009 | 0.047 |
| Not light MLB | 1932 | 0.010 | -0.003 | 0.022 |
| Secondary outcome: xwOBA allowed | 2084 | 0.003 | -0.004 | 0.011 |
| Same-period split (odd games to even games) | 2319 | 0.040 | 0.023 | 0.057 |

Same-period split, weight on stuff: +0.86 points per SD, 98% interval [+0.65, +1.08].

20 other fold assignments: gain between 0.7% and 1.0% (median 0.9%).

Comparisons pointing the other way: Season 2024.

## With short stat lines, like Triple-A's

Only pitcher-seasons with 300 or fewer batters faced (1,304, median 215; the locked sample's median is about 170): gain 0.7% [-0.7%, 2.2%], weight on stuff +0.41 points per SD, 98% interval [+0.10, +0.72].

## At the locked test's size

300 random subsamples of about 385 outcomes: the middle 95% of measured gains runs from -2.3% to 3.6%. The success rule would pass 41% of them. (The rule it replaced, an interval on the gain above zero, would pass 0%.)

## Choosing the interval and the test

Simulated worlds with a known truth (real Triple-A population and call-up odds, invented MLB talent, realistic batters faced). `coverage` is how often a 95% interval contains the world's average estimate.

| world | interval | true_gain | mean_estimate | coverage | pass_rate | width |
|---|---|---|---|---|---|---|
| stuff adds nothing | A | 0.000 | -0.001 | 0.896 | 0.014 | 0.023 |
| stuff adds nothing | B | 0.000 | -0.001 | 0.992 | 0.002 | 0.042 |
| stuff adds nothing | C | 0.000 | -0.001 | 0.996 | 0.000 | 0.041 |
| stuff adds | A | 0.052 | 0.048 | 0.834 | 0.588 | 0.081 |
| stuff adds | B | 0.052 | 0.048 | 0.922 | 0.346 | 0.108 |
| stuff adds | C | 0.052 | 0.048 | 0.906 | 0.298 | 0.110 |
| stuff matters more for likely call-ups | A | 0.038 | 0.045 | 0.848 | 0.534 | 0.081 |
| stuff matters more for likely call-ups | B | 0.038 | 0.045 | 0.960 | 0.298 | 0.108 |
| stuff matters more for likely call-ups | C | 0.038 | 0.045 | 0.940 | 0.252 | 0.110 |
| clubs know more than us | A | 0.052 | 0.039 | 0.816 | 0.500 | 0.075 |
| clubs know more than us | B | 0.052 | 0.039 | 0.926 | 0.220 | 0.102 |
| clubs know more than us | C | 0.052 | 0.039 | 0.922 | 0.194 | 0.103 |
| nothing, and clubs know more | A | 0.000 | -0.001 | 0.920 | 0.026 | 0.019 |
| nothing, and clubs know more | B | 0.000 | -0.001 | 0.996 | 0.004 | 0.036 |
| nothing, and clubs know more | C | 0.000 | -0.001 | 0.998 | 0.000 | 0.036 |

Chosen by the rule in the plan: **version C**.

How often each test says stuff adds something. In the two "nothing" worlds that is a false alarm (2,000 simulated tests for the stuff-weight and Clark-West columns); elsewhere it is a correct detection.

| world | true_gain | gain interval A | gain interval B | gain interval C | stuff weight, 95% | stuff weight, 98% | stuff weight, 99% | SUCCESS RULE: weight 98%, gain > 0 | Clark-West, z > 2.33 |
|---|---|---|---|---|---|---|---|---|---|
| stuff adds nothing | 0.000 | 0.014 | 0.002 | 0.000 | 0.029 | 0.017 | 0.011 | 0.017 | 0.024 |
| stuff adds | 0.052 | 0.588 | 0.346 | 0.298 | 0.958 | 0.924 | 0.888 | 0.918 | 0.840 |
| stuff matters more for likely call-ups | 0.038 | 0.534 | 0.298 | 0.252 | 0.972 | 0.948 | 0.926 | 0.942 | 0.846 |
| clubs know more than us | 0.052 | 0.500 | 0.220 | 0.194 | 0.948 | 0.910 | 0.864 | 0.896 | 0.762 |
| nothing, and clubs know more | 0.000 | 0.026 | 0.004 | 0.000 | 0.015 | 0.006 | 0.003 | 0.005 | 0.028 |
