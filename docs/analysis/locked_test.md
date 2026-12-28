# Locked test: Triple-A 2023-25

Snapshot `2026-12-05` · generated 2026-12-27

Plan frozen at commit `22d2d92a43`. Run once.

385 outcomes from 356 pitchers, worth about 245 after weighting.

- **How much stuff adds to results:** 1.4% lower squared error, 95% interval [-1.6%, 4.5%].
- **Weight on stuff in the combined model:** +0.50 points of K-BB% per SD of Arsenal Score, 98% interval [-0.04, +1.11].
- **Success rule** (weight on stuff above zero at the 98% level, and a positive gain): **no pass**. Strong (gain of 6.5% or more): no.
- **Stuff alone vs results alone:** -4.9% [-13.4%, 3.6%] (positive = stuff alone predicts better).
- **Share of outcome variance explained, out of fold:** results 9.4%, stuff 5.0%, both 10.7%.

| comparison | outcomes | gain | lo95 | hi95 |
|---|---|---|---|---|
| Main (call-up weights) | 385 | 0.014 | -0.016 | 0.045 |
| Unweighted | 385 | 0.004 | -0.023 | 0.031 |
| Weighted by batters faced | 385 | 0.004 | -0.022 | 0.030 |
| Boosted-tree call-up weights | 385 | 0.014 | -0.016 | 0.044 |
| Season 2023 | 127 | 0.024 | -0.028 | 0.076 |
| Season 2024 | 135 | 0.024 | -0.013 | 0.060 |
| Season 2025 | 123 | -0.016 | -0.061 | 0.029 |
| Not light MLB | 302 | 0.013 | -0.019 | 0.045 |
| Secondary outcome: xwOBA allowed | 385 | 0.007 | -0.012 | 0.025 |
| Same-period split (odd games to even games) | 932 | 0.024 | 0.002 | 0.046 |

Same-period split, weight on stuff: +0.67 points per SD, 98% interval [+0.34, +1.02].

20 other fold assignments: gain between -0.6% and 2.4% (median 1.4%).

Comparisons pointing the other way: Season 2025.
