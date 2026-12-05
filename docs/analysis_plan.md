# Analysis Plan

**Status: DRAFT.** Items marked **TO DECIDE** must be filled in before this file is tagged `plan-frozen`. Nothing touches the 2025 Triple-A cohort until then.

## 1. Question

**Primary:** After adjusting for parks and strike-zone rules, and correcting for who gets called up, does Triple-A stuff predict MLB performance better than Triple-A results, or add to them?

**Secondary:**
1. How many pitches does a stuff grade need to stabilize, compared with results-based metrics?
2. Do teams promote on stuff or on results?
3. What kinds of Triple-A stuff fail to translate? (v2)
4. Which current Triple-A arms are misread by their stat lines?

## 2. Population and cohorts

- **Unit:** pitcher-season in Triple-A.
- **Population:** pre-debut pitchers with at least **TO DECIDE** Triple-A pitches in the season. Exclude MLB rehab assignments and position players pitching.
- **Scope option (TO DECIDE):** pre-debut only, or also pitchers with fewer than ~30 MLB innings (prior MLB time then becomes a feature).
- **Development cohorts:** Triple-A 2023, 2024.
- **Locked test 1:** Triple-A 2025. Opened once, at the end of v1.
- **Locked test 2 (forward):** Triple-A 2026. List committed before 2027 Opening Day, graded after the 2027 season.

## 3. Data

- Baseball Savant pitch-level Statcast: MLB 2020–2026, Triple-A 2023–2026.
- MLB Stats API: transactions, player info, game feeds.
- All raw pulls saved as dated snapshots. No re-pulls mid-project.

**Audits before modeling:**
- Column audit: confirm Triple-A files have the fields used below (arm angle, spin axis, release, `vx0/vy0/vz0/ax/ay/az`, etc.).
- Tracking completeness by park and season.
- Level calibration: compare traits for pitchers who threw the same pitch type at both levels within a few weeks; correct any systematic offset.
- Pitch labels: reclassify pitches with one method applied identically at both levels.
- ID check: player IDs match across MLB and Triple-A.

## 4. Adjustments

- **Park-neutral traits:** per pitch type, mixed model: trait ~ (1 | pitcher × pitch type × season) + park fixed effect + month. Applied to MLB and Triple-A. Fit without MLB outcomes.
- **Park factors for results:** PA outcome ~ batter FE + pitcher FE + park FE + season, multi-year, shrunk. Separate for K, BB, HR, contact quality.
- **Season-relative outcomes:** every outcome expressed relative to that season's league average.
- **Strike-zone flag** (full ABS / challenge / human), confirmed game by game. Used in command work only.

## 5. Stuff model

- **Training data:** MLB only.
- **Targets:** whiff per swing; damage on contact (xwOBAcon). Combined with count-based run values. No called-strike targets.
- **Features:** velocity, induced vertical break, horizontal break (mirrored to arm-side/glove-side), spin, spin axis deviation (observed vs movement-inferred), extension, release height/side, arm angle, location-adjusted vertical approach angle, differences from primary fastball, batter same/opposite hand.
- **Model:** XGBoost, separate for fastballs, breaking balls, offspeed.
- **Time ordering:** Triple-A season *t* is graded by a model trained only on MLB data through season *t*.

## 6. Arsenal Score

- **Grades by side:** every pitch graded as if thrown to a RHH and to a LHH; weighted by usage against each side (usage shrunk toward overall mix for small samples).
- **Components (per side):** usage-weighted mean grade; best pitch; second-best pitch; depth = number of pitches graded above average with usage of at least **TO DECIDE (proposed: 8%)**.
- **Weights:** ridge regression on standardized components, fit on MLB pitcher-seasons. Components from odd-numbered games, target = season-relative, park-adjusted K-BB% in even-numbered games. Fit separately for starters and relievers. Same folds and time ordering as the stuff model.
- **Scale:** 100 = average.
- **Overall score:** vs-RHH and vs-LHH scores weighted by MLB exposure share for the pitcher's handedness.
- **Also reported:** platoon gap; weaker-side score.
- **Shrinkage:** empirical Bayes toward the Triple-A average, based on pitch count.

## 7. Command (v1 proxies)

Zone rate, edge rate, walk rate. Full command model deferred to v2.

## 8. Outcomes

| Outcome | Sample | Notes |
|---|---|---|
| Same-period split: Triple-A odd-game stuff → even-game results | All Triple-A pitchers | Selection-free. Cleanest test |
| First half → second half Triple-A | Pitchers still in Triple-A | Weighted for remaining in Triple-A |
| Debut (monthly-snapshot hazard model) | All | v1: simple version; v2: full hazard model |
| MLB K-BB% over first 150 BF, season-relative, park-adjusted | Debuted | **Primary** |
| MLB xwOBA allowed, first 150 BF | Debuted | Secondary |
| Stuck: active-roster days in first 162 team games after debut (IL days excluded) | Debut cohorts with full follow-up | v2. Flag September debuts |

## 9. Selection correction

- Call-up model uses only information available before the call-up: Triple-A stuff, results, age, role, organization, parent-club record. Predicted out-of-fold.
- **Main approach:** shrink each pitcher's MLB window stats toward the season's rookie average, then equal weight per pitcher × inverse probability weight.
- **Sensitivity:** precision weights (by BF); unweighted.
- IPW trimmed at the **TO DECIDE (proposed: 99th)** percentile; check overlap between debuted and non-debuted.
- Heckman two-step (parent-club pitcher injuries as excluded variable): appendix only.
- **Never:** set weights based on MLB results.

## 10. Validation and success criteria

- **Comparison:** stuff only vs results only vs both. The results-only baseline gets the same park adjustments, shrinkage and as-of dates, and includes K%, BB%, whiff%, CSW%, age, role.
- **Primary success criterion:** combined model reduces out-of-sample error on the primary outcome vs results-only by at least **TO DECIDE** and the pitcher-bootstrap 95% CI on the improvement excludes zero.
- **Robustness:** direction must agree across weighted/unweighted, the same-period split, and each development cohort. Disagreement is reported as fragility.
- **Secondary checks:** MLB stuff grades vs FanGraphs Stuff+; stabilization (Arsenal Score vs K-BB%); stuck model AUC/Brier (v2).
- **Power check:** before freezing, estimate detectable improvement given 2025 cohort size.

## 11. Leakage rules

1. One pitcher-level fold assignment, saved to file, used by every model.
2. Time-ordered training (Section 5).
3. Triple-A features use only pitches thrown before the as-of date (debut date for debuted pitchers; snapshot date in the hazard model).
4. No post-call-up variables (MLB role, MLB pitch mix, MLB velocity) as controls in the primary test.
5. Hyperparameters tuned inside training folds only.
6. Adjustment models fit without MLB outcomes.
7. Stabilization splits by odd/even games, not pitches.

## 12. Scouting output (v3)

- Pre-debut 2026 Triple-A pitchers above the minimum pitch count (set from the stabilization analysis, reliability ≈ **TO DECIDE**).
- Ranked by probability that shrunk stuff exceeds shrunk results by more than **TO DECIDE**.
- Game-level bootstrap intervals; percentiles within role (starter/reliever by share of games started).
- Committed and tagged before 2027 Opening Day.
- **Grading rules (TO DECIDE before commit):** metrics, and how pitchers without 2027 MLB time are graded.

## 13. Decisions to finalize before `plan-frozen`

- [ ] Minimum Triple-A pitches for inclusion
- [ ] Scope: pre-debut only vs < ~30 MLB IP
- [ ] Primary improvement threshold
- [ ] Depth usage cutoff
- [ ] IPW trim percentile
- [ ] Reliability target for the scouting-list minimum
- [ ] Ranking margin for the scouting list
- [ ] Grading rules for the 2026 list
