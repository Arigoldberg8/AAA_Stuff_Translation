# Analysis Plan

**Status: final, in force once tagged `plan-frozen`.** Nothing in this file, `config/` or `src/` changes between that tag and the locked test. No MLB performance outcome of a study-sample pitcher is looked at until the locked test is run.

## 1. Question

**Primary:** After adjusting for parks and strike-zone rules, and correcting for who gets called up, does Triple-A stuff predict MLB performance better than Triple-A results, or add to them?

**Secondary:**
1. How many pitches does a stuff grade need to stabilize, compared with results-based metrics?
2. Do teams promote on stuff or on results?
3. What kinds of Triple-A stuff fail to translate? (v2)
4. Which current Triple-A arms are misread by their stat lines?

## 2. Population and cohorts

- **Unit:** one MLB outcome (a debut or a return stint), paired with the pitcher's Triple-A season just before it.
- **Population, as of the first day of each Triple-A season:**
  - **Pre-debut:** no MLB debut yet.
  - **Light MLB:** debuted in 2020 or later (the start of our MLB data) with at most 130 MLB batters faced (about 30 innings) before the season. Their prior MLB K%, BB% and batters faced are included in the results-only baseline, plus a group indicator.
  - **Excluded:** everyone else (established MLB pitchers), MLB rehab outings, position players pitching.
- **Minimum:** 300 usable Triple-A pitches before the as-of date (debut for pre-debut pitchers, the first MLB game after season start for light-MLB pitchers).
- **Counting rules:**
  - Each MLB outcome counts once, assigned to the pitcher's last Triple-A season before it.
  - A pitcher can have two outcomes (a debut, then a return), so tests and intervals are clustered by pitcher.
- **No development cohort.** Every Triple-A-to-MLB outcome is held for the locked test. Choices that would otherwise be tuned on outcomes are made without them:
  - **Rehearsal:** the locked test's own code is run end to end on MLB pitchers outside the study: predict next season's K-BB% (first 150 batters) from this season's stuff and results, for seasons 2021–25. Pitchers with 1–130 prior MLB batters play the part of light-MLB pitchers, and the weights correct for who pitches again the next season. This catches bugs and checks the machinery without touching study outcomes. The locked-test script is then run on the real study predictors with invented outcomes.
  - **Offset decision** (apply level offsets or not): made by comparing non-study pitchers' Triple-A and MLB grades, with no outcomes used (Section 5).
- **Locked test 1:** Triple-A 2023–25 (about 385 outcomes: about 300 pre-debut, 85 light MLB). Opened once, at the end of v1. Results are also reported for each season separately.
- **Locked test 2 (forward):** Triple-A 2026. List committed before 2027 Opening Day, graded after the 2027 season.
- **Secondary analysis:** pre-debut pitchers only (about 300 outcomes).
- Design chosen from the power analysis in `docs/analysis/step1_report.md` (Section 6).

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
- **Context adjustment for results** (park factors and everything else a pitcher doesn't control). Fit separately at each level and for each rate: K, BB, home runs per ball in play, xwOBA on contact, xwOBA per plate appearance, whiffs per swing, CSW per pitch, zone rate, edge rate.
  - Model: rate ~ season × month × strike-zone system + platoon mix + home/road + batter-season + pitcher-season + park (one effect per venue across seasons). Platoon mix is measured relative to what is normal for the pitcher's throwing hand: a left-hander always faces fewer same-hand batters, and that is part of who he is, not context.
  - Two stages, solved exactly: (1) parks, with pitchers and batters as **fixed** effects, so parks are compared only through the same players elsewhere; (2) everything else given the parks, with batters and pitchers as random effects.
  - Variances: batter and pitcher variances are the covariance between odd- and even-game halves of the same player-season; the park variance is estimated by maximum likelihood from the raw park effects and their standard errors. Park effects are shrunk accordingly.
  - Disclosure: a first version used random player effects throughout and the plain same-hand indicator. Checks on non-study MLB pitchers showed home staffs' stuff leaking into park factors and left-handers' normal platoon mix being adjusted away, so both were changed. No study pitcher's MLB results were involved.
  - A pitcher's adjusted rate is his actual rate minus the context he faced (batters, parks, month, zone system, platoon mix, home/road), expressed relative to the league average that season.
  - **Shrinkage:** adjusted rate × n / (n + k), with k = residual variance / pitcher variance for that rate and level.
  - **Time rule:** the adjustment for season *t* uses seasons through *t* only.
  - **Exclusions:** study pitchers are left out of the MLB fits. Triple-A fits use all Triple-A pitchers (no MLB outcomes involved), minus rehab outings, position players and neutral-site games.
- **Strike-zone system, by game:** each Triple-A game is classified as full ABS or human umpire from its own calls (share of takes within 3 inches of the side edges that match the rulebook zone exactly), pooled over the league's games that day and that half-week (the system was set by league and day). This settles which days used full ABS in 2023 and early 2024.

## 5. Stuff model

- **Training data:** MLB pitches only (2020 onward), excluding every study-sample pitcher (locked and forward tests).
- **Targets (swings only, bunts excluded):** P(whiff | swing), P(foul | contact), expected xwOBA on balls in play. No called-strike targets.
- **Combination:** the three predictions are combined into expected runs per swing using MLB run values by count (whiff, foul, and ball in play as a function of xwOBA), averaged over the MLB count mix so a grade doesn't depend on the count. Run values come from MLB seasons through the cutoff, excluding study pitchers.
- **Scale (Stuff+):** 100 = average MLB pitcher-pitch type in the cutoff season (100+ pitches), 10 = one SD, higher = better for the pitcher.
- **Features (park-neutral):** velocity, induced vertical break, horizontal break (mirrored to arm side), spin, spin axis deviation (observed minus movement-inferred), extension, release height and side, arm angle, location-adjusted vertical approach angle, differences from the primary fastball (velocity, horizontal and vertical break, spin, axis deviation), batter same/opposite hand. No pitch location.
- **Model:** XGBoost, one per pitch family (fastball, cutter, breaking, offspeed) and target. Fixed hyperparameters; number of trees by early stopping on a pitcher-grouped 10% of the training data. At most 600,000 training rows per model.
- **Time rule, both levels:** for cutoff season *t* and fold *k*, models train on MLB seasons through *t* minus fold *k*, and grade season-*t* pitches of fold-*k* pitchers at both levels. Every MLB grade is out of fold; every grade for season *t* uses only data through *t*.
- **Triple-A versions:** each Triple-A pitch is graded with its park-neutral traits as measured ("raw") and with the MLB-minus-Triple-A level offsets added ("offset").
- **Offset decision (pre-registered, no outcomes used).** The question is which version makes a pitch's Triple-A grade match the grade the same pitch gets in MLB.
  - Cells: non-study pitchers, same season (2023–26), month and cleaned pitch type, at least 15 usable pitches at each level.
  - Cross-fitting: for each fold *k*, offsets are re-estimated from cells of pitchers outside fold *k*, and fold-*k* pitchers' Triple-A pitches are re-graded with those offsets by the same fold-*k* models that graded their MLB pitches.
  - Metric: weighted mean squared difference between a cell's MLB Stuff+ and its Triple-A Stuff+, weight = 1 / (1/n_aaa + 1/n_mlb).
  - Rule: use the offset version if its cross-fitted error is lower than the raw version's; otherwise raw. Bias, correlation and a pitcher-bootstrap interval on the difference are reported.
  - (This replaces the earlier idea of deciding with the same-period Triple-A split, which keeps its role as a validation check and stays unread until the locked test.)

## 6. Arsenal Score

- **Pitch grades by batter side:** a pitcher's grade for each pitch type is the mean Stuff+ of the pitches he actually threw to right-handed and to left-handed batters (the stuff model already accounts for same vs opposite hand). Shrinkage (k = 50 pitches): the overall grade for a pitch is shrunk toward the MLB average for that pitch type that season, and each side's grade is shrunk toward the pitcher's overall grade for that pitch. (Changed from grading every pitch twice as if thrown to each side: that needed models that weren't saved for 2020–22, and usage already comes from actual pitches.)
- **Usage by side:** share of pitches thrown to that side.
- **Components (per side):**
  - usage-weighted mean grade;
  - best and second-best grade among pitches thrown at least 8% of the time (second-best = 80 when fewer than two pitches qualify);
  - depth = number of pitches thrown at least 8% of the time and graded above their pitch type's MLB average.
- **Overall components:** side components weighted by the MLB share of pitches to right- and left-handed batters for the pitcher's throwing hand that season. A side with no pitches takes the other side's components.
- **Weights:** ridge regression on standardized overall components, fit separately for starters and relievers, on non-study MLB pitcher-seasons with at least 300 pitches in odd-numbered games and 50 batters faced in even-numbered games. Components come from odd games; target = K-BB% in even games adjusted for context (Section 4) and relative to the season's league average (both computed without study pitchers); weighted by even-game batters faced. Ridge strength chosen by pitcher-grouped 5-fold CV (weights normalized to mean 1). A role with fewer than 100 training rows uses a model fit on both roles. **Time rule:** weights for season *t* use MLB seasons through *t* only.
  - Disclosure: after a first run on these non-study MLB rows, the row weights were normalized to mean 1, the ridge grid was extended to 10,000 and the 100-row pooling rule was added, because the ridge strength had hit the top of the original grid. No study pitcher's MLB results were involved.
  - Change made with the results baseline: the first version used an unadjusted target, the pitcher's full-season Triple-A role, and pitch-type averages that included study pitchers. The target is now context-adjusted, the role is as-of (below), and study pitchers are left out of the averages and the platoon exposure shares.
- **Scale:** 100 + 10 × (prediction − mean) / SD, over that cutoff's MLB training rows.
- **Triple-A:** components use only pre-outcome pitches (the as-of rule), and role is starter if at least half of his pre-outcome Triple-A appearances were starts.
- **Also reported:** side scores (weights applied to each side's components), platoon gap (vs RHH minus vs LHH), weaker-side score, and a pitch-type-relative Stuff+ for display (100 + 10 × (grade − pitch-type mean) / pitch-type SD, MLB that season).

## 7. Command (v1 proxies)

Zone rate, edge rate, walk rate. Full command model deferred to v2.

- Location is scaled to the batter's zone: horizontal distance from the middle of the plate / 10 inches, vertical distance from the middle of the zone / half the zone height; the larger of the two is the pitch's distance.
- **Zone rate:** share of pitches with distance at most 1. **Edge rate:** share with distance between 0.67 and 1.33 (Statcast's shadow band).

## 8. Outcomes

| Outcome | Sample | Notes |
|---|---|---|
| Same-period split: Triple-A odd-game stuff and results → even-game K-BB% | Triple-A pre-debut and light-MLB pitchers with 300+ as-of pitches | Selection-free. Cleanest test. Same comparison code, no weights, no prior MLB stats, at least 50 even-game batters |
| First half → second half Triple-A | Pitchers still in Triple-A | v2. The same-period split answers the same question without selection |
| Call-up (half-month hazard model) | All pre-debut and light-MLB pitchers with 300+ pitches | Section 9. v2: richer version |
| MLB K-BB% over the first 150 BF of the outcome stint (debut or return), season-relative, park-adjusted | Pitchers with an MLB outcome | **Primary** |
| MLB xwOBA allowed, same window | Pitchers with an MLB outcome | Secondary |
| Stuck: active-roster days in first 162 team games after debut (IL days excluded) | Debut cohorts with full follow-up | v2. Flag September debuts |

**How the MLB outcome is built.** The first 150 MLB batters from the outcome date on, through the end of the season after the Triple-A season. K and BB are context-adjusted (Section 4) and relative to the league, then shrunk toward the average study pitcher in the same outcome season: (adjusted total + k × average) / (batters + k), with k from the MLB context fits. There is no minimum number of batters; short stints are pulled most of the way to the average. xwOBA is built the same way.

## 9. Selection correction

The call-up model uses whether and when pitchers were called up, never how they performed in MLB, so it is fit before the locked test is opened.

- **Population:** every pre-debut or light-MLB Triple-A pitcher-season with at least 300 usable as-of pitches, called up or not (the same rule as the study sample).
- **At risk:** from the day after a pitcher's 300th pitch until his MLB outcome, the day his next Triple-A season reaches 300 pitches (that season then becomes his row), or the end of the following MLB season. Check: the outcomes in this timeline must be exactly the study sample.
- **Model:** hazard of an MLB outcome, in half-month steps. Poisson regression on events with days at risk as exposure, period effects (part of the season, and first or following year), ridge penalty chosen inside training folds. Predictions are out of fold (global pitcher folds). All seasons are used; this is a model of selection, not of performance.
- **Covariates, all as of the start of each half-month:** Arsenal Score, the six results predictors (Section 10), age and age squared, role, group, throwing hand, 40-man roster status, squares of Arsenal Score and K-BB%, both interacted with role and with 40-man status, and 40-man status in the opening weeks of the next season. (The 40-man interactions were added after a first fit overpredicted call-ups for the likeliest pitchers.)
  - 40-man status is rebuilt from transactions and lagged 14 days, so the roster move that comes with a call-up doesn't count.
  - Parent-club need (pitchers placed on the MLB injured list in the last 30 days), parent-club winning percentage and whether the pitcher has pitched in the last 21 days are used in the promotion question below but not in the weights: need and record affect who gets called up but say little about how he'll pitch, and would only add noise to the weights; activity can't be carried forward past a call-up.
- **Selection probability:** for each study row, the chance that he would have had an MLB outcome at any point in his at-risk window, using his own covariates up to the call-up and holding them there afterward. Becoming a new row the next year is treated as a competing event at its average rate by period and role.
- **Weight** = 1 / selection probability, trimmed, then scaled to mean 1.
- **Checks reported:** calibration, overlap (how much of the population has a very low chance of being called up), balance (do the weighted study pitchers look like the whole population?), and effective sample size.
- **Sensitivity:** the same weights from a boosted-tree hazard model.
- **Promotion question (secondary question 2):** hazard models with (a) period, role, age, group, hand, activity and parent-club need and record; (b) a + results; (c) a + stuff; (d) a + both. Compared out of fold by log-likelihood and by within-period concordance. Hazard ratios per SD of Arsenal Score and shrunk K-BB% come from one joint model, with pitcher-bootstrap intervals. 40-man status is left out here because adding a pitcher to the 40-man is itself part of the promotion decision.
- **Main approach:** shrink each pitcher's MLB window stats toward the average study pitcher that season (Section 8), then equal weight per pitcher × inverse probability weight.
- **Sensitivity:** precision weights, batters / (batters + 92); unweighted.
- Weights are trimmed at the **95th** percentile of the test sample's own weights. Chosen by simulation on the real Triple-A population with invented MLB talent (step 5 report, section 4). The 99th removes more bias but leaves the 385 locked outcomes worth about 145, against about 245 at the 95th.
- Heckman two-step (parent-club pitcher injuries as the excluded variable): appendix only, after the locked test.
- **Never:** set weights based on MLB results.

## 10. Validation and success criteria

- **Comparison:** stuff only vs results only vs both.
  - **All three** include age (July 1 of the season), role (as-of) and group (pre-debut / light MLB).
  - **Results-only** adds K%, BB%, whiff%, CSW%, zone rate and edge rate from the as-of Triple-A season (all context-adjusted, season-relative and shrunk), and for light-MLB pitchers prior MLB K%, BB% (adjusted, shrunk) and log batters faced, set to zero for pre-debut pitchers.
  - **Stuff-only** adds the Arsenal Score. **Both** adds the Arsenal Score to the results-only model.
  - For the secondary outcome (xwOBA allowed), results-only also includes home runs per ball in play, xwOBA on contact and xwOBA per plate appearance.
- **How the comparison is fit** (needed because there is no development cohort): cross-fitting inside the locked sample. Ridge regression is fit on the pitchers in four of the five global folds and predicts the fifth, rotating through all five. Predictors are standardized and the ridge strength is chosen inside the training folds only (pitcher-grouped CV). The main weights (Section 9) are used for fitting and scoring. A pitcher with two outcomes is always in one fold. Robustness: repeated with 20 other fold assignments.
- **By season and for pre-debut pitchers only:** computed from the same out-of-fold predictions, not refit.
- **Interval on the improvement:** pitcher-clustered bootstrap with 2,000 resamples. Three versions were compared by simulation with a known truth: (A) resample pitchers and keep their out-of-fold predictions; (B) resample and refit the whole cross-fit, percentile interval; (C) refit as in B, estimate ± 1.96 bootstrap SDs. Rule: among versions with a false-alarm rate of at most 2.5% when stuff adds nothing, use the one whose coverage is closest to 95%. The rule chose **version C** (recorded in `config/project.yaml`).
- **Improvement** = 1 − weighted squared error of "both" / weighted squared error of "results-only", on the out-of-fold predictions.
- **Primary success criterion (does stuff add anything?):** on the 2023–25 locked test, the 98% pitcher-bootstrap interval on the Arsenal Score's weight in the combined model is above zero, and the measured improvement is positive. The combined model is fit once on the whole locked sample with the main weights and no ridge penalty (shrinking the results' weights would leave part of their signal for stuff to pick up). The Arsenal Score is built entirely outside this sample, so testing its one weight here is a clean test.
- **Size (how much?):** the improvement with its 95% interval is always reported next to the pass/fail result and leads the write-up. An improvement of at least **6.5%** is labeled **strong**. A pass can mean a real but small effect; a miss does not show that stuff doesn't matter.
  - Why this rule: in simulation (step 6 report) it passes about 92% of the time when stuff truly adds 5%, with 1.7% false alarms. The two rules it replaced were an interval on the improvement above zero (passes about 30% of the time) and, before that, the same plus an improvement of at least 6.5%. Both changes were made before the freeze with no study outcomes seen. The current rule was designed from simulations before the rehearsal was run and approved after it.
- **Guards:** the locked-test script runs only with a `plan-frozen` tag, only if the plan, config and code are unchanged since that tag, and only once.
- **Robustness:** direction must agree across weighted/unweighted, the same-period split, 2023, 2024 and 2025 separately, and pre-debut only. Disagreement is reported as fragility.
- **Later checks, not part of the locked test:** MLB stuff grades vs FanGraphs Stuff+; stuck model AUC/Brier (v2).
- **Stabilization (descriptive, Triple-A only):** for N = 100, 200, 300, 400, 600 and 800 pitches, take pitcher-seasons with at least N pre-outcome pitches in both odd- and even-numbered games, use the first N pitches of each half, and report the correlation between halves for Arsenal Score, usage-weighted Stuff+, whiff rate per swing and K-BB% (plate appearances ending on those pitches).
- **Power check:** done (step 1 report; its figures and the first step 4 and 5 simulations assumed every outcome covers 150 batters, but a quarter of the locked outcomes cover 53 or fewer, so step 6 supersedes them; success rule and cross-fitting checked by simulation in the step 4 report), with outcome reliability estimated only from MLB debuts outside the Triple-A pool. Disclosure: an earlier draft computed it on all 2020+ debuts, which included study pitchers; only the aggregate reliability, mean and SD of K-BB% were seen, nothing linking outcomes to predictors.

## 11. Leakage rules

1. One pitcher-level fold assignment, saved to file, used by every model.
2. Time-ordered training (Section 5).
3. Triple-A features use only pitches thrown before the as-of date (debut date for pre-debut pitchers; first MLB game after season start for light-MLB pitchers; snapshot date in the hazard model).
4. No post-call-up variables (MLB role, MLB pitch mix, MLB velocity) as controls in the primary test.
5. Hyperparameters tuned inside training folds only.
6. Adjustment models are fit without study pitchers' MLB outcomes.
7. Stabilization splits by odd/even games, not pitches.
8. The stuff model and Arsenal Score weights never train on a study-sample pitcher's own MLB pitches (pitcher-grouped folds), because his MLB pitches after the call-up are his outcome.
9. Nothing in the study sample's MLB performance is read until the locked test: no summaries, plots or spot checks. This covers prior MLB stats for light-MLB pitchers too, because one pitcher's earlier debut can be another row's outcome: that code is tested on other pitchers and refuses study pitchers until the locked test unlocks it.
10. Level offsets, run values, Stuff+ scaling, pitch-type averages and MLB context adjustments are estimated without study-sample pitchers.

## 12. Scouting output: the 2026 list

**Who is eligible.** Pre-debut and light-MLB pitchers with at least 300 as-of Triple-A pitches in 2026 and no MLB outcome by the end of 2026. 300 pitches is the study minimum, and the Arsenal Score's split-half reliability there is 0.92 (target: at least 0.90).

**How the list is made.**
- Gap = Arsenal Score minus shrunk K-BB%, each in SDs among eligible pitchers of the same role.
- Whole games are resampled 1,000 times to get the probability that a pitcher's gap is larger than **1 SD**.
- **Stuff better than the stat line:** gap above +1 SD with at least **80%** probability. **Stat line better than the stuff:** gap below −1 SD with at least 80% probability. Each list is ranked by that probability, then by gap. Names were not looked at when these numbers were chosen; only counts were (about 26 and 28 pitchers).
- Percentiles within role and the locked-sample projections are shown next to each name.
- Both lists are committed and tagged before 2027 Opening Day whatever the locked test says. If the locked test doesn't pass, they carry a note saying so.

**How the lists are graded, after the 2027 season.**
- One grade per pitcher:
  - at least 50 MLB batters in 2027: MLB K-BB% over the first 150, built as in Section 8;
  - otherwise at least 100 Triple-A batters in 2027: Triple-A K-BB%, context-adjusted and shrunk;
  - otherwise not graded. Ungraded pitchers are counted and reported, never scored as misses.
- Grade = (actual − results-only projection) / SD of that projection's errors. The MLB projection is the results-only model fit on the whole locked sample. The Triple-A projection uses the same Triple-A predictors, fit on 2023→24, 2024→25 and 2025→26 pitchers who meet the eligibility rule and faced 100 or more Triple-A batters the next year.
- **List result:** average grade of the first list minus the second, with a 95% bootstrap interval over pitchers. It succeeds if the interval is above zero. The share of each list that beat its projection is also reported.
- About half of such pitchers could be graded in past years (step 7 report), so each list will have only about 13 graded names. The list result alone will probably be inconclusive; the forward test below carries more weight.

**Forward test.** Every 2026 study pitcher with an MLB outcome by the end of 2027, predicted by the models fit on the 2023–25 locked sample with no refitting. Reported: the improvement from adding stuff, with its interval, and the weight on stuff with 2023–26 pooled. Call-up weights come from the same call-up model rerun with 2027 dates.

## 13. Decisions, all made before `plan-frozen`

- [x] Minimum Triple-A pitches for inclusion: 300
- [x] Scope: pre-debut + light MLB (at most 130 MLB batters faced, debut 2020 or later)
- [x] Cohorts: no development cohort; lock 2023–25; MLB-only rehearsal; forward test 2026
- [x] Success rule: 98% interval on stuff's weight above zero, and a positive improvement; 6.5% or more is labeled strong
- [x] Final comparison: cross-fit by pitcher fold inside the locked sample
- [x] Interval on the improvement: version C (refit bootstrap, ± 1.96 SDs)
- [x] Depth usage cutoff: 8%
- [x] IPW trim percentile: 95th
- [x] Scouting-list minimum: 300 pitches (reliability 0.92)
- [x] Scouting-list gap: 1 SD with at least 80% probability
- [x] Grading rules for the 2026 list: Section 12
