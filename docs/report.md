# Win probability for IPL chases under a changing game

Aranya Ghosh

## 1. Problem

Given the state of a second innings (runs needed, balls left, wickets in hand, plus whatever else we
know), estimate the probability that the chasing side wins. This is the "win predictor" shown on
broadcasts and used for things like win probability added.

Most public IPL projects train a classifier on ball-by-ball data and report accuracy from a random
train/test split. That setup has two problems:

1. **Leakage.** Balls from the same match are almost duplicates of each other. If they are shuffled
   into both train and test, the model is partly evaluated on matches it has already seen. Team
   averages computed over the full dataset leak future results the same way.
2. **The game moves.** The impact player rule (from 2023) gives each side an extra batter. Average
   first-innings scores went from 171 (2022) to 183, 190, 192 and 196 in 2023-2026. A random split
   hides this completely, because every era appears in both train and test.

So the questions here are:

- How well do the usual approaches do when evaluated on seasons they haven't seen?
- Can features be built that stay valid when scoring levels shift, without retraining?

## 2. Data

Cricsheet ball-by-ball data for IPL 2008-2026 (1,243 matches). After removing ties (16), no results (9)
and rain-affected matches (41), 1,177 chases remain, with 137,032 non-terminal ball states. The
cleaning rules are in `data/README.md`.

DLS games have to be inferred, since the data has no revised-target field. A match is kept only if the
first innings was 20 overs or all out, and the chasing side won exactly when it passed the
first-innings total.

Chase win rate by target, before and after the rule change:

| target | 2008-22 | 2023-26 |
|---|---|---|
| up to 150 | 80% (275) | 85% (33) |
| 151-170 | 58% (248) | 80% (46) |
| 171-190 | 45% (218) | 62% (53) |
| 191-210 | 28% (106) | 44% (66) |
| 211+ | 8% (51) | 26% (81) |

The same holds when you condition on the required rate at the halfway point. With 8-10 an over
needed off the last 10 overs, chasers won 56% before 2023 and 74% after (notebook, last section).
So it isn't only that targets got bigger. Sides also convert the same situation more often, which
fits a deeper batting line-up.

## 3. Features

All of these use information available at that ball. Anything aggregated over matches (Elo, par,
venue) uses only matches *before* the current one. There is a unit test for this
(`test_par_does_not_see_the_current_match`).

**Match state.** Runs left, legal balls left (wides and no-balls don't count), wickets left (retired
hurt doesn't count), target, current and required rate.

**Recent scoring.** Runs and wickets in the last 12 and 30 deliveries, and deliveries since the last wicket.

**Pre-match context.** Elo difference (K=24, ratings pulled 30% toward the mean each season, ties
count as half a win) and whether the chasing side won the toss.

**Par score and venue.** Par is the mean of the previous 70 full first innings, about one season.
The venue effect is the mean residual (score minus par) at that ground, shrunk towards zero with
8 pseudo-matches.

**Resource table.** The idea is borrowed from Duckworth-Lewis. From first innings in 2008-2022,
estimate the average share of a full innings' runs still to come given (balls left, wickets left).
Sparse cells are interpolated, and the table is forced to be monotone in both directions. As a
check, halfway through with 10 wickets in hand gives 0.605, against 0.60 from the DLS standard
edition (34.1/56.6).

**Era-normalised features.** These divide everything measured in runs by what's normal right now:

- `need_ratio` = runs needed / (resources left x (par + venue effect))
- `rrr_rel`, `crr_rel` = required / current rate divided by the par run rate
- `target_rel` = target / (par + venue effect)
- recent runs divided by par runs for the same number of overs

A `need_ratio` of 1 means "needs exactly what an average side would score from here, in this era,
at this ground". The "raw" feature set uses the same information without the normalisation.

## 4. Models and evaluation

| name | description |
|---|---|
| tutorial_lr | one-hot chasing team, defending team, city + runs/balls/wickets left, target, CRR, RRR. The standard tutorial setup. |
| lr_raw / lr_era | logistic regression |
| gbm_raw / gbm_era | LightGBM, early stopping on 2023 |
| gbm_era_mono | LightGBM with monotone constraints (more runs needed is worse, more balls and wickets is better) |
| gam_raw / gam_era | logistic regression on cubic B-spline expansions (6 knots per feature, C=0.1), i.e. an additive model |

**Split.** Train on 2008-2022 (898 matches), validate on 2023 (71), test on 2024-2026 (208). The
GBM's early stopping and the GAM's knots and C (chosen from {4, 6} x {0.1, 1}) were picked on 2023 only.

**Metrics.** Log loss is the primary metric, since we care about the probabilities and not just
which side of 0.5 they fall. Brier, AUC, expected calibration error (10 bins) and accuracy are
reported too. Accuracy is a poor metric here, because late-innings states are easy and dominate the count.

**Uncertainty.** Confidence intervals come from 2,000 bootstrap resamples of whole *matches*, not
balls. The ~115 states within a match are highly correlated, so ball-level resampling gives intervals
that are far too narrow. Model comparisons use paired differences on the same resamples.

**Common-sense check.** Each test state gets nudged one step harder (one more run needed, one
fewer wicket, one fewer ball), and I count how often the predicted probability goes *up* by more than 0.5pp.

## 5. Results

### 5.1 Held-out seasons

| model | log loss (95% CI) | Brier | AUC | ECE |
|---|---|---|---|---|
| tutorial_lr | 0.559 (0.458-0.670) | 0.174 | 0.868 | 0.134 |
| lr_raw | 0.398 (0.340-0.457) | 0.129 | 0.913 | 0.081 |
| gbm_raw | 0.427 (0.377-0.477) | 0.135 | 0.908 | 0.093 |
| gam_raw | 0.395 (0.323-0.468) | 0.126 | 0.920 | 0.092 |
| lr_era | 0.375 (0.327-0.429) | 0.118 | 0.919 | 0.051 |
| gbm_era | 0.393 (0.348-0.442) | 0.124 | 0.910 | 0.053 |
| gbm_era_mono | 0.386 (0.340-0.437) | 0.121 | 0.915 | 0.061 |
| gam_era | **0.366** (0.319-0.417) | **0.115** | **0.922** | **0.048** |

Paired log-loss differences, era minus raw (negative = era better):

| model class | Δ log loss | 95% CI |
|---|---|---|
| logistic regression | -0.023 | -0.055 to +0.008 |
| LightGBM | -0.041 | -0.074 to -0.009 |
| GAM | -0.029 | -0.076 to +0.014 |

Every model beats the tutorial baseline, with all CIs excluding zero. Era normalisation improves every
model class, but the difference is only clearly significant for the GBM. That fits how trees work:
they can't extrapolate beyond the run totals in training, and post-2023 targets are often outside
that range. The GAM on era features is the best model on every metric, so it's the one the app ships.

The GBM doesn't beat the simpler models in any configuration. With ~900 training matches and features
that are already close to the right scale, there isn't much interaction structure left for trees to find.

Monotonicity violations: raw GBM 1-2% of states, era GBM without constraints 1.4-1.9%, era GBM with
constraints ≤0.4%, GAM ≤0.4%, logistic regression ~0%.

### 5.2 Ablation (era GAM)

| removed | Δ log loss (95% CI) |
|---|---|
| Elo + toss | +0.005 (-0.004 to +0.013) |
| recent-overs momentum | +0.001 (-0.002 to +0.003) |
| resource-table features | +0.001 (-0.005 to +0.005) |

None of the groups is individually significant for the GAM. Its spline terms on the par-relative rates
can approximate the resource curve by themselves. For the monotone GBM, removing the resource features
cost +0.025 (+0.010 to +0.040). So the important ingredient is the par normalisation; the resource
table is a convenient way to give it to a tree model.

"Momentum" adding nothing beyond the current state was a bit of a surprise. Once you know runs, balls and
wickets, how the side got there doesn't seem to matter much, at least in aggregate.

### 5.3 Drift, season by season

For every season from 2015, predictions come from (a) a model retrained on all earlier seasons, (b) the
same with recency weighting (half-life 3 seasons), and from 2023 onwards (c) a model frozen at 2022.

| average season-ahead log loss | 2015-2022 | 2023-2026 |
|---|---|---|
| raw, retrained each season | 0.466 | 0.413 |
| era, retrained each season | 0.461 | 0.399 |
| era, recency-weighted | 0.463 | 0.401 |

| 2026 | log loss | ECE | mean P at first ball |
|---|---|---|---|
| raw, frozen at 2022 | 0.397 | 0.165 | 0.36 |
| raw, retrained | 0.344 | 0.131 | 0.41 |
| era, frozen at 2022 | 0.308 | 0.079 | 0.55 |
| era, retrained | 0.308 | 0.085 | 0.54 |
| *actual chase win rate* | | | *0.64* |

The frozen era model is as good as retraining every season, while the frozen raw model drifts badly.
Recency weighting doesn't help, which suggests that once features are normalised, older seasons are
still useful data.

There is still a bias in the era models. They slightly overrate chasers in 2023-2025 and underrate them
in 2026. Par adjusts for how many runs are scored, not for how much easier a given chase has become
with an extra batter. A feature for batting depth would address this directly (Section 7).

### 5.4 Win probability added

WPA per delivery = P(after) - P(before), credited to the batter and debited from the bowler.
2024-2026 chases, each season scored by a model trained only on earlier seasons.

Top chasing batters: SS Iyer +2.31, Ashutosh Sharma +2.06, Abhishek Sharma +1.99, V Kohli +1.72,
JC Buttler +1.69. Top bowlers defending: JJ Bumrah +3.08, SP Narine +2.43, Rashid Khan +1.31.

The comeback and collapse lists are a useful sanity check because they're well known matches. The
biggest comeback is DC chasing 210 against LSG in March 2025, at 2% at the lowest point. Second is RR
chasing 224 at Eden Gardens in April 2024 (2%). The biggest collapse is KKR failing to chase 112
against PBKS in April 2025, when they had been at 99%. 111 is the lowest total ever defended in a full-length (not rain-shortened) IPL match.

## 6. Notes on the original version

The first version of this repository reported results it had never produced and could not run:
directory names with trailing spaces broke every import, and no data or model was included. Its
training code had two problems that would have inflated any reported score:

- 10-fold `StratifiedKFold(shuffle=True)` over individual balls, so the same matches appear in train and test;
- team and venue averages computed over the full dataset (future results leak into past rows).

It also counted wides and no-balls as legal deliveries, labelled the share of toss winners choosing to bat as a venue's batting-first win rate, and filled
several model features with a constant 0.5 because the code that should have computed them didn't exist (6 of 25; a seventh,
`innings`, was always 2). These are fixed here, and the infrastructure (Docker, Redis, Grafana, API) is gone,
because a model like this doesn't need it.

## 7. Next steps

- **Batting depth.** Use the playing XI (available in the data) to estimate the remaining batting
  strength from each player's career strike rate and average. I expect this to fix the remaining
  post-2023 bias.
- **First innings.** Model the projected total as a distribution, then feed it through the chase model.
- **Venue conditions.** Day/night and dew are known to favour chasing at some grounds.
- **Proper uncertainty for WPA.** Season totals of ±1 are within noise for many players. A bootstrap
  over matches would show which rankings mean anything.

## Reproducing

`make all` rebuilds everything from the pinned data commit in about a minute on a laptop. All numbers
in this document come from `reports/*.md` and `reports/*.csv`.
