# Evaluation methodology

This document describes how predictions of player fouls committed per match are fitted and scored. It contains no results; see the README for those, or run `python -m fouls demo` for a synthetic example. The implementation is in `src/fouls/models.py` and `src/fouls/evaluation.py`.

## Data and target

- One row per player per match with minutes played greater than zero and a known position, for one season and a chosen set of leagues, pooled.
- Target: `Y`, the number of fouls committed by the player in the match. A missing `fouls_committed` value is treated as zero. The share of missing values is reported in the data table of every evaluation run.
- Predicted quantity: the probability `P(Y >= k)` for `k = 1, 2, 3`.

## Time-ordered split

- Matches are ordered by kickoff time, then fixture id. The first 65% of matches are the training set, the last 35% the validation set. No match in the validation set precedes a training match.
- All fitted quantities (position rates, shrinkage strength, regression coefficients, dispersion, team and referee features, expected minutes) use training rows only and are frozen before the validation set is scored.
- Scoring uses validation rows with at least 45 minutes played. There is no starter flag in the data, so this threshold stands in for "started the match". It conditions on minutes played, which is not known before the match.

## Exposure

Every model predicts a rate per 90 minutes, and the expected count for a row is `mu = rate * minutes / 90`.

- "Expected" minutes: the training mean of minutes among rows with at least 45 minutes, per league and position. This is the headline setting.
- "Actual" minutes: the minutes the player really played. This is reported as a diagnostic only, because it uses information from after the match. It shows how much of the error comes from minutes timing.

## Baselines

- **B0, position mean per 90.** The pooled training rate of fouls per 90 minutes for each league and position.
- **B1, shrunk player rate.** For a player in a given match, the fouls and 90-minute units from all of that player's earlier matches are combined with the B0 rate as a prior:

  `rate = (earlier fouls + s * B0 rate) / (earlier 90s + s)`

  The history only contains matches that kicked off earlier, so nothing from the match being predicted or from later matches enters the rate. The strength `s` is in units of player-90s.
- **Choosing `s` by time-ordered cross-validation.** The training matches are cut into six consecutive time chunks. For fold `f = 1..5`, the B0 prior and the dispersion are fitted on chunks before `f`, and the negative binomial log-likelihood is evaluated on chunk `f`. The log-likelihoods are summed over folds for each `s` in a fixed grid (0.5 to 64, doubling). The best `s` is used. The validation set plays no part in this choice, and no fold ever trains on data that comes after its test chunk.

## Models

Both models are negative binomial regressions with a log link and the offset `log(minutes / 90)`. The dispersion `alpha` (variance `mu + alpha * mu^2`) is estimated by maximum likelihood, alternating with iteratively reweighted least squares for the coefficients. Standard errors come from the information matrix at the fitted dispersion.

- **M1, structural.** Position, league (when more than one is pooled), home or away, a referee feature and an opponent feature.
  - Referee feature: the log ratio of the referee's mean total fouls per match to the league mean, computed from training matches, leaving out the match itself, and shrunk to the league mean.
  - Opponent feature: the same construction for the number of fouls the opposing team draws per match.
  - Leaving out the match itself keeps a training row from seeing its own outcome through these features.
- **M2, structural plus history.** M1 with the log of the B1 rate per 90 added as a regressor with a free coefficient.

## Scoring

For each model, threshold and validation row, with predicted probability `p` and outcome `o = 1[Y >= k]`:

- **Log-loss:** `-(o log p + (1 - o) log(1 - p))`. Probabilities are clipped away from 0 and 1.
- **Brier score:** `(p - o)^2`.

Probabilities come from the negative binomial tail with the fitted dispersion of the model.

## Uncertainty

- **Match-cluster bootstrap.** Players in the same match share a referee, opponents and game state, so rows are not independent. The bootstrap resamples whole matches with replacement (2000 replicates, fixed seed) and reports the 2.5th and 97.5th percentiles of the mean.
- **Paired differences.** Comparisons between models (for example M2 minus B1) take the row-wise difference of the loss terms first and then bootstrap the mean, so the interval reflects the paired comparison. A negative difference means the first model is better. An interval that excludes zero is called statistically detectable here; the comparisons are not corrected for multiple testing.
- Differences are reported pooled and per league.

## Calibration

Validation rows are sorted by the predicted probability of M2 (expected minutes) and cut into ten groups of equal size. For each group and threshold the report prints the mean predicted probability next to the observed frequency. Large gaps in the top groups show over- or under-confidence where the probabilities are largest.

## Synthetic check

`src/fouls/synth.py` generates a league from a known negative binomial model (position rates, a home effect, referee strictness, team foul-drawing tendency, player-level rate differences, substitutions) into the same SQLite schema. The test suite fits M1 and M2 to it and checks that the generating position and home coefficients, and the dispersion when player rates are equal, are recovered within a few standard errors. This validates the fitting code, not the real-data results.
