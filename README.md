# fouls-predictor

Predict how many fouls a player commits in a football match from historical player statistics, and evaluate the predictions honestly.

The project ingests finished fixtures and per-player match statistics from API-Football into a local SQLite database, fits two baselines and two negative binomial count models, and scores them out of sample with log-loss and Brier score for the events `P(fouls >= 1)`, `P(fouls >= 2)` and `P(fouls >= 3)`. Intervals come from a match-cluster bootstrap. The method is described in [docs/evaluation.md](docs/evaluation.md).

A synthetic-data mode generates a league from a known model, so the whole pipeline runs offline with no API key.

## Architecture

```
                 API-Football (v3)
                        |
        +---------------v----------------+
        | apifootball.py: HTTP client     |
        |  - one request per 6.5 s        |
        |  - retries with backoff         |
        |  - daily quota read from headers|
        +---------------+----------------+
                        |
        +---------------v----------------+
        | ingest.py: resumable ingestion  |
        |  - lists finished fixtures once |
        |    per league and season        |
        |  - fetches pending fixtures,    |
        |    stops before the daily       |
        |    budget runs out              |
        +---------------+----------------+
                        |
                 SQLite (data/stats.db)          synth.py (offline)
                 fixtures, player_match,  <----- known negative binomial model
                 ingest log, quota               -> data/demo.db
                        |
        +---------------v----------------+
        | models.py: B0, B1, M1, M2       |
        | evaluation.py: time-ordered     |
        |  split, log-loss, Brier,        |
        |  bootstrap, calibration         |
        +---------------+----------------+
                        |
                  Markdown report
```

Ingestion is resumable: a fixture that has been fetched is never requested again, so a run that stops on the daily budget continues from the same point the next day. `stats-check` compares summed player fouls with the team totals the API reports for a few fixtures.

## Install and run (PowerShell)

Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Put your API-Football key in `.env` as `API_FOOTBALL_KEY`. The key is read from the file and is never printed or logged.

```powershell
.\.venv\Scripts\python.exe -m fouls stats-ingest --data-dir data
.\.venv\Scripts\python.exe -m fouls stats-check --data-dir data
.\.venv\Scripts\python.exe -m fouls evaluate --db data\stats.db --out report.md
```

- `stats-ingest` fetches the leagues and seasons listed in `config/stats_scope.toml`. Options `--league` and `--season` narrow a run.
- `stats-check` compares player sums with team totals for a few fixtures.
- `evaluate` fits everything on the earlier part of the season and scores the later part. Defaults are season 2024 and five European leagues; use `--season` and `--leagues` to change them.

### Demo without an API key

```powershell
.\.venv\Scripts\python.exe -m fouls demo
```

This writes a synthetic league (20 teams, 24 referees of different strictness, players with positions and true per-90 rates, two seasons) to `data\demo.db`, evaluates the last season and prints a summary: the fitted coefficients next to the generating values, log-loss and Brier by model, and the M2 versus B1 comparison. Nothing is downloaded. The numbers describe the synthetic world only.

## Results

Real API-Football data, season 2024, Premier League, La Liga, Serie A, Bundesliga and Ligue 1 pooled. Matches are split by kickoff time: 1141 training matches (2024-08-15 to 2025-02-21) and 615 validation matches (2025-02-22 to 2025-05-29). 54,421 player rows have minutes above zero. Scoring uses the 13,934 validation rows with at least 45 minutes played, with expected minutes (the training mean per league and position). The models are described in [docs/evaluation.md](docs/evaluation.md): B0 is the position mean per 90, B1 the player's own shrunk rate, M1 the structural negative binomial model, M2 the structural model plus the B1 rate.

Observed base rates on the scored rows: `P(Y>=1)` = 0.553, `P(Y>=2)` = 0.233, `P(Y>=3)` = 0.082.

Log-loss with 95% match-cluster bootstrap intervals (lower is better):

| event | B0 | B1 | M1 | M2 |
|---|---|---|---|---|
| Y>=1 | 0.6188 [0.6135, 0.6242] | 0.6013 [0.5949, 0.6075] | 0.6178 [0.6124, 0.6235] | 0.6001 [0.5935, 0.6065] |
| Y>=2 | 0.5177 [0.5111, 0.5242] | 0.4989 [0.4914, 0.5061] | 0.5166 [0.5098, 0.5235] | 0.4980 [0.4901, 0.5059] |
| Y>=3 | 0.2756 [0.2653, 0.2864] | 0.2623 [0.2515, 0.2733] | 0.2747 [0.2650, 0.2853] | 0.2616 [0.2512, 0.2720] |

Brier scores follow the same ordering.

What the numbers say:

- **Player history beats the position mean.** B1 has a lower log-loss than B0 at every threshold (the intervals are separate for Y>=1 and Y>=2 and overlap slightly for Y>=3), and M2 improves on M1 by 0.013 to 0.019 in pooled log-loss (every paired interval is below zero). Structural features alone (M1) are barely better than the position mean.
- **Structural features add a small gain on top of history.** M2 minus B1 in log-loss, pooled: Y>=1 -0.0013 [-0.0022, -0.0003]; Y>=2 -0.0009 [-0.0019, +0.0002]; Y>=3 -0.0007 [-0.0016, +0.0002]. The gain is statistically detectable for `P(Y>=1)` and not for the higher thresholds. Brier differences are at most 0.0007 pooled. Per league, only Serie A is consistently better; the other four leagues are inside the noise. Using actual minutes (a diagnostic) the Y>=2 gain also clears zero.
- **The structural terms have the expected signs.** In M2 the referee feature (+0.66, SE 0.15) and the opponent's fouls-drawn feature (+0.93, SE 0.08) are clearly positive, home is slightly negative (-0.034, SE 0.012), and league and position terms vanish once the player rate is included. The coefficient on the log B1 rate is 1.095 (SE 0.028), slightly above 1, so B1 shrinks player rates a little too much.
- **Calibration drifts at high thresholds.** M2 over-predicts in the upper deciles, more so at higher `k`:

| decile | Y>=1 pred / obs | Y>=2 pred / obs | Y>=3 pred / obs |
|---|---|---|---|
| 1 | 0.052 / 0.057 | 0.008 / 0.011 | 0.001 / 0.003 |
| 5 | 0.595 / 0.576 | 0.238 / 0.215 | 0.072 / 0.058 |
| 9 | 0.738 / 0.714 | 0.399 / 0.346 | 0.169 / 0.129 |
| 10 | 0.806 / 0.786 | 0.503 / 0.443 | 0.254 / 0.219 |

  Part of this is drift in the data: fouls per 90 fell from 1.079 in the training period to 1.053 in the validation period. Decile 1 is mostly goalkeepers.

Limits of these results:

- There is no starter flag, so scoring uses rows with at least 45 minutes as an approximation. This conditions on minutes played, which is not known before kickoff, and is optimistic for a pre-match setting.
- About half of the `fouls_committed` values are missing and are treated as zero. This was checked on a sample of fixtures, not for every league.
- One season and one data provider; no result here says anything about other seasons, other leagues or other data sources.
- Intervals are not corrected for multiple comparisons, and the per-league differences are small relative to their intervals.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests use small hand-written synthetic fixtures in `tests/fixtures/` and the synthetic generator; no data or real API responses are stored in the repository. One test fits the models to generated data and checks that the generating coefficients are recovered within a few standard errors.

## Data note

You need your own API-Football key. No data is redistributed: `data/` is git-ignored, and raw payloads are never committed. Check the provider's terms before sharing anything derived from its data.

## Limitations

- The models predict a rate per 90 minutes and take minutes as given (a training mean in the headline setting). Lineup and substitution uncertainty is not modelled.
- Player history is within one season, so early-season predictions rely mostly on the position prior.
- The referee and opponent features are shrunk historical averages and carry their own noise.
- The negative binomial dispersion is a single constant per model, which is one reason the upper tail is over-predicted.
- Results come from one provider's statistics, including its handling of missing fouls values.

## Layout

- `src/fouls/`: `apifootball`, `parse`, `store`, `ingest`, `check`, `models`, `evaluation`, `synth`, `demo`, `scope`, `db`, `envfile`, `logs`, `timeutil`, and the command line in `__main__`.
- `config/stats_scope.toml`: leagues and seasons to ingest.
- `migrations/`: SQL schema scripts.
- `docs/evaluation.md`: methodology.
- `tests/`: pytest suite and fixtures.
