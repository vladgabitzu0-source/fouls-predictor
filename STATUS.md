# Status

## Done

- Task 1: skeleton and adapted code.
  - Package `fouls` with API client, parsers, SQLite store, resumable ingestion, team-total check, count models and evaluation report.
  - Commands: `stats-ingest`, `stats-check`, `evaluate`.
- Task 2: synthetic data, demo and documentation.
  - `src/fouls/synth.py` generates a synthetic league (teams, referees of different strictness, players with positions and true per-90 rates, two seasons) from a known negative binomial model into the same SQLite schema.
  - `python -m fouls demo` writes `data/demo.db`, runs the evaluation and prints a summary with the generating values; offline, no API key.
  - Parameter-recovery tests in `tests/test_synth.py`: position and home coefficients within a few standard errors, dispersion recovered when player rates are equal.
  - `docs/evaluation.md` (methodology) and `README.md` (architecture, install, results on real data, limits).

## Next

- Re-run `evaluate` on current data and refresh the README Results section.
- Check null handling of `fouls_committed` per league, not only on a sample.
- Add a starter flag or lineup data to replace the 45-minute approximation.
