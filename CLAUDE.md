# fouls-predictor

Predict how many fouls a player commits in a match from historical player statistics, and evaluate the predictions honestly. Purely football statistics and prediction. Public portfolio project.

## Rules

- Windows and PowerShell only. Python 3 in `.venv`.
- No inline comments. Type hints. Small pure functions. pytest.
- Data source is API-Football only. The key comes from `.env` as `API_FOOTBALL_KEY` and is never printed, logged or committed.
- Never commit data, raw payloads or real API responses. Tests use small hand-written synthetic fixtures in `tests/fixtures/`.
- Do not commit unless asked.

## Layout

- `src/fouls/` package: `apifootball` client, `parse`, `store` (SQLite), `ingest`, `check`, `models`, `evaluation`, `synth`, `demo`, `scope`, `db`, `envfile`, `logs`, `timeutil`, `__main__` (commands `stats-ingest`, `stats-check`, `evaluate`, `demo`).
- `config/stats_scope.toml` leagues and seasons to ingest.
- `migrations/` SQL schema scripts.
- `tests/` pytest suite and synthetic fixtures. `STATUS.md` current state.

## Definition of done

- `.\.venv\Scripts\python.exe -m pytest -q` passes.
- `STATUS.md` is updated.
