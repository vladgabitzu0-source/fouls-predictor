from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from fouls import demo, models as skill, synth
from fouls.__main__ import build_parser

SEASON = 2024


def generate_rows(tmp_path: Path, params: synth.SynthParams) -> tuple[Path, skill.Rows]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "synthetic.db"
    synth.generate(path, params)
    return path, skill.load_rows(path, (params.league_id,), SEASON)


def fit_all_train(rows: skill.Rows, params: synth.SynthParams) -> skill.NBModel:
    _, model = skill.fit_model_m1(rows, np.ones(len(rows), dtype=bool), (params.league_id,))
    return model


def test_round_robin_pairs_every_team_once_per_round_and_every_pair_once() -> None:
    rounds = synth.round_robin(list(range(1, 21)))
    assert len(rounds) == 19
    for matches in rounds:
        assert sorted(team for match in matches for team in match) == list(range(1, 21))
    pairs = [frozenset(match) for matches in rounds for match in matches]
    assert len(pairs) == len(set(pairs)) == 190


def test_lineup_has_eleven_starters_and_consistent_minutes() -> None:
    rng = np.random.default_rng(3)
    squad = synth.build_squad(1, rng, 0.3)
    minutes = synth.lineup_minutes(squad, rng)
    assert sum(1 for value in minutes.values() if value == 90) >= 8
    assert sum(minutes.values()) == 11 * 90
    assert len(minutes) == 11 + synth.SUBSTITUTIONS


def test_generation_is_deterministic_and_drawn_matches_opponent_fouls(tmp_path: Path) -> None:
    params = synth.SynthParams(n_teams=6, seasons=(SEASON,))
    first, _ = generate_rows(tmp_path / "first", params)
    second, _ = generate_rows(tmp_path / "second", params)
    query = "SELECT * FROM player_match ORDER BY fixture_id, player_id"
    with sqlite3.connect(first) as one, sqlite3.connect(second) as two:
        assert one.execute(query).fetchall() == two.execute(query).fetchall()
        mismatches = one.execute(
            "SELECT COUNT(*) FROM ("
            "SELECT fixture_id, team_id, SUM(fouls_drawn) AS drawn, SUM(COALESCE(fouls_committed, 0)) AS committed "
            "FROM player_match GROUP BY fixture_id, team_id) a JOIN ("
            "SELECT fixture_id, team_id, SUM(fouls_drawn) AS drawn, SUM(COALESCE(fouls_committed, 0)) AS committed "
            "FROM player_match GROUP BY fixture_id, team_id) b "
            "ON a.fixture_id = b.fixture_id AND a.team_id < b.team_id WHERE a.drawn != b.committed OR b.drawn != a.committed"
        ).fetchone()[0]
    assert mismatches == 0


def test_zero_counts_are_hidden_as_null_only_when_zero(tmp_path: Path) -> None:
    params = synth.SynthParams(n_teams=6, seasons=(SEASON,), null_zero_share=1.0)
    path, _ = generate_rows(tmp_path, params)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM player_match WHERE committed_was_null = 1 AND fouls_committed IS NOT NULL").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM player_match WHERE fouls_committed = 0").fetchone()[0] == 0


def test_fitted_model_recovers_generating_coefficients(tmp_path: Path) -> None:
    params = synth.SynthParams(seasons=(SEASON,), player_sd=0.0)
    _, rows = generate_rows(tmp_path, params)
    model = fit_all_train(rows, params)
    truth = synth.true_coefficients(params)
    fitted = dict(zip(model.names, zip(model.coefficients, model.standard_errors)))
    for name, value in truth.items():
        estimate, error = fitted[name]
        assert error < 0.15
        assert abs(estimate - value) < 3.5 * error, name
    assert abs(model.alpha - params.alpha) < 0.02
    assert 0.6 < fitted["opp_drawn_log_ratio"][0] < 1.5
    assert 0.5 < fitted["referee_log_ratio"][0] < 2.0


def test_position_effects_survive_player_level_heterogeneity(tmp_path: Path) -> None:
    params = synth.SynthParams(seasons=(SEASON,))
    _, rows = generate_rows(tmp_path, params)
    model = fit_all_train(rows, params)
    truth = synth.true_coefficients(params)
    fitted = dict(zip(model.names, zip(model.coefficients, model.standard_errors)))
    for name, value in truth.items():
        estimate, error = fitted[name]
        assert abs(estimate - value) < 3.5 * error, name
    assert model.alpha > params.alpha


def test_player_history_coefficient_is_near_one_when_rates_vary_by_player(tmp_path: Path) -> None:
    params = synth.SynthParams(seasons=(SEASON,))
    _, rows = generate_rows(tmp_path, params)
    is_train = skill.train_row_mask(rows, 0.65)
    b1 = skill.fit_baseline_b1(rows, is_train, 8.0)
    _, model = skill.fit_model_m2(rows, is_train, (params.league_id,), b1.rate_per_90)
    estimate = dict(zip(model.names, model.coefficients))["log_b1_rate"]
    assert 0.6 < estimate < 1.5


def test_summary_selects_sections_and_reports_generating_values() -> None:
    params = synth.SynthParams()
    report = ["header", "", "### Data", "", "x", "### Coefficients (log scale)", "", "| a |", "### Other", "y"]
    lines = demo.summary_lines(report, params)
    assert "header" in lines
    assert "### Coefficients (log scale)" in lines
    assert "x" not in lines and "y" not in lines
    assert any(line.startswith("Generating values") for line in lines)


def test_demo_runs_offline_and_writes_database(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    assert demo.run_demo(tmp_path, synth.SynthParams(seed=5, n_teams=8)) == 0
    printed = capsys.readouterr().out
    assert (tmp_path / "demo.db").exists()
    assert "Generating values" in printed
    assert "M2" in printed and "B0" in printed


def test_demo_command_is_registered() -> None:
    assert build_parser().parse_args(["demo", "--seed", "3"]).seed == 3
