from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from fouls import models as skill


def make_rows(records: list[tuple]) -> skill.Rows:
    return skill.rows_from_records(records)


def record(fixture: int, kickoff: str, player: int, team: int, opponent: int, minutes: float, y: int, referee: str = "R", league: int = 39, position: str = "M", drawn: int = 0, home: int = 1) -> tuple:
    return (fixture, kickoff, league, player, team, opponent, position, minutes, y, drawn, home, referee)


def test_nb_tail_probabilities_match_direct_pmf() -> None:
    mu = np.array([0.3, 1.2, 2.5])
    alpha = 0.4
    r = 1.0 / alpha
    tails = skill.nb_tail_probabilities(mu, alpha)
    p0 = (r / (r + mu)) ** r
    p1 = p0 * r * mu / (r + mu)
    p2 = p1 * (r + 1) / 2 * mu / (r + mu)
    assert np.allclose(tails[:, 0], 1 - p0)
    assert np.allclose(tails[:, 1], 1 - p0 - p1)
    assert np.allclose(tails[:, 2], 1 - p0 - p1 - p2)
    assert np.all(np.diff(tails, axis=1) < 0)


def test_negative_binomial_fit_recovers_parameters() -> None:
    rng = np.random.default_rng(1)
    n = 20000
    feature = rng.normal(size=n)
    minutes = rng.uniform(20, 90, size=n)
    offset = np.log(minutes / 90.0)
    true_beta = np.array([0.1, 0.5])
    true_alpha = 0.3
    x = np.column_stack([np.ones(n), feature])
    mu = np.exp(x @ true_beta + offset)
    r = 1.0 / true_alpha
    y = rng.poisson(rng.gamma(r, mu / r)).astype(float)
    model = skill.fit_negative_binomial(x, y, offset, ("intercept", "feature"))
    assert np.allclose(model.coefficients, true_beta, atol=0.05)
    assert abs(model.alpha - true_alpha) < 0.05


def test_train_mask_splits_by_kickoff_order() -> None:
    records = [record(f, f"2024-09-{f:02d}T15:00:00Z", 1, 1, 2, 90, 0) for f in (5, 1, 3, 2, 4, 6, 7, 8, 9, 10)]
    rows = make_rows(sorted(records, key=lambda r: r[1]))
    mask = skill.train_row_mask(rows, 0.6)
    assert sorted(rows.fixture_id[mask].tolist()) == [1, 2, 3, 4, 5, 6]
    assert rows.kickoff[mask].max() < rows.kickoff[~mask].min()


def test_loo_ratio_excludes_own_observation_and_ignores_validation() -> None:
    entity = np.array([0, 0, 0, 0])
    value = np.array([10.0, 20.0, 30.0, 1000.0])
    is_train = np.array([True, True, True, False])
    prior = np.full(4, 20.0)
    ratio = skill.loo_shrunk_log_ratio(entity, value, is_train, prior, strength=2.0)
    assert np.isclose(ratio[0], np.log((50.0 + 40.0) / 4.0 / 20.0))
    assert np.isclose(ratio[3], np.log((60.0 + 40.0) / 5.0 / 20.0))


def test_player_history_uses_only_previous_rows() -> None:
    rows = make_rows(
        [
            record(1, "2024-09-01T15:00:00Z", 7, 1, 2, 90, 3),
            record(2, "2024-09-08T15:00:00Z", 7, 1, 2, 45, 1),
            record(3, "2024-09-15T15:00:00Z", 7, 1, 2, 90, 5),
        ]
    )
    previous_y, previous_exposure = skill.player_history(rows)
    assert previous_y.tolist() == [0.0, 3.0, 4.0]
    assert previous_exposure.tolist() == [0.0, 1.0, 1.5]
    rate = skill.shrunk_rate(np.full(3, 1.0), previous_y, previous_exposure, 1.0)
    assert np.allclose(rate, [1.0, 2.0, 5.0 / 2.5])


def test_bootstrap_interval_brackets_estimate_and_resamples_matches() -> None:
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(200), 5)
    terms = rng.normal(1.0, 0.5, size=len(clusters))
    estimate, low, high = skill.cluster_bootstrap_mean(terms, clusters, rng, replicates=500)
    assert np.isclose(estimate, terms.mean())
    assert low < estimate < high
    assert high - low < 0.2


def test_calibration_deciles_partition_rows() -> None:
    p = np.linspace(0.01, 0.99, 100)
    y = (p > 0.5).astype(float)
    bins = skill.calibration_deciles(p, y)
    assert sum(n for n, _, _ in bins) == 100
    assert bins[0][2] == 0.0 and bins[-1][2] == 1.0


def test_load_rows_is_read_only_and_null_counts_as_zero(tmp_path: Path) -> None:
    db = tmp_path / "stats.db"
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, league_id INT, season INT, kickoff_utc TEXT,
            home_team_id INT, away_team_id INT, referee TEXT, status TEXT);
        CREATE TABLE player_match (fixture_id INT, player_id INT, player_name TEXT, team_id INT, position TEXT,
            minutes INT, fouls_committed INT, fouls_drawn INT, committed_was_null INT);
        INSERT INTO fixtures VALUES (1, 39, 2024, '2024-08-17T14:00:00Z', 10, 20, 'A. Ref', 'FT');
        INSERT INTO player_match VALUES (1, 1, 'a', 10, 'D', 90, NULL, NULL, 1);
        INSERT INTO player_match VALUES (1, 2, 'b', 20, 'F', 60, 2, 1, 0);
        INSERT INTO player_match VALUES (1, 3, 'c', 20, 'F', 0, NULL, NULL, 1);
        """
    )
    connection.commit()
    connection.close()
    rows = skill.load_rows(db, (39,), 2024)
    assert rows.y.tolist() == [0, 2]
    assert rows.home.tolist() == [1, 0]
    assert rows.opp_team_id.tolist() == [20, 10]
    assert skill.null_counts(db, (39,), 2024) == {39: (2, 1)}
    try:
        skill.open_readonly(db).execute("INSERT INTO fixtures VALUES (2, 39, 2024, 'x', 1, 2, NULL, 'FT')")
    except sqlite3.OperationalError:
        return
    raise AssertionError("read-only connection accepted a write")


def test_models_run_end_to_end_on_simulated_matches() -> None:
    rng = np.random.default_rng(5)
    records = []
    for fixture in range(1, 61):
        kickoff = f"2024-{9 + fixture // 31:02d}-{fixture % 28 + 1:02d}T15:00:00Z"
        teams = (1, 2, 3, 4)
        first = teams[fixture % 4]
        second = teams[(fixture + 1 + fixture // 4) % 4]
        if second == first:
            second = teams[(teams.index(first) + 1) % 4]
        for team, opponent, home in ((first, second, 1), (second, first, 0)):
            for slot in range(11):
                player = team * 100 + slot
                position = "GDMF"[(slot + team) % 4 if slot else 0]
                rate = 0.3 + 0.08 * slot * (1 + team % 3)
                minutes = int(rng.choice([90, 90, 70, 45]))
                records.append(record(fixture, kickoff, player, team, opponent, minutes, int(rng.poisson(rate * minutes / 90)), referee=f"R{fixture % 5}", position=position, drawn=int(rng.poisson(1 + team % 2)), home=home))
    rows = make_rows(sorted(records, key=lambda r: (r[1], r[0])))
    is_train = skill.train_row_mask(rows, 0.65)
    b0 = skill.fit_baseline_b0(rows, is_train)
    scores = skill.tune_shrinkage(rows, is_train, folds=3)
    strength = max(scores, key=scores.get)
    b1 = skill.fit_baseline_b1(rows, is_train, strength)
    m1, model = skill.fit_model_m1(rows, is_train, (39,))
    m2, model2 = skill.fit_model_m2(rows, is_train, (39,), b1.rate_per_90)
    held = ~is_train
    for fit in (b0, b1, m1, m2):
        probabilities = skill.predict(skill.Fit(fit.rate_per_90[held], fit.alpha), rows.minutes[held])
        assert probabilities.shape == (held.sum(), 3)
        assert np.all((probabilities > 0) & (probabilities < 1))
    assert strength in skill.SHRINK_GRID
    assert model.alpha > 0
    assert model2.names[-1] == "log_b1_rate"
    assert len(model2.standard_errors) == len(model2.coefficients)
    assert np.all(model2.standard_errors > 0)


def test_time_ordered_chunks_cover_train_only_and_follow_time() -> None:
    records = [record(f, f"2024-09-{f:02d}T15:00:00Z", 1, 1, 2, 90, 0) for f in range(1, 21)]
    rows = make_rows(records)
    is_train = skill.train_row_mask(rows, 0.5)
    chunk = skill.time_ordered_chunks(rows, is_train, 5)
    assert set(chunk[~is_train].tolist()) == {-1}
    assert chunk[is_train].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def simulated_players(rate_for_player, seed: int) -> skill.Rows:
    rng = np.random.default_rng(seed)
    records = []
    for fixture in range(1, 101):
        kickoff = f"2024-{9 + fixture // 28:02d}-{fixture % 28 + 1:02d}T15:00:00Z"
        for player in range(1, 9):
            records.append(record(fixture, kickoff, player, 1, 2, 90, int(rng.poisson(rate_for_player(player)))))
    return make_rows(sorted(records, key=lambda r: (r[1], r[0])))


def test_tuning_prefers_strong_shrinkage_when_players_are_identical() -> None:
    rows = simulated_players(lambda player: 1.0, 11)
    is_train = skill.train_row_mask(rows, 0.8)
    scores = skill.tune_shrinkage(rows, is_train, folds=4)
    assert max(scores, key=scores.get) >= 16.0


def test_tuning_prefers_weak_shrinkage_when_players_differ() -> None:
    rows = simulated_players(lambda player: 0.2 * player ** 1.2, 12)
    is_train = skill.train_row_mask(rows, 0.8)
    scores = skill.tune_shrinkage(rows, is_train, folds=4)
    assert max(scores, key=scores.get) <= 4.0


def test_standard_errors_shrink_with_sample_size() -> None:
    rng = np.random.default_rng(2)
    errors = []
    for n in (500, 8000):
        x = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = rng.poisson(np.exp(x @ np.array([0.0, 0.3]))).astype(float)
        errors.append(skill.fit_negative_binomial(x, y, np.zeros(n), ("a", "b")).standard_errors[1])
    assert errors[1] < errors[0] / 3
