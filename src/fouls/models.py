from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

POSITIONS = ("G", "D", "M", "F")
THRESHOLDS = (1, 2, 3)
STARTER_PROXY_MINUTES = 45
SHRINK_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
CV_FOLDS = 5
LOG_ALPHA_BOUNDS = (-7.0, 3.0)
PROB_EPS = 1e-9


@dataclass(frozen=True)
class Rows:
    fixture_id: np.ndarray
    kickoff: np.ndarray
    league: np.ndarray
    player_id: np.ndarray
    team_id: np.ndarray
    opp_team_id: np.ndarray
    position: np.ndarray
    minutes: np.ndarray
    y: np.ndarray
    drawn: np.ndarray
    home: np.ndarray
    referee: np.ndarray

    def __len__(self) -> int:
        return len(self.fixture_id)

    def select(self, mask: np.ndarray) -> Rows:
        return Rows(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})


@dataclass(frozen=True)
class Fit:
    rate_per_90: np.ndarray
    alpha: float


@dataclass(frozen=True)
class NBModel:
    coefficients: np.ndarray
    names: tuple[str, ...]
    alpha: float
    standard_errors: np.ndarray


def open_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def load_rows(db_path: Path, leagues: tuple[int, ...], season: int) -> Rows:
    marks = ",".join("?" for _ in leagues)
    sql = f"""
        SELECT f.fixture_id, f.kickoff_utc, f.league_id, p.player_id, p.team_id,
               CASE WHEN p.team_id = f.home_team_id THEN f.away_team_id ELSE f.home_team_id END,
               p.position, p.minutes, COALESCE(p.fouls_committed, 0), COALESCE(p.fouls_drawn, 0),
               CASE WHEN p.team_id = f.home_team_id THEN 1 ELSE 0 END, COALESCE(f.referee, '')
        FROM player_match p JOIN fixtures f ON f.fixture_id = p.fixture_id
        WHERE f.season = ? AND f.league_id IN ({marks}) AND p.minutes > 0 AND p.position IS NOT NULL
        ORDER BY f.kickoff_utc, f.fixture_id, p.player_id
    """
    connection = open_readonly(db_path)
    try:
        records = connection.execute(sql, (season, *leagues)).fetchall()
    finally:
        connection.close()
    return rows_from_records(records)


def rows_from_records(records: list[tuple]) -> Rows:
    columns = list(zip(*records)) if records else [() for _ in range(12)]
    return Rows(
        fixture_id=np.array(columns[0], dtype=np.int64),
        kickoff=np.array(columns[1], dtype=object),
        league=np.array(columns[2], dtype=np.int64),
        player_id=np.array(columns[3], dtype=np.int64),
        team_id=np.array(columns[4], dtype=np.int64),
        opp_team_id=np.array(columns[5], dtype=np.int64),
        position=np.array(columns[6], dtype=object),
        minutes=np.array(columns[7], dtype=float),
        y=np.array(columns[8], dtype=np.int64),
        drawn=np.array(columns[9], dtype=np.int64),
        home=np.array(columns[10], dtype=np.int64),
        referee=np.array(columns[11], dtype=object),
    )


def null_counts(db_path: Path, leagues: tuple[int, ...], season: int) -> dict[int, tuple[int, int]]:
    marks = ",".join("?" for _ in leagues)
    sql = f"""
        SELECT f.league_id, COUNT(*), SUM(p.fouls_committed IS NULL)
        FROM player_match p JOIN fixtures f ON f.fixture_id = p.fixture_id
        WHERE f.season = ? AND f.league_id IN ({marks}) AND p.minutes > 0
        GROUP BY f.league_id
    """
    connection = open_readonly(db_path)
    try:
        return {league: (total, nulls) for league, total, nulls in connection.execute(sql, (season, *leagues))}
    finally:
        connection.close()


def train_row_mask(rows: Rows, train_fraction: float) -> np.ndarray:
    kickoff_by_fixture = {int(f): str(k) for f, k in zip(rows.fixture_id, rows.kickoff)}
    ordered = sorted(kickoff_by_fixture, key=lambda f: (kickoff_by_fixture[f], f))
    train_ids = ordered[: int(len(ordered) * train_fraction)]
    return np.isin(rows.fixture_id, np.array(train_ids, dtype=np.int64))


def loo_shrunk_log_ratio(
    entity: np.ndarray, value: np.ndarray, is_train: np.ndarray, prior_mean: np.ndarray, strength: float
) -> np.ndarray:
    size = int(entity.max()) + 1
    weight = is_train.astype(float)
    total = np.bincount(entity, weights=value * weight, minlength=size)
    count = np.bincount(entity, weights=weight, minlength=size)
    own_value = value * weight
    rate = (total[entity] - own_value + strength * prior_mean) / (count[entity] - weight + strength)
    return np.log(rate / prior_mean)


def codes(values: list) -> np.ndarray:
    index: dict = {}
    return np.array([index.setdefault(v, len(index)) for v in values], dtype=np.int64)


def league_means(leagues: np.ndarray, value: np.ndarray, is_train: np.ndarray) -> np.ndarray:
    means = {}
    for league in np.unique(leagues):
        selected = (leagues == league) & is_train
        means[league] = float(value[selected].mean())
    return np.array([means[league] for league in leagues])


def context_features(rows: Rows, is_train_row: np.ndarray, referee_strength: float, team_strength: float) -> tuple[np.ndarray, np.ndarray]:
    fixtures: dict[int, list] = {}
    team_drawn: dict[tuple[int, int], int] = {}
    for fixture, league, referee, y, drawn, team, train in zip(
        rows.fixture_id, rows.league, rows.referee, rows.y, rows.drawn, rows.team_id, is_train_row
    ):
        entry = fixtures.setdefault(int(fixture), [int(league), str(referee), 0, bool(train)])
        entry[2] += int(y)
        key = (int(fixture), int(team))
        team_drawn[key] = team_drawn.get(key, 0) + int(drawn)
    fixture_ids = list(fixtures)
    fixture_league = np.array([fixtures[f][0] for f in fixture_ids])
    fixture_total = np.array([fixtures[f][2] for f in fixture_ids], dtype=float)
    fixture_train = np.array([fixtures[f][3] for f in fixture_ids])
    referee_feature = loo_shrunk_log_ratio(
        codes([fixtures[f][1] for f in fixture_ids]),
        fixture_total,
        fixture_train,
        league_means(fixture_league, fixture_total, fixture_train),
        referee_strength,
    )
    referee_by_fixture = dict(zip(fixture_ids, referee_feature))
    team_keys = list(team_drawn)
    team_train = np.array([fixtures[k[0]][3] for k in team_keys])
    team_league = np.array([fixtures[k[0]][0] for k in team_keys])
    team_value = np.array([team_drawn[k] for k in team_keys], dtype=float)
    team_feature = loo_shrunk_log_ratio(
        codes([k[1] for k in team_keys]),
        team_value,
        team_train,
        league_means(team_league, team_value, team_train),
        team_strength,
    )
    drawn_by_team_match = dict(zip(team_keys, team_feature))
    referee_column = np.array([referee_by_fixture[int(f)] for f in rows.fixture_id])
    opponent_column = np.array([drawn_by_team_match[(int(f), int(t))] for f, t in zip(rows.fixture_id, rows.opp_team_id)])
    return referee_column, opponent_column


def design_matrix(
    rows: Rows, leagues: tuple[int, ...], referee_feature: np.ndarray, opponent_feature: np.ndarray
) -> tuple[np.ndarray, tuple[str, ...]]:
    columns = [np.ones(len(rows))]
    names = ["intercept"]
    for position in POSITIONS[1:]:
        columns.append((rows.position == position).astype(float))
        names.append(f"pos_{position}")
    for league in leagues[1:]:
        columns.append((rows.league == league).astype(float))
        names.append(f"league_{league}")
    columns += [rows.home.astype(float), referee_feature, opponent_feature]
    names += ["home", "referee_log_ratio", "opp_drawn_log_ratio"]
    return np.column_stack(columns), tuple(names)


def nb_loglik(y: np.ndarray, mu: np.ndarray, alpha: float) -> float:
    r = 1.0 / alpha
    accumulated = np.zeros(len(y))
    for step in range(int(y.max()) if len(y) else 0):
        accumulated += np.where(y > step, np.log(r + step), 0.0)
    return float(np.sum(accumulated + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def maximize_scalar(objective, low: float, high: float, iterations: int = 60) -> float:
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = low, high
    a = right - ratio * (right - left)
    b = left + ratio * (right - left)
    fa, fb = objective(a), objective(b)
    for _ in range(iterations):
        if fa < fb:
            left, a, fa = a, b, fb
            b = left + ratio * (right - left)
            fb = objective(b)
        else:
            right, b, fb = b, a, fa
            a = right - ratio * (right - left)
            fa = objective(a)
    return (left + right) / 2.0


def fit_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    best = maximize_scalar(lambda log_alpha: nb_loglik(y, mu, math.exp(log_alpha)), *LOG_ALPHA_BOUNDS)
    return math.exp(best)


def irls_step(x: np.ndarray, y: np.ndarray, offset: np.ndarray, beta: np.ndarray, alpha: float) -> np.ndarray:
    eta = np.clip(x @ beta + offset, -20.0, 20.0)
    mu = np.exp(eta)
    weight = mu / (1.0 + alpha * mu)
    working = eta - offset + (y - mu) / mu
    gram = x.T @ (x * weight[:, None]) + 1e-8 * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ (weight * working))


def fit_negative_binomial(
    x: np.ndarray, y: np.ndarray, offset: np.ndarray, names: tuple[str, ...], rounds: int = 30
) -> NBModel:
    beta = np.zeros(x.shape[1])
    beta[0] = math.log(max(y.sum(), 1) / np.exp(offset).sum())
    alpha = 0.1
    for _ in range(rounds):
        previous_beta, previous_alpha = beta.copy(), alpha
        for _ in range(15):
            updated = irls_step(x, y, offset, beta, alpha)
            converged = np.max(np.abs(updated - beta)) < 1e-9
            beta = updated
            if converged:
                break
        mu = np.exp(np.clip(x @ beta + offset, -20.0, 20.0))
        alpha = fit_alpha(y, mu)
        if np.max(np.abs(beta - previous_beta)) < 1e-7 and abs(alpha - previous_alpha) < 1e-6:
            break
    return NBModel(beta, names, alpha, standard_errors(x, offset, beta, alpha))


def standard_errors(x: np.ndarray, offset: np.ndarray, beta: np.ndarray, alpha: float) -> np.ndarray:
    mu = np.exp(np.clip(x @ beta + offset, -20.0, 20.0))
    weight = mu / (1.0 + alpha * mu)
    return np.sqrt(np.diag(np.linalg.inv(x.T @ (x * weight[:, None]))))


def nb_tail_probabilities(mu: np.ndarray, alpha: float, thresholds: tuple[int, ...] = THRESHOLDS) -> np.ndarray:
    r = 1.0 / alpha
    ratio = mu / (r + mu)
    pmf = np.exp(r * np.log(r / (r + mu)))
    cumulative = pmf.copy()
    tails = {}
    for count in range(max(thresholds)):
        tails[count + 1] = 1.0 - cumulative
        pmf = pmf * (r + count) / (count + 1) * ratio
        cumulative = cumulative + pmf
    return np.column_stack([np.clip(tails[k], PROB_EPS, 1.0 - PROB_EPS) for k in thresholds])


def position_rates(rows: Rows, mask: np.ndarray) -> dict[tuple[int, str], float]:
    rates = {}
    for league in np.unique(rows.league):
        for position in POSITIONS:
            selected = mask & (rows.league == league) & (rows.position == position)
            exposure = rows.minutes[selected].sum()
            rates[(int(league), position)] = 90.0 * rows.y[selected].sum() / exposure if exposure > 0 else 0.0
    return rates


def lookup(rows: Rows, table: dict[tuple[int, str], float]) -> np.ndarray:
    return np.array([table[(int(l), str(p))] for l, p in zip(rows.league, rows.position)])


def player_history(rows: Rows) -> tuple[np.ndarray, np.ndarray]:
    seen: dict[int, list[float]] = {}
    previous_y = np.zeros(len(rows))
    previous_exposure = np.zeros(len(rows))
    for index, (player, minutes, y) in enumerate(zip(rows.player_id, rows.minutes, rows.y)):
        history = seen.setdefault(int(player), [0.0, 0.0])
        previous_y[index], previous_exposure[index] = history
        history[0] += float(y)
        history[1] += float(minutes) / 90.0
    return previous_y, previous_exposure


def shrunk_rate(prior: np.ndarray, previous_y: np.ndarray, previous_exposure: np.ndarray, strength: float) -> np.ndarray:
    return (previous_y + strength * prior) / (previous_exposure + strength)


def fit_baseline_b0(rows: Rows, is_train: np.ndarray) -> Fit:
    rate = lookup(rows, position_rates(rows, is_train))
    mu_train = rate[is_train] * rows.minutes[is_train] / 90.0
    return Fit(rate, fit_alpha(rows.y[is_train], mu_train))


def time_ordered_chunks(rows: Rows, is_train: np.ndarray, chunks: int) -> np.ndarray:
    kickoff_by_fixture = {int(f): str(k) for f, k in zip(rows.fixture_id[is_train], rows.kickoff[is_train])}
    ordered = sorted(kickoff_by_fixture, key=lambda f: (kickoff_by_fixture[f], f))
    chunk_of = {fixture: rank * chunks // len(ordered) for rank, fixture in enumerate(ordered)}
    return np.array([chunk_of.get(int(f), -1) for f in rows.fixture_id])


def tune_shrinkage(rows: Rows, is_train: np.ndarray, folds: int = CV_FOLDS) -> dict[float, float]:
    chunk = time_ordered_chunks(rows, is_train, folds + 1)
    previous_y, previous_exposure = player_history(rows)
    scores = {strength: 0.0 for strength in SHRINK_GRID}
    for fold in range(1, folds + 1):
        fit_part = (chunk >= 0) & (chunk < fold)
        held_part = chunk == fold
        prior = lookup(rows, position_rates(rows, fit_part))
        for strength in SHRINK_GRID:
            rate = shrunk_rate(prior, previous_y, previous_exposure, strength)
            mu = np.maximum(rate * rows.minutes / 90.0, 1e-6)
            alpha = fit_alpha(rows.y[fit_part], mu[fit_part])
            scores[strength] += nb_loglik(rows.y[held_part], mu[held_part], alpha)
    return scores


def fit_baseline_b1(rows: Rows, is_train: np.ndarray, strength: float) -> Fit:
    prior = lookup(rows, position_rates(rows, is_train))
    previous_y, previous_exposure = player_history(rows)
    rate = shrunk_rate(prior, previous_y, previous_exposure, strength)
    mu_train = np.maximum(rate[is_train] * rows.minutes[is_train] / 90.0, 1e-6)
    return Fit(rate, fit_alpha(rows.y[is_train], mu_train))


def fit_glm(
    rows: Rows,
    is_train: np.ndarray,
    leagues: tuple[int, ...],
    extra: tuple[tuple[str, np.ndarray], ...] = (),
    referee_strength: float = 10.0,
    team_strength: float = 10.0,
) -> tuple[Fit, NBModel]:
    referee_feature, opponent_feature = context_features(rows, is_train, referee_strength, team_strength)
    x, names = design_matrix(rows, leagues, referee_feature, opponent_feature)
    if extra:
        x = np.column_stack([x, *[column for _, column in extra]])
        names = names + tuple(name for name, _ in extra)
    offset = np.log(rows.minutes / 90.0)
    model = fit_negative_binomial(x[is_train], rows.y[is_train].astype(float), offset[is_train], names)
    return Fit(np.exp(x @ model.coefficients), model.alpha), model


def fit_model_m1(rows: Rows, is_train: np.ndarray, leagues: tuple[int, ...]) -> tuple[Fit, NBModel]:
    return fit_glm(rows, is_train, leagues)


def fit_model_m2(rows: Rows, is_train: np.ndarray, leagues: tuple[int, ...], b1_rate: np.ndarray) -> tuple[Fit, NBModel]:
    return fit_glm(rows, is_train, leagues, extra=(("log_b1_rate", np.log(b1_rate)),))


def expected_minutes(rows: Rows, is_train: np.ndarray, floor: float = STARTER_PROXY_MINUTES) -> np.ndarray:
    table = {}
    for league in np.unique(rows.league):
        for position in POSITIONS:
            selected = is_train & (rows.minutes >= floor) & (rows.league == league) & (rows.position == position)
            table[(int(league), position)] = float(rows.minutes[selected].mean()) if selected.any() else 90.0
    return lookup(rows, table)


def predict(fit: Fit, minutes: np.ndarray) -> np.ndarray:
    mu = np.maximum(fit.rate_per_90 * minutes / 90.0, 1e-6)
    return nb_tail_probabilities(mu, fit.alpha)


def outcomes(rows: Rows) -> np.ndarray:
    return np.column_stack([(rows.y >= k).astype(float) for k in THRESHOLDS])


def log_loss_terms(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def brier_terms(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (p - y) ** 2


def cluster_bootstrap_mean(
    terms: np.ndarray, clusters: np.ndarray, rng: np.random.Generator, replicates: int = 2000
) -> tuple[float, float, float]:
    _, cluster_index = np.unique(clusters, return_inverse=True)
    size = int(cluster_index.max()) + 1
    sums = np.bincount(cluster_index, weights=terms, minlength=size)
    counts = np.bincount(cluster_index, minlength=size).astype(float)
    draws = rng.integers(0, size, size=(replicates, size))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def calibration_deciles(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[tuple[int, float, float]]:
    order = np.argsort(p, kind="stable")
    return [(len(part), float(p[part].mean()), float(y[part].mean())) for part in np.array_split(order, bins)]
