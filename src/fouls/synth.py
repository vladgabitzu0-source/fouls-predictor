from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from fouls.models import POSITIONS
from fouls.parse import FixtureRow, PlayerMatchRow
from fouls.store import counts, open_db, store_fixture_list, store_player_stats
from fouls.timeutil import utc_iso

BASE_RATES = {"G": 0.20, "D": 1.05, "M": 1.15, "F": 0.85}
SQUAD_SIZES = {"G": 3, "D": 7, "M": 7, "F": 6}
LINEUP_SIZES = {"G": 1, "D": 4, "M": 4, "F": 2}
DRAWN_WEIGHTS = {"G": 0.1, "D": 0.8, "M": 1.0, "F": 1.2}
ROTATION_DECAY = 0.6
SUBSTITUTIONS = 3
KICKOFF_HOURS = (13, 15, 17, 19)
ROUND_DAYS = 7
SEASON_START = (8, 12)


@dataclass(frozen=True)
class SynthParams:
    seed: int = 20260
    league_id: int = 900
    seasons: tuple[int, ...] = (2023, 2024)
    n_teams: int = 20
    n_referees: int = 24
    home_effect: float = -0.05
    referee_sd: float = 0.15
    team_draw_sd: float = 0.12
    player_sd: float = 0.35
    alpha: float = 0.05
    null_zero_share: float = 0.5


@dataclass(frozen=True)
class Player:
    player_id: int
    name: str
    team_id: int
    position: str
    rate_per_90: float


@dataclass(frozen=True)
class World:
    squads: dict[int, tuple[Player, ...]]
    referee_effect: dict[str, float]
    team_effect: dict[int, float]


def centered_normal(rng: np.random.Generator, size: int, sd: float) -> np.ndarray:
    draws = rng.normal(0.0, sd, size=size)
    return draws - draws.mean()


def true_coefficients(params: SynthParams) -> dict[str, float]:
    base = math.log(BASE_RATES["G"])
    coefficients = {"intercept": base}
    for position in POSITIONS[1:]:
        coefficients[f"pos_{position}"] = math.log(BASE_RATES[position]) - base
    coefficients["home"] = params.home_effect
    return coefficients


def build_squad(team_id: int, rng: np.random.Generator, player_sd: float) -> tuple[Player, ...]:
    players: list[Player] = []
    for position in POSITIONS:
        for _ in range(SQUAD_SIZES[position]):
            serial = len(players) + 1
            rate = BASE_RATES[position] * math.exp(rng.normal(0.0, player_sd) - player_sd**2 / 2.0)
            players.append(Player(team_id * 100 + serial, f"Player {team_id:02d}-{serial:02d}", team_id, position, rate))
    return tuple(players)


def build_world(params: SynthParams, rng: np.random.Generator) -> World:
    team_ids = list(range(1, params.n_teams + 1))
    referees = [f"Referee {index:02d}" for index in range(1, params.n_referees + 1)]
    referee_effect = dict(zip(referees, centered_normal(rng, params.n_referees, params.referee_sd).tolist()))
    team_effect = dict(zip(team_ids, centered_normal(rng, params.n_teams, params.team_draw_sd).tolist()))
    squads = {team_id: build_squad(team_id, rng, params.player_sd) for team_id in team_ids}
    return World(squads, referee_effect, team_effect)


def round_robin(team_ids: list[int]) -> list[list[tuple[int, int]]]:
    teams = list(team_ids)
    half = len(teams) // 2
    rounds: list[list[tuple[int, int]]] = []
    for index in range(len(teams) - 1):
        pairs = [(teams[i], teams[-1 - i]) for i in range(half)]
        rounds.append([pair if (index + i) % 2 == 0 else (pair[1], pair[0]) for i, pair in enumerate(pairs)])
        teams = [teams[0], teams[-1], *teams[1:-1]]
    return rounds


def season_schedule(team_ids: list[int], season: int, rng: np.random.Generator) -> list[tuple[datetime, int, int]]:
    first_leg = round_robin(team_ids)
    second_leg = [[(away, home) for home, away in matches] for matches in first_leg]
    start = datetime(season, *SEASON_START, tzinfo=timezone.utc)
    schedule: list[tuple[datetime, int, int]] = []
    for index, matches in enumerate(first_leg + second_leg):
        for home, away in matches:
            hour = KICKOFF_HOURS[int(rng.integers(len(KICKOFF_HOURS)))]
            schedule.append((start + timedelta(days=ROUND_DAYS * index, hours=hour), home, away))
    return sorted(schedule, key=lambda item: (item[0], item[1]))


def lineup_minutes(squad: tuple[Player, ...], rng: np.random.Generator) -> dict[int, int]:
    starters: list[Player] = []
    for position, size in LINEUP_SIZES.items():
        pool = [player for player in squad if player.position == position]
        weights = np.exp(-ROTATION_DECAY * np.arange(len(pool)))
        chosen = rng.choice(len(pool), size=size, replace=False, p=weights / weights.sum())
        starters += [pool[int(index)] for index in chosen]
    bench = [player for player in squad if player not in starters and player.position != "G"]
    outfield = [player for player in starters if player.position != "G"]
    entering = rng.choice(len(bench), size=SUBSTITUTIONS, replace=False)
    leaving = rng.choice(len(outfield), size=SUBSTITUTIONS, replace=False)
    minutes = {player.player_id: 90 for player in starters}
    for incoming, outgoing in zip(entering, leaving):
        minute = int(rng.integers(46, 86))
        minutes[outfield[int(outgoing)].player_id] = minute
        minutes[bench[int(incoming)].player_id] = 90 - minute
    return minutes


def expected_fouls(
    player: Player, minutes: int, is_home: bool, referee_effect: float, opponent_effect: float, home_effect: float
) -> float:
    log_multiplier = (home_effect if is_home else 0.0) + referee_effect + opponent_effect
    return player.rate_per_90 * minutes / 90.0 * math.exp(log_multiplier)


def draw_counts(rng: np.random.Generator, means: list[float], alpha: float) -> list[int]:
    r = 1.0 / alpha
    return [int(rng.negative_binomial(r, r / (r + mean))) for mean in means]


def assign_drawn(
    rng: np.random.Generator, total: int, opponents: list[Player], minutes: dict[int, int]
) -> dict[int, int]:
    weights = np.array([minutes[player.player_id] * DRAWN_WEIGHTS[player.position] for player in opponents])
    shares = rng.multinomial(total, weights / weights.sum())
    return {player.player_id: int(share) for player, share in zip(opponents, shares)}


def side_rows(
    world: World,
    params: SynthParams,
    rng: np.random.Generator,
    team_id: int,
    opponent_id: int,
    is_home: bool,
    referee: str,
) -> tuple[list[Player], dict[int, int], dict[int, int]]:
    minutes = lineup_minutes(world.squads[team_id], rng)
    players = [player for player in world.squads[team_id] if player.player_id in minutes]
    means = [
        expected_fouls(
            player,
            minutes[player.player_id],
            is_home,
            world.referee_effect[referee],
            world.team_effect[opponent_id],
            params.home_effect,
        )
        for player in players
    ]
    committed = dict(zip((player.player_id for player in players), draw_counts(rng, means, params.alpha)))
    return players, minutes, committed


def build_player_rows(
    fixture_id: int,
    params: SynthParams,
    rng: np.random.Generator,
    home: tuple[list[Player], dict[int, int], dict[int, int]],
    away: tuple[list[Player], dict[int, int], dict[int, int]],
) -> list[PlayerMatchRow]:
    drawn: dict[int, int] = {}
    for own, other in ((home, away), (away, home)):
        drawn.update(assign_drawn(rng, sum(own[2].values()), other[0], other[1]))
    return [
        player_row(fixture_id, player, side[1], side[2], drawn.get(player.player_id, 0), rng, params)
        for side in (home, away)
        for player in side[0]
    ]


def player_row(
    fixture_id: int,
    player: Player,
    minutes: dict[int, int],
    committed: dict[int, int],
    drawn: int,
    rng: np.random.Generator,
    params: SynthParams,
) -> PlayerMatchRow:
    count = committed[player.player_id]
    hidden = count == 0 and rng.random() < params.null_zero_share
    return PlayerMatchRow(
        fixture_id, player.player_id, player.name, player.team_id, player.position,
        minutes[player.player_id], None if hidden else count, drawn, 1 if hidden else 0,
    )


def generate(path: Path, params: SynthParams = SynthParams()) -> dict[str, int]:
    rng = np.random.default_rng(params.seed)
    world = build_world(params, rng)
    team_ids = sorted(world.squads)
    referees = sorted(world.referee_effect)
    connection = open_db(path)
    connection.execute("PRAGMA synchronous=OFF")
    try:
        next_id = 1
        for season in params.seasons:
            next_id = store_season(connection, params, world, rng, team_ids, referees, season, next_id)
        return counts(connection)
    finally:
        connection.close()


def store_season(
    connection: sqlite3.Connection,
    params: SynthParams,
    world: World,
    rng: np.random.Generator,
    team_ids: list[int],
    referees: list[str],
    season: int,
    first_id: int,
) -> int:
    fixtures: list[FixtureRow] = []
    player_rows: dict[int, list[PlayerMatchRow]] = {}
    schedule = season_schedule(team_ids, season, rng)
    for offset, (kickoff, home_id, away_id) in enumerate(schedule):
        fixture_id = first_id + offset
        referee = referees[int(rng.integers(len(referees)))]
        fixtures.append(FixtureRow(fixture_id, params.league_id, season, utc_iso(kickoff), home_id, away_id, referee, "FT"))
        home = side_rows(world, params, rng, home_id, away_id, True, referee)
        away = side_rows(world, params, rng, away_id, home_id, False, referee)
        player_rows[fixture_id] = build_player_rows(fixture_id, params, rng, home, away)
    season_end = schedule[-1][0] + timedelta(days=1)
    store_fixture_list(connection, params.league_id, season, fixtures, season_end)
    for fixture_id, rows in player_rows.items():
        store_player_stats(connection, fixture_id, rows, season_end)
    return first_id + len(schedule)
