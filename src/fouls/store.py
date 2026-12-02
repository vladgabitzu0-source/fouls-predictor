import sqlite3
from dataclasses import astuple
from datetime import datetime
from pathlib import Path

from fouls.db import connect, migrate
from fouls.parse import FixtureRow, PlayerMatchRow
from fouls.timeutil import parse_utc, utc_iso

def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = connect(path)
    migrate(connection)
    return connection


def save_quota(connection: sqlite3.Connection, limit: int | None, remaining: int, observed_at: datetime) -> None:
    connection.execute(
        "INSERT INTO api_quota (id, requests_limit, requests_remaining, observed_at) VALUES (1, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET requests_limit = excluded.requests_limit, "
        "requests_remaining = excluded.requests_remaining, observed_at = excluded.observed_at",
        (limit, remaining, utc_iso(observed_at)),
    )
    connection.commit()


def stored_remaining_today(connection: sqlite3.Connection, now: datetime) -> int | None:
    row = connection.execute("SELECT requests_remaining, observed_at FROM api_quota WHERE id = 1").fetchone()
    if row is None:
        return None
    observed = parse_utc(row[1])
    return row[0] if observed.date() == now.date() else None


def is_listed(connection: sqlite3.Connection, league_id: int, season: int) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM league_seasons WHERE league_id = ? AND season = ?", (league_id, season)
        ).fetchone()
        is not None
    )


def store_fixture_list(
    connection: sqlite3.Connection, league_id: int, season: int, fixtures: list[FixtureRow], listed_at: datetime
) -> None:
    with connection:
        connection.executemany(
            "INSERT OR IGNORE INTO fixtures (fixture_id, league_id, season, kickoff_utc, home_team_id, "
            "away_team_id, referee, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [astuple(fixture) for fixture in fixtures],
        )
        connection.execute(
            "INSERT OR REPLACE INTO league_seasons (league_id, season, fixtures_listed_at) VALUES (?, ?, ?)",
            (league_id, season, utc_iso(listed_at)),
        )


def pending_fixture_ids(connection: sqlite3.Connection, league_id: int, season: int) -> list[int]:
    rows = connection.execute(
        "SELECT f.fixture_id FROM fixtures f LEFT JOIN fixture_ingest i ON i.fixture_id = f.fixture_id "
        "WHERE f.league_id = ? AND f.season = ? AND i.fixture_id IS NULL ORDER BY f.kickoff_utc, f.fixture_id",
        (league_id, season),
    )
    return [row[0] for row in rows]


def store_player_stats(
    connection: sqlite3.Connection, fixture_id: int, players: list[PlayerMatchRow], fetched_at: datetime
) -> None:
    with connection:
        connection.executemany(
            "INSERT OR REPLACE INTO player_match (fixture_id, player_id, player_name, team_id, position, "
            "minutes, fouls_committed, fouls_drawn, committed_was_null) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [astuple(player) for player in players],
        )
        connection.execute(
            "INSERT OR REPLACE INTO fixture_ingest (fixture_id, fetched_at, n_players) VALUES (?, ?, ?)",
            (fixture_id, utc_iso(fetched_at), len(players)),
        )


def counts(connection: sqlite3.Connection) -> dict[str, int]:
    queries = {
        "fixtures": "SELECT COUNT(*) FROM fixtures",
        "fixtures_with_players": "SELECT COUNT(*) FROM fixture_ingest",
        "player_rows": "SELECT COUNT(*) FROM player_match",
        "committed_null": "SELECT COUNT(*) FROM player_match WHERE committed_was_null = 1",
        "league_seasons_listed": "SELECT COUNT(*) FROM league_seasons",
    }
    return {name: connection.execute(sql).fetchone()[0] for name, sql in queries.items()}
