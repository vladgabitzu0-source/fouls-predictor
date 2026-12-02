import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from fouls.apifootball import ApiFootballClient
from fouls.ingest import remember_quota
from fouls.parse import parse_team_fouls

DEFAULT_FIXTURE_LIMIT = 5


@dataclass(frozen=True)
class TeamComparison:
    fixture_id: int
    team_id: int
    player_sum: int
    team_total: int | None

    @property
    def difference(self) -> int | None:
        return None if self.team_total is None else self.team_total - self.player_sum


def checked_fixture_ids(connection: sqlite3.Connection, limit: int) -> list[int]:
    rows = connection.execute(
        "SELECT i.fixture_id FROM fixture_ingest i JOIN fixtures f ON f.fixture_id = i.fixture_id "
        "ORDER BY f.kickoff_utc, i.fixture_id LIMIT ?",
        (limit,),
    )
    return [row[0] for row in rows]


def compare_fixture(
    connection: sqlite3.Connection, fixture_id: int, team_totals: dict[int, int | None]
) -> list[TeamComparison]:
    rows = connection.execute(
        "SELECT team_id, COALESCE(SUM(fouls_committed), 0) FROM player_match WHERE fixture_id = ? "
        "GROUP BY team_id ORDER BY team_id",
        (fixture_id,),
    )
    return [TeamComparison(fixture_id, team_id, player_sum, team_totals.get(team_id)) for team_id, player_sum in rows]


def run_check(
    connection: sqlite3.Connection,
    client: ApiFootballClient,
    clock: Callable[[], datetime],
    limit: int = DEFAULT_FIXTURE_LIMIT,
) -> list[TeamComparison]:
    comparisons: list[TeamComparison] = []
    for fixture_id in checked_fixture_ids(connection, limit):
        response = client.get("/fixtures/statistics", {"fixture": fixture_id})
        comparisons += compare_fixture(connection, fixture_id, parse_team_fouls(response.payload))
        remember_quota(connection, client, clock())
    return comparisons


def format_comparisons(comparisons: list[TeamComparison]) -> str:
    lines = [f"{'fixture':>10} {'team':>8} {'player_sum':>10} {'team_total':>10} {'diff':>6}"]
    for item in comparisons:
        total = "-" if item.team_total is None else str(item.team_total)
        diff = "-" if item.difference is None else str(item.difference)
        lines.append(f"{item.fixture_id:>10} {item.team_id:>8} {item.player_sum:>10} {total:>10} {diff:>6}")
    return "\n".join(lines)
