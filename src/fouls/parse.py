from dataclasses import dataclass
from typing import Any

from fouls.timeutil import parse_utc, utc_iso

FINISHED_STATUSES = "FT-AET-PEN"


@dataclass(frozen=True)
class FixtureRow:
    fixture_id: int
    league_id: int
    season: int
    kickoff_utc: str
    home_team_id: int
    away_team_id: int
    referee: str | None
    status: str


@dataclass(frozen=True)
class PlayerMatchRow:
    fixture_id: int
    player_id: int
    player_name: str
    team_id: int
    position: str | None
    minutes: int | None
    fouls_committed: int | None
    fouls_drawn: int | None
    committed_was_null: int


def parse_fixture_list(payload: dict[str, Any]) -> list[FixtureRow]:
    rows: list[FixtureRow] = []
    for entry in payload.get("response", []):
        fixture = entry["fixture"]
        rows.append(
            FixtureRow(
                fixture_id=int(fixture["id"]),
                league_id=int(entry["league"]["id"]),
                season=int(entry["league"]["season"]),
                kickoff_utc=utc_iso(parse_utc(fixture["date"])),
                home_team_id=int(entry["teams"]["home"]["id"]),
                away_team_id=int(entry["teams"]["away"]["id"]),
                referee=fixture.get("referee"),
                status=fixture["status"]["short"],
            )
        )
    return rows


def parse_player_stats(payload: dict[str, Any], fixture_id: int) -> list[PlayerMatchRow]:
    rows: list[PlayerMatchRow] = []
    for team_block in payload.get("response", []):
        team_id = int(team_block["team"]["id"])
        for entry in team_block.get("players", []):
            statistics = entry.get("statistics") or [{}]
            stats = statistics[0]
            games = stats.get("games") or {}
            fouls = stats.get("fouls") or {}
            committed = fouls.get("committed")
            rows.append(
                PlayerMatchRow(
                    fixture_id=fixture_id,
                    player_id=int(entry["player"]["id"]),
                    player_name=entry["player"]["name"],
                    team_id=team_id,
                    position=games.get("position"),
                    minutes=games.get("minutes"),
                    fouls_committed=committed,
                    fouls_drawn=fouls.get("drawn"),
                    committed_was_null=1 if committed is None else 0,
                )
            )
    return rows


def parse_team_fouls(payload: dict[str, Any]) -> dict[int, int | None]:
    totals: dict[int, int | None] = {}
    for team_block in payload.get("response", []):
        value = next(
            (item["value"] for item in team_block.get("statistics", []) if item.get("type") == "Fouls"),
            None,
        )
        totals[int(team_block["team"]["id"])] = None if value is None else int(value)
    return totals
