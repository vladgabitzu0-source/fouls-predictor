import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from fouls.apifootball import ApiFootballClient, ApiFootballError, DailyQuotaExhausted
from fouls.store import (
    is_listed,
    pending_fixture_ids,
    save_quota,
    store_fixture_list,
    store_player_stats,
    stored_remaining_today,
)
from fouls.parse import FINISHED_STATUSES, parse_fixture_list, parse_player_stats
from fouls.scope import StatsScope

STOP_BELOW_REMAINING = 8

logger = logging.getLogger(__name__)


@dataclass
class IngestSummary:
    stopped_reason: str = "complete"
    requests_made: int = 0
    fixtures_listed: int = 0
    fixtures_fetched: int = 0
    player_rows: int = 0
    requests_remaining: int | None = None


def budget_low(connection: sqlite3.Connection, client: ApiFootballClient, now: datetime) -> bool:
    remaining = client.requests_remaining
    if remaining is None:
        remaining = stored_remaining_today(connection, now)
    return remaining is not None and remaining < STOP_BELOW_REMAINING


def remember_quota(connection: sqlite3.Connection, client: ApiFootballClient, now: datetime) -> None:
    if client.requests_remaining is not None:
        save_quota(connection, client.requests_limit, client.requests_remaining, now)


def ingest(
    connection: sqlite3.Connection,
    client: ApiFootballClient,
    scope: StatsScope,
    clock: Callable[[], datetime],
    league_ids: tuple[int, ...] | None = None,
    seasons: tuple[int, ...] | None = None,
) -> IngestSummary:
    summary = IngestSummary()
    wanted_leagues = [league for league in scope.league_ids if league_ids is None or league in league_ids]
    wanted_seasons = [season for season in scope.seasons if seasons is None or season in seasons]
    try:
        for season in wanted_seasons:
            for league_id in wanted_leagues:
                if not ingest_league_season(connection, client, league_id, season, clock, summary):
                    return finish(connection, client, clock, summary, "budget")
    except DailyQuotaExhausted:
        return finish(connection, client, clock, summary, "budget")
    except ApiFootballError as error:
        logger.error("ingestion stopped: %s", error)
        return finish(connection, client, clock, summary, "error")
    return finish(connection, client, clock, summary, "complete")


def finish(
    connection: sqlite3.Connection,
    client: ApiFootballClient,
    clock: Callable[[], datetime],
    summary: IngestSummary,
    reason: str,
) -> IngestSummary:
    remember_quota(connection, client, clock())
    summary.stopped_reason = reason
    summary.requests_made = client.requests_made
    summary.requests_remaining = (
        client.requests_remaining
        if client.requests_remaining is not None
        else stored_remaining_today(connection, clock())
    )
    return summary


def ingest_league_season(
    connection: sqlite3.Connection,
    client: ApiFootballClient,
    league_id: int,
    season: int,
    clock: Callable[[], datetime],
    summary: IngestSummary,
) -> bool:
    if not is_listed(connection, league_id, season):
        if budget_low(connection, client, clock()):
            return False
        response = client.get("/fixtures", {"league": league_id, "season": season, "status": FINISHED_STATUSES})
        fixtures = parse_fixture_list(response.payload)
        store_fixture_list(connection, league_id, season, fixtures, clock())
        remember_quota(connection, client, clock())
        summary.fixtures_listed += len(fixtures)
        logger.info("league %s season %s: %d finished fixtures listed", league_id, season, len(fixtures))
    for fixture_id in pending_fixture_ids(connection, league_id, season):
        if budget_low(connection, client, clock()):
            return False
        response = client.get("/fixtures/players", {"fixture": fixture_id})
        players = parse_player_stats(response.payload, fixture_id)
        store_player_stats(connection, fixture_id, players, clock())
        remember_quota(connection, client, clock())
        summary.fixtures_fetched += 1
        summary.player_rows += len(players)
    return True
