import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from fouls.apifootball import (
    ApiFootballClient,
    ApiFootballError,
    DailyQuotaExhausted,
)
from fouls.envfile import MissingApiKey, load_env_file, parse_env_lines, require_api_key
from fouls.check import compare_fixture, format_comparisons, run_check
from fouls.store import counts, open_db
from fouls import __main__ as cli
from fouls.ingest import STOP_BELOW_REMAINING, ingest
from fouls.parse import parse_fixture_list, parse_player_stats, parse_team_fouls
from fouls.scope import StatsScope, load_stats_scope

FIXTURES = Path(__file__).parent / "fixtures"
SECRET = "super-secret-key-123"
NOW = datetime(2026, 11, 4, 12, 0, tzinfo=timezone.utc)


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


LISTING = load("fixtures_list.json")
PLAYERS = load("players.json")
STATISTICS = load("statistics.json")
FIRST_FIXTURE = 9001


def quota_headers(remaining: int) -> dict[str, str]:
    return {
        "x-ratelimit-requests-limit": "100",
        "x-ratelimit-requests-remaining": str(remaining),
        "x-ratelimit-limit": "10",
        "x-ratelimit-remaining": "9",
    }


class FakeApi:
    def __init__(self, start_remaining: int = 90) -> None:
        self.remaining = start_remaining
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.keys: set[str | None] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.calls.append((request.url.path, params))
        self.keys.add(request.headers.get("x-apisports-key"))
        self.remaining -= 1
        if request.url.path == "/fixtures":
            body = LISTING
        elif request.url.path == "/fixtures/players":
            body = PLAYERS
        else:
            body = STATISTICS
        return httpx.Response(200, json=body, headers=quota_headers(self.remaining))


@pytest.fixture
def sleeps() -> list[float]:
    return []


def make_client(handler, sleeps: list[float]) -> ApiFootballClient:
    return ApiFootballClient(SECRET, transport=httpx.MockTransport(handler), sleep=sleeps.append, clock=lambda: 0.0)


@pytest.fixture
def connection(tmp_path: Path):
    db = open_db(tmp_path / "stats.db")
    yield db
    db.close()


def test_env_parsing_handles_comments_quotes_and_export() -> None:
    text = '# note\nAPI_FOOTBALL_KEY="abc"\nexport OTHER=1\nEMPTY=\nnot a line\n'
    assert parse_env_lines(text) == {"API_FOOTBALL_KEY": "abc", "OTHER": "1"}


def test_env_file_does_not_override_existing_values(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("API_FOOTBALL_KEY=from_file\nB=2\n", encoding="utf-8")
    environ = {"API_FOOTBALL_KEY": "from_env"}
    assert load_env_file(env_file, environ) == ["B"]
    assert environ["API_FOOTBALL_KEY"] == "from_env"
    assert load_env_file(tmp_path / "missing.env", environ) == []


def test_missing_key_raises_without_value_in_message() -> None:
    with pytest.raises(MissingApiKey, match="API_FOOTBALL_KEY"):
        require_api_key({})


def test_env_example_has_no_value() -> None:
    text = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    assert parse_env_lines(text) == {}
    assert "API_FOOTBALL_KEY" in text


def test_scope_file() -> None:
    scope = load_stats_scope()
    assert scope.league_ids == (39, 140, 135, 78, 61, 2, 3, 848)
    assert scope.seasons == (2024, 2023, 2022)


def test_parse_fixture_list() -> None:
    rows = parse_fixture_list(LISTING)
    first = rows[0]
    assert (first.fixture_id, first.league_id, first.season, first.status) == (9001, 39, 2024, "FT")
    assert first.kickoff_utc == "2024-08-16T19:00:00Z"
    assert first.referee == "A. Example, Country"
    assert len(rows) == 3
    assert rows[1].referee is None
    assert rows[2].status == "AET"


def test_parse_players_keeps_null_as_null_and_flags_it() -> None:
    rows = parse_player_stats(PLAYERS, FIRST_FIXTURE)
    assert len(rows) == 8
    keeper = next(row for row in rows if row.player_id == 1)
    assert keeper.player_name == "Player One"
    assert keeper.fouls_committed is None
    assert keeper.committed_was_null == 1
    assert keeper.minutes == 90
    assert keeper.position == "G"
    assert all((row.fouls_committed is None) == bool(row.committed_was_null) for row in rows)
    assert sum(row.committed_was_null for row in rows) == 4
    assert next(row for row in rows if row.player_id == 2).fouls_committed == 3
    empty = next(row for row in rows if row.player_id == 8)
    assert empty.minutes is None and empty.position is None


def test_parse_team_fouls() -> None:
    assert parse_team_fouls(STATISTICS) == {101: 5, 102: None}


def test_client_sends_key_header_and_reads_quota_headers(sleeps: list[float]) -> None:
    api = FakeApi(start_remaining=50)
    with make_client(api, sleeps) as client:
        response = client.get("/fixtures", {"league": 39})
    assert api.keys == {SECRET}
    assert response.requests_remaining == 49
    assert response.requests_limit == 100
    assert client.requests_remaining == 49


def test_client_spaces_requests(sleeps: list[float]) -> None:
    ticks = iter([0.0, 1.0, 1.0])
    api = FakeApi()
    client = ApiFootballClient(
        SECRET, transport=httpx.MockTransport(api), sleep=sleeps.append, clock=lambda: next(ticks), min_interval=6.5
    )
    with client:
        client.get("/fixtures", {})
        client.get("/fixtures", {})
    assert sleeps == [5.5]


def test_client_retries_429_then_succeeds(sleeps: list[float]) -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, headers=quota_headers(80))
        return httpx.Response(200, json=LISTING, headers=quota_headers(79))

    with make_client(handler, sleeps) as client:
        response = client.get("/fixtures", {})
    assert attempts["n"] == 3
    assert response.requests_remaining == 79
    assert 10.0 in sleeps and 20.0 in sleeps


def test_client_retries_rate_limit_error_in_body(sleeps: list[float]) -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(200, json={"errors": {"rateLimit": "Too many requests"}, "response": []})
        return httpx.Response(200, json=LISTING, headers=quota_headers(70))

    with make_client(handler, sleeps) as client:
        client.get("/fixtures", {})
    assert attempts["n"] == 2


def test_client_gives_up_after_repeated_5xx(sleeps: list[float]) -> None:
    with make_client(lambda request: httpx.Response(503), sleeps) as client:
        with pytest.raises(ApiFootballError, match="HTTP 503"):
            client.get("/fixtures", {})
        assert client.requests_made == 4


def test_client_raises_daily_quota_and_plan_errors(sleeps: list[float]) -> None:
    quota = httpx.Response(200, json={"errors": {"requests": "limit reached"}, "response": []})
    plan = httpx.Response(200, json={"errors": {"plan": "Free plans do not have access to the Ids parameter."}})
    with make_client(lambda request: quota, sleeps) as client:
        with pytest.raises(DailyQuotaExhausted):
            client.get("/fixtures", {})
    with make_client(lambda request: plan, sleeps) as client:
        with pytest.raises(ApiFootballError, match="Free plans"):
            client.get("/fixtures", {"ids": "1-2"})


def test_key_never_reaches_logs(sleeps: list[float], caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with make_client(lambda request: httpx.Response(503), sleeps) as client:
        with pytest.raises(ApiFootballError) as raised:
            client.get("/fixtures", {})
    assert SECRET not in caplog.text
    assert SECRET not in str(raised.value)


def test_ingest_lists_then_fetches_each_fixture(connection, sleeps: list[float]) -> None:
    api = FakeApi()
    scope = StatsScope((39,), (2024,))
    with make_client(api, sleeps) as client:
        summary = ingest(connection, client, scope, lambda: NOW)
    assert summary.stopped_reason == "complete"
    assert summary.fixtures_listed == 3
    assert summary.fixtures_fetched == 3
    assert [path for path, _ in api.calls] == ["/fixtures"] + ["/fixtures/players"] * 3
    assert api.calls[0][1] == {"league": "39", "season": "2024", "status": "FT-AET-PEN"}
    totals = counts(connection)
    assert totals["fixtures"] == 3
    assert totals["fixtures_with_players"] == 3
    assert totals["player_rows"] == 24
    assert totals["committed_null"] == 12
    stored_null = connection.execute(
        "SELECT COUNT(*) FROM player_match WHERE fouls_committed IS NULL AND committed_was_null = 1"
    ).fetchone()[0]
    assert stored_null == 12
    assert connection.execute("SELECT COUNT(*) FROM player_match WHERE fouls_committed IS NULL").fetchone()[0] == 12


def test_ingest_stops_below_margin_and_resumes(connection, sleeps: list[float]) -> None:
    scope = StatsScope((39,), (2024,))
    api = FakeApi(start_remaining=10)
    with make_client(api, sleeps) as client:
        first = ingest(connection, client, scope, lambda: NOW)
    assert first.stopped_reason == "budget"
    assert first.fixtures_fetched == 2
    assert api.remaining == STOP_BELOW_REMAINING - 1
    assert counts(connection)["fixtures_with_players"] == 2

    next_day = datetime(2026, 11, 5, 8, 0, tzinfo=timezone.utc)
    resumed_api = FakeApi(start_remaining=100)
    with make_client(resumed_api, sleeps) as client:
        resumed = ingest(connection, client, scope, lambda: next_day)
    assert resumed.stopped_reason == "complete"
    assert [path for path, _ in resumed_api.calls] == ["/fixtures/players"]
    assert counts(connection)["fixtures_with_players"] == 3
    assert counts(connection)["league_seasons_listed"] == 1


def test_same_day_restart_makes_no_request_when_stored_budget_is_low(connection, sleeps: list[float]) -> None:
    scope = StatsScope((39,), (2024,))
    with make_client(FakeApi(start_remaining=10), sleeps) as client:
        ingest(connection, client, scope, lambda: NOW)
    idle = FakeApi()
    with make_client(idle, sleeps) as client:
        summary = ingest(connection, client, scope, lambda: NOW)
    assert idle.calls == []
    assert summary.stopped_reason == "budget"
    assert summary.requests_remaining == STOP_BELOW_REMAINING - 1


def test_ingest_orders_seasons_before_leagues(connection, sleeps: list[float]) -> None:
    api = FakeApi()
    scope = StatsScope((39, 140), (2024, 2023))
    with make_client(api, sleeps) as client:
        ingest(connection, client, scope, lambda: NOW, league_ids=(39, 140), seasons=(2024, 2023))
    listing_calls = [(p["league"], p["season"]) for path, p in api.calls if path == "/fixtures"]
    assert listing_calls[0] == ("39", "2024")


def test_ingest_stops_on_plan_error_and_keeps_state(connection, sleeps: list[float]) -> None:
    plan = httpx.Response(200, json={"errors": {"plan": "Free plans do not have access to this season."}})
    with make_client(lambda request: plan, sleeps) as client:
        summary = ingest(connection, client, StatsScope((39,), (2026,)), lambda: NOW)
    assert summary.stopped_reason == "error"
    assert counts(connection)["league_seasons_listed"] == 0


def test_stats_check_compares_player_sums_with_team_totals(connection, sleeps: list[float]) -> None:
    api = FakeApi()
    with make_client(api, sleeps) as client:
        ingest(connection, client, StatsScope((39,), (2024,)), lambda: NOW)
        comparisons = run_check(connection, client, lambda: NOW)
    assert len(comparisons) == 6
    by_team = {item.team_id: item for item in comparisons if item.fixture_id == FIRST_FIXTURE}
    assert by_team[101].team_total == 5
    assert by_team[101].player_sum == 4
    assert by_team[101].difference == 1
    assert by_team[102].team_total is None
    assert by_team[102].difference is None
    report = format_comparisons(comparisons)
    assert "team_total" in report and "diff" in report


def test_compare_fixture_handles_missing_team_total(connection, sleeps: list[float]) -> None:
    with make_client(FakeApi(), sleeps) as client:
        ingest(connection, client, StatsScope((39,), (2024,)), lambda: NOW)
    comparisons = compare_fixture(connection, FIRST_FIXTURE, {})
    assert all(item.difference is None for item in comparisons)
    assert "-" in format_comparisons(comparisons)


def test_database_has_expected_tables(tmp_path: Path) -> None:
    connection = open_db(tmp_path / "stats.db")
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    connection.close()
    assert {"fixtures", "player_match", "league_seasons", "fixture_ingest", "api_quota"} <= tables


def test_safety_margin_is_eight_and_boundary_is_exclusive(connection, sleeps: list[float]) -> None:
    assert STOP_BELOW_REMAINING == 8
    api = FakeApi(start_remaining=9)
    with make_client(api, sleeps) as client:
        summary = ingest(connection, client, StatsScope((39,), (2024,)), lambda: NOW)
    assert summary.fixtures_fetched == 1
    assert summary.stopped_reason == "budget"
    assert api.remaining == 7


class ScopeApi(FakeApi):
    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/fixtures":
            return super().__call__(request)
        params = dict(request.url.params)
        self.calls.append((request.url.path, params))
        self.remaining -= 1
        league, season = int(params["league"]), int(params["season"])
        body = json.loads(json.dumps(LISTING))
        for index, entry in enumerate(body["response"]):
            entry["fixture"]["id"] = league * 100000 + season * 10 + index
            entry["league"]["id"] = league
            entry["league"]["season"] = season
        return httpx.Response(200, json=body, headers=quota_headers(self.remaining))


def run_cli_ingest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: ScopeApi, day: datetime, capsys) -> int:
    monkeypatch.setattr(
        cli, "build_api_client", lambda: ApiFootballClient(SECRET, transport=httpx.MockTransport(api), sleep=lambda s: None, clock=lambda: 0.0)
    )
    monkeypatch.setattr(cli, "now_utc", lambda: day)
    return cli.main(["stats-ingest", "--data-dir", str(tmp_path)])


def test_cli_without_arguments_walks_full_scope_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = ScopeApi(start_remaining=1000)
    assert run_cli_ingest(monkeypatch, tmp_path, api, NOW, capsys) == 0
    listing_order = [(int(p["league"]), int(p["season"])) for path, p in api.calls if path == "/fixtures"]
    scope = load_stats_scope()
    assert listing_order == [(league, season) for season in scope.seasons for league in scope.league_ids]
    assert all(p["status"] == "FT-AET-PEN" for path, p in api.calls if path == "/fixtures")
    connection = open_db(tmp_path / "stats.db")
    try:
        assert counts(connection)["league_seasons_listed"] == 24
        assert counts(connection)["fixtures_with_players"] == 72
    finally:
        connection.close()
    assert "stopped: complete" in capsys.readouterr().out


def test_cli_stops_at_margin_exits_zero_and_resumes_next_day(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first_api = ScopeApi(start_remaining=30)
    assert run_cli_ingest(monkeypatch, tmp_path, first_api, NOW, capsys) == 0
    assert "stopped: budget" in capsys.readouterr().out
    assert first_api.remaining == STOP_BELOW_REMAINING - 1
    first_calls = len(first_api.calls)

    same_day_api = ScopeApi(start_remaining=1000)
    assert run_cli_ingest(monkeypatch, tmp_path, same_day_api, NOW, capsys) == 0
    assert same_day_api.calls == []
    capsys.readouterr()

    next_day = datetime(2026, 11, 5, 8, 0, tzinfo=timezone.utc)
    second_api = ScopeApi(start_remaining=1000)
    assert run_cli_ingest(monkeypatch, tmp_path, second_api, next_day, capsys) == 0
    assert "stopped: complete" in capsys.readouterr().out
    assert first_calls + len(second_api.calls) == 24 + 72
    already = {(path, tuple(sorted(p.items()))) for path, p in first_api.calls}
    assert all((path, tuple(sorted(p.items()))) not in already for path, p in second_api.calls)
