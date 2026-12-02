import argparse
import logging
import sys
from pathlib import Path

from fouls.apifootball import ApiFootballClient
from fouls.check import format_comparisons, run_check
from fouls.envfile import load_env_file, require_api_key
from fouls.ingest import ingest
from fouls.logs import configure_logging
from fouls.scope import EVAL_LEAGUES, EVAL_SEASON, load_stats_scope, parse_leagues
from fouls.store import counts, open_db
from fouls.timeutil import now_utc

DEFAULT_DATA_DIR = Path("data")
DB_NAME = "stats.db"
DEMO_SEED = 20260

logger = logging.getLogger(__name__)


def build_api_client() -> ApiFootballClient:
    load_env_file(Path(".env"))
    return ApiFootballClient(require_api_key())


def run_stats_ingest(data_dir: Path, leagues: list[int] | None, seasons: list[int] | None) -> int:
    scope = load_stats_scope()
    connection = open_db(data_dir / DB_NAME)
    try:
        with build_api_client() as client:
            summary = ingest(
                connection,
                client,
                scope,
                now_utc,
                tuple(leagues) if leagues else None,
                tuple(seasons) if seasons else None,
            )
        totals = counts(connection)
    finally:
        connection.close()
    print(
        f"stopped: {summary.stopped_reason}; requests: {summary.requests_made}; "
        f"remaining today: {summary.requests_remaining}; fixtures listed: {summary.fixtures_listed}; "
        f"fixtures fetched: {summary.fixtures_fetched}; player rows: {summary.player_rows}"
    )
    print("; ".join(f"{name}: {value}" for name, value in totals.items()))
    return 0


def run_stats_check(data_dir: Path, limit: int) -> int:
    connection = open_db(data_dir / DB_NAME)
    try:
        with build_api_client() as client:
            comparisons = run_check(connection, client, now_utc, limit)
    finally:
        connection.close()
    print(format_comparisons(comparisons))
    return 0


def run_evaluate(arguments: argparse.Namespace) -> int:
    from fouls import evaluation

    return evaluation.execute(arguments)


def run_demo_command(data_dir: Path, seed: int) -> int:
    from fouls.demo import run_demo
    from fouls.synth import SynthParams

    return run_demo(data_dir, SynthParams(seed=seed))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fouls", description="Player fouls prediction from historical match statistics")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("stats-ingest", help="fetch finished fixtures and player statistics")
    ingest_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ingest_parser.add_argument("--league", type=int, action="append", dest="leagues")
    ingest_parser.add_argument("--season", type=int, action="append", dest="seasons")
    check_parser = commands.add_parser("stats-check", help="compare player fouls sums with team totals")
    check_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    check_parser.add_argument("--limit", type=int, default=5)
    evaluate_parser = commands.add_parser("evaluate", help="offline evaluation of the models")
    evaluate_parser.add_argument("--db", type=Path, default=DEFAULT_DATA_DIR / DB_NAME)
    evaluate_parser.add_argument("--out", type=Path, default=None)
    evaluate_parser.add_argument("--season", type=int, default=EVAL_SEASON)
    evaluate_parser.add_argument("--leagues", type=parse_leagues, default=EVAL_LEAGUES)
    demo_parser = commands.add_parser("demo", help="generate a synthetic league and evaluate on it (offline, no API key)")
    demo_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    demo_parser.add_argument("--seed", type=int, default=DEMO_SEED)
    return parser


def dispatch(arguments: argparse.Namespace) -> int:
    if arguments.command == "stats-ingest":
        return run_stats_ingest(arguments.data_dir, arguments.leagues, arguments.seasons)
    if arguments.command == "stats-check":
        return run_stats_check(arguments.data_dir, arguments.limit)
    if arguments.command == "demo":
        return run_demo_command(arguments.data_dir, arguments.seed)
    return run_evaluate(arguments)


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    data_dir = getattr(arguments, "data_dir", None)
    configure_logging(data_dir)
    try:
        return dispatch(arguments)
    except Exception:
        logger.exception("unhandled error in %s", arguments.command)
        return 1


def entry() -> None:
    sys.exit(main())


if __name__ == "__main__":
    entry()
