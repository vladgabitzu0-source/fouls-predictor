import tomllib
from dataclasses import dataclass
from pathlib import Path

SCOPE_PATH = Path(__file__).resolve().parents[2] / "config" / "stats_scope.toml"

EVAL_LEAGUES = (39, 140, 135, 78, 61)
EVAL_SEASON = 2024
LEAGUE_NAMES = {39: "Premier League", 140: "La Liga", 135: "Serie A", 78: "Bundesliga", 61: "Ligue 1"}


@dataclass(frozen=True)
class StatsScope:
    league_ids: tuple[int, ...]
    seasons: tuple[int, ...]


def load_stats_scope(path: Path = SCOPE_PATH) -> StatsScope:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return StatsScope(tuple(int(v) for v in data["league_ids"]), tuple(int(v) for v in data["seasons"]))


def parse_leagues(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())
