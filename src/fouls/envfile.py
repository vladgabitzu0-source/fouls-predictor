import os
from collections.abc import MutableMapping
from pathlib import Path

API_KEY_NAME = "API_FOOTBALL_KEY"


class MissingApiKey(RuntimeError):
    pass


def parse_env_lines(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and value:
            values[name] = value
    return values


def load_env_file(path: Path, environ: MutableMapping[str, str] = os.environ) -> list[str]:
    if not path.exists():
        return []
    loaded: list[str] = []
    for name, value in parse_env_lines(path.read_text(encoding="utf-8")).items():
        if name not in environ:
            environ[name] = value
            loaded.append(name)
    return loaded


def require_api_key(environ: MutableMapping[str, str] = os.environ) -> str:
    key = environ.get(API_KEY_NAME, "").strip()
    if not key:
        raise MissingApiKey(f"{API_KEY_NAME} is not set; put it in .env or the environment")
    return key
