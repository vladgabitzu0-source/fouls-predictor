import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def connect(path: Path | str) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path))
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def applied_versions(connection: sqlite3.Connection) -> set[str]:
    connection.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY)")
    return {row[0] for row in connection.execute("SELECT version FROM schema_migrations")}


def migrate(connection: sqlite3.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    done = applied_versions(connection)
    applied: list[str] = []
    for script in sorted(migrations_dir.glob("*.sql")):
        if script.name in done:
            continue
        connection.executescript(script.read_text(encoding="utf-8"))
        connection.execute("INSERT INTO schema_migrations (version) VALUES (?)", (script.name,))
        connection.commit()
        applied.append(script.name)
    return applied
