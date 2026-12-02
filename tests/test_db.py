from pathlib import Path

from fouls.db import applied_versions, connect, migrate


def write_script(directory: Path, name: str, sql: str) -> None:
    (directory / name).write_text(sql, encoding="utf-8")


def test_migrations_apply_in_order_and_only_once(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    write_script(scripts, "002_second.sql", "ALTER TABLE items ADD COLUMN label TEXT;")
    write_script(scripts, "001_first.sql", "CREATE TABLE items (id INTEGER PRIMARY KEY);")
    connection = connect(tmp_path / "test.db")
    assert migrate(connection, scripts) == ["001_first.sql", "002_second.sql"]
    assert migrate(connection, scripts) == []
    assert applied_versions(connection) == {"001_first.sql", "002_second.sql"}
    connection.close()


def test_packaged_migrations_create_schema(tmp_path: Path) -> None:
    connection = connect(tmp_path / "test.db")
    assert migrate(connection) == ["001_init.sql"]
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    connection.close()
    assert {"fixtures", "player_match", "league_seasons", "fixture_ingest", "api_quota"} <= tables
