import logging
import re
import sys
from pathlib import Path

import pytest

from fouls import __main__ as cli
from fouls.logs import CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME, configure_logging, log_path


@pytest.fixture(autouse=True)
def restore_root_logger():
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    yield
    for handler in list(root.handlers):
        if handler not in saved_handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(saved_level)


def flush_all() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def named_handlers(name: str) -> list[logging.Handler]:
    return [handler for handler in logging.getLogger().handlers if handler.get_name() == name]


def test_writes_utf8_lines_with_utc_timestamp(tmp_path: Path) -> None:
    configure_logging(tmp_path)
    logging.getLogger("fouls.test").info("Alpha FC - Beta United")
    flush_all()
    text = log_path(tmp_path).read_text(encoding="utf-8")
    assert "Alpha FC - Beta United" in text
    assert "INFO fouls.test" in text
    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z INFO", text)


def test_creates_missing_logs_directory(tmp_path: Path) -> None:
    configure_logging(tmp_path / "nested" / "data")
    assert log_path(tmp_path / "nested" / "data").parent.is_dir()


def test_rotates_when_file_exceeds_limit(tmp_path: Path) -> None:
    configure_logging(tmp_path, max_bytes=500)
    for index in range(40):
        logging.getLogger("fouls.test").info("line %d %s", index, "x" * 50)
    flush_all()
    assert log_path(tmp_path).with_name("fouls.log.1").exists()


def test_repeated_configuration_does_not_duplicate_handlers(tmp_path: Path) -> None:
    configure_logging(tmp_path)
    configure_logging(tmp_path)
    assert len(named_handlers(FILE_HANDLER_NAME)) == 1
    assert len(named_handlers(CONSOLE_HANDLER_NAME)) <= 1


def test_no_console_handler_without_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    configure_logging(tmp_path)
    assert named_handlers(CONSOLE_HANDLER_NAME) == []
    logging.getLogger("fouls.test").warning("still logged")
    flush_all()
    assert "still logged" in log_path(tmp_path).read_text(encoding="utf-8")


def test_unhandled_exception_is_logged_and_returns_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(data_dir: Path, leagues: list[int] | None, seasons: list[int] | None) -> int:
        raise RuntimeError("boom before any request")

    monkeypatch.setattr(cli, "run_stats_ingest", explode)
    assert cli.main(["stats-ingest", "--data-dir", str(tmp_path)]) == 1
    flush_all()
    text = log_path(tmp_path).read_text(encoding="utf-8")
    assert "unhandled error in stats-ingest" in text
    assert "RuntimeError: boom before any request" in text


def test_main_survives_missing_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(cli, "run_stats_ingest", lambda data_dir, leagues, seasons: 0)
    assert cli.main(["stats-ingest", "--data-dir", str(tmp_path)]) == 0
