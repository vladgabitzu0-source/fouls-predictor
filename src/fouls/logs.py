import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)sZ %(levelname)s %(name)s %(message)s"
FILE_HANDLER_NAME = "fouls-file"
CONSOLE_HANDLER_NAME = "fouls-console"
MAX_LOG_BYTES = 1_000_000
BACKUP_COUNT = 5


def log_path(data_dir: Path, filename: str = "fouls.log") -> Path:
    return data_dir / "logs" / filename


def build_file_handler(data_dir: Path, max_bytes: int = MAX_LOG_BYTES, filename: str = "fouls.log") -> RotatingFileHandler:
    path = log_path(data_dir, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=BACKUP_COUNT, encoding="utf-8")
    handler.set_name(FILE_HANDLER_NAME)
    handler.setFormatter(utc_formatter())
    return handler


def utc_formatter() -> logging.Formatter:
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    return formatter


def build_console_handler() -> logging.Handler | None:
    if sys.stderr is None:
        return None
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(CONSOLE_HANDLER_NAME)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    return handler


def configure_logging(data_dir: Path | None, max_bytes: int = MAX_LOG_BYTES, filename: str = "fouls.log") -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() in (FILE_HANDLER_NAME, CONSOLE_HANDLER_NAME):
            root.removeHandler(handler)
            handler.close()
    root.setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    console = build_console_handler()
    if console is not None:
        root.addHandler(console)
    if data_dir is not None:
        root.addHandler(build_file_handler(data_dir, max_bytes, filename))
