from __future__ import annotations

import logging
import sys
from typing import TextIO

from utilities.config import LoggingConfig

LOG_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


class ColorLogFormatter(logging.Formatter):
    RESET = "\033[0m"
    DIM = "\033[2m"
    COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;35m",
    }

    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S"
        )

    def format(self, record: logging.LogRecord) -> str:
        original_levelname = record.levelname
        original_name = record.name
        padded_level = f"{record.levelname:<8}"

        color = self.COLORS.get(record.levelno, "")
        record.levelname = f"{color}{padded_level}{self.RESET}"
        record.name = f"{self.DIM}{record.name}{self.RESET}"

        try:
            return super().format(record)
        finally:
            record.levelname = original_levelname
            record.name = original_name


def configure_logging(
    config: LoggingConfig | None = None,
    *,
    stream: TextIO | None = None,
) -> None:
    active_config = config or LoggingConfig()
    output_stream = stream or sys.stderr
    handler = logging.StreamHandler(output_stream)
    handler.setFormatter(ColorLogFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(_level_number(active_config.level))

    third_party_level = _level_number(active_config.third_party_level)
    for logger_name in active_config.quiet_loggers:
        logging.getLogger(logger_name).setLevel(third_party_level)

    logging.captureWarnings(True)


def _level_number(level_name: str) -> int:
    normalized = level_name.upper()
    if normalized not in LOG_LEVELS:
        valid = ", ".join(sorted(LOG_LEVELS))
        raise ValueError(f"Unknown log level {level_name!r}. Valid values: {valid}")
    return LOG_LEVELS[normalized]
