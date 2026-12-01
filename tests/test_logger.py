"""Tests for src/logger.py: one console and one file handler, configured once.

Every log file lives in tmp_path; tests/conftest.py removes the handlers after each test.
"""
import logging
from pathlib import Path

import pytest

from src.logger import setup_logging


def _pipeline_handlers() -> list[logging.Handler]:
    """Return the handlers that setup_logging added to the root logger.

    Inputs: none.
    Outputs: list of handlers whose name starts with "pipeline-".
    Why: pytest adds its own handlers to the root logger; only ours are counted.
    """
    return [h for h in logging.getLogger().handlers if (h.get_name() or "").startswith("pipeline-")]


def test_unit_message_reaches_console_and_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One log record appears on the console and in the log file, in a new logs folder."""
    log_file = tmp_path / "logs" / "pipeline.log"
    setup_logging(log_file, "INFO")
    logging.getLogger("src.test").info("Loaded %d rows", 24)
    for handler in _pipeline_handlers():
        handler.flush()
    assert "INFO src.test: Loaded 24 rows" in capsys.readouterr().err
    assert "INFO src.test: Loaded 24 rows" in log_file.read_text()


def test_unit_second_call_adds_no_handlers(tmp_path: Path) -> None:
    """Calling setup_logging twice keeps exactly one console and one file handler."""
    log_file = tmp_path / "pipeline.log"
    setup_logging(log_file)
    setup_logging(log_file)
    assert sorted(h.get_name() for h in _pipeline_handlers()) == ["pipeline-console", "pipeline-file"]


def test_unit_level_is_applied(tmp_path: Path) -> None:
    """The configured level filters lower records out of the log file."""
    log_file = tmp_path / "pipeline.log"
    setup_logging(log_file, "warning")
    logging.getLogger("src.test").info("hidden")
    logging.getLogger("src.test").warning("shown")
    for handler in _pipeline_handlers():
        handler.flush()
    assert "shown" in log_file.read_text() and "hidden" not in log_file.read_text()


def test_unit_unknown_level_raises(tmp_path: Path) -> None:
    """An unknown level raises ValueError naming the config key to check."""
    with pytest.raises(ValueError, match=r"logging\.level"):
        setup_logging(tmp_path / "pipeline.log", "LOUD")
