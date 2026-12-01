"""Shared pytest fixtures for every test file.

Keeps the pipeline's log handlers from leaking between tests.
"""
import logging
from collections.abc import Iterator

import pytest


def _remove_pipeline_handlers() -> None:
    """Close and remove the console and file handlers that setup_logging adds to the root logger.

    Inputs: none.
    Outputs: none.
    Why: a handler left over from one test would keep writing into another test's tmp_path.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if (handler.get_name() or "").startswith("pipeline-"):
            root.removeHandler(handler)
            handler.close()


@pytest.fixture(autouse=True)
def clean_pipeline_logging() -> Iterator[None]:
    """Start and end every test without the pipeline's log handlers, restoring the root log level."""
    level = logging.getLogger().level
    _remove_pipeline_handlers()
    yield
    _remove_pipeline_handlers()
    logging.getLogger().setLevel(level)
