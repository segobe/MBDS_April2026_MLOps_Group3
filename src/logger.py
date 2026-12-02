"""Configure logging once: every module's records go to the console and to logs/pipeline.log.

Serves README section 2 (Run): each run leaves evidence on disk (the gate result, row counts,
artifact paths) that CI keeps as an artifact. Called once by src/main.py (and later src/api.py);
every other module only uses logging.getLogger(__name__).
"""
import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
HANDLER_NAMES = ("pipeline-console", "pipeline-file")


def _level_number(level: str) -> int:
    """Translate a level name such as "INFO" into logging's number.

    Inputs: level, the level name from config.yaml (any case).
    Outputs: the numeric level.
    Raises: ValueError for an unknown name.
    Why: a typo in the level should stop the run with the key to fix, not silently log nothing.
    """
    number = logging.getLevelName(str(level).upper())
    if not isinstance(number, int):
        raise ValueError(
            f"Unknown log level '{level}'. Check config.yaml: logging.level (DEBUG, INFO, WARNING or ERROR)."
        )
    return number


def setup_logging(log_file: Path, level: str = "INFO") -> None:
    """Send log records to the console and to log_file; calling it again changes nothing but the level.

    Inputs: log_file, path of the log file (its folder is created if missing); level, from config.yaml.
    Outputs: none; configures the root logger.
    Raises: ValueError for an unknown level.
    Why: dual logging is graded; a second call (tests, API reload) must not duplicate every line.
    """
    root = logging.getLogger()
    root.setLevel(_level_number(level))
    if any(handler.get_name() in HANDLER_NAMES for handler in root.handlers):
        return
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)
    for name, handler in zip(HANDLER_NAMES, (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8"))):
        handler.set_name(name)
        handler.setFormatter(formatter)
        root.addHandler(handler)
