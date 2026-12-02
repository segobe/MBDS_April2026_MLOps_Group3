"""Read the pipeline settings from config.yaml and the optional local secrets from .env.

Serves README section 2 (Setup and Run): every non-secret setting lives in config.yaml, so behaviour
changes without touching code; secrets stay out of Git in .env (laptop), GitHub Secrets or Render.
Called by src/main.py (and later src/api.py) once at start-up.
"""
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS = (
    "paths", "logging", "problem", "split", "cleaning", "features", "model", "evaluation", "validation",
    "quality_gate",
)


def _read_yaml(path: Path) -> object:
    """Parse a YAML file into Python objects.

    Inputs: path, an existing YAML file.
    Outputs: the parsed content (normally a dict).
    Raises: ValueError if the file is not valid YAML.
    Why: a YAML typo should name the file to fix, not show a parser traceback.
    """
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
        raise ValueError(f"{path} is not valid YAML: {err}. Check the indentation and quotes near that line.") from err


def load_config(config_path: Path) -> dict:
    """Load config.yaml and check that every required section is there.

    Inputs: config_path, path to config.yaml.
    Outputs: the settings as a dict, with the same keys the modules receive as parameters.
    Raises: FileNotFoundError if the file is missing; ValueError for invalid YAML, a file that is not
        a set of sections, or a missing section.
    Why: a broken or incomplete config stops the run at once, before any data is read.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}. Create config.yaml at the repository root.")
    cfg = _read_yaml(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must contain named sections such as 'paths:', got {type(cfg).__name__}.")
    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ValueError(f"{path} is missing the sections {missing}. Add them to config.yaml.")
    logger.info("Loaded settings from %s", path)
    return cfg


def load_env(env_path: Path) -> bool:
    """Load secrets from a local .env file into the environment, if the file exists.

    Inputs: env_path, path to the .env file.
    Outputs: True if the file was loaded, False if there is none.
    Why: on a laptop the keys come from .env; in CI and on Render they are already in the environment,
        so a missing file is normal and existing values are never overwritten.
    """
    path = Path(env_path)
    if not path.is_file():
        logger.info("No .env file at %s: using the environment as it is", path)
        return False
    load_dotenv(path, override=False)
    logger.info("Loaded local settings from %s (values are never logged)", path)
    return True
