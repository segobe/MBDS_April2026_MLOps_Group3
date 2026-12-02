"""Tests for src/config.py: reading config.yaml and the optional .env file.

Uses the repository's config.yaml for known values and tmp_path files for every error.
"""
import os
from pathlib import Path

import pytest

from src.config import REQUIRED_SECTIONS, load_config, load_env

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _write(tmp_path: Path, text: str) -> Path:
    """Write text to tmp_path/config.yaml and return the path.

    Inputs: tmp_path, pytest's temporary folder; text, the file content.
    Outputs: path of the written file.
    Why: every error test needs a small, broken config file of its own.
    """
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_unit_repo_config_has_team_values() -> None:
    """The committed config.yaml holds the values agreed in TEAM_BRIEF.md."""
    cfg = load_config(REPO_CONFIG)
    assert cfg["quality_gate"] == {"metric_key": "weighted_mae_ratio", "comparison": "<=", "threshold": 0.85}
    assert cfg["cleaning"] == {"cutoff_hour": 17, "demand_column": "cnt"}
    assert cfg["model"]["quantile"] == pytest.approx(2 / 3)
    assert cfg["split"]["time_ordered"] is True
    assert cfg["paths"]["log_file"] == "logs/pipeline.log"


def test_unit_missing_file_raises(tmp_path: Path) -> None:
    """A path without a file raises FileNotFoundError naming the path."""
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config(tmp_path / "missing.yaml")


def test_unit_invalid_yaml_raises(tmp_path: Path) -> None:
    """Broken YAML raises ValueError that says the file is not valid YAML."""
    with pytest.raises(ValueError, match="not valid YAML"):
        load_config(_write(tmp_path, "paths: [unclosed\n"))


def test_unit_not_a_mapping_raises(tmp_path: Path) -> None:
    """A YAML list instead of sections raises ValueError naming the type found."""
    with pytest.raises(ValueError, match="list"):
        load_config(_write(tmp_path, "- paths\n- problem\n"))


@pytest.mark.parametrize("missing", ["quality_gate", "logging"])
def test_unit_missing_section_raises(tmp_path: Path, missing: str) -> None:
    """A config without a required section raises ValueError naming that section."""
    text = "".join(f"{section}: {{}}\n" for section in REQUIRED_SECTIONS if section != missing)
    with pytest.raises(ValueError, match=missing):
        load_config(_write(tmp_path, text))


def test_unit_load_env_reads_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing .env file is loaded into the environment and reported as loaded."""
    monkeypatch.setenv("BIKE_TEST_SETTING", "placeholder")
    monkeypatch.delenv("BIKE_TEST_SETTING")
    env_file = tmp_path / ".env"
    env_file.write_text("BIKE_TEST_SETTING=from-file\n")
    assert load_env(env_file) is True
    assert os.environ["BIKE_TEST_SETTING"] == "from-file"


def test_unit_load_env_keeps_existing_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A value already set in the environment (CI, Render) wins over the .env file."""
    monkeypatch.setenv("BIKE_TEST_SETTING", "from-environment")
    env_file = tmp_path / ".env"
    env_file.write_text("BIKE_TEST_SETTING=from-file\n")
    load_env(env_file)
    assert os.environ["BIKE_TEST_SETTING"] == "from-environment"


def test_unit_load_env_without_file_is_fine(tmp_path: Path) -> None:
    """A missing .env file is normal in CI and on Render: no error, reported as not loaded."""
    assert load_env(tmp_path / ".env") is False
