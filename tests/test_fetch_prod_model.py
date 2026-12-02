"""Tests for scripts/fetch_prod_model.py: download the model version aliased prod for the release image.

src.registry.download_prod_model is replaced by a fake, so no test needs W&B, a key or the network.
"""
from functools import partial
from pathlib import Path

import pytest

from scripts import fetch_prod_model
from src import registry

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _fake_download(calls: list, cfg: dict, destination: Path) -> str:
    """Write a placeholder model file to destination and report version v5, like the registry would.

    Inputs: calls, collects the destinations asked for; cfg, the settings; destination, the model path.
    Outputs: the version "v5".
    Why: the script's own logic (paths, output, messages) is tested, not W&B.
    """
    calls.append(destination)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_bytes(b"model")
    return "v5"


def _raise(error: Exception, cfg: dict, destination: Path) -> str:
    """Raise error instead of downloading, like the registry does for a missing alias or file.

    Inputs: error, the exception to raise; cfg and destination, ignored.
    Outputs: none, it always raises.
    Raises: error.
    Why: main() must turn registry errors into exit code 1 so the release stops.
    """
    raise error


@pytest.fixture
def fake_registry(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the registry download with _fake_download; returns the list of requested destinations."""
    calls: list = []
    monkeypatch.setattr(registry, "download_prod_model", partial(_fake_download, calls))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    return calls


def test_unit_fetch_downloads_to_given_output(fake_registry: list, tmp_path: Path) -> None:
    """The model lands at --output and the resolved version is returned."""
    target = tmp_path / "models" / "model.joblib"
    assert fetch_prod_model.fetch_prod_model(REPO_CONFIG, target, tmp_path / ".env") == "v5"
    assert fake_registry == [target] and target.read_bytes() == b"model"


def test_unit_fetch_default_output_is_paths_model(
    fake_registry: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --output, the model goes to config.yaml: paths.model under the repository root (here tmp_path)."""
    monkeypatch.setattr(fetch_prod_model, "PROJECT_ROOT", tmp_path)
    fetch_prod_model.fetch_prod_model(REPO_CONFIG, None, tmp_path / ".env")
    assert fake_registry == [tmp_path / "models" / "model.joblib"]


def test_unit_write_github_output_appends_version(tmp_path: Path) -> None:
    """In GitHub Actions the version is appended to $GITHUB_OUTPUT for the docker build step."""
    output = tmp_path / "github_output"
    output.write_text("OTHER=1\n", encoding="utf-8")
    fetch_prod_model.write_github_output("v5", str(output))
    assert output.read_text(encoding="utf-8") == "OTHER=1\nMODEL_VERSION=v5\n"


def test_unit_write_github_output_outside_actions_does_nothing(tmp_path: Path) -> None:
    """Outside GitHub Actions there is no $GITHUB_OUTPUT, and nothing is written anywhere."""
    fetch_prod_model.write_github_output("v5", None)
    assert list(tmp_path.iterdir()) == []


def test_integration_main_prints_version_and_writes_output(
    fake_registry: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() returns 0, prints MODEL_VERSION=v5 and writes it to $GITHUB_OUTPUT."""
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    assert fetch_prod_model.main(["--output", str(tmp_path / "model.joblib"), "--env", str(tmp_path / ".env")]) == 0
    assert "MODEL_VERSION=v5" in capsys.readouterr().out
    assert output.read_text(encoding="utf-8") == "MODEL_VERSION=v5\n"


@pytest.mark.parametrize(
    "error",
    [RuntimeError("No model found at team/bike-demand-forecast/bike_demand_model:prod"), FileNotFoundError("no file")],
)
def test_integration_main_registry_error_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    """A missing prod alias or model file makes main() return 1 and print the reason, so the release stops."""
    monkeypatch.setattr(registry, "download_prod_model", partial(_raise, error))
    assert fetch_prod_model.main(["--output", str(tmp_path / "model.joblib"), "--env", str(tmp_path / ".env")]) == 1
    assert "FAILED" in capsys.readouterr().err


def test_integration_main_missing_config_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A config path that does not exist fails cleanly with exit code 1 and names the file."""
    assert fetch_prod_model.main(["--config", str(tmp_path / "missing.yaml"), "--env", str(tmp_path / ".env")]) == 1
    assert "missing.yaml" in capsys.readouterr().err
