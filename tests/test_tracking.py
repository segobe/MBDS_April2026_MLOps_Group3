"""Tests for src/tracking.py: W&B runs, metrics, lineage, the model artifact and prediction batches.

wandb is always replaced by the recording fake from conftest.py (fake_wandb): no network, no key.
"""
import logging
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import tracking
from src.config import load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _cfg(enabled: bool = True, batch_size: int = 3) -> dict:
    """Build the smallest settings dict tracking needs.

    Inputs: enabled, wandb.enabled; batch_size, api.log_batch_size.
    Outputs: a dict with the wandb and api sections.
    Why: each test changes one value without depending on the real config.yaml.
    """
    return {
        "wandb": {
            "enabled": enabled, "project": "bike-test", "name": None, "group": "unit", "tags": ["test"],
            "model_artifact_name": "bike_demand_model", "model_alias": "prod",
        },
        "api": {"log_batch_size": batch_size},
    }


def _online(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch tracking on as on a laptop with a key: WANDB_MODE=online and a dummy WANDB_API_KEY.

    Inputs: monkeypatch, pytest's patcher.
    Outputs: none; the environment is restored after the test.
    Why: several tests need the online path; the fake wandb makes sure nothing is sent.
    """
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")


def _raise_comm_error(**kwargs: object) -> None:
    """Fail like wandb.init does without a network or with a wrong key.

    Inputs: kwargs, ignored.
    Outputs: none.
    Raises: wandb.errors.CommError, always.
    Why: tests the error paths of start_run and log_prediction_batch.
    """
    raise tracking.wandb.errors.CommError("network unreachable")


def _git_ok(*args: object, **kwargs: object) -> SimpleNamespace:
    """Answer like subprocess.run for git rev-parse HEAD in a repository.

    Inputs: args and kwargs, ignored.
    Outputs: a result whose stdout is the commit abc123 with a newline.
    Why: the lineage tests must not depend on the real repository state.
    """
    return SimpleNamespace(stdout="abc123\n")


def _raise_error(error: Exception, *args: object, **kwargs: object) -> None:
    """Raise the given error, as subprocess.run does without git or outside a repository.

    Inputs: error, the exception to raise; args and kwargs, ignored.
    Outputs: none.
    Raises: error, always.
    Why: tests the 'unknown' commit path.
    """
    raise error


def test_unit_repo_config_has_wandb_and_batch_settings() -> None:
    """The committed config.yaml names the project, the artifact, the prod alias and a batch size."""
    cfg = load_config(REPO_CONFIG)
    assert cfg["wandb"]["project"] == "bike-demand-forecast"
    assert cfg["wandb"]["model_artifact_name"] == "bike_demand_model"
    assert cfg["wandb"]["model_alias"] == "prod"
    assert isinstance(cfg["api"]["log_batch_size"], int) and cfg["api"]["log_batch_size"] >= 1


def test_unit_start_run_disabled_mode_returns_none(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WANDB_MODE=disabled gives no run even with a key, and wandb.init is never called."""
    _online(monkeypatch)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert tracking.start_run(_cfg()) is None
    assert fake_wandb.calls["init"] == []


def test_unit_start_run_without_key_returns_none(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Online mode without WANDB_API_KEY gives no run instead of an error."""
    monkeypatch.setenv("WANDB_MODE", "online")
    assert tracking.start_run(_cfg()) is None
    assert fake_wandb.calls["init"] == []


def test_unit_start_run_config_switch_off_returns_none(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """wandb.enabled false in config.yaml gives no run even with a key."""
    _online(monkeypatch)
    assert tracking.start_run(_cfg(enabled=False)) is None
    assert fake_wandb.calls["init"] == []


def test_unit_start_run_online_sends_whole_config(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """An online run gets the project, the entity from the environment and the whole config with lineage."""
    _online(monkeypatch)
    monkeypatch.setenv("WANDB_ENTITY", "test-team")
    cfg = {**_cfg(), "lineage": {"git_commit": "abc123", "data_md5": "d41d8cd9"}}
    run = tracking.start_run(cfg)
    init = fake_wandb.calls["init"][0]
    assert run is not None and len(fake_wandb.calls["init"]) == 1
    assert (init["project"], init["entity"]) == ("bike-test", "test-team")
    assert (init["mode"], init["job_type"]) == ("online", "train")
    assert init["config"]["lineage"] == {"git_commit": "abc123", "data_md5": "d41d8cd9"}
    assert (init["group"], init["tags"]) == ("unit", ["test"])


def test_unit_start_run_empty_mode_means_online(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty WANDB_MODE, as in a freshly copied .env.example, starts an online run when a key is set."""
    _online(monkeypatch)
    monkeypatch.setenv("WANDB_MODE", "")
    tracking.start_run(_cfg())
    assert fake_wandb.calls["init"][0]["mode"] == "online"


def test_unit_start_run_offline_needs_no_key(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """WANDB_MODE=offline starts a local run without a key and without an entity."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert tracking.start_run(_cfg()) is not None
    assert fake_wandb.calls["init"][0]["mode"] == "offline"
    assert fake_wandb.calls["init"][0]["entity"] is None


def test_unit_start_run_unknown_mode_raises(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A WANDB_MODE outside online, offline, disabled raises ValueError naming WANDB_MODE."""
    monkeypatch.setenv("WANDB_MODE", "cloud")
    with pytest.raises(ValueError, match=r"WANDB_MODE 'cloud'"):
        tracking.start_run(_cfg())


@pytest.mark.parametrize("missing", ["project", "model_artifact_name"])
def test_unit_start_run_missing_setting_raises(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Tracking switched on without a project or an artifact name raises ValueError naming the key."""
    _online(monkeypatch)
    cfg = _cfg()
    del cfg["wandb"][missing]
    with pytest.raises(ValueError, match=rf"config.yaml: wandb.{missing}"):
        tracking.start_run(cfg)


def test_unit_start_run_init_error_raises_runtime_error(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A W&B error at start-up becomes a RuntimeError that names the key and the way to switch tracking off."""
    _online(monkeypatch)
    monkeypatch.setattr(fake_wandb, "init", _raise_comm_error)
    with pytest.raises(RuntimeError, match=r"WANDB_API_KEY.*WANDB_MODE=disabled"):
        tracking.start_run(_cfg())


def test_unit_helpers_do_nothing_without_run(fake_wandb: SimpleNamespace, tmp_path: Path) -> None:
    """With run=None, log_metrics, log_model_artifact and finish_run send nothing and raise nothing."""
    tracking.log_metrics(None, {"weighted_mae": 1.0}, "validation")
    tracking.log_model_artifact(None, tmp_path / "missing.joblib", _cfg(), {})
    tracking.finish_run(None, failed=True)
    assert fake_wandb.calls == {"init": [], "log": [], "artifacts": [], "finish": []}


def test_unit_log_metrics_adds_prefix(fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Metrics 67.92 and 0.804 are logged once as validation/weighted_mae and validation/weighted_mae_ratio."""
    _online(monkeypatch)
    run = tracking.start_run(_cfg())
    tracking.log_metrics(run, {"weighted_mae": 67.92, "weighted_mae_ratio": 0.804}, "validation")
    assert fake_wandb.calls["log"] == [{"validation/weighted_mae": 67.92, "validation/weighted_mae_ratio": 0.804}]


def test_unit_log_model_artifact_once_with_metadata(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model file is logged once as a 'model' artifact carrying the lineage metadata."""
    _online(monkeypatch)
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model")
    metadata = {"git_commit": "abc123", "data_md5": "d41d8cd9", "model_class": "HistGradientBoostingRegressor"}
    tracking.log_model_artifact(tracking.start_run(_cfg()), model_path, _cfg(), metadata)
    [artifact] = fake_wandb.calls["artifacts"]
    assert (artifact.name, artifact.type, artifact.metadata) == ("bike_demand_model", "model", metadata)
    assert artifact.files == [str(model_path)]


def test_unit_log_model_artifact_missing_file_raises(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model path without a file raises FileNotFoundError naming paths.model, and nothing is logged."""
    _online(monkeypatch)
    with pytest.raises(FileNotFoundError, match=r"config.yaml: paths.model"):
        tracking.log_model_artifact(tracking.start_run(_cfg()), tmp_path / "missing.joblib", _cfg(), {})
    assert fake_wandb.calls["artifacts"] == []


@pytest.mark.parametrize("failed, exit_code", [(False, 0), (True, 1)])
def test_unit_finish_run_exit_code(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failed: bool, exit_code: int
) -> None:
    """finish_run closes a successful run with exit code 0 and a failed one with exit code 1."""
    _online(monkeypatch)
    tracking.finish_run(tracking.start_run(_cfg()), failed=failed)
    assert fake_wandb.calls["finish"] == [exit_code]


def test_unit_collect_lineage_reads_commit_and_md5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The commit comes from git rev-parse HEAD and the md5 from outs[0].md5 in hour.csv.dvc."""
    monkeypatch.setattr(tracking.subprocess, "run", _git_ok)
    (tmp_path / "hour.csv.dvc").write_text("outs:\n- md5: 1234abcd\n  size: 10\n  path: hour.csv\n")
    assert tracking.collect_lineage(tmp_path, tmp_path / "hour.csv") == {"git_commit": "abc123", "data_md5": "1234abcd"}


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])]
)
def test_unit_collect_lineage_unknown_without_git_or_pointer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    """Without git (or outside a repo) and without hour.csv.dvc both lineage fields are 'unknown', with a warning."""
    monkeypatch.setattr(tracking.subprocess, "run", partial(_raise_error, error))
    with caplog.at_level(logging.WARNING):
        lineage = tracking.collect_lineage(tmp_path, tmp_path / "hour.csv")
    assert lineage == {"git_commit": "unknown", "data_md5": "unknown"}
    assert "hour.csv.dvc" in caplog.text


@pytest.mark.parametrize("text", ["outs: []\n", "path: hour.csv\n", "- just a list\n"])
def test_unit_collect_lineage_broken_pointer_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> None:
    """A hour.csv.dvc without outs[0].md5 raises ValueError naming the file and the key."""
    monkeypatch.setattr(tracking.subprocess, "run", _git_ok)
    (tmp_path / "hour.csv.dvc").write_text(text)
    with pytest.raises(ValueError, match=r"hour.csv.dvc.*outs\[0\].md5"):
        tracking.collect_lineage(tmp_path, tmp_path / "hour.csv")


def test_unit_prediction_batch_disabled_sends_nothing(fake_wandb: SimpleNamespace) -> None:
    """With tracking disabled, even a full batch is neither sent nor kept."""
    tracking.log_prediction_batch(_cfg(batch_size=1), [{"ts": "2012-12-20 08:00", "prediction": 300.0}])
    assert fake_wandb.calls["init"] == [] and tracking._PENDING_PREDICTIONS == []


def test_unit_prediction_batch_waits_for_batch_size(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch size 3: two rows send nothing, the third row sends one batch of 3 rows as an inference run."""
    _online(monkeypatch)
    rows = [{"ts": f"2012-12-20 0{hour}:00", "prediction": 100.0 + hour} for hour in range(3)]
    tracking.log_prediction_batch(_cfg(batch_size=3), rows[:2])
    assert fake_wandb.calls["init"] == []
    tracking.log_prediction_batch(_cfg(batch_size=3), rows[2:])
    [logged] = fake_wandb.calls["log"]
    assert fake_wandb.calls["init"][0]["job_type"] == "inference" and fake_wandb.calls["finish"] == [None]
    assert logged["predictions"].columns == ["ts", "prediction"] and len(logged["predictions"].data) == 3
    assert logged["predictions/rows"] == 3 and tracking._PENDING_PREDICTIONS == []


@pytest.mark.parametrize("size", [0, "50", None])
def test_unit_prediction_batch_bad_size_raises(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, size: object
) -> None:
    """A batch size that is not a whole number of at least 1 raises ValueError naming api.log_batch_size."""
    _online(monkeypatch)
    cfg = _cfg()
    cfg["api"]["log_batch_size"] = size
    with pytest.raises(ValueError, match=r"config.yaml: api.log_batch_size"):
        tracking.log_prediction_batch(cfg, [{"ts": "2012-12-20 08:00", "prediction": 300.0}])


def test_unit_prediction_batch_send_error_only_warns(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A W&B error while sending a batch logs a warning and never breaks the caller (the API keeps answering)."""
    _online(monkeypatch)
    monkeypatch.setattr(fake_wandb, "init", _raise_comm_error)
    with caplog.at_level(logging.WARNING):
        tracking.log_prediction_batch(_cfg(batch_size=1), [{"ts": "2012-12-20 08:00", "prediction": 300.0}])
    assert "1 prediction rows not sent to W&B" in caplog.text
