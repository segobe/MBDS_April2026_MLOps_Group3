"""Tests for src/registry.py: resolve the prod alias to a model version, download it and load it.

wandb is always replaced by the recording fake from conftest.py (fake_wandb): no network, no key.
"""
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest

from src import registry

PROD_REF = "bike-test/bike_demand_model:prod"


def _cfg(model_path: Path) -> dict:
    """Build the smallest settings dict the registry needs.

    Inputs: model_path, where the downloaded model must land (config.yaml: paths.model).
    Outputs: a dict with the wandb and paths sections.
    Why: each test points the model path at its own tmp_path.
    """
    return {
        "wandb": {"project": "bike-test", "model_artifact_name": "bike_demand_model", "model_alias": "prod"},
        "paths": {"model": str(model_path)},
    }


def _stored_model(tmp_path: Path, name: str = "model.joblib") -> Path:
    """Write a small joblib file that stands for a registered model.

    Inputs: tmp_path, the test folder; name, the file name inside the artifact.
    Outputs: the path of the written file.
    Why: load_prod_model must load a real joblib file after the download.
    """
    source = tmp_path / "artifact" / name
    source.parent.mkdir(parents=True)
    joblib.dump({"model": "stand-in"}, source)
    return source


def test_unit_download_resolves_prod_to_version(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Alias prod on version v7 downloads the file to paths.model and returns 'v7'."""
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")
    fake_wandb.store[PROD_REF] = fake_wandb.registry_artifact("v7", _stored_model(tmp_path))
    destination = tmp_path / "models" / "model.joblib"
    assert registry.download_prod_model(_cfg(destination), destination) == "v7"
    assert destination.is_file()


@pytest.mark.parametrize(
    "entity, alias, ref",
    [
        ("test-team", None, "test-team/bike-test/bike_demand_model:prod"),
        (None, "staging", "bike-test/bike_demand_model:staging"),
    ],
)
def test_unit_download_uses_entity_and_alias_from_environment(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    entity: str | None, alias: str | None, ref: str,
) -> None:
    """WANDB_ENTITY is put in front of the reference and WANDB_MODEL_ALIAS replaces prod."""
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")
    for name, value in (("WANDB_ENTITY", entity), ("WANDB_MODEL_ALIAS", alias)):
        if value:
            monkeypatch.setenv(name, value)
    fake_wandb.store[ref] = fake_wandb.registry_artifact("v3", _stored_model(tmp_path))
    destination = tmp_path / "models" / "model.joblib"
    assert registry.download_prod_model(_cfg(destination), destination) == "v3"


def test_unit_download_missing_alias_raises(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No version carries prod: RuntimeError naming the project, the artifact name and prod."""
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")
    destination = tmp_path / "model.joblib"
    with pytest.raises(RuntimeError, match=r"project 'bike-test'.*artifact 'bike_demand_model'.*alias 'prod'"):
        registry.download_prod_model(_cfg(destination), destination)


def test_unit_download_without_key_raises(fake_wandb: SimpleNamespace, tmp_path: Path) -> None:
    """Without WANDB_API_KEY the download stops at once with a RuntimeError naming the key."""
    destination = tmp_path / "model.joblib"
    with pytest.raises(RuntimeError, match=r"WANDB_API_KEY"):
        registry.download_prod_model(_cfg(destination), destination)


def test_unit_download_wrong_file_name_raises(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An artifact without the file named in paths.model raises FileNotFoundError naming paths.model."""
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")
    fake_wandb.store[PROD_REF] = fake_wandb.registry_artifact("v7", _stored_model(tmp_path, "other.joblib"))
    destination = tmp_path / "models" / "model.joblib"
    with pytest.raises(FileNotFoundError, match=r"config.yaml: paths.model"):
        registry.download_prod_model(_cfg(destination), destination)


def test_unit_load_prod_model_returns_model_and_version(
    fake_wandb: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """load_prod_model downloads prod to paths.model and returns the loaded object with its version."""
    monkeypatch.setenv("WANDB_API_KEY", "dummy-test-value")
    fake_wandb.store[PROD_REF] = fake_wandb.registry_artifact("v7", _stored_model(tmp_path))
    model, version = registry.load_prod_model(_cfg(tmp_path / "models" / "model.joblib"))
    assert (model, version) == ({"model": "stand-in"}, "v7")


@pytest.mark.parametrize("source", [None, "", "local"])
def test_unit_serving_model_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str | None) -> None:
    """MODEL_SOURCE unset, empty or local loads the file at paths.model and reports version "local"."""
    joblib.dump({"weights": [1, 2]}, tmp_path / "model.joblib")
    monkeypatch.delenv("MODEL_SOURCE", raising=False)
    if source is not None:
        monkeypatch.setenv("MODEL_SOURCE", source)

    loaded = registry.load_serving_model({"paths": {"model": str(tmp_path / "model.joblib")}})

    assert loaded == ({"weights": [1, 2]}, "local")


@pytest.mark.parametrize("image_version, expected", [("v0", "v0"), ("", "local")])
def test_unit_serving_model_local_reports_image_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, image_version: str, expected: str
) -> None:
    """A local model reports MODEL_VERSION (set by the Docker build) when it is set, else "local"."""
    joblib.dump({"weights": [1, 2]}, tmp_path / "model.joblib")
    monkeypatch.delenv("MODEL_SOURCE", raising=False)
    monkeypatch.setenv("MODEL_VERSION", image_version)

    loaded = registry.load_serving_model({"paths": {"model": str(tmp_path / "model.joblib")}})

    assert loaded == ({"weights": [1, 2]}, expected)


def test_unit_serving_model_wandb_uses_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    """MODEL_SOURCE=wandb returns what load_prod_model returns."""
    monkeypatch.setenv("MODEL_SOURCE", "wandb")
    monkeypatch.setattr(registry, "load_prod_model", lambda cfg: (cfg["name"], "v7"))

    assert registry.load_serving_model({"name": "prod model"}) == ("prod model", "v7")


def test_unit_serving_model_unknown_source_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any other MODEL_SOURCE raises ValueError naming the value and the variable."""
    monkeypatch.setenv("MODEL_SOURCE", "s3")

    with pytest.raises(ValueError, match=r"MODEL_SOURCE 's3'.*local.*wandb"):
        registry.load_serving_model({})
