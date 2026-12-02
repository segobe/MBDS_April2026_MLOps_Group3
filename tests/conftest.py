"""Shared pytest fixtures for every test file.

Keeps the pipeline's log handlers from leaking between tests, switches W&B off by default and offers
a recording fake of wandb, so no test ever needs the network or a W&B key.
"""
import logging
import shutil
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace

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


@pytest.fixture(autouse=True)
def wandb_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test with WANDB_MODE=disabled and no W&B key, entity, alias or image model version."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    for name in ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_MODEL_ALIAS", "MODEL_VERSION"):
        monkeypatch.delenv(name, raising=False)


def _fake_finish(calls: dict[str, list], exit_code: int | None = None) -> None:
    """Record the exit code a fake run was finished with.

    Inputs: calls, the fake's call record; exit_code, as passed to run.finish.
    Outputs: none; appends exit_code to calls["finish"].
    Why: tests check that a failed pipeline closes the run as failed (exit code 1).
    """
    calls["finish"].append(exit_code)


def _fake_init(calls: dict[str, list], **kwargs: object) -> SimpleNamespace:
    """Record wandb.init's arguments and return a fake run that records log, log_artifact and finish.

    Inputs: calls, the fake's call record; kwargs, the arguments src.tracking passes to wandb.init.
    Outputs: a fake run with name, id, log, log_artifact and finish.
    Why: the tests see exactly what would have been sent to W&B, without the network.
    """
    calls["init"].append(kwargs)
    return SimpleNamespace(
        name=f"fake-run-{len(calls['init'])}", id="fake-id",
        log=calls["log"].append, log_artifact=calls["artifacts"].append, finish=partial(_fake_finish, calls),
    )


def _fake_artifact(**kwargs: object) -> SimpleNamespace:
    """Build a fake wandb.Artifact that remembers its name, type, metadata and added files.

    Inputs: kwargs, the arguments src.tracking passes to wandb.Artifact.
    Outputs: a namespace with those arguments, files (list) and add_file.
    Why: the tests check the artifact's metadata and that the model file was added.
    """
    files: list[str] = []
    return SimpleNamespace(**kwargs, files=files, add_file=files.append)


def _fake_lookup(store: dict[str, SimpleNamespace], errors: object, name: str, type: str | None = None) -> object:
    """Return the fake registry artifact stored under a reference such as "project/name:prod".

    Inputs: store, reference -> fake artifact; errors, wandb.errors; name, the reference; type, ignored.
    Outputs: the stored fake artifact.
    Raises: wandb.errors.CommError when nothing is stored under name, like W&B for a missing alias.
    Why: lets the registry tests choose which aliases exist.
    """
    if name not in store:
        raise errors.CommError(f"artifact '{name}' not found")
    return store[name]


def _fake_download(source: Path, root: str) -> str:
    """Copy a prepared model file into root, as artifact.download does.

    Inputs: source, the file the fake artifact holds; root, the download folder.
    Outputs: root, the folder the file was copied into.
    Why: the registry tests need a real file to load after the download.
    """
    Path(root).mkdir(parents=True, exist_ok=True)
    shutil.copy(source, Path(root) / source.name)
    return root


def make_registry_artifact(version: str, source: Path) -> SimpleNamespace:
    """Build a fake registry artifact with a version and a download that copies source.

    Inputs: version, for example "v7"; source, the model file the artifact holds.
    Outputs: a namespace with version and download(root=...).
    Why: shared by the registry tests to put a model version under an alias.
    """
    return SimpleNamespace(version=version, download=partial(_fake_download, source))


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace wandb in src.tracking and src.registry with a recording fake (calls, store, registry_artifact)."""
    from src import registry, tracking

    errors = tracking.wandb.errors
    calls: dict[str, list] = {"init": [], "log": [], "artifacts": [], "finish": []}
    store: dict[str, SimpleNamespace] = {}
    fake = SimpleNamespace(
        init=partial(_fake_init, calls), Artifact=_fake_artifact, Table=SimpleNamespace, errors=errors,
        Api=partial(SimpleNamespace, artifact=partial(_fake_lookup, store, errors)), calls=calls, store=store,
        registry_artifact=make_registry_artifact,
    )
    monkeypatch.setattr(tracking, "wandb", fake)
    monkeypatch.setattr(registry, "wandb", fake)
    monkeypatch.setattr(tracking, "_PENDING_PREDICTIONS", [])
    return fake
