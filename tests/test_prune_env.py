"""Tests for scripts/prune_env.py: which packages the serving image can drop from the locked environment.

Fake conda-meta folders in tmp_path only; never a real conda environment.
"""
import json
from pathlib import Path

import pytest

from scripts import prune_env


def _fake_env(tmp_path: Path, packages: dict[str, list[str]]) -> Path:
    """Write one conda-meta JSON file per package, as conda and micromamba do.

    Inputs: tmp_path, the test folder; packages, name -> dependency specs such as "numpy >=1.26".
    Outputs: the fake environment folder.
    Why: prune_env reads only conda-meta, so a few small JSON files stand for a whole environment.
    """
    meta = tmp_path / "env" / "conda-meta"
    meta.mkdir(parents=True)
    for name, depends in packages.items():
        (meta / f"{name}-1.0-0.json").write_text(json.dumps({"name": name, "depends": depends}))
    (meta / "history").write_text("not a package")
    return tmp_path / "env"


def test_unit_packages_to_remove_keeps_roots_and_dependencies(tmp_path: Path) -> None:
    """Root fastapi needs pydantic and python; pytest and its pluggy are dropped; shared python is kept."""
    env = _fake_env(tmp_path, {
        "python": ["__glibc >=2.17"], "fastapi": ["pydantic >=2", "python >=3.9"], "pydantic": ["python"],
        "pytest": ["pluggy", "python"], "pluggy": ["python"],
    })
    assert prune_env.packages_to_remove(env, ["fastapi"]) == ["pluggy", "pytest"]


def test_unit_packages_to_remove_nothing_when_all_needed(tmp_path: Path) -> None:
    """When every package is a root or a dependency of one, nothing is removed."""
    env = _fake_env(tmp_path, {"python": [], "pandas": ["numpy", "python"], "numpy": ["python"]})
    assert prune_env.packages_to_remove(env, ["pandas"]) == []


def test_unit_unknown_root_raises(tmp_path: Path) -> None:
    """A root that is not installed raises ValueError naming it and the lock file."""
    env = _fake_env(tmp_path, {"python": []})
    with pytest.raises(ValueError, match=r"fastapi.*conda-lock.yml"):
        prune_env.packages_to_remove(env, ["python", "fastapi"])


def test_unit_missing_conda_meta_raises(tmp_path: Path) -> None:
    """A folder without conda-meta raises FileNotFoundError naming conda-meta."""
    with pytest.raises(FileNotFoundError, match=r"conda-meta"):
        prune_env.packages_to_remove(tmp_path, ["python"])


def test_unit_main_prints_one_name_per_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command line prints the packages to remove, one per line, for micromamba remove."""
    env = _fake_env(tmp_path, {"python": [], "flake8": ["python"], "dvc": ["python"]})
    prune_env.main([str(env), "python"])
    assert capsys.readouterr().out.split() == ["dvc", "flake8"]
