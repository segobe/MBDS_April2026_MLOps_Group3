"""Tests for Dockerfile and .dockerignore: the serving image gets every module it needs and nothing else.

Reads the two files as text; needs neither Docker nor a build. Catches the usual breakage early: a new
import in src/api.py without a matching "!" line in .dockerignore, or a development folder let into the image.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
IMPORT_PATTERN = re.compile(r"^(?:from src\.(\w+) import|import src\.(\w+))", re.MULTILINE)


def _rules() -> list[str]:
    """Read the .dockerignore rules without comments and blank lines.

    Inputs: none; reads .dockerignore at the repository root.
    Outputs: the rules in file order.
    Why: the order matters: "*" first, then the "!" exceptions.
    """
    lines = (REPO / ".dockerignore").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def _allowed() -> set[str]:
    """Return the paths .dockerignore lets back into the build context.

    Inputs: none.
    Outputs: the paths of the "!" rules, without the "!".
    Why: the allow-list is the complete list of what the image can contain.
    """
    return {rule[1:] for rule in _rules() if rule.startswith("!")}


def _modules_needed_by(start: str) -> set[str]:
    """Follow "from src.x import" lines from one module to every src module it needs, directly or not.

    Inputs: start, a module name in src/, e.g. "api".
    Outputs: the module names, start included.
    Why: the image must contain each of them, or the API fails at start-up.
    """
    needed, todo = set(), [start]
    while todo:
        name = todo.pop()
        if name in needed:
            continue
        needed.add(name)
        text = (REPO / "src" / f"{name}.py").read_text()
        todo.extend(first or second for first, second in IMPORT_PATTERN.findall(text))
    return needed


def test_unit_dockerignore_is_an_allow_list() -> None:
    """The first rule excludes everything; .env is excluded again after the exceptions."""
    rules = _rules()
    assert rules[0] == "*"
    assert ".env" in rules and ".env.*" in rules


def test_unit_api_needs_known_modules() -> None:
    """Worked out by hand from the imports: api needs config, infer, logger, registry, tracking and their helpers."""
    assert _modules_needed_by("api") == {
        "api", "config", "infer", "logger", "registry", "tracking", "clean_data", "validate", "utils",
    }


def test_unit_dockerignore_allows_every_module_the_api_needs() -> None:
    """Every module src/api.py needs, plus features.py (the saved pipeline refers to it), enters the image."""
    needed = {f"src/{name}.py" for name in _modules_needed_by("api") | {"features", "__init__"}}
    assert needed <= _allowed()
    assert {"config.yaml", "models/model.joblib", "conda-lock.yml"} <= _allowed()


@pytest.mark.parametrize(
    "path", ["src/main.py", "src/train.py", "src/evaluate.py", "src/load_data.py", "tests", "notebooks", "data",
             ".git", ".env", "logs", "wandb"],
)
def test_unit_dockerignore_keeps_development_files_out(path: str) -> None:
    """Training code, tests, notebooks, data, logs and secrets are never let back into the build context."""
    assert not any(allowed == path or allowed.startswith(f"{path}/") for allowed in _allowed())


@pytest.mark.parametrize(
    "line",
    ["--file /tmp/conda-lock.yml", "FROM debian:", "USER app", "HEALTHCHECK", "--port ${PORT:-8000}",
     "ARG GIT_COMMIT", "ARG MODEL_VERSION", "GIT_COMMIT=${GIT_COMMIT}", "MODEL_VERSION=${MODEL_VERSION}"],
)
def test_unit_dockerfile_has_required_parts(line: str) -> None:
    """The Dockerfile installs from the lock, runs as app, checks /health, uses PORT and sets both build args."""
    assert line in (REPO / "Dockerfile").read_text()


def test_unit_dockerfile_bakes_in_no_secret() -> None:
    """No instruction line names an API key, token, secret or password: keys arrive at run time only."""
    lines = [line for line in (REPO / "Dockerfile").read_text().splitlines() if not line.lstrip().startswith("#")]
    assert lines and not any(re.search(r"API_KEY|TOKEN|SECRET|PASSWORD", line) for line in lines)
