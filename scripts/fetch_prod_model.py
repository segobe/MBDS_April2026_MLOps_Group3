"""Download the model version aliased prod in W&B, so the release image carries exactly that version.

Serves README sections 2 (CI/CD) and 7 (Releases): a person moves the alias prod in W&B; the release workflow
runs this script and bakes that version into the image (MODEL_VERSION, shown by /health).
Read-only in W&B: it never logs, tags or moves anything. The alias logic lives in src/registry.py, shared with
the API. Needs WANDB_API_KEY and WANDB_ENTITY (.env on a laptop; GitHub Secret and Variable in the workflow).
Usage, from the repo root: python -m scripts.fetch_prod_model [--output models/model.joblib]
"""
import argparse
import os
import sys
from pathlib import Path

from src import registry
from src.config import load_config, load_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_github_output(version: str, github_output: str | None) -> None:
    """Append MODEL_VERSION=<version> to the GitHub Actions output file, if there is one.

    Inputs: version, e.g. "v3"; github_output, the $GITHUB_OUTPUT path, or None outside GitHub Actions.
    Outputs: none.
    Why: the next workflow step passes the version to docker build, so /health can report it.
    """
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"MODEL_VERSION={version}\n")


def fetch_prod_model(config_path: Path, output: Path | None, env_path: Path) -> str:
    """Download the aliased model and report its version.

    Inputs: config_path, config.yaml; output, where to save the model (None: config.yaml paths.model);
        env_path, an optional .env file with WANDB_API_KEY and WANDB_ENTITY.
    Outputs: the resolved version, e.g. "v3"; also written to $GITHUB_OUTPUT when set.
    Raises: FileNotFoundError or ValueError for a bad config; RuntimeError or FileNotFoundError from the registry.
    Why: the release ships the version a person approved, never whatever model happens to be on disk.
    """
    load_env(env_path)
    cfg = load_config(config_path)
    destination = Path(output) if output else PROJECT_ROOT / cfg["paths"]["model"]
    version = registry.download_prod_model(cfg, destination)
    write_github_output(version, os.environ.get("GITHUB_OUTPUT"))
    return version


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options.

    Inputs: argv, the arguments (None reads sys.argv).
    Outputs: the parsed options (config, output, env).
    Why: the defaults fit the repository; tests and the workflow can point elsewhere.
    """
    parser = argparse.ArgumentParser(description="Download the W&B model version aliased prod.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=None, help="default: config.yaml paths.model")
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env", help="optional .env with the W&B key")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download the prod model and print its version.

    Inputs: argv, the command-line arguments (None reads sys.argv).
    Outputs: 0 on success (prints MODEL_VERSION=<version>), 1 when the model cannot be fetched.
    Why: a non-zero exit stops the release before an image without an approved model is built.
    """
    args = _parse_args(argv)
    try:
        version = fetch_prod_model(args.config, args.output, args.env)
    except (RuntimeError, FileNotFoundError, ValueError) as err:
        print(f"FAILED to fetch the prod model: {err}", file=sys.stderr)
        return 1
    print(f"MODEL_VERSION={version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
