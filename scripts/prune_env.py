"""List the packages of a conda environment that the API does not need.

Serves README "Docker": the image installs the exact versions from conda-lock.yml (the same lock CI uses),
then removes everything that is not a serving package or a dependency of one (pytest, flake8, dvc,
matplotlib, Jupyter, conda-lock), so the image stays lean without a second, drifting environment file.
Used by the Dockerfile's builder stage:
    python scripts/prune_env.py /opt/env python pandas ... > remove.txt
    micromamba remove -y -p /opt/env --force $(cat remove.txt)
Prints its result, one package name per line (scripts may print; src/ modules log).
"""
import argparse
import json
from pathlib import Path


def read_installed(env_dir: Path) -> dict[str, list[str]]:
    """Read every installed package and the names of its dependencies from conda-meta.

    Inputs: env_dir, the conda environment folder.
    Outputs: package name -> dependency names (the first word of each spec, e.g. "numpy" from "numpy >=1.26").
    Raises: FileNotFoundError when env_dir has no conda-meta folder or no package records in it.
    Why: conda-meta is the record conda and micromamba keep of what they installed and why.
    """
    meta = Path(env_dir) / "conda-meta"
    records = sorted(meta.glob("*.json")) if meta.is_dir() else []
    if not records:
        raise FileNotFoundError(f"No package records in {meta}. Pass the folder of an installed conda environment.")
    installed = {}
    for record in records:
        content = json.loads(record.read_text())
        installed[content["name"]] = [spec.split()[0] for spec in content.get("depends", [])]
    return installed


def needed_packages(installed: dict[str, list[str]], roots: list[str]) -> set[str]:
    """Collect the roots and, step by step, everything they depend on.

    Inputs: installed, from read_installed; roots, the packages the API imports directly.
    Outputs: the names of all packages to keep.
    Raises: ValueError when a root is not installed.
    Why: removing a dependency of fastapi or scikit-learn would break the API at start-up.
    """
    missing = [root for root in roots if root not in installed]
    if missing:
        raise ValueError(f"Root packages {missing} are not installed. Check the Dockerfile list and conda-lock.yml.")
    keep, todo = set(), list(roots)
    while todo:
        name = todo.pop()
        if name in keep or name not in installed:  # not installed: virtual packages such as __glibc
            continue
        keep.add(name)
        todo.extend(installed[name])
    return keep


def packages_to_remove(env_dir: Path, roots: list[str]) -> list[str]:
    """Name every installed package that is neither a root nor needed by one.

    Inputs: env_dir, the conda environment folder; roots, the packages the API imports directly.
    Outputs: the package names to remove, sorted.
    Raises: FileNotFoundError from read_installed; ValueError from needed_packages.
    Why: the image keeps only what serving needs, at the versions conda-lock.yml pinned.
    """
    installed = read_installed(env_dir)
    return sorted(set(installed) - needed_packages(installed, roots))


def main(argv: list[str] | None = None) -> None:
    """Print the packages to remove, one per line, for micromamba remove.

    Inputs: argv, the command line arguments (env_dir, then the root packages); None reads sys.argv.
    Outputs: none; prints the names.
    Why: the Dockerfile reads the list from standard output.
    """
    parser = argparse.ArgumentParser(description="List the conda packages the serving image does not need.")
    parser.add_argument("env_dir", type=Path, help="installed conda environment, e.g. /opt/env")
    parser.add_argument("roots", nargs="+", help="packages the API imports directly")
    args = parser.parse_args(argv)
    print("\n".join(packages_to_remove(args.env_dir, args.roots)))


if __name__ == "__main__":
    main()
