"""Read the model a person aliased prod in the W&B registry, download it and load it.

Serves README "Experiment tracking and model registry": the live API serves the version a person promoted
after comparing runs on validation, never simply the newest one. Only this module and src/tracking.py
import wandb. Used by the API (load_serving_model, chosen by MODEL_SOURCE) and by the prod model download script.
"""
import logging
import os
from pathlib import Path

import wandb

from src.utils import load_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIAS = "prod"
LOCAL_VERSION = "local"


def _artifact_reference(cfg: dict) -> tuple[str, str]:
    """Build the W&B reference of the aliased model, e.g. "team/bike-demand-forecast/bike_demand_model:prod".

    Inputs: cfg, the settings (wandb.project, wandb.model_artifact_name, wandb.model_alias);
        WANDB_ENTITY and WANDB_MODEL_ALIAS from the environment, if set.
    Outputs: (reference, alias).
    Why: the entity is a secret-map value and the alias can be switched (e.g. to roll back) without code.
    """
    settings = cfg["wandb"]
    alias = os.environ.get("WANDB_MODEL_ALIAS") or settings.get("model_alias") or DEFAULT_ALIAS
    reference = f"{settings['project']}/{settings['model_artifact_name']}:{alias}"
    entity = os.environ.get("WANDB_ENTITY")
    return (f"{entity}/{reference}" if entity else reference), alias


def download_prod_model(cfg: dict, destination: Path) -> str:
    """Resolve the alias (prod by default) to a model version and download its file to destination.

    Inputs: cfg, the settings (wandb section); destination, the model file path (config.yaml: paths.model).
    Outputs: the resolved version, e.g. "v7".
    Raises: RuntimeError without WANDB_API_KEY or when no version carries the alias;
        FileNotFoundError when the artifact has no file named like destination.
    Why: the API and scripts serve exactly the version a person promoted, and can report it.
    """
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(
            "WANDB_API_KEY is not set, so the prod model cannot be downloaded from W&B. "
            "Set it in .env or the Render Environment, or load the local model instead (MODEL_SOURCE=local)."
        )
    reference, alias = _artifact_reference(cfg)
    try:
        artifact = wandb.Api().artifact(reference, type="model")
    except (wandb.errors.CommError, ValueError) as err:
        raise RuntimeError(
            f"No model found at {reference}: W&B project '{cfg['wandb']['project']}', artifact "
            f"'{cfg['wandb']['model_artifact_name']}', alias '{alias}'. Give a version the alias in the W&B "
            "interface (README, Experiment tracking and model registry) and check WANDB_ENTITY."
        ) from err
    path = Path(destination)
    artifact.download(root=str(path.parent))
    if not path.is_file():
        raise FileNotFoundError(
            f"Model version {artifact.version} of {reference} has no file {path.name}. "
            "Check config.yaml: paths.model (the file name must match the one the pipeline logged)."
        )
    logger.info("Downloaded %s (version %s) to %s", reference, artifact.version, path)
    return artifact.version


def load_prod_model(cfg: dict) -> tuple[object, str]:
    """Download the aliased model to paths.model and load it.

    Inputs: cfg, the settings (wandb and paths sections).
    Outputs: (the fitted pipeline, its version such as "v7").
    Raises: RuntimeError or FileNotFoundError from download_prod_model.
    Why: the API (MODEL_SOURCE=wandb) loads the promoted model once at start-up and reports its version.
    """
    destination = PROJECT_ROOT / cfg["paths"]["model"]
    version = download_prod_model(cfg, destination)
    return load_model(destination), version


def load_serving_model(cfg: dict) -> tuple[object, str]:
    """Load the model the API serves from the place MODEL_SOURCE names.

    Inputs: cfg, the settings (paths section, and wandb for MODEL_SOURCE=wandb); MODEL_SOURCE from the
        environment: local (also when unset or empty) or wandb.
    Outputs: (the fitted pipeline, its version: for the file at paths.model, MODEL_VERSION (set by the Docker
        build, e.g. "v7") or else "local"; for wandb the resolved version such as "v7").
    Raises: ValueError for another MODEL_SOURCE; FileNotFoundError or RuntimeError when the model is not there.
    Why: a laptop serves the model it just trained, the live service the version a person promoted; an image
        with a baked-in model still reports which registry version it carries.
    """
    source = os.environ.get("MODEL_SOURCE") or "local"
    if source == "wandb":
        return load_prod_model(cfg)
    if source != "local":
        raise ValueError(f"Unknown MODEL_SOURCE '{source}'. Check .env or the environment: use local or wandb.")
    return load_model(PROJECT_ROOT / cfg["paths"]["model"]), os.environ.get("MODEL_VERSION") or LOCAL_VERSION
