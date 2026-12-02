"""Write experiment evidence to Weights & Biases: run config, lineage, metrics, the model artifact, predictions.

Serves README "Experiment tracking and model registry": every gated training run is traceable to its
code (git commit), its data (md5 of hour.csv from DVC) and its metrics, and only a model that passed the
gate becomes an artifact version a person can alias prod. Only this module and src/registry.py import wandb.
Every helper accepts run=None and then does nothing, so WANDB_MODE=disabled or a missing key never breaks
the pipeline, the tests or the API.
"""
import logging
import os
import subprocess
from pathlib import Path

import wandb
import yaml

logger = logging.getLogger(__name__)

MODES = ("online", "offline", "disabled")
REQUIRED_KEYS = ("project", "model_artifact_name")
UNKNOWN = "unknown"
_PENDING_PREDICTIONS: list[dict] = []


def _tracking_mode(cfg: dict) -> str:
    """Decide the W&B mode for this process.

    Inputs: cfg, the settings (wandb.enabled); WANDB_MODE and WANDB_API_KEY from the environment.
    Outputs: "online", "offline" or "disabled" (switched off in config.yaml, by WANDB_MODE or by a missing key).
    Raises: ValueError for a WANDB_MODE other than online, offline or disabled; ValueError from _check_settings.
    Why: tracking is optional; an online run without a key would fail, so it is switched off instead.
    """
    if not cfg.get("wandb", {}).get("enabled", False):
        return "disabled"
    mode = (os.environ.get("WANDB_MODE") or "online").strip().lower()  # empty in a copied .env.example = online
    if mode not in MODES:
        raise ValueError(f"Unknown WANDB_MODE '{mode}'. Check .env or the environment: use one of {MODES}.")
    if mode == "online" and not os.environ.get("WANDB_API_KEY"):
        return "disabled"
    if mode != "disabled":
        _check_settings(cfg["wandb"])
    return mode


def _check_settings(settings: dict) -> None:
    """Stop when tracking is on but the project or the artifact name is missing.

    Inputs: settings, the wandb section of config.yaml.
    Outputs: none.
    Raises: ValueError naming the missing key.
    Why: a run without a project or an artifact name could not be found or registered later.
    """
    for key in REQUIRED_KEYS:
        if not settings.get(key):
            raise ValueError(f"Tracking is on but wandb.{key} is empty. Check config.yaml: wandb.{key}.")


def _init_run(cfg: dict, mode: str, job_type: str, run_config: dict | None) -> object:
    """Start one W&B run with the project settings from config.yaml and the entity from the environment.

    Inputs: cfg, the settings; mode, online or offline; job_type, "train" or "inference"; run_config, logged as config.
    Outputs: the W&B run.
    Raises: wandb.errors.Error from wandb.init (network, key, entity).
    Why: training runs and prediction batches land in the same project, told apart by job_type.
    """
    settings = cfg["wandb"]
    return wandb.init(
        project=settings["project"], entity=os.environ.get("WANDB_ENTITY") or None, name=settings.get("name"),
        group=settings.get("group"), tags=settings.get("tags"), job_type=job_type, config=run_config, mode=mode,
    )


def start_run(cfg: dict) -> object | None:
    """Start the training run with the whole config (lineage included) as its W&B config.

    Inputs: cfg, the settings from config.yaml plus a "lineage" section (collect_lineage).
    Outputs: the W&B run, or None when tracking is off (config.yaml, WANDB_MODE=disabled or no WANDB_API_KEY).
    Raises: ValueError from _tracking_mode; RuntimeError when W&B refuses the run.
    Why: main.py owns the run, so every gated training run is recorded with the settings that produced it.
    """
    mode = _tracking_mode(cfg)
    if mode == "disabled":
        logger.info("W&B tracking off (wandb.enabled, WANDB_MODE=disabled or no WANDB_API_KEY): run not tracked")
        return None
    try:
        run = _init_run(cfg, mode, "train", cfg)
    except wandb.errors.Error as err:
        raise RuntimeError(
            f"Could not start the W&B run: {err}. Check WANDB_API_KEY and WANDB_ENTITY in .env, "
            "or set WANDB_MODE=disabled to run without tracking."
        ) from err
    logger.info("W&B run %s started (mode %s, project %s)", run.id, mode, cfg["wandb"]["project"])
    return run


def log_metrics(run: object | None, metrics: dict[str, float], prefix: str) -> None:
    """Log metrics under a prefix, for example validation/weighted_mae_ratio.

    Inputs: run, the W&B run or None; metrics, name -> value; prefix, "validation" or "test".
    Outputs: none; does nothing when run is None.
    Why: the prefix keeps validation (used for the gate) and test (scored once) apart when comparing runs.
    """
    if run is None:
        return
    run.log({f"{prefix}/{name}": float(value) for name, value in metrics.items()})


def log_model_artifact(run: object | None, model_path: Path, cfg: dict, metadata: dict) -> None:
    """Log the saved model as a new version of the model artifact, with its lineage as metadata.

    Inputs: run, the W&B run or None; model_path, the saved model; cfg, the settings (wandb.model_artifact_name);
        metadata, lineage and metrics stored on the artifact version.
    Outputs: none; does nothing when run is None.
    Raises: FileNotFoundError if model_path has no file.
    Why: only a model that passed the gate becomes a version a person can alias prod.
    """
    if run is None:
        return
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"No model file at {path} to register. Check config.yaml: paths.model.")
    artifact = wandb.Artifact(name=cfg["wandb"]["model_artifact_name"], type="model", metadata=metadata)
    artifact.add_file(str(path))
    run.log_artifact(artifact)
    logger.info("Logged %s as a new version of W&B artifact %s", path, cfg["wandb"]["model_artifact_name"])


def finish_run(run: object | None, failed: bool = False) -> None:
    """Close the run as successful (exit code 0) or failed (exit code 1).

    Inputs: run, the W&B run or None; failed, True after a failed gate or any pipeline error.
    Outputs: none; does nothing when run is None.
    Why: a failed run stays visible in W&B as failed, so it is never mistaken for a release candidate.
    """
    if run is None:
        return
    run.finish(exit_code=1 if failed else 0)
    logger.info("W&B run finished as %s", "failed" if failed else "successful")


def _git_commit(repo_root: Path) -> str:
    """Return the current commit hash, or "unknown" without git or outside a repository.

    Inputs: repo_root, the folder to run git in.
    Outputs: the full commit hash or "unknown".
    Why: links a run and its model to the exact code; Docker images and some CI steps have no .git folder.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as err:
        logger.warning("Git commit not available (%s): lineage records '%s'", err, UNKNOWN)
        return UNKNOWN
    return result.stdout.strip()


def _data_md5(raw_data_path: Path) -> str:
    """Return the md5 of the raw data from its DVC pointer (hour.csv.dvc), or "unknown" without one.

    Inputs: raw_data_path, the raw CSV (config.yaml: paths.raw_data); the pointer sits next to it.
    Outputs: outs[0].md5 from the pointer, or "unknown" if there is no pointer yet.
    Raises: ValueError when the pointer exists but has no outs[0].md5.
    Why: DVC already computed the md5; reading it ties the run to the exact data version in the B2 bucket.
    """
    pointer = Path(f"{raw_data_path}.dvc")
    if not pointer.is_file():
        logger.warning("No DVC pointer %s: lineage records data md5 '%s'", pointer, UNKNOWN)
        return UNKNOWN
    content = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    outs = content.get("outs") if isinstance(content, dict) else None
    if not outs or not isinstance(outs[0], dict) or "md5" not in outs[0]:
        raise ValueError(f"{pointer} has no outs[0].md5. Recreate it with: dvc add {raw_data_path}")
    return str(outs[0]["md5"])


def collect_lineage(repo_root: Path, raw_data_path: Path) -> dict[str, str]:
    """Collect the lineage fields logged with every run and model: git commit and raw data md5.

    Inputs: repo_root, the repository folder; raw_data_path, the raw CSV (config.yaml: paths.raw_data).
    Outputs: {"git_commit": ..., "data_md5": ...}, each "unknown" if not available.
    Raises: ValueError from _data_md5 for a broken DVC pointer.
    Why: a live prediction can then be traced to its model, data and commit.
    """
    return {"git_commit": _git_commit(repo_root), "data_md5": _data_md5(raw_data_path)}


def _batch_size(cfg: dict) -> int:
    """Read api.log_batch_size and check it is a whole number of at least 1.

    Inputs: cfg, the settings (api.log_batch_size).
    Outputs: the batch size.
    Raises: ValueError for a missing, non-integer or too small value.
    Why: a wrong batch size would either never send predictions or send one run per request.
    """
    size = cfg.get("api", {}).get("log_batch_size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError(
            f"api.log_batch_size must be a whole number of at least 1, got {size!r}. "
            "Check config.yaml: api.log_batch_size."
        )
    return size


def _send_batch(cfg: dict, mode: str, rows: list[dict]) -> None:
    """Send prediction rows to W&B as one table in a short inference run; a W&B error only warns.

    Inputs: cfg, the settings; mode, online or offline; rows, the prediction rows (same keys in each row).
    Outputs: none.
    Why: monitoring must never stop the API from answering, so a failed send is logged, not raised.
    """
    columns = list(rows[0])
    table = wandb.Table(columns=columns, data=[[row.get(column) for column in columns] for row in rows])
    try:
        run = _init_run(cfg, mode, "inference", None)
        run.log({"predictions": table, "predictions/rows": len(rows)})
        run.finish()
    except wandb.errors.Error as err:
        logger.warning("%d prediction rows not sent to W&B: %s", len(rows), err)
        return
    logger.info("Sent %d prediction rows to W&B", len(rows))


def log_prediction_batch(cfg: dict, rows: list[dict]) -> None:
    """Collect prediction rows and send them to W&B once api.log_batch_size rows are waiting.

    Inputs: cfg, the settings (wandb and api sections); rows, the new prediction rows, e.g. ts and prediction.
    Outputs: none; does nothing when tracking is off.
    Raises: ValueError from _tracking_mode or _batch_size.
    Why: used by the API (task 07); batching keeps one W&B run per many requests instead of one per request.
    """
    mode = _tracking_mode(cfg)
    if mode == "disabled":
        return
    size = _batch_size(cfg)
    _PENDING_PREDICTIONS.extend(rows)
    if len(_PENDING_PREDICTIONS) < size:
        return
    batch = list(_PENDING_PREDICTIONS)
    _PENDING_PREDICTIONS.clear()
    _send_batch(cfg, mode, batch)
