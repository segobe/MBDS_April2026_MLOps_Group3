"""Run the bike demand pipeline end to end with one command: python -m src.main.

Serves README "1. Business case": Solution (nightly batch, a forecast for every hour of tomorrow)
and Goal and success metrics (quality gate: weighted_mae_ratio <= 0.85 on the validation split).
Orchestrates only: the logic here is the split, the gate check and the selection of tomorrow's rows;
every setting comes from config.yaml (loaded into SETTINGS below), secrets from the environment or .env.
Owns the W&B run (src/tracking.py): evidence first, gate second, artifact last.
"""
import logging
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import train_test_split

from src.clean_data import clean_dataframe
from src.config import load_config, load_env
from src.evaluate import evaluate_model
from src.features import get_feature_preprocessor
from src.infer import run_inference
from src.load_data import load_raw_data
from src.logger import setup_logging
from src.tracking import collect_lineage, finish_run, log_metrics, log_model_artifact, start_run
from src.train import train_model
from src.utils import load_csv, load_model, save_csv, save_model
from src.validate import validate_dataframe

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SETTINGS = load_config(PROJECT_ROOT / "config.yaml")


def _check_split_inputs(
    X: pd.DataFrame, y: pd.Series, test_size: float, val_size: float, stratify: bool, time_ordered: bool
) -> None:
    """Stop when the split settings or the inputs cannot give three valid parts.

    Inputs: X and y, features and target; test_size and val_size, shares of all rows;
        stratify and time_ordered, the split mode flags.
    Outputs: none.
    Raises: ValueError for sizes outside (0, 1) or summing to 1 or more, both flags set, or unequal lengths.
    Why: a wrong split silently leaks the future or scores the model on too few rows.
    """
    if not (0 < test_size < 1 and 0 < val_size < 1) or test_size + val_size >= 1:
        raise ValueError(
            f"test_size {test_size} and val_size {val_size} must each be between 0 and 1 and sum to less than 1. "
            "Check SETTINGS['split']."
        )
    if stratify and time_ordered:
        raise ValueError(
            "stratify and time_ordered cannot both be true. "
            "Check SETTINGS['split']['stratify'] and SETTINGS['split']['time_ordered']."
        )
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)}. Pass features and target of the same rows.")


def _split_time_ordered(X: pd.DataFrame, y: pd.Series, test_size: float, val_size: float) -> tuple:
    """Split by row order: the last rows are test, the rows before them validation.

    Inputs: X and y, sorted by time; test_size and val_size, shares of all rows.
    Outputs: (X_train, X_val, X_test, y_train, y_val, y_test).
    Raises: ValueError if the train part would be empty.
    Why: the model is always scored on hours after the ones it learned from (notebook section 4).
    """
    n_test, n_val = round(test_size * len(X)), round(val_size * len(X))
    n_train = len(X) - n_val - n_test
    if n_train < 1:
        raise ValueError(
            f"Splitting {len(X)} rows into validation {n_val} and test {n_test} leaves no training rows. "
            "Check SETTINGS['split'] and the size of the data."
        )
    cuts = [slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, len(X))]
    return tuple(X.iloc[cut] for cut in cuts) + tuple(y.iloc[cut] for cut in cuts)


def _split_random(
    X: pd.DataFrame, y: pd.Series, test_size: float, val_size: float, random_state: int, stratify: bool
) -> tuple:
    """Split with train_test_split twice, optionally stratified by y (course contract).

    Inputs: X and y; test_size and val_size, shares of all rows; random_state, the seed; stratify, keep y shares.
    Outputs: (X_train, X_val, X_test, y_train, y_val, y_test).
    Why: kept for the course contract; this project uses time_ordered=True.
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), random_state=random_state,
        stratify=y_rest if stratify else None,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float, val_size: float,
    random_state: int, stratify: bool, time_ordered: bool = False,
) -> tuple:
    """Split features and target into train, validation and test parts.

    Inputs: X and y; test_size and val_size, shares of all rows; random_state and stratify, for the
        random path; time_ordered, keep row order (SETTINGS passes True).
    Outputs: (X_train, X_val, X_test, y_train, y_val, y_test).
    Raises: ValueError from _check_split_inputs or _split_time_ordered.
    Why: the split happens before anything is fitted, so no information leaks from validation or test.
    """
    _check_split_inputs(X, y, test_size, val_size, stratify, time_ordered)
    if time_ordered:
        parts = _split_time_ordered(X, y, test_size, val_size)
    else:
        parts = _split_random(X, y, test_size, val_size, random_state, stratify)
    logger.info("Split %d rows: train %d, validation %d, test %d", len(X), len(parts[0]), len(parts[1]), len(parts[2]))
    return parts


def _resolve_paths(paths: dict) -> dict[str, Path]:
    """Turn every path in SETTINGS['paths'] into an absolute path under PROJECT_ROOT.

    Inputs: paths, the SETTINGS['paths'] dictionary (relative or absolute strings).
    Outputs: the same keys with absolute Path values; absolute inputs stay as they are.
    Why: python -m src.main then works from any folder, not only the repo root.
    """
    return {name: PROJECT_ROOT / path for name, path in paths.items()}


def _gate_met(metrics: dict[str, float], gate: dict) -> bool:
    """Check one metric against the quality gate.

    Inputs: metrics, evaluate_model output; gate, SETTINGS['quality_gate'] (metric_key, comparison, threshold).
    Outputs: True if the metric meets the threshold in the given direction.
    Raises: ValueError for an unknown comparison or a metric key that is not in metrics.
    Why: the release decision is a setting, not code (README, Goal and success metrics).
    """
    if gate["comparison"] not in ("<=", ">="):
        raise ValueError(
            f"Unknown comparison '{gate['comparison']}', use '<=' or '>='. "
            "Check SETTINGS['quality_gate']['comparison']."
        )
    if gate["metric_key"] not in metrics:
        raise ValueError(
            f"Metric '{gate['metric_key']}' is not in the evaluation output {sorted(metrics)}. "
            "Check SETTINGS['quality_gate']['metric_key'] and SETTINGS['evaluation']['baseline_column']."
        )
    value = metrics[gate["metric_key"]]
    return value <= gate["threshold"] if gate["comparison"] == "<=" else value >= gate["threshold"]


def _log_split_ranges(ts: pd.Series, parts: dict[str, pd.DataFrame]) -> None:
    """Log the first and last timestamp of each split part.

    Inputs: ts, the timestamps of all cleaned rows; parts, {name: X part} sharing ts's index.
    Outputs: none.
    Why: the log shows that train ends before validation starts, as evidence for the chronological split.
    """
    # The warm-up rows dropped by clean_data move the boundaries about a day off Q3/Q4 2012 (accepted in the brief).
    for name, part in parts.items():
        logger.info("%s split: %s to %s", name, ts.loc[part.index].min(), ts.loc[part.index].max())


def _check_feature_columns(X_train: pd.DataFrame) -> None:
    """Stop when a feature column from SETTINGS is not in the training data.

    Inputs: X_train, the training features.
    Outputs: none.
    Raises: ValueError listing the missing columns.
    Why: fails before the fit with a clear message instead of a scikit-learn error mid-pipeline.
    """
    features = SETTINGS["features"]
    missing = [c for c in features["calendar_columns"] + features["past_demand_columns"] if c not in X_train.columns]
    if missing:
        raise ValueError(f"Feature columns {missing} are not in the training data. Check SETTINGS['features'].")


def _features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the target from the features; ts is dropped from the features.

    Inputs: df, cleaned rows.
    Outputs: (X, y) with X = every column except the target and the id column.
    Why: training and inference must pass the model exactly the same columns.
    """
    problem = SETTINGS["problem"]
    return df.drop(columns=[problem["target_column"], problem["id_column"]]), df[problem["target_column"]]


def _enforce_gate(metrics: dict[str, float]) -> None:
    """Stop the run when the validation metrics do not meet the quality gate.

    Inputs: metrics, evaluate_model output on the validation split.
    Outputs: none; logs the gate result.
    Raises: RuntimeError naming the metric, its value, the threshold and the setting when the gate is not met.
    Why: called before save_model, so a model that fails the gate is never saved, released or used to forecast.
    """
    gate = SETTINGS["quality_gate"]
    met = _gate_met(metrics, gate)
    args = (gate["metric_key"], metrics[gate["metric_key"]], gate["comparison"], gate["threshold"])
    if not met:
        logger.error("Quality gate NOT met: %s = %.3f (needs %s %.2f)", *args)
        raise RuntimeError(
            "Quality gate NOT met: {} = {:.3f} (needs {} {:.2f}). No model was saved. "
            "Improve the model, do not relax config.yaml: quality_gate.threshold.".format(*args)
        )
    logger.info("Quality gate met: %s = %.3f (%s %.2f)", *args)


def _publish_model(
    model: object, paths: dict[str, Path], run: object | None, test_split: tuple, metadata: dict
) -> None:
    """Steps 9 and 10, only after the gate is met: save the model, score the test split once, register it.

    Inputs: model, the fitted pipeline; paths, the resolved SETTINGS['paths']; run, the W&B run or None;
        test_split, (X_test, y_test); metadata, lineage and validation metrics for the artifact.
    Outputs: none; writes the model and logs the test metrics and the model artifact.
    Why: artifact last: only a model that passed the gate is saved and becomes a W&B version.
    """
    save_model(model, paths["model"])
    test_metrics = evaluate_model(model, *test_split, SETTINGS["problem"]["problem_type"], **SETTINGS["evaluation"])
    logger.info("Test split, scored once after the gate (report only, never used for choices): %s", test_metrics)
    log_metrics(run, test_metrics, "test")
    metadata = {
        **metadata, **{f"test_{name}": value for name, value in test_metrics.items()},
        "model_class": type(model.named_steps["model"]).__name__, "sklearn_version": sklearn_version,
    }
    log_model_artifact(run, paths["model"], SETTINGS, metadata)


def _run_training(paths: dict[str, Path], run: object | None, lineage: dict[str, str]) -> None:
    """Steps 3 to 10: load, clean, validate, split, train, log validation, enforce the gate, publish the model.

    Inputs: paths, the resolved SETTINGS['paths']; run, the W&B run or None; lineage, commit and data md5.
    Outputs: none; writes the processed data and, only if the gate is met, the model.
    Raises: RuntimeError from _enforce_gate when the gate is not met.
    Why: every training run starts from the untouched raw file and is scored on unseen hours.
    """
    problem, target = SETTINGS["problem"], SETTINGS["problem"]["target_column"]
    clean = clean_dataframe(load_raw_data(paths["raw_data"]), target_column=target, **SETTINGS["cleaning"])
    validate_dataframe(clean, target_column=target, **SETTINGS["validation"])
    save_csv(clean, paths["processed_data"])
    X, y = _features_and_target(clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, **SETTINGS["split"])
    _log_split_ranges(clean[problem["id_column"]], {"train": X_train, "validation": X_val, "test": X_test})
    _check_feature_columns(X_train)
    model = train_model(
        X_train, y_train, get_feature_preprocessor(**SETTINGS["features"]), problem["problem_type"],
        SETTINGS["model"], SETTINGS["split"]["random_state"],
    )
    val_metrics = evaluate_model(model, X_val, y_val, problem["problem_type"], **SETTINGS["evaluation"])
    log_metrics(run, val_metrics, "validation")  # evidence first: logged even when the gate fails
    _enforce_gate(val_metrics)
    metadata = {**lineage, **{f"validation_{name}": value for name, value in val_metrics.items()}}
    _publish_model(model, paths, run, (X_test, y_test), metadata)


def _run_inference(paths: dict[str, Path]) -> None:
    """Step 11: clean and validate the inference file, forecast tomorrow's rows and save them.

    Inputs: paths, the resolved SETTINGS['paths'].
    Outputs: none; writes the predictions with ts first.
    Raises: ValueError if the inference file has no rows with missing demand.
    Why: the 18:00 batch turns history up to the cutoff into tomorrow's hourly forecast.
    """
    demand = SETTINGS["cleaning"]["demand_column"]
    clean = clean_dataframe(load_csv(paths["inference_data"]), target_column=None, **SETTINGS["cleaning"])
    validate_dataframe(clean, **SETTINGS["validation"])
    # Tomorrow = rows with missing demand. Not is_imputed: clean_data inserts the hours after the
    # cutoff on D - 1 with demand 0, and those must not be forecast.
    tomorrow = clean[clean[demand].isna()]
    if tomorrow.empty:
        raise ValueError(
            f"The inference file has no rows with missing '{demand}' to forecast. "
            "Check SETTINGS['paths']['inference_data']."
        )
    predictions = run_inference(load_model(paths["model"]), _features_and_target(tomorrow)[0])
    predictions.insert(0, "ts", tomorrow[SETTINGS["problem"]["id_column"]])
    save_csv(predictions, paths["predictions"])


def main() -> None:
    """Run the whole pipeline from config.yaml: train, enforce the gate, forecast tomorrow.

    Inputs: none; every value comes from SETTINGS (config.yaml), secrets from the environment or .env.
    Outputs: none; writes the processed data, the model, the predictions and logs/pipeline.log.
    Raises: RuntimeError when the quality gate is not met; no model or forecast is written then.
        Any error closes the W&B run as failed and is raised again.
    Why: one command that teammates, CI and the nightly batch all run the same way.
    """
    # 1. Resolve every path against PROJECT_ROOT
    paths = _resolve_paths(SETTINGS["paths"])
    # 2. The only logging setup of the pipeline: console and log file; then local secrets, if any
    setup_logging(paths["log_file"], SETTINGS["logging"]["level"])
    load_env(PROJECT_ROOT / ".env")
    # The W&B run gets the whole config plus lineage (None when tracking is off)
    lineage = collect_lineage(PROJECT_ROOT, paths["raw_data"])
    run = start_run({**SETTINGS, "lineage": lineage})
    failed = True
    try:
        # 3 to 10. Load, clean, validate, split, train, log validation, enforce the gate, publish the model
        _run_training(paths, run, lineage)
        # 11. Inference for tomorrow
        _run_inference(paths)
        failed = False
    finally:
        # A failed gate or any other error closes the run as failed; the error itself is raised unchanged
        finish_run(run, failed=failed)
    # 12. Where the artifacts are
    logger.info("Artifacts: %s | %s | %s", paths["processed_data"], paths["model"], paths["predictions"])


if __name__ == "__main__":
    main()
