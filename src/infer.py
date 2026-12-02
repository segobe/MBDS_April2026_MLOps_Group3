"""Step 7 (infer): tomorrow's hourly forecast from the saved Pipeline.

Serves README section 1, "Solution": the Operations Manager plans crew hours from a 24-hour
forecast produced the evening before. Only predict, never fit: the saved Pipeline runs the same
steps as training, so the forecast is the one that passed the gate. Predictions are clipped at 0
(same rule as evaluate) and keep the input index. forecast_from_raw is the whole path from raw hourly
rows to the forecast, shared by src/main.py (nightly batch) and src/api.py (/predict).
"""
import logging

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.clean_data import clean_dataframe
from src.validate import validate_dataframe

logger = logging.getLogger(__name__)


def _check_inference_inputs(model: Pipeline, X_infer: pd.DataFrame, include_proba: bool) -> None:
    """Stop when the model cannot predict, there are no rows, or probabilities are requested.

    Inputs: model, the loaded model; X_infer, tomorrow's feature rows; include_proba, the caller's flag.
    Outputs: none.
    Raises: TypeError if model has no predict method; ValueError if X_infer is empty or include_proba is True.
    Why: each problem gets its own clear message instead of a confusing scikit-learn error at 18:00.
    """
    if not hasattr(model, "predict"):
        raise TypeError(
            f"model has no predict method, got {type(model).__name__}. "
            "Check that SETTINGS['paths']['model'] points to the file saved by train."
        )
    if X_infer.empty:
        raise ValueError(
            "No rows to forecast: the inference data is empty. "
            "Check the inference file at SETTINGS['paths']['inference_data']."
        )
    if include_proba:
        raise ValueError(
            "include_proba=True is not supported: a regression model has no probabilities. "
            "Call run_inference with include_proba=False."
        )


def run_inference(model: Pipeline, X_infer: pd.DataFrame, include_proba: bool = False) -> pd.DataFrame:
    """Predict demand for each row of X_infer, clipped at 0, keeping the input index.

    Inputs: model, the fitted Pipeline from utils.load_model; X_infer, tomorrow's feature rows;
        include_proba, must stay False for this regression model.
    Outputs: DataFrame with one float column 'prediction' and the same index as X_infer.
    Raises: TypeError or ValueError from _check_inference_inputs.
    Why: the planner needs one non-negative forecast per hour, joinable back to its ts by index.
    """
    _check_inference_inputs(model, X_infer, include_proba)
    predictions = np.clip(model.predict(X_infer), 0, None)  # no negative rentals
    result = pd.DataFrame({"prediction": predictions.astype(float)}, index=X_infer.index)
    logger.info(
        "Predicted %d rows, min %.1f, max %.1f", len(result), result["prediction"].min(), result["prediction"].max()
    )
    return result


def forecast_from_raw(model: Pipeline, df_raw: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Turn raw hourly rows into the forecast of every hour with empty demand.

    Inputs: model, the fitted Pipeline; df_raw, rows in the hour.csv layout: history up to the cutoff on D - 1
        plus the 24 hours of D with empty demand; settings, the config.yaml settings
        (cleaning, validation and problem sections).
    Outputs: DataFrame with ts and prediction, sorted by ts.
    Raises: ValueError from clean_dataframe or validate_dataframe, or if no row has empty demand.
    Why: the nightly batch and the API must give the same forecast for the same rows.
    """
    problem, demand = settings["problem"], settings["cleaning"]["demand_column"]
    clean = clean_dataframe(df_raw, target_column=None, **settings["cleaning"])
    validate_dataframe(clean, **settings["validation"])
    # Tomorrow = rows with missing demand. Not is_imputed: clean_data inserts the hours after the
    # cutoff on D - 1 with demand 0, and those must not be forecast.
    tomorrow = clean[clean[demand].isna()]
    if tomorrow.empty:
        raise ValueError(
            f"The input has no rows with missing '{demand}' to forecast. Leave the demand of the forecast day "
            "empty. Check the request or the file at SETTINGS['paths']['inference_data']."
        )
    predictions = run_inference(model, tomorrow.drop(columns=[problem["target_column"], problem["id_column"]]))
    predictions.insert(0, "ts", tomorrow[problem["id_column"]])
    return predictions
