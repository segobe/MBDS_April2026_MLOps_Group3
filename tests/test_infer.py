"""Tests for src/infer.py: tomorrow's hourly forecast from the saved model.

Every test uses tiny synthetic DataFrames or tmp_path, never the real data/ or models/ folders.
"""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import infer
from src.config import load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _make_infer_frame() -> pd.DataFrame:
    """Build 3 feature rows with index [10, 11, 12].

    Inputs: none.
    Outputs: DataFrame with hr and lag_48, indexed 10 to 12.
    Why: a non-default index proves predictions stay linked to their hour.
    """
    return pd.DataFrame({"hr": [0, 1, 2], "lag_48": [14.0, 35.0, 30.0]}, index=[10, 11, 12])


def _constant_model(value: float) -> DummyRegressor:
    """Fit a DummyRegressor that always predicts value.

    Inputs: value, the constant prediction.
    Outputs: a fitted DummyRegressor.
    Why: a constant model makes every expected prediction known by hand.
    """
    return DummyRegressor(strategy="constant", constant=value).fit(_make_infer_frame(), [0.0, 0.0, 0.0])


def test_unit_prediction_column_same_index_input_unchanged() -> None:
    """Predictions come back in one 'prediction' column, same index, value 7.0, input untouched."""
    X_infer = _make_infer_frame()
    before = X_infer.copy()

    result = infer.run_inference(_constant_model(7), X_infer)

    expected = pd.DataFrame({"prediction": [7.0, 7.0, 7.0]}, index=[10, 11, 12])
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(X_infer, before)


def test_unit_negative_predictions_clipped() -> None:
    """A model predicting -5 gives 0.0, since rentals cannot be negative."""
    result = infer.run_inference(_constant_model(-5), _make_infer_frame())

    assert result["prediction"].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("case", "expected_error", "match"),
    [
        ("empty", ValueError, r"inference.*SETTINGS\['paths'\]\['inference_data'\]"),
        ("include_proba", ValueError, "regression model has no probabilities"),
        ("no_predict", TypeError, r"object.*SETTINGS\['paths'\]\['model'\]"),
    ],
)
def test_unit_invalid_inputs_raise(case: str, expected_error: type, match: str) -> None:
    """Empty input, include_proba=True and a model without predict each raise a clear error."""
    model = object() if case == "no_predict" else _constant_model(7)
    X_infer = _make_infer_frame().iloc[0:0] if case == "empty" else _make_infer_frame()

    with pytest.raises(expected_error, match=match):
        infer.run_inference(model, X_infer, include_proba=case == "include_proba")


def test_integration_saved_model_reloaded_then_infer(tmp_path: Path) -> None:
    """A model saved and reloaded with utils gives the same forecast as before saving."""
    from src import utils

    model = _constant_model(12.5)
    before = infer.run_inference(model, _make_infer_frame())
    utils.save_model(model, tmp_path / "model.joblib")

    after = infer.run_inference(utils.load_model(tmp_path / "model.joblib"), _make_infer_frame())

    pd.testing.assert_frame_equal(after, before)


def _make_raw_frame() -> pd.DataFrame:
    """Build 2 days in the hour.csv layout: 2011-01-01 up to 16:00, then 2011-01-02 with empty demand.

    Inputs: none.
    Outputs: DataFrame with 17 history rows and 24 rows to forecast.
    Why: the smallest input that has both history and a day to forecast.
    """
    ts = pd.date_range("2011-01-01", periods=48, freq="h")
    df = pd.DataFrame(
        {
            "dteday": ts.strftime("%Y-%m-%d"), "season": 1, "yr": 0, "mnth": 1, "hr": ts.hour, "holiday": 0,
            "weekday": (ts.day_of_week + 1) % 7, "workingday": 0, "casual": 1.0, "registered": 2.0, "cnt": 3.0,
        }
    )
    df.loc[df.index >= 24, ["casual", "registered", "cnt"]] = None
    return df[(df.index < 17) | (df.index >= 24)]


def test_integration_forecast_from_raw_returns_only_the_empty_day() -> None:
    """Only the 24 rows with empty demand are forecast: not the history, not the evening hours clean_data adds."""
    df_raw = _make_raw_frame()
    before = df_raw.copy()

    result = infer.forecast_from_raw(_constant_model(7), df_raw, load_config(REPO_CONFIG))

    assert list(result.columns) == ["ts", "prediction"]
    assert result["ts"].tolist() == list(pd.date_range("2011-01-02", periods=24, freq="h"))
    assert result["prediction"].tolist() == [7.0] * 24
    pd.testing.assert_frame_equal(df_raw, before)


def test_unit_forecast_from_raw_hides_target_and_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model gets neither the target nor ts, the same columns as in training."""
    seen = []
    model = _constant_model(7)
    monkeypatch.setattr(model, "predict", lambda X: seen.extend(X.columns) or X["lag_48"].fillna(0).to_numpy())

    infer.forecast_from_raw(model, _make_raw_frame(), load_config(REPO_CONFIG))

    assert "lag_48" in seen and not {"cnt", "ts"} & set(seen)


def test_unit_forecast_from_raw_without_empty_rows_raises() -> None:
    """Rows that all have demand raise ValueError naming the demand column and the inference file setting."""
    with pytest.raises(ValueError, match=r"missing 'cnt'.*SETTINGS\['paths'\]\['inference_data'\]"):
        infer.forecast_from_raw(_constant_model(7), _make_raw_frame().head(17), load_config(REPO_CONFIG))
