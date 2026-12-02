"""Tests for src/api.py: the request contract, the forecast endpoint, health, logging and monitoring.

Synthetic requests and a tiny fitted pipeline in tmp_path only; W&B is off or replaced by the fake in conftest.py.
"""
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.clean_data import clean_dataframe
from src.features import get_feature_preprocessor
from src.train import train_model
from src.utils import save_model

SAMPLE_REQUEST = Path(__file__).resolve().parents[1] / "scripts" / "sample_request.json"
FORECAST_DAY = "2011-01-30"


def _make_records(history_days: int = 29) -> list[dict]:
    """Build a valid request: days of history up to 16:00 on D - 1 plus the 24 hours of D with empty demand.

    Inputs: history_days, days before D, starting 2011-01-01.
    Outputs: one dict per hour in the hour.csv layout; with 29 days of history, D is FORECAST_DAY.
    Why: the agreed /predict contract (TEAM_BRIEF.md), small enough to change one value per test.
    """
    ts = pd.date_range("2011-01-01", periods=(history_days + 1) * 24, freq="h")
    records = [
        {
            "instant": i + 1, "dteday": hour.strftime("%Y-%m-%d"), "season": 1, "yr": 0, "mnth": 1, "hr": hour.hour,
            "holiday": 0, "weekday": (hour.day_of_week + 1) % 7, "workingday": int(hour.day_of_week < 5),
            "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.1,
            "casual": 5, "registered": 10 * hour.hour, "cnt": 10 * hour.hour + 5,
        }
        for i, hour in enumerate(ts)
    ]
    for record in records[-24:]:
        record.update(casual=None, registered=None, cnt=None)
    return records[:-31] + records[-24:]


@pytest.fixture(scope="module")
def tiny_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Path of the team pipeline fitted with 5 small trees on 40 synthetic days, shared by this file."""
    clean = clean_dataframe(pd.DataFrame(_make_records(40)), **api.SETTINGS["cleaning"])
    history = clean[clean["cnt"].notna()]
    model = train_model(
        history.drop(columns=["cnt", "ts"]), history["cnt"], get_feature_preprocessor(**api.SETTINGS["features"]),
        "regression", {**api.SETTINGS["model"], "max_iter": 5}, 42,
    )
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    save_model(model, path)
    return path


@pytest.fixture
def api_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiny_model_path: Path) -> None:
    """Point the API at the tiny model and a log file in tmp_path, without reading a local .env."""
    monkeypatch.setitem(api.SETTINGS["paths"], "model", str(tiny_model_path))
    monkeypatch.setitem(api.SETTINGS["paths"], "log_file", str(tmp_path / "pipeline.log"))
    monkeypatch.setattr(api, "load_env", Path)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.delenv("MODEL_SOURCE", raising=False)


@pytest.fixture
def client(api_settings: None) -> Iterator[TestClient]:
    """A started API with the tiny model; a server error becomes a 500 response, as in production."""
    with TestClient(api.app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_unit_health_with_model(client: TestClient) -> None:
    """/health is 200 and names the loaded version and the commit."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "local", "git_commit": "abc123"}


def test_unit_no_model_gives_503(
    api_settings: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a model file the API still starts, logs why, and /health and /predict answer 503."""
    monkeypatch.setitem(api.SETTINGS["paths"], "model", str(tmp_path / "missing.joblib"))
    monkeypatch.delenv("GIT_COMMIT")

    with TestClient(api.app) as test_client:
        health = test_client.get("/health")
        predict = test_client.post("/predict", json={"records": _make_records()})

    assert health.status_code == 503
    assert health.json() == {"status": "no model loaded", "model_version": None, "git_commit": "unknown"}
    assert predict.status_code == 503 and "No model loaded" in predict.json()["detail"]
    assert "missing.joblib" in caplog.text


def test_integration_predict_returns_24_forecasts(client: TestClient) -> None:
    """A valid request returns D's 24 hours in order, none negative, with the model version."""
    response = client.post("/predict", json={"records": _make_records()})

    assert response.status_code == 200
    body = response.json()
    assert body["n_forecasts"] == len(body["forecasts"]) == 24 and body["model_version"] == "local"
    assert [row["ts"] for row in body["forecasts"]] == [f"{FORECAST_DAY}T{hour:02d}:00:00" for hour in range(24)]
    assert all(row["prediction"] >= 0 for row in body["forecasts"])


def test_integration_sample_request_returns_24_forecasts(client: TestClient) -> None:
    """The committed scripts/sample_request.json, which the grader posts, is valid and gives 24 forecasts."""
    response = client.post("/predict", json=json.loads(SAMPLE_REQUEST.read_text()))

    assert response.status_code == 200
    assert response.json()["n_forecasts"] == 24
    assert {row["ts"][:10] for row in response.json()["forecasts"]} == {"2012-12-20"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("humidity", 0.5),
        ("hr", None),
        ("hr", "ten"),
        ("hr", "10"),
        ("hr", 24),
        ("cnt", -1),
        ("dteday", "01/02/2011"),
        ("temp", float("nan")),
        ("cnt", float("inf")),
    ],
)
def test_unit_invalid_record_gives_422(client: TestClient, field: str, value: object) -> None:
    """An extra field, a wrong type, a value out of range or a non-finite number is a 422 naming the field."""
    records = _make_records()
    records[0][field] = value

    body = json.dumps({"records": records})  # json= would refuse to send NaN
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "records", 0, field]


@pytest.mark.parametrize("field", ["hr", "cnt"])
def test_unit_missing_field_gives_422(client: TestClient, field: str) -> None:
    """Every field must be sent; unknown demand is an explicit null, not a left-out field."""
    records = _make_records()
    del records[0][field]

    response = client.post("/predict", json={"records": records})

    assert response.status_code == 422
    assert response.json()["detail"] == [
        {"type": "missing", "loc": ["body", "records", 0, field], "msg": "Field required"}
    ]


@pytest.mark.parametrize("body", [{}, {"records": []}, {"records": _make_records(), "extra": 1}, [1, 2]])
def test_unit_invalid_body_gives_422(client: TestClient, body: object) -> None:
    """No records, an empty list, an unknown top-level field or a bare list is a 422."""
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no_empty_demand", "no rows with missing 'cnt'"),
        ("duplicate_hour", "Duplicate hour"),
        ("impossible_date", "2011-13-45"),
        ("half_a_rental", "whole numbers"),
        ("dates_too_far_apart", "at most 60 are allowed"),
    ],
)
def test_integration_bad_data_gives_422_with_reason(client: TestClient, case: str, message: str) -> None:
    """A valid schema with data the pipeline rejects is a 422 with the pipeline's message, never a 500."""
    records = _make_records()
    changed = {
        "no_empty_demand": records[:-24],
        "duplicate_hour": records + records[:1],
        "impossible_date": [{**records[0], "dteday": "2011-13-45"}, *records[1:]],
        "half_a_rental": [{**records[0], "cnt": 2.5}, *records[1:]],
        "dates_too_far_apart": [{**records[0], "dteday": "2010-01-01"}, *records[1:]],
    }

    response = client.post("/predict", json={"records": changed[case]})

    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_integration_request_without_history_still_answers(client: TestClient) -> None:
    """Only D's 24 empty rows take the same path as an inference file without history: 24 forecasts."""
    response = client.post("/predict", json={"records": _make_records()[-24:]})

    assert response.status_code == 200 and response.json()["n_forecasts"] == 24


def test_unit_correlation_id_returned_and_logged(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    """The caller's correlation ID comes back and is logged with status and latency; without one, one is made."""
    with caplog.at_level(logging.INFO):
        given = client.get("/health", headers={"x-correlation-id": "night-run-1"})
        generated = client.get("/health")

    assert given.headers["x-correlation-id"] == "night-run-1"
    assert len(generated.headers["x-correlation-id"]) == 32
    [line] = [r.getMessage() for r in caplog.records if "night-run-1" in r.getMessage()]
    assert "GET /health status=200" in line and "latency_ms=" in line


def test_unit_unexpected_error_is_logged_as_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A bug in our own code stays a 500 (not blamed on the caller), and the request line is still logged."""
    monkeypatch.setattr(api, "forecast_from_raw", None)

    with caplog.at_level(logging.INFO):
        response = client.post("/predict", json={"records": _make_records()})

    assert response.status_code == 500
    assert "POST /predict status=500" in caplog.text


def test_integration_tracking_disabled_sends_nothing(client: TestClient, fake_wandb: SimpleNamespace) -> None:
    """With WANDB_MODE=disabled /predict still answers and nothing is sent."""
    assert client.post("/predict", json={"records": _make_records()}).status_code == 200
    assert fake_wandb.calls["init"] == []


def test_integration_predictions_sent_once_per_batch(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, fake_wandb: SimpleNamespace
) -> None:
    """With a batch size of 48, the first 24 forecasts wait and the second request sends all 48 once."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setitem(api.SETTINGS["api"], "log_batch_size", 48)

    client.post("/predict", json={"records": _make_records()}, headers={"x-correlation-id": "first"})
    assert fake_wandb.calls["init"] == []
    client.post("/predict", json={"records": _make_records()})

    [logged] = fake_wandb.calls["log"]
    assert logged["predictions/rows"] == 48
    assert logged["predictions"].columns == ["ts", "prediction", "model_version", "correlation_id"]
    first_row = logged["predictions"].data[0]
    assert first_row[0] == f"{FORECAST_DAY}T00:00:00" and first_row[2:] == ["local", "first"]


def test_unit_wrong_tracking_setting_only_warns(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A wrong WANDB_MODE is logged as a warning; the forecast is still returned."""
    monkeypatch.setenv("WANDB_MODE", "sometimes")

    assert client.post("/predict", json={"records": _make_records()}).status_code == 200
    assert "24 predictions not recorded" in caplog.text and "WANDB_MODE" in caplog.text
