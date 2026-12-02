"""Serve tomorrow's hourly forecast over HTTP: GET /health, POST /predict and the built-in page at /docs.

Serves README "Serving with FastAPI" and section 1, "Solution": the same forecast as the nightly batch, on
request. A request carries raw hourly rows in the hour.csv layout and takes the same path as the pipeline's
inference file (src/infer.py: forecast_from_raw). This module only checks the request, calls that function and
reports: no feature or model logic lives here. Start it with: uvicorn src.api:app
"""
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config import load_config, load_env
from src.infer import forecast_from_raw
from src.logger import setup_logging
from src.registry import load_serving_model
from src.tracking import log_prediction_batch

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SETTINGS = load_config(PROJECT_ROOT / "config.yaml")

CORRELATION_HEADER = "x-correlation-id"


class HourlyRecord(BaseModel):
    """One hour in the hour.csv layout; demand (casual, registered, cnt) is null for the hours to forecast."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    instant: int = Field(ge=1)
    dteday: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="Date as YYYY-MM-DD")
    season: int = Field(ge=1, le=4)
    yr: int = Field(ge=0, description="Years since 2011")
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6, description="0 = Sunday")
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1)
    atemp: float = Field(ge=0, le=1)
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)
    casual: float | None = Field(ge=0)
    registered: float | None = Field(ge=0)
    cnt: float | None = Field(ge=0)


class PredictRequest(BaseModel):
    """29 days of history up to 16:00 on D - 1, plus the 24 hours of D with empty demand."""

    model_config = ConfigDict(extra="forbid")

    records: list[HourlyRecord] = Field(min_length=1)


class HourlyForecast(BaseModel):
    """The forecast of one hour, in rentals."""

    ts: datetime
    prediction: float


class PredictResponse(BaseModel):
    """The forecasts in time order and the model version that made them."""

    forecasts: list[HourlyForecast]
    model_version: str
    n_forecasts: int


class HealthResponse(BaseModel):
    """Whether a model is loaded, which version, and the commit the service was built from."""

    status: str
    model_version: str | None
    git_commit: str


def _load_model_or_none() -> tuple[object | None, str | None]:
    """Load the model chosen by MODEL_SOURCE, or log why there is none.

    Inputs: none; SETTINGS and the environment.
    Outputs: (model, version), or (None, None) when it cannot be found or downloaded.
    Raises: ValueError for an unknown MODEL_SOURCE.
    Why: the service must start without a model, so that /health can report the problem as a 503.
    """
    try:
        return load_serving_model(SETTINGS)
    except (FileNotFoundError, RuntimeError) as err:
        logger.error("No model loaded, /health and /predict answer 503: %s", err)
        return None, None


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Set up logging, local secrets and the model once, before the first request.

    Inputs: application, the FastAPI application; its state receives model and model_version.
    Outputs: none; yields while the API is running.
    Why: loading the model per request would be slow and could change the version between two requests.
    """
    setup_logging(PROJECT_ROOT / SETTINGS["paths"]["log_file"], SETTINGS["logging"]["level"])
    load_env(PROJECT_ROOT / ".env")
    application.state.model, application.state.model_version = _load_model_or_none()
    logger.info("API started with model version %s", application.state.model_version)
    yield


app = FastAPI(title="Hourly bike rental demand forecast", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def report_invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    """Answer 422 with the type, place and message of every schema error.

    Inputs: _request, the rejected request (required by FastAPI, not used); error, what Pydantic found.
    Outputs: a 422 response in FastAPI's usual layout, without the rejected values.
    Why: FastAPI's own handler repeats the rejected value, and a NaN cannot be written as JSON: bad input
        would end as a 500.
    """
    detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.middleware("http")
async def log_request(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Log one line per request and return its correlation ID in the x-correlation-id header.

    Inputs: request, the incoming request; call_next, the rest of the application.
    Outputs: the response with the correlation ID header.
    Why: one ID links the caller's record, our log line and the recorded predictions.
    """
    correlation_id = request.headers.get(CORRELATION_HEADER) or uuid.uuid4().hex
    request.state.correlation_id = correlation_id
    start, status = time.perf_counter(), 500  # stays 500 when call_next raises
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers[CORRELATION_HEADER] = correlation_id
        return response
    finally:
        logger.info(
            "%s %s status=%d latency_ms=%.1f correlation_id=%s",
            request.method, request.url.path, status, (time.perf_counter() - start) * 1000, correlation_id,
        )


def _records_to_frame(records: list[HourlyRecord]) -> pd.DataFrame:
    """Turn the request rows into the raw frame load_csv would give for the same data.

    Inputs: records, the validated request rows.
    Outputs: DataFrame in the hour.csv layout; empty demand is a missing float.
    Why: a column of only nulls would become text-like (object), while the same CSV column is float.
    """
    df = pd.DataFrame([record.model_dump() for record in records])
    return df.astype({"casual": float, "registered": float, "cnt": float})


def _check_request_span(df: pd.DataFrame, max_days: int) -> None:
    """Stop when the first and last date of the request are too far apart.

    Inputs: df, the raw request rows; max_days, the most days a request may cover (config.yaml: api.max_request_days).
    Outputs: none; dates that do not exist are left to clean_dataframe, which names them.
    Raises: ValueError naming the number of days and the limit.
    Why: cleaning adds every missing hour in between, so two rows centuries apart would block the service.
    """
    dates = pd.to_datetime(df["dteday"], format="%Y-%m-%d", errors="coerce")
    days = (dates.max() - dates.min()).days + 1
    if days > max_days:
        raise ValueError(
            f"The request covers {days} days, at most {max_days} are allowed. Send 29 days of history and the "
            "forecast day. Limit: config.yaml: api.max_request_days."
        )


def _record_predictions(rows: list[dict]) -> None:
    """Hand the predictions to src/tracking.py, which sends them in batches; a wrong setting only warns.

    Inputs: rows, one dict per forecast hour.
    Outputs: none.
    Why: runs after the response is sent; monitoring must never cost the planner a forecast.
    """
    try:
        log_prediction_batch(SETTINGS, rows)
    except ValueError as err:
        logger.warning("%d predictions not recorded: %s", len(rows), err)


@app.get("/health", responses={503: {"model": HealthResponse}})
def health(request: Request, response: Response) -> HealthResponse:
    """Report whether the service can forecast: 200 with a model, 503 without.

    Inputs: request, gives access to the loaded model; response, to set the status code.
    Outputs: HealthResponse.
    Why: the deployment and the smoke test check this before any forecast is trusted.
    """
    state = request.app.state
    if state.model is None:
        response.status_code = 503
    return HealthResponse(
        status="no model loaded" if state.model is None else "ok",
        model_version=state.model_version, git_commit=os.environ.get("GIT_COMMIT") or "unknown",
    )


@app.post("/predict")
def predict(body: PredictRequest, request: Request, background_tasks: BackgroundTasks) -> PredictResponse:
    """Forecast every hour of the request that has empty demand.

    Inputs: body, the raw hourly rows; request, gives the model and correlation ID; background_tasks, FastAPI's queue.
    Outputs: PredictResponse with the forecasts in time order.
    Raises: HTTPException 503 without a model; 422 with the pipeline's message when the data breaks a rule.
    Why: new records take the same path as the pipeline's inference file, so both give the same forecast.
    """
    state = request.app.state
    if state.model is None:
        raise HTTPException(status_code=503, detail="No model loaded. Check /health and the service log.")
    df_raw = _records_to_frame(body.records)
    try:
        _check_request_span(df_raw, SETTINGS["api"]["max_request_days"])
        forecast = forecast_from_raw(state.model, df_raw, SETTINGS)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    forecasts = [HourlyForecast(ts=row.ts, prediction=row.prediction) for row in forecast.itertuples()]
    source = {"model_version": state.model_version, "correlation_id": request.state.correlation_id}
    background_tasks.add_task(_record_predictions, [{**row.model_dump(mode="json"), **source} for row in forecasts])
    return PredictResponse(forecasts=forecasts, model_version=state.model_version, n_forecasts=len(forecasts))
