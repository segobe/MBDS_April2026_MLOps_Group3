"""Tests for scripts/smoke_test.py: the release check of a running API (local, Docker or Render).

urllib's urlopen is replaced by a fake that answers from a routing table, so the request code, the
checks and main() are tested without Docker, Render or the network; time is faked so polling is instant.
"""
import io
import json
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import smoke_test

HEALTH = {"status": "ok", "model_version": "v3", "git_commit": "abc123"}


def _forecasts(count: int, prediction: float = 12.5) -> dict:
    """Build a /predict answer with count hourly forecasts.

    Inputs: count, number of forecasts; prediction, the value of each.
    Outputs: dict in the API's response layout (forecasts, model_version, n_forecasts).
    Why: every test starts from a valid answer and breaks one thing.
    """
    forecasts = [{"ts": f"2012-12-20T{hour:02d}:00:00", "prediction": prediction} for hour in range(count)]
    return {"forecasts": forecasts, "model_version": "v3", "n_forecasts": count}


def _payload(history: int = 2, tomorrow: int = 3) -> dict:
    """Build a request with history rows (demand known) and tomorrow rows (demand empty).

    Inputs: history and tomorrow, the number of rows of each kind.
    Outputs: dict with records, as in scripts/sample_request.json.
    Why: the expected number of forecasts is the number of rows with empty demand.
    """
    rows = [{"hr": hour, "cnt": 10} for hour in range(history)]
    return {"records": rows + [{"hr": hour, "cnt": None} for hour in range(tomorrow)]}


def _route(request: urllib.request.Request) -> str:
    """Name the route a request is for: health, predict, or invalid (the probe with an unknown field).

    Inputs: request, the urllib request the script built.
    Outputs: "health", "predict" or "invalid".
    Why: the fake answers the valid request and the invalid-body probe differently, like the real API.
    """
    if request.full_url.endswith("/health"):
        return "health"
    payload = json.loads(request.data)
    return "invalid" if "unexpected_field" in payload["records"][0] else "predict"


def _fake_urlopen(
    routes: dict, sent: list, request: urllib.request.Request, timeout: float = 60
) -> SimpleNamespace:
    """Answer like urllib.request.urlopen from routes: {route: (status, body)}; status 0 means no connection.

    Inputs: routes, the canned answers; sent, collects (method, url, payload); request, as urlopen gets it;
        timeout, ignored.
    Outputs: a response with status, read and close.
    Raises: urllib.error.HTTPError for a status of 400 or more, urllib.error.URLError for status 0.
    Why: exercises the script's real error handling without a server.
    """
    sent.append((request.get_method(), request.full_url, json.loads(request.data) if request.data else None))
    status, body = routes[_route(request)]
    if status == 0:
        raise urllib.error.URLError(body)
    data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    if status >= 400:
        raise urllib.error.HTTPError(request.full_url, status, "error", None, io.BytesIO(data))
    return SimpleNamespace(status=status, read=io.BytesIO(data).read, close=io.BytesIO().close)


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace urlopen for one test with a working fake API; tests change routes to break one answer."""
    api = SimpleNamespace(
        routes={"health": (200, HEALTH), "predict": (200, _forecasts(3)), "invalid": (422, {"detail": "extra"})},
        sent=[],
    )
    monkeypatch.setattr(smoke_test.urllib.request, "urlopen", partial(_fake_urlopen, api.routes, api.sent))
    monkeypatch.setattr(smoke_test.time, "sleep", lambda seconds: None)
    return api


def test_unit_request_json_reads_status_and_json(fake_api: SimpleNamespace) -> None:
    """A 200 answer comes back as (200, parsed JSON) from a GET without a body."""
    assert smoke_test.request_json("http://api/health") == (200, HEALTH)
    assert fake_api.sent == [("GET", "http://api/health", None)]


def test_unit_request_json_keeps_http_errors(fake_api: SimpleNamespace) -> None:
    """An HTTP error such as 500 is returned with its body as a POST result, not raised."""
    fake_api.routes["predict"] = (500, {"detail": "boom"})
    assert smoke_test.request_json("http://api/predict", _payload()) == (500, {"detail": "boom"})
    assert fake_api.sent[0][0] == "POST"


def test_unit_request_json_non_json_body(fake_api: SimpleNamespace) -> None:
    """A body that is not JSON comes back as text, so the error message can show it."""
    fake_api.routes["health"] = (503, "Service Unavailable")
    assert smoke_test.request_json("http://api/health") == (503, "Service Unavailable")


def test_unit_request_json_no_connection_gives_status_0(fake_api: SimpleNamespace) -> None:
    """A service that does not answer gives status 0 and the reason, never an exception."""
    fake_api.routes["health"] = (0, "connection refused")
    assert smoke_test.request_json("http://api/health") == (0, "connection refused")


def test_unit_wait_until_healthy_retries_until_ready(
    fake_api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sleeping service (Render free tier) is polled until /health answers 200."""
    answers = iter([(0, "refused"), (503, "starting"), (200, HEALTH)])
    monkeypatch.setattr(smoke_test, "request_json", lambda url, payload=None, timeout=60: next(answers))
    assert smoke_test.wait_until_healthy("http://api", "", timeout_s=60, interval_s=1) == HEALTH


def test_unit_wait_until_healthy_waits_for_new_commit(
    fake_api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With an expected commit, the old release still answering 200 does not count as ready."""
    answers = iter([(200, {**HEALTH, "git_commit": "old"}), (200, {**HEALTH, "git_commit": "new"})])
    monkeypatch.setattr(smoke_test, "request_json", lambda url, payload=None, timeout=60: next(answers))
    assert smoke_test.wait_until_healthy("http://api", "new", timeout_s=60, interval_s=1)["git_commit"] == "new"


def test_unit_wait_until_healthy_times_out(fake_api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A service that never becomes healthy raises RuntimeError naming the wait and the last answer."""
    fake_api.routes["health"] = (503, "starting")
    clock = iter([0.0, 5.0, 11.0])
    monkeypatch.setattr(smoke_test.time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match=r"/health.*10 s.*503"):
        smoke_test.wait_until_healthy("http://api", "", timeout_s=10, interval_s=1)


def test_unit_expected_forecast_count() -> None:
    """The API forecasts exactly the rows with empty demand: 3 here, 24 in the real sample request."""
    assert smoke_test.expected_forecast_count(_payload(history=2, tomorrow=3)) == 3
    sample = json.loads(Path(smoke_test.SAMPLE_REQUEST).read_text(encoding="utf-8"))
    assert smoke_test.expected_forecast_count(sample) == 24


def test_unit_check_predict_accepts_valid_answer(fake_api: SimpleNamespace) -> None:
    """One non-negative forecast per row to forecast passes and returns the answer."""
    assert smoke_test.check_predict("http://api", _payload())["n_forecasts"] == 3


@pytest.mark.parametrize(
    "answer, match",
    [
        ((500, {"detail": "boom"}), r"/predict returned 500"),
        ((200, _forecasts(2)), r"expected 3 forecasts, got 2"),
        ((200, {**_forecasts(3), "n_forecasts": 2}), r"expected 3 forecasts, got 3 .*n_forecasts 2"),
        ((200, _forecasts(3, prediction=-1.0)), r"negative"),
    ],
)
def test_unit_check_predict_rejects_bad_answers(fake_api: SimpleNamespace, answer: tuple, match: str) -> None:
    """A failed call, a wrong count or a negative forecast stops the smoke test with a clear message."""
    fake_api.routes["predict"] = answer
    with pytest.raises(RuntimeError, match=match):
        smoke_test.check_predict("http://api", _payload())


def test_unit_check_rejects_invalid_sends_extra_field(fake_api: SimpleNamespace) -> None:
    """The probe adds one unknown field to the first row and expects 422; the input is not changed."""
    payload = _payload()
    smoke_test.check_rejects_invalid("http://api", payload)
    sent = fake_api.sent[0][2]["records"]
    assert sent[0]["unexpected_field"] == 1 and len(sent) == len(payload["records"])
    assert "unexpected_field" not in payload["records"][0]


def test_unit_check_rejects_invalid_fails_when_accepted(fake_api: SimpleNamespace) -> None:
    """An API that accepts an unknown field breaks the strict contract: RuntimeError."""
    fake_api.routes["invalid"] = (200, _forecasts(3))
    with pytest.raises(RuntimeError, match=r"expected 422, got 200"):
        smoke_test.check_rejects_invalid("http://api", _payload())


@pytest.mark.parametrize("expected", ["", "v3"])
def test_unit_check_model_version_passes(expected: str) -> None:
    """No expected version, or the same version as /health, passes."""
    smoke_test.check_model_version(HEALTH, expected)


def test_unit_check_model_version_mismatch() -> None:
    """A different model version than the release promised raises RuntimeError naming both."""
    with pytest.raises(RuntimeError, match=r"expected model_version v4, got v3"):
        smoke_test.check_model_version(HEALTH, "v4")


def _write_request(tmp_path: Path) -> Path:
    """Write a small request file and return its path.

    Inputs: tmp_path, pytest's temporary folder.
    Outputs: path of request.json with 2 history rows and 3 rows to forecast.
    Why: main() reads the request from a file, like scripts/sample_request.json.
    """
    path = tmp_path / "request.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    return path


def test_integration_main_passes_against_working_api(
    fake_api: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() runs health, predict and the invalid probe, returns 0 and prints PASSED with the version."""
    args = ["--url", "http://api/", "--request", str(_write_request(tmp_path)), "--expect-commit", "abc123",
            "--expect-model-version", "v3", "--timeout", "5", "--interval", "1"]
    assert smoke_test.main(args) == 0
    assert [url for _, url, _ in fake_api.sent] == ["http://api/health", "http://api/predict", "http://api/predict"]
    assert "SMOKE TEST PASSED" in capsys.readouterr().out


def test_integration_main_fails_with_exit_code_1(
    fake_api: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wrong forecast count makes main() return 1 and print FAILED with the reason."""
    fake_api.routes["predict"] = (200, _forecasts(1))
    args = ["--url", "http://api", "--request", str(_write_request(tmp_path)), "--timeout", "5", "--interval", "1"]
    assert smoke_test.main(args) == 1
    assert "SMOKE TEST FAILED" in capsys.readouterr().err


def test_integration_main_missing_request_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A request file that does not exist fails cleanly with exit code 1, before any call."""
    assert smoke_test.main(["--url", "http://api", "--request", str(tmp_path / "missing.json")]) == 1
    assert "missing.json" in capsys.readouterr().err
