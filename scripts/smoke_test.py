"""Smoke test a running bike demand API: local, in Docker, or the live Render service.

Serves README sections 2 (CI/CD) and 7 (Releases): the release workflow runs it against the new image before
publishing it and against Render after the deploy; a failure stops the release (exit code 1).
Checks: GET /health is 200 (on the expected commit and model version, if given); POST /predict with
scripts/sample_request.json returns one non-negative forecast per row with empty demand; a body with an
unknown field is rejected with 422. Standard library only, so it runs on any machine with Python 3.
Usage: python scripts/smoke_test.py --url http://localhost:8000 [--expect-commit SHA] [--expect-model-version v3]
"""
import argparse
import copy
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE_REQUEST = Path(__file__).resolve().parent / "sample_request.json"
DEMAND_FIELD = "cnt"  # empty in the rows the API forecasts (README, Serving with FastAPI)
PROBE_FIELD = "unexpected_field"


def _decode(raw: bytes) -> object:
    """Turn a response body into JSON, or keep it as text when it is not JSON.

    Inputs: raw, the response body.
    Outputs: the parsed JSON, or the text.
    Why: error pages (503 while Render wakes up) are often plain text, and the message should show them.
    """
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def request_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, object]:
    """Send a GET (no payload) or a JSON POST and return the status and the body; never raise on HTTP errors.

    Inputs: url, the full address; payload, the JSON body or None; timeout, seconds for this call.
    Outputs: (status, body); status 0 when the service does not answer at all, with the reason as body.
    Why: a sleeping or failing service is an expected state while polling, not a crash.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as err:
        return err.code, _decode(err.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
        return 0, str(getattr(err, "reason", err))
    try:
        return response.status, _decode(response.read())
    finally:
        response.close()


def _is_ready(status: int, body: object, expect_commit: str) -> bool:
    """Decide whether a /health answer means the expected release is up.

    Inputs: status and body of /health; expect_commit, the git commit that must be live, or "".
    Outputs: True when /health is 200 and, if a commit is expected, reports exactly that commit.
    Why: right after a deploy the old release still answers 200; only the new commit counts.
    """
    return status == 200 and isinstance(body, dict) and (not expect_commit or body.get("git_commit") == expect_commit)


def wait_until_healthy(base_url: str, expect_commit: str, timeout_s: float, interval_s: float) -> dict:
    """Poll /health until the expected release answers 200, or give up after timeout_s.

    Inputs: base_url, e.g. https://<service>.onrender.com; expect_commit, or ""; timeout_s and interval_s, seconds.
    Outputs: the /health answer of the live release.
    Raises: RuntimeError when the service is not ready in time, naming the last answer.
    Why: a free Render service sleeps and needs about a minute to wake up; a deploy takes a few minutes.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        status, body = request_json(f"{base_url}/health", timeout=max(interval_s, 10.0))
        print(f"/health -> {status} {body}", flush=True)
        if _is_ready(status, body, expect_commit):
            return body
        if time.monotonic() >= deadline:
            wanted = f" on commit {expect_commit}" if expect_commit else ""
            raise RuntimeError(
                f"/health did not answer 200{wanted} within {timeout_s:g} s; last answer {status}: {body}"
            )
        time.sleep(interval_s)


def expected_forecast_count(payload: dict) -> int:
    """Count the rows the API must forecast: those with empty demand.

    Inputs: payload, a /predict request ({"records": [...]}).
    Outputs: the number of rows whose demand field is empty (24 in scripts/sample_request.json).
    Why: the request also carries 29 days of history, which the API uses but does not forecast.
    """
    return sum(1 for record in payload["records"] if record.get(DEMAND_FIELD) is None)


def check_predict(base_url: str, payload: dict) -> dict:
    """Post the request to /predict and check the forecasts.

    Inputs: base_url, the API address; payload, the request.
    Outputs: the /predict answer.
    Raises: RuntimeError for a status other than 200, a wrong number of forecasts or a negative forecast.
    Why: proves the live model answers a real request the way the README promises.
    """
    status, body = request_json(f"{base_url}/predict", payload)
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"/predict returned {status}: {body}")
    expected, forecasts = expected_forecast_count(payload), body.get("forecasts", [])
    if len(forecasts) != expected or body.get("n_forecasts") != expected:
        raise RuntimeError(
            f"expected {expected} forecasts, got {len(forecasts)} (n_forecasts {body.get('n_forecasts')})"
        )
    negative = [forecast for forecast in forecasts if forecast["prediction"] < 0]
    if negative:
        raise RuntimeError(f"{len(negative)} negative forecasts, e.g. {negative[0]}: rentals cannot be negative")
    return body


def check_rejects_invalid(base_url: str, payload: dict) -> None:
    """Send the request with one unknown field added and expect 422.

    Inputs: base_url, the API address; payload, a valid request (not changed).
    Outputs: none.
    Raises: RuntimeError when the API does not answer 422.
    Why: the strict request contract (extra="forbid") is part of the grade; a typo must never reach the model.
    """
    probe = copy.deepcopy(payload)
    probe["records"][0][PROBE_FIELD] = 1
    status, body = request_json(f"{base_url}/predict", probe)
    if status != 422:
        raise RuntimeError(f"/predict with an unknown field: expected 422, got {status}: {body}")


def check_model_version(health: dict, expected: str) -> None:
    """Check that /health reports the model version the release promised.

    Inputs: health, the /health answer; expected, the version such as "v3", or "" to skip.
    Outputs: none.
    Raises: RuntimeError when the versions differ.
    Why: proves the image carries the version a person aliased prod in W&B.
    """
    if expected and health.get("model_version") != expected:
        raise RuntimeError(f"expected model_version {expected}, got {health.get('model_version')}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options.

    Inputs: argv, the arguments (None reads sys.argv).
    Outputs: the parsed options.
    Why: the same script serves a laptop, the CI container and the live service.
    """
    parser = argparse.ArgumentParser(description="Smoke test a running bike demand API.")
    parser.add_argument("--url", required=True, help="base address, e.g. http://localhost:8000")
    parser.add_argument("--request", default=str(SAMPLE_REQUEST), help="JSON request for /predict")
    parser.add_argument("--expect-commit", default="", help="git commit /health must report")
    parser.add_argument("--expect-model-version", default="", help="model version /health must report")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for /health")
    parser.add_argument("--interval", type=float, default=15.0, help="seconds between /health checks")
    return parser.parse_args(argv)


def run_smoke_test(args: argparse.Namespace) -> dict:
    """Run every check in order: health, model version, forecasts, contract probe.

    Inputs: args, the parsed options.
    Outputs: a summary with model_version, git_commit and n_forecasts.
    Raises: RuntimeError for a failed check; OSError or ValueError for an unreadable request file.
    Why: one call that the release workflow can trust.
    """
    payload = json.loads(Path(args.request).read_text(encoding="utf-8"))
    base_url = args.url.rstrip("/")
    health = wait_until_healthy(base_url, args.expect_commit, args.timeout, args.interval)
    check_model_version(health, args.expect_model_version)
    answer = check_predict(base_url, payload)
    check_rejects_invalid(base_url, payload)
    return {"model_version": health.get("model_version"), "git_commit": health.get("git_commit"),
            "n_forecasts": answer["n_forecasts"]}


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test and report it.

    Inputs: argv, the command-line arguments (None reads sys.argv).
    Outputs: 0 when every check passes, 1 otherwise (the release workflow stops on 1).
    Why: a clear PASSED or FAILED line is the evidence in the workflow log.
    """
    args = _parse_args(argv)
    try:
        summary = run_smoke_test(args)
    except (RuntimeError, OSError, ValueError) as err:
        print(f"SMOKE TEST FAILED: {err}", file=sys.stderr)
        return 1
    print(f"SMOKE TEST PASSED: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
