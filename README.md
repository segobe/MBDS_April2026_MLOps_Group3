# Hourly Bike Rental Demand Forecasting

[![CI](https://github.com/segobe/MBDS_April2026_MLOps_Group3/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/segobe/MBDS_April2026_MLOps_Group3/actions/workflows/ci.yml)

> Capital Bikeshare should fund this MLOps forecasting system because every forecast comes from a model that passed a quality gate, can be traced to its code and data, and can be rolled back in minutes, unlike a one-off notebook.

## Quick start
Setup, tests and the pipeline run: [section 2](#2-setup-test-and-run). Results and evidence: [section 3](#3-results-and-evidence). Model card, changelog and releases: [sections 5 to 7](#5-model-card).

### Live links
| What | Where |
| --- | --- |
| Code and pull requests | https://github.com/segobe/MBDS_April2026_MLOps_Group3 |
| CI runs | https://github.com/segobe/MBDS_April2026_MLOps_Group3/actions |
| Experiment tracking and model registry (W&B, public) | https://forge.coreweave.com/wandb/segobe-ie-university/bike-demand-forecast |
| Live API | https://mbds-april2026-mlops-group3.onrender.com/health (status, model version, commit), https://mbds-april2026-mlops-group3.onrender.com/docs (try `POST /predict` with `scripts/sample_request.json`). The free service sleeps when idle: the first call can take about a minute |
| Serving image (public) | `ghcr.io/segobe/mbds_april2026_mlops_group3`, one tag per release: https://github.com/segobe/MBDS_April2026_MLOps_Group3/pkgs/container/mbds_april2026_mlops_group3 |
| Business video (10 minutes) | https://youtu.be/n6fbGStg8gw |


## 1. Business case

### Context
Client: Capital Bikeshare, Operations Planning and Fleet Management business unit. This is a hypothetical scenario built on the public UCI Bike Sharing Dataset (`hour.csv`). It does not describe the company's actual technology, processes, organisation or forecasting capabilities.

Maturity:
- Data: Medium. 17,379 consistently structured hourly observations (2011 to 2012) with rental counts, weather, calendar and seasonal variables, and no reported missing values. The client's real data infrastructure and governance are not verified.
- Technology: Low (assumed). We start from CSV data and build the ML infrastructure in this project.
- Process: Low (assumed). Automated monitoring and retraining do not exist in this scenario.
- People: Medium (assumed). Operations and technical specialists collaborate.

Ownership: Operations Planning owns the business use of the predictions. Data Engineering / ML Engineering owns the technical system (deployment, monitoring, retraining).

### Problem and baseline
Every evening, the Operations Planning and Fleet Management team decides how many crew hours to schedule for each shift of the next day: redistribution drivers, station checks and maintenance. The crew's workload follows rental demand, and demand swings strongly by hour, weekday and season.

The team is assumed to plan from historical reports and experience; this is not verified as Capital Bikeshare's real procedure. When tomorrow's demand is under-estimated, the gap is covered with overtime and short-notice call-ins, which cost more than regular hours. When it is over-estimated, scheduled crew sit idle. Both cost money; under-staffing costs more.

The decision this system supports: crew hours per shift for tomorrow, set at about 18:00 with rental data up to 17:00.

From problem to gate, in one line: under-forecasts cause overtime and call-ins (assumed to cost twice as much as idle hours), so the model is scored with `weighted_mae` (under-forecasts weighted 2x), and it may only replace today's rule if it is at least 15 % better than that rule (same hour last week): a `weighted_mae_ratio` of at most 0.85.

Baseline: two simple rules, scored with `weighted_mae` in rentals per hour on the chronological test period (2012-10-01 to 2012-12-31), source: `hour.csv`.
- Weekday by hour average (uses only data before the test period): 134.98
- Same hour last week: 104.72 (the better simple rule)

Crew KPI baselines: To be measured (client rosters and payroll records).

### Goal and success metrics
The Operations Manager uses the system-wide hourly forecast to decide how many crew hours to schedule per shift, the evening before.

Business KPI: idle crew hours per week, target **10 % lower than the baseline during the six-month pilot** (assumption to agree with the client); guardrail: overtime and short-notice call-in crew hours per week must not increase. Baselines are measured in the first four pilot weeks from the client's rosters and payroll records.

ML metric: `weighted_mae` (under-forecast weighted 2x, assumption to validate) of at most 0.85 x the better simple rule on unseen data, because under-forecasting causes overtime and call-ins, which cost more than idle hours. Release decision checked at weights 1.5, 2 and 3.

| Type | Metric (exact name) | Baseline | Target or threshold |
| --- | --- | --- | --- |
| Business KPI | Idle crew hours per week | Measured in the first 4 pilot weeks | 10 % lower during the pilot (assumption to agree with client) |
| Guardrail KPI | Overtime and short-notice call-in crew hours per week | To be measured | Must not increase |
| ML metric | `weighted_mae` (rentals per hour, 2x under-forecast, assumption) | 104.72 (same hour last week, test period) | At most 0.85 x the better simple rule, checked at weights 1.5, 2, 3 |
| Limit | Nightly batch completion | n/a | Run at 18:00, ready by 18:30 (to validate with client) |
| Limit | Inference cost | n/a | Under EUR 0.01 per prediction (initial estimate) |

Release criteria: no promotion to production unless the model meets the `weighted_mae` gate, the batch completes on time, and data quality and leakage checks (with the 17:00 cutoff) pass.

### Solution
The Operations Manager receives a system-wide forecast of total rentals for each hour of tomorrow to decide how many crew hours to schedule per shift. The Operations Manager approves the final roster.

The model predicts `cnt` for each hour of tomorrow from calendar variables and rentals up to 17:00 today, as a nightly batch run at 18:00 and ready by 18:30 (times to validate with the client).

If the batch fails, outputs are invalid or input data is older than the cutoff: same hour last week; if that data is also missing: the stored weekday by hour average.

Scope: the first version forecasts system-wide hourly demand. `hour.csv` contains no station identifier, so station-level decisions are out of scope.

### Data
Source: UCI Bike Sharing Dataset (`hour.csv`), created by Hadi Fanaee-T and distributed through the UCI Machine Learning Repository. The rental data originates from Capital Bikeshare. Licence: CC BY 4.0.

Size: 17,379 recorded hours, January 2011 to December 2012; 165 missing hours inserted as zero rentals and flagged (assumption: no rentals recorded).

Label: `cnt`, the hourly total of casual and registered rentals, known only after the hour ends.

Refresh: the UCI file is a fixed snapshot. In the scenario, new data enters at the nightly 18:00 batch, and a Data Engineering team owns ingestion, validation and versioning.

Inputs: calendar variables, `lag_48`, `lag_168`, the 7-day mean ending at the 17:00 cutoff, same hour yesterday (only for hours before 17:00), the last hour before the cutoff (16:00), and three level and trend features: the same hour averaged over the last 4 weeks, the 24-hour mean ending at 16:00, and the last 7 days' level divided by the last 28 days' level. Every input uses only rentals up to 16:00 the day before, so each forecast needs 29 days of hourly history. Weather, `casual`, `registered` and `is_imputed` are excluded.

Personal data: none. The data is aggregated hourly counts with no customer identifiers. Production access would still need security and governance controls.

### Value, cost and risks
Benefit over a non-AI approach: at least 15% lower `weighted_mae` than the better simple rule (same hour last week). Effects on idle crew hours and overtime must be validated in the pilot with client rosters.

Rough cost (illustrative estimates, excluding salaries and existing infrastructure):
- People: one Data Scientist / ML Engineer full time, one Data Engineer part time, one Operations representative part time
- Infrastructure: EUR 20 to 100 per month
- Time: 6 to 8 weeks for development, testing and first release, including pilot preparation. The six-month pilot is separate.

Scales to: station-level forecasting once station data exists, cutoff-based features for each forecast hour, electric scooter fleets, public transport capacity planning, and other bike-sharing operators or cities, reusing the MLOps architecture with new data and validation.

Limitation: training data covers 2011 to 2012, so recent operational data is needed before production.

| Risk | Mitigation |
| --- | --- |
| Data quality issues, missing or inconsistent records | Automated schema validation (required columns and their data types), missing-value checks, duplicate detection |
| Understaffing from under-forecasts | Under-forecasts weighted 2x in training and gate; guardrail KPI on overtime and call-in hours; Operations Manager approves the roster |
| Drift from changing demand | If 4-week `weighted_mae` is no longer 15% better than same hour last week, switch to fallback, retrain on recent data, release only through the gate |
| Batch not ready by 18:30 or input data older than the cutoff | Freshness check, then same hour last week, then stored weekday by hour average |
| Unauthorised access or misuse | Authentication, role-based access control, logging of roster decisions |

### Open gaps
- **Margin to the gate:** the model is 20 % better than same hour last week on validation (ratio 0.804, gate 0.85, section 3). It still under-forecasts a rising demand level (43 % of validation hours under-forecast, against the 1/3 the 2/3 quantile aims for), so a stronger trend than in 2012 could push the ratio back over the gate. Next step: watch the ratio on every retraining (W&B tracking, task 06).
- **Fallback not built yet:** a failed gate stops the run before the model is saved, but the fallback forecast (same hour last week, then the weekday by hour average) and the input freshness check do not exist yet.
- Idle crew hour and overtime baselines are measured in the first four pilot weeks (client rosters and payroll records); the 10 % idle-hour target is an assumption to agree with the client.
- The 2x under-forecast weight and the 15% threshold are assumptions to validate with the client (the sensitivity check at 1.5 and 3 shows the decision does not depend on the weight).
- Batch times (18:00 run, 18:30 ready) are assumptions to validate with the client's planning routine; the nightly schedule itself is not set up.
- The 4-week drift window is a starting choice, not yet tested.
- Cost per prediction can only be measured in the deployed system.

## 2. Setup, test and run

### Setup (once per laptop)
1. Clone the repo and open the folder in VS Code (**File > Open Folder**):
   ```bash
   git clone https://github.com/segobe/MBDS_April2026_MLOps_Group3.git
   ```
2. In the VS Code terminal, at the repo root, create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate bike-demand
   ```
   Check: the prompt starts with `(bike-demand)` and `python --version` shows 3.12. If `environment.yml` changes later: `conda env update -f environment.yml --prune`
3. In VS Code: `>Python: Select Interpreter`, pick `bike-demand`.
4. Get the data key. The data lives in the team's Backblaze B2 bucket (section [Data versioning](#data-versioning)). Ask the admin privately for the **read-only** key (a keyID and an applicationKey), then type it into your own terminal, never into a chat, a file or a commit:
   ```bash
   dvc remote modify --local b2 access_key_id <your_b2_key_id>
   dvc remote modify --local b2 secret_access_key <your_b2_application_key>
   ```
   DVC writes the key into `.dvc/config.local`, which Git ignores (`.dvc/config.local.example` shows its structure). Check: `git status` does not list `.dvc/config.local`. If a key ever lands anywhere else, tell the admin: the key is deleted in Backblaze and replaced.
5. Download the data versioned in `dvc.lock` (`hour.csv` and the demo inference file):
   ```bash
   dvc pull
   ```
   Check: `data/raw/hour.csv` and `data/inference/inference_input.csv` exist. Never open and re-save them (Excel, an editor): that changes their fingerprint and DVC sees new data.

   Without a key: download `hour.csv` (UCI Bike Sharing Dataset) into `data/raw/` and build the demo file with `python scripts/make_demo_inference.py`; `dvc status` must then show no changed data (same fingerprints as the pointers).

   Only if you change the demo date: the demo file is built from `hour.csv` by `python scripts/make_demo_inference.py --date 2012-12-20 --history-days 29` (the defaults). There is no real "tomorrow" in a fixed 2012 dataset, so the script keeps the 29 days before the date (history up to 16:00 the day before; the 4-week features need it) plus that day's 24 hours with the demand removed. Then run `dvc add data/inference/inference_input.csv`, and the data owner (read-write key) runs `dvc push`; commit the new `.dvc` pointer with `dvc.lock`.
   **TEMP: demo only.** These rows may have appeared in training, so the forecast is a demonstration of the pipeline, never out-of-sample evidence.

6. Optional, for experiment tracking: copy `.env.example` to `.env` and fill in your own W&B key and the team entity (see [Experiment tracking and model registry](#experiment-tracking-and-model-registry)). `.env` stays on your laptop (`.gitignore`); without it the pipeline still runs, untracked.

Data, models, reports, logs, `.env` and `.dvc/config.local` are never committed (`.gitignore`); Git holds only the small `.dvc` pointers.

### Test (repo root, `bike-demand` active)
```bash
pytest -vv                                                                   # all tests, none skipped
pytest --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=95  # branch coverage, fails below 95 %
flake8 --max-complexity 10 src tests                                         # style and complexity: no output = clean
```
The tests use small synthetic data only; they need neither `hour.csv`, the demo file nor a B2 key.

### Run
```bash
dvc repro
```
One command trains, checks the quality gate and forecasts tomorrow: `dvc repro` runs `python -m src.main` (the stage in `dvc.yaml`) when the code, `config.yaml` or the data changed, and otherwise reports `Data and pipelines are up to date`. Never run both commands: DVC already runs `main.py`. It writes:

| Output | What it is for |
| --- | --- |
| `data/processed/clean.csv` | The cleaned hourly calendar with the past-demand features, kept for inspection and audit |
| `models/model.joblib` | The fitted pipeline (feature recipe + model), reused for the forecast |
| `reports/predictions.csv` | Tomorrow's forecast: `ts` (hour) and `prediction` (rentals), 24 rows |

Every run also writes its log to `logs/pipeline.log` (console and file, same lines); the log states whether the quality gate is met. If it is not, the run stops with an error before saving: no new model and no new forecast are written (files from an earlier run stay as they were), `dvc repro` fails too and `dvc.lock` is not updated. After a met gate the test split is scored once and logged as a report (never used for choices). With a W&B key set, the same run is also recorded in W&B (section [Experiment tracking and model registry](#experiment-tracking-and-model-registry)). Always start the pipeline from the terminal, not the VS Code Run button. Every setting (paths, cutoff, split, model, gate, log level) lives in `config.yaml`; change values there only, never in the code.

### Configuration and secrets
| Place | Holds | In Git? |
| --- | --- | --- |
| `config.yaml` | Every non-secret setting: paths, target, split, cutoff, features, model, metric, gate, log level | Yes |
| `.env` (from `.env.example`) | Your own keys on your laptop: `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_MODE`, `MODEL_SOURCE`, `WANDB_MODEL_ALIAS` | No |
| `.dvc/config.local` (written by `dvc remote modify --local`, structure in `.dvc/config.local.example`) | Your Backblaze B2 key: read-only for `dvc pull`; read-write only for the data owner's `dvc push` | No |
| GitHub Secrets and Variables | Keys and names for CI and the release workflow; `B2_KEY_ID` and `B2_APPLICATION_KEY` hold the **read-only** B2 key for `dvc pull` in CI | No |
| Render Environment | Keys the live API needs (prediction logs) | No |

Same key name, separate copies: your laptop, GitHub and Render cannot read each other's settings. `src/config.py` reads `config.yaml` and, if present, `.env`; a value already set in the environment (CI, Render) is never overwritten. `src/logger.py` sets up logging once for the whole run.

### Data versioning
Git keeps the code and two small pointer files; the CSVs themselves live in the team's Backblaze B2 bucket `mlops-group-3` (folder `dvcstore`, S3 endpoint `https://s3.eu-central-003.backblazeb2.com`), the default DVC remote `b2` in `.dvc/config`. B2 speaks the S3 protocol, so DVC reaches it through the `dvc-s3` plugin (`environment.yml`). `.dvc/config` holds only the bucket and endpoint; the keys stay in each person's `.dvc/config.local` and in GitHub Secrets.

Why the data is never in Git: Git keeps every version of every file forever, so a large or confidential CSV committed once stays in the history even after deletion. DVC keeps only a fingerprint in Git and the file itself in the bucket, and `dvc pull` fetches exactly the version a commit names.

| Key | Can | Who has it |
| --- | --- | --- |
| `dvc-readonly` | `dvc pull` | Every member (from the admin) and CI (`B2_KEY_ID`, `B2_APPLICATION_KEY`) |
| `dvc-readwrite` | `dvc pull` and `dvc push` | The data owner only (task 05), on their laptop |

| File | In Git | What it records |
| --- | --- | --- |
| `data/raw/hour.csv.dvc`, `data/inference/inference_input.csv.dvc` | Yes | Fingerprint (MD5) and size of each CSV; `dvc pull` downloads exactly that version |
| `dvc.yaml` | Yes | The one stage `pipeline`: command `python -m src.main`, its inputs (`src`, `config.yaml`, both CSVs) and outputs |
| `dvc.lock` | Yes | Fingerprints of every input and output of the last `dvc repro`: which code, settings and data produced the model and forecast |
| The CSVs, `clean.csv`, `model.joblib`, `predictions.csv` | No | Data in the B2 bucket; the three outputs are rebuilt by `dvc repro` (`cache: false`, never uploaded) |

`dvc.lock` must always match the code, `config.yaml` and the data in the same commit (a stale lock fails the reproducibility check). The pipeline is deterministic, so a fresh clone that runs `dvc pull` and `dvc repro` rebuilds the same files and leaves `git status` clean.

| Change | Then |
| --- | --- |
| `src/` or `config.yaml` (every such pull request) | `dvc repro`, commit the new `dvc.lock` with the change |
| New version of a CSV | `dvc add <file>`, `dvc repro`, `dvc push`, commit the `.dvc` pointer and `dvc.lock` |
| Nothing (check only) | `dvc status` prints `Data and pipelines are up to date` |

The B2 bucket is private (keys only for the team and CI). The data itself is public: `hour.csv` is the UCI Bike Sharing file and the demo inference file is rebuilt from it by `scripts/make_demo_inference.py`, so anyone can reproduce `dvc.lock` without our keys: download `hour.csv` (Setup, step 4), build the demo file, run `dvc repro`. The fingerprints in `data/raw/hour.csv.dvc` and `dvc.lock` prove it is the same data.

### Experiment tracking and model registry
Weights & Biases (W&B) records every training run and keeps the models that passed the gate as versions of one artifact. `src/main.py` owns the run; only `src/tracking.py` (writes) and `src/registry.py` (reads) import `wandb`.

**Switch it on or off.** In `.env`: `WANDB_API_KEY` (your key from wandb.ai/authorize), `WANDB_ENTITY` (the team) and `WANDB_MODE`:

| `WANDB_MODE` | What happens |
| --- | --- |
| `online` (or empty) with a key | The run is sent to the project `bike-demand-forecast` (`config.yaml`: `wandb`) |
| `offline` | The run is stored locally in `wandb/` (ignored by Git); upload later with `wandb sync wandb/offline-run-*` |
| `disabled`, or no key | No tracking at all; the pipeline, the tests and the API behave exactly as without W&B |

`wandb.enabled: false` in `config.yaml` also switches it off. The tests always run with `WANDB_MODE=disabled` and a fake `wandb`, so they never need a key or the network.

**What a run records** (evidence first, gate second, artifact last):

| Step | Recorded in W&B |
| --- | --- |
| Start | The whole `config.yaml` as the run config, plus `lineage`: `git_commit` (`git rev-parse HEAD`) and `data_md5` (from `data/raw/hour.csv.dvc`); both `unknown` if not available |
| Validation | `validation/weighted_mae`, `validation/baseline_weighted_mae`, `validation/weighted_mae_ratio` and the other `evaluate_model` metrics, logged **before** the gate, so a failed run still shows why |
| Gate not met | The run is finished as **failed** (exit code 1); no model is saved and nothing is registered |
| Gate met | `models/model.joblib` is saved, the test split is scored once (`test/...` metrics, a report, never used for choices) and the model is logged as a new version (`v0`, `v1`, ...) of the artifact `bike_demand_model` |
| Any other error | The run is finished as failed and the error is raised unchanged |

Metadata on each model version (the lineage fields): `git_commit`, `data_md5`, `model_class`, `sklearn_version`, every `validation_...` and `test_...` metric.

**Compare runs.** W&B project `bike-demand-forecast` > **Runs** (table view) > add the columns `validation/weighted_mae_ratio` and `lineage.git_commit`, sort by `validation/weighted_mae_ratio` (lower is better; the gate is 0.85). Failed runs are marked as failed. Choose on validation only, never on `test/...`.

**Move `prod` (a person does it, code never does):**
1. W&B project > **Artifacts** > `model` > `bike_demand_model`.
2. Pick the version whose run has the best `validation/weighted_mae_ratio` (the version page links to its run).
3. On the version page, **Aliases** > add `prod`. W&B moves the alias off the previous version, so exactly one version carries `prod`.
4. Roll back: give `prod` back to the previous version the same way. The API reads the alias, not a version number.

**Read `prod`.** `src/registry.py`: `download_prod_model(cfg, destination)` resolves `prod` (or `WANDB_MODEL_ALIAS`) to a version such as `v7`, downloads `model.joblib` and returns the version; `load_prod_model(cfg)` also loads it (the API with `MODEL_SOURCE=wandb`, task 07). Without a key, or if no version carries the alias, it stops with an error naming the project, the artifact and the alias.

**Trace a live prediction.** Prediction batches (`api.log_batch_size` rows, `log_prediction_batch`) are sent as `inference` runs in the same project. Each run holds a `predictions` table with `ts`, `prediction`, `model_version` and `correlation_id`; the same ID is in the `x-correlation-id` header of the `/predict` answer and in the service log line of that request. From a model version: its run > **Overview** > config `lineage.git_commit` (the code on GitHub) and `lineage.data_md5` (compare with `md5` in `data/raw/hour.csv.dvc`).

### Serving with FastAPI
`src/api.py` gives the same forecast as the nightly batch, on request. It checks the request, then calls the function the pipeline also uses (`forecast_from_raw` in `src/infer.py`: clean, validate, keep the hours with empty demand, predict). It never changes the model.

**Run it locally** (repo root, `bike-demand` active, after `python -m src.main` has saved a model):
```bash
uvicorn src.api:app --reload
```
Open http://127.0.0.1:8000/docs to try it in the browser, or post the sample from a second terminal (in PowerShell write `curl.exe`):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@scripts/sample_request.json"
```

| Address | Answer |
| --- | --- |
| `GET /health` | 200 with `status`, `model_version` and `git_commit`; 503 if no model is loaded (the log says why) |
| `POST /predict` | 200 with one forecast per hour with empty demand; 422 for bad input; 503 if no model is loaded |
| `GET /docs` | FastAPI's built-in page, the only user interface |

**Request.** Raw hourly rows in the `hour.csv` layout: 29 days of history up to 16:00 on D - 1, plus the 24 hours of day D with `casual`, `registered` and `cnt` set to `null`. Every field must be present. Three rows of `scripts/sample_request.json` (first hour of history, last known hour, last hour to forecast):
```json
{"records": [
{"instant": 16399, "dteday": "2012-11-21", "season": 4, "yr": 1, "mnth": 11, "hr": 0, "holiday": 0, "weekday": 3, "workingday": 1, "weathersit": 1, "temp": 0.34, "atemp": 0.3636, "hum": 0.81, "windspeed": 0.0, "casual": 1, "registered": 25, "cnt": 26},
{"instant": 17086, "dteday": "2012-12-19", "season": 4, "yr": 1, "mnth": 12, "hr": 16, "holiday": 0, "weekday": 3, "workingday": 1, "weathersit": 1, "temp": 0.42, "atemp": 0.4242, "hum": 0.5, "windspeed": 0.3582, "casual": 37, "registered": 297, "cnt": 334},
{"instant": 17117, "dteday": "2012-12-20", "season": 4, "yr": 1, "mnth": 12, "hr": 23, "holiday": 0, "weekday": 4, "workingday": 1, "weathersit": 3, "temp": 0.4, "atemp": 0.4091, "hum": 0.82, "windspeed": 0.2985, "casual": null, "registered": null, "cnt": null}
]}
```
**The sample is demo only: its rows may have appeared in training.** It holds the same 712 rows as the demo inference file (section 2, Setup), so its forecast shows that the service works, not how accurate it is.

With less history the service still answers, like the pipeline, but the forecast is worse and the log has a warning.

**Response** (24 forecasts in time order, shortened):
```json
{"forecasts": [{"ts": "2012-12-20T00:00:00", "prediction": 35.69}, {"ts": "2012-12-20T01:00:00", "prediction": 17.95}], "model_version": "local", "n_forecasts": 24}
```

**Bad input is always a 422 that says what is wrong:**

| Case | Example | `detail` |
| --- | --- | --- |
| Unknown field | `"humidity": 0.5` | `Extra inputs are not permitted`, with the row and field |
| Missing field | no `hr` | `Field required` |
| Wrong type | `"hr": "ten"` (also `"10"`: numbers are never read from text) | `Input should be a valid integer` |
| Out of range | `"hr": 24` | `Input should be less than or equal to 23` |

Rows with a correct layout but unusable data (a duplicate hour, no hour with empty demand, more than `api.max_request_days` days) are a 422 with the pipeline's own message.

**Which model is served.** `MODEL_SOURCE` in `.env` or the environment: `local` (default) loads `models/model.joblib` and reports version `local` (in the Docker image: the `MODEL_VERSION` it was built with); `wandb` downloads the version aliased `prod` and reports it, for example `v7`. The model is loaded once at start-up, so restart the service after moving `prod`. `GIT_COMMIT` (set by the Docker image) appears in `/health`.

**Logging and monitoring.** Every request is one log line with method, path, status, latency and correlation ID. Send your own ID in the `x-correlation-id` header, or the service makes one; it comes back in the same header. After the response is sent, the predictions (`ts`, `prediction`, `model_version`, `correlation_id`) go to W&B in batches of at least `api.log_batch_size` rows. With tracking off nothing is sent and the service works the same.

### Docker
The serving image runs the same API in a container, the way Render runs it. It holds only what `/health` and `/predict` need.

**Build and run** (repo root, Docker Desktop running, a model at `models/model.joblib` from `python -m src.main`):
```bash
docker build --platform linux/amd64 -t bike-api --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg MODEL_VERSION=v0 .
docker run --rm --platform linux/amd64 -p 8000:8000 -e WANDB_MODE=disabled bike-api
```
Then, from a second terminal: `curl http://localhost:8000/health` and the `/predict` call from [Serving with FastAPI](#serving-with-fastapi) with `localhost` (or http://localhost:8000/docs). `MODEL_VERSION` is the W&B version of the model you bake in (`bike_demand_model:prod`); `/health` shows it together with `GIT_COMMIT`. Keys are never built into the image: pass them at run time, for example `--env-file .env` on your laptop or the Render Environment live.

**Platform note.** Render and GitHub Actions run x86-64 (`linux/amd64`). On a Mac with an Apple chip, always build and run with `--platform linux/amd64`: Docker emulates it, so the build is slower, but the image is the one that will be deployed.

**What the image contains and why:**

| Part | Why |
| --- | --- |
| Builder stage `mambaorg/micromamba` | Installs the exact versions from `conda-lock.yml` (the same lock CI uses), so the image and CI never drift |
| `scripts/prune_env.py` in the builder | Keeps only the serving packages (python, pandas, numpy, scikit-learn, joblib, pyyaml, python-dotenv, wandb, fastapi, uvicorn, pydantic) and their dependencies; pytest, flake8, dvc, matplotlib, Jupyter and conda-lock are removed, plus caches, headers and docs |
| Runtime stage `debian:trixie-slim` | Only the pruned environment is copied over; no compilers, no package manager |
| `config.yaml`, 10 modules of `src/`, `models/model.joblib` | What `src/api.py` imports, plus `features.py` (the saved pipeline refers to it). Not `main.py`, `train.py`, `evaluate.py`, `load_data.py`, tests, notebooks or data |
| User `app` (not root) | Owns `/app`, where the API writes `logs/`, `wandb/` and (with `MODEL_SOURCE=wandb`) `models/` |
| `HEALTHCHECK` on `/health`, `CMD uvicorn ... --port ${PORT:-8000}` | Docker and Render see whether a model is loaded; Render sets `PORT` |

`.dockerignore` is an allow-list: `*` excludes everything, then only the files above are let back in, so `.env`, `.git`, `data/`, `notebooks/`, `tests/` and `logs/` never reach the build. To add a file to the image, add a `!` line there and a `COPY` line in the `Dockerfile`.

**Locked environment.** `conda-lock.yml` pins every package for Linux (CI and Docker); on your laptop keep using `environment.yml`. Whenever `environment.yml` changes, regenerate the lock in the same pull request, then check it:
```bash
conda-lock -f environment.yml -p linux-64
conda-lock -f environment.yml -p linux-64 --check-input-hash   # says the lock is up to date
```

### Continuous integration
`.github/workflows/ci.yml` runs on every pull request into `dev` or `main`, on every push to `main`, and when the release workflow calls it. A newer push to the same pull request cancels the older run. Its only secret is the **read-only** B2 key (GitHub Secrets `B2_KEY_ID` and `B2_APPLICATION_KEY`, set by the admin); W&B is always off (`WANDB_MODE=disabled`), so CI never uploads anything.

| Job, step | What it checks | Fails when |
| --- | --- | --- |
| `lint`: flake8 | `flake8 --max-complexity 10 src tests` and the grader's `flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests` | Any flake8 message |
| `lint`: secrets | `detect-secrets` (1.5.0) scans every tracked file except the hash-only files (`conda-lock.yml`, `dvc.lock`, `data/*.dvc`) and the notebooks (plot images) | Any finding |
| `test-and-build` 1 | Installs the exact linux-64 versions from `conda-lock.yml` (the same lock as the Docker image), packages cached between runs | The lock cannot be installed |
| `test-and-build` 2 | `dvc pull` downloads the data version named by the `.dvc` pointers from the B2 bucket; then `dvc status` checks that `dvc.lock` records this commit's code, `config.yaml` and data | Missing key or data; **stale `dvc.lock`** (run `dvc repro` locally and commit `dvc.lock`) |
| `test-and-build` 3 | `dvc repro`: the full pipeline with the enforced quality gate | The gate is not met (no model is saved) or any pipeline error |
| `test-and-build` 4 | The gate line from `logs/pipeline.log` goes to the run's **Summary** page | Never (written also after a failure) |
| `test-and-build` 5 | `pytest --cov=src --cov-branch --cov-fail-under=90` | A failed test, or branch coverage below 90 % (course floor; the team target stays 95 %) |
| `test-and-build` 6 | Uploads `logs/pipeline.log`, `dvc.lock` and `coverage.xml` as the artifact `ci-<commit SHA>` (kept 30 days) | Never (uploaded also after a failure) |
| `test-and-build` 7 | `docker build` of the serving image with `GIT_COMMIT` and a dummy `MODEL_VERSION`, using the model from step 3 | The image does not build |

The `dvc.lock` check compares inputs only (code, settings, data). Outputs are rebuilt by step 3; their bytes may differ between your laptop and Linux, so CI does not compare them.

**Branch rules.** `dev` and `main` are protected (Settings > Branches, set by the admin): a pull request is required, `lint` and `test-and-build` must be green, and one approval is needed. A red or missing check blocks the merge; never weaken a check to get green (no lower coverage floor, no `--exit-zero`, no `continue-on-error`). A red CI on `dev` is the team's top priority: whoever merged last fixes it.

**Read a failed run.** On the pull request, **Details** next to the red check opens the run; the red step shows the command and its output, the **Summary** page shows the gate result, and the artifact `ci-<commit SHA>` at the bottom of the Summary page holds `logs/pipeline.log`, `dvc.lock` and the coverage report. Run the same command locally (section 2, Test and Run) to reproduce it before pushing a fix.

**Secret scan.** The scan skips only the files that hold hashes by design (`conda-lock.yml`, `dvc.lock`, `data/*.dvc`) and the notebooks, whose plot images are long base64 strings; every other tracked file must have zero findings. There is no baseline file on purpose: a baseline stores hashed findings itself, which a plain `detect-secrets scan` of the repository flags again. Check locally before pushing, in a throwaway environment so `bike-demand` stays as `environment.yml` defines it:
```bash
python -m venv /tmp/ds && /tmp/ds/bin/pip install detect-secrets==1.5.0
/tmp/ds/bin/detect-secrets scan --exclude-files '^(conda-lock\.yml|dvc\.lock|data/.*\.dvc|notebooks/.*\.ipynb)$'
```
The `results` must be empty. A real key found: remove it, rotate the key, tell the admin. Never paste a key into a notebook either: the notebooks are skipped by the scan, so reviewers check them by eye.

### Continuous deployment and releases
A person makes two decisions; GitHub Actions does the rest the same way every time.

| Step | Who | What happens |
| --- | --- | --- |
| 1. Choose the model | A person, in W&B | Move the alias `prod` to the gated model version that should ship (compare runs on validation first) |
| 2. Publish a release | A person, on GitHub | Releases > Draft a new release > tag `vX.Y.Z` (new), target `main` > Publish release |
| 3. `guard` | `release-guard.yml` | Stops unless the tag is `vX.Y.Z` and its commit is on `main` |
| 4. `ci` | `ci.yml`, called again | The full CI on the tag: lint, `dvc pull`, `dvc repro` with the gate, tests, image build |
| 5. `publish-image` | `deploy.yml` | `python -m scripts.fetch_prod_model` downloads the version aliased `prod`; one image is built with that model, `GIT_COMMIT` and `MODEL_VERSION`; `scripts/smoke_test.py` checks the container; the image is pushed to `ghcr.io/segobe/mbds_april2026_mlops_group3` as `X.Y.Z`, `X.Y`, `latest` and `sha-<commit>` |
| 6. `deploy` | `deploy.yml` | Render's deploy hook runs that exact image; `scripts/smoke_test.py` checks the live URL until it serves the release commit |

The model CI trains only proves the code still passes the gate; it is never shipped. Only **Publish release** deploys: saving a draft, creating a tag or moving `prod` changes nothing live.

**Roll back.** Actions > "CD - Deploy to Render" > Run workflow > tag of the earlier release (for example `v1.0.0`). The guard checks the tag, `ci` and `publish-image` are skipped, and Render redeploys the existing image `ghcr.io/segobe/mbds_april2026_mlops_group3:1.0.0`: code and model go back together, nothing is rebuilt. Then move `prod` back to that model version in W&B, so the next release does not ship the rolled-back model, and add a line to [Releases](#7-releases) with the tag, date and reason.

**Smoke test by hand.** Against any running API (local, Docker or Render):
```bash
python scripts/smoke_test.py --url http://localhost:8000
python scripts/smoke_test.py --url https://<service>.onrender.com --expect-commit <sha> --expect-model-version v3
```
It checks `/health`, posts `scripts/sample_request.json` to `/predict` (24 non-negative forecasts expected) and sends one body with an unknown field (422 expected); it prints `SMOKE TEST PASSED` or `SMOKE TEST FAILED` with the reason and exits 1 on failure.

**One-time setup (admin).**

| Where | Name | Kind | Value |
| --- | --- | --- | --- |
| GitHub > Settings > Secrets and variables > Actions | `WANDB_API_KEY` | Secret | W&B key that can read the team's registry |
| same | `B2_KEY_ID`, `B2_APPLICATION_KEY` | Secrets | read-only B2 key (CI `dvc pull`) |
| same | `RENDER_DEPLOY_HOOK_URL` | Secret | Render > service > Settings > Deploy Hook |
| same | `WANDB_ENTITY` | Variable | `segobe-ie-university` |
| same | `RENDER_SERVICE_URL` | Variable | the service's base address, `https://<service>.onrender.com`, no trailing path |
| GitHub > Packages > the image > Package settings | visibility | setting | **Public**, so Render can pull it without a password |
| Render > the service > Environment | `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_MODE=online` | env vars | only for prediction logs; the model is inside the image |
| same | `SSL_CERT_FILE` | env var | Set in the image since `v1.0.4`; only images up to `v1.0.3` need it on Render: `/opt/env/ssl/cacert.pem`. The W&B uploader (`wandb-core`, a Go program) only trusts system certificates, which the slim image does not have; without it the upload fails with `x509: certificate signed by unknown authority` and the API logs `prediction rows not sent to W&B` |

The first release is a planned stop: Render can only run an image that exists, so `deploy` fails at "Check the deploy settings" the first time. Then: Render > New > Web Service > Existing Image > `ghcr.io/segobe/mbds_april2026_mlops_group3:<version>`, health check path `/health`, Auto-Deploy off; copy its Deploy Hook into `RENDER_DEPLOY_HOOK_URL` and its address into `RENDER_SERVICE_URL`; re-run the failed job. Every later release deploys without manual steps.

**Keep Render's image tag current.** A release passes its image to Render through the deploy hook, but Render's own setting (Settings > Image URL) keeps the tag it was created with. Saving environment variables or a manual deploy in Render redeploys that stored tag, not the latest release. After each release or rollback, set the Image URL tag to the release that is live, and check `/health` after any change in Render.

If `publish-image` fails while installing the environment with a corrupted package download (`Found incorrect downloads`), it is a transient network error: open the run and use **Re-run failed jobs**; never publish a second release for it. If the push to ghcr.io is `denied`, check Settings > Actions > General > Workflow permissions: **Read and write permissions**.

### Team workflow
1. Read `TEAM_BRIEF.md` (owners, branch names and shared decisions) and your task file (shared by the admin)
2. Switch to `dev`, run `>Git: Pull`, then `>Git: Create Branch From...`, pick `dev`, and use your branch from the brief
3. Tests first, then code; open a Pull Request into `dev`, one teammate reviews. Never commit directly to `dev` or `main` (both are protected)
4. Merge with **Create a merge commit** (not squash), then delete the branch on GitHub and locally

## 3. Results and evidence

| Evidence | Value | Source |
| --- | --- | --- |
| Validation `weighted_mae`, model and same hour last week | 67.92 vs 84.45 rentals per hour (July to September 2012) | `main` log |
| `weighted_mae_ratio` and gate status (threshold 0.85) | 0.804: **met** (enforced: a failed gate saves no model) | `main` log |
| Sensitivity at `under_weight` 1.5 and 3 | 0.823 and 0.781: the decision does not change | `notebooks/gate_improvement.ipynb` |
| Test split, scored once after the choice | ratio 0.713 (75.7 vs 106.2 rentals per hour, October to December 2012) | `notebooks/gate_improvement.ipynb` |
| Training time and time to forecast one day | 2.4 s training; the whole run, including the 24-hour forecast, about 7 s | `main` log |
| Size of the system: modules, tests, branch coverage | 14 modules, 261 tests, 99 % | pytest output |

How the ratio got below the gate, all chosen on the validation split:

| Step | Validation ratio | Evidence |
| --- | --- | --- |
| Original three past-demand features, `max_iter` 622 | 1.296 | `notebooks/max_iter_and_gate.ipynb` |
| Same hour yesterday and last hour before the cutoff added, `max_iter` 300 | 0.927 | `notebooks/max_iter_and_gate.ipynb` |
| Three level and trend features added, smaller trees (7 leaves, `learning_rate` 0.03, `min_samples_leaf` 20, `max_iter` 600) | 0.804 | `notebooks/gate_improvement.ipynb` |

Neither change works alone: the new features with the old trees give 0.933, the small trees without the new features 0.99 to 1.04. `max_iter` 600 sits in the middle of a plateau (0.80 to 0.81 from 500 to 1000 iterations), so the result does not depend on one lucky setting. 2-week versions of the features stay at 0.85 to 0.88, so the 4-week history is needed. The test split was scored only once, in the notebook, for the configuration already chosen, and was never used for choices.

**Value, cost and complexity.** The model now passes the gate: it beats same hour last week by 20 % on validation and by 29 % on the test period, scored once. The safety net makes that number trustworthy: every run validates the data, inserts and flags missing hours, enforces the 17:00 cutoff (a leakage test proves no feature, including the three new ones, reads later data), and reports the gate on hours the model never saw. The cost is small: a full run takes about 7 seconds, far inside the 18:00 to 18:30 window, so the EUR 20 to 100 per month infrastructure estimate is generous. The complexity is the real price: fourteen modules, 261 tests and the team rules to maintain, against one notebook. The gate is enforced (a failed gate saves no model); the complexity pays off fully once the release path is built on top of it.

### README agrees with the settings
| Item | README | Setting (`config.yaml`) | Agrees |
| --- | --- | --- | --- |
| Metric and gate | `weighted_mae`, ratio <= 0.85 | `quality_gate`: `weighted_mae_ratio`, `<=`, 0.85 | ✓ |
| Under-forecast weight | 2 (with sensitivity) | `evaluation.under_weight` = 2.0, `model.quantile` = 2/3 | ✓ |
| Baseline | same hour last week | `evaluation.baseline_column` = `lag_168` | ✓ |
| Cutoff | data up to 17:00 | `cleaning.cutoff_hour` = 17 | ✓ |
| Split | chronological, about Q3 validation, Q4 test | `split`: `time_ordered` = True, 0.126 / 0.126 | ✓ |
| Excluded inputs | weather, `casual`, `registered` | `features`: only calendar and past-demand columns | ✓ |


## 4. Repository structure

Every file in the repository and who owns it (`TEAM_BRIEF.md`, Owners). Generated and ignored by Git: `data/**/*.csv`, `models/`, `reports/`, `logs/`, `wandb/`, `.env`, `.dvc/config.local`.

```text
.
├── .github/
│   ├── pull_request_template.md         # checklist shown on every pull request                              Sebastian Gollhofer
│   └── workflows/
│       ├── ci.yml                       # every PR: lint, secret scan; locked env, dvc pull, dvc repro + gate, tests, Docker build   Sebastiano Cuniberti
│       ├── deploy.yml                   # published release: guard, ci, image with the prod model + smoke test, Render deploy; rollback by tag   Sebastian Gollhofer
│       └── release-guard.yml            # a release tag must be vX.Y.Z and on main                            Sebastian Gollhofer
├── config.yaml                          # every non-secret setting: paths, split, cutoff, features, model, gate, W&B, API   Sebastian Gollhofer
├── .env.example                         # names of the secrets and switches, never values (copy to .env)      Ahsan Shaik
├── environment.yml                      # dependencies, Python 3.12 pinned                                     Sebastian Gollhofer
├── conda-lock.yml                       # exact linux-64 versions for CI and Docker                            Ahsan Shaik
├── Dockerfile                           # serving image: locked env pruned to serving packages, non-root, /health check   Ahsan Shaik
├── .dockerignore                        # allow-list: only the files the image needs enter the build           Ahsan Shaik
├── .flake8, pytest.ini                  # quality tool settings (120 characters, tests in tests/)              Sebastian Gollhofer
├── dvc.yaml                             # one stage: dvc repro runs python -m src.main                         Sebastiano Cuniberti
├── dvc.lock                             # fingerprints of code, config, data and outputs of the last run       Sebastiano Cuniberti
├── .dvcignore                           # keeps __pycache__ out of the src fingerprint                         Sebastiano Cuniberti
├── .dvc/
│   ├── config                           # default remote b2: Backblaze B2 bucket and endpoint, no key          Sebastiano Cuniberti
│   └── config.local.example             # structure of a B2 key for config.local (ignored), placeholders only  Sebastiano Cuniberti
├── data/
│   ├── raw/hour.csv.dvc                 # pointer to UCI Bike Sharing hour.csv in the B2 bucket                Sebastiano Cuniberti
│   └── inference/inference_input.csv.dvc   # pointer to the TEMP demo file built from hour.csv                 Sebastiano Cuniberti
├── notebooks/                           # the lab: exploration only, imports from src/
│   ├── bike_demand_forecast.ipynb       # original assignment 1 notebook, kept frozen for comparison           Sebastian Gollhofer
│   ├── max_iter_and_gate.ipynb          # max_iter, gate sensitivity, runtimes                                 Sebastian Gollhofer
│   └── gate_improvement.ipynb           # trend features and model settings that pass the gate                 Daniel Rodriguez
├── src/
│   ├── main.py          # orchestrates every step, split, enforced quality gate, owns the W&B run   Sebastian Gollhofer
│   ├── config.py        # reads config.yaml and the optional .env                                   Sebastian Gollhofer
│   ├── logger.py        # console and logs/pipeline.log, set up once                                Sebastian Gollhofer
│   ├── utils.py         # CSV and model read/write helpers                                          Daniel Rodriguez
│   ├── load_data.py     # reads the raw CSV                                                          Daniel Rodriguez
│   ├── clean_data.py    # hourly calendar, 17:00 cutoff features, no leakage                         Sebastian Gollhofer
│   ├── validate.py      # data quality and column type rules, never fixes data                       Daniella Jimenez
│   ├── features.py      # unfitted feature recipe (calendar + past demand)                           Daniel Rodriguez
│   ├── train.py         # fits the pipeline (quantile loss 2/3)                                      Ahsan Shaik
│   ├── evaluate.py      # weighted_mae and ratio to same hour last week                              Sebastiano Cuniberti
│   ├── infer.py         # forecasts for tomorrow from raw rows, shared by main and the API           Daniel Rodriguez
│   ├── tracking.py      # W&B runs, lineage, metrics, model artifact (writes)                        Ahsan Shaik
│   ├── registry.py      # resolves the prod alias, downloads the model (reads)                       Ahsan Shaik
│   └── api.py           # FastAPI service: /health, /predict, /docs; no ML logic                     Daniella Jimenez
├── scripts/
│   ├── make_demo_inference.py           # builds the TEMP demo inference file (--date, --history-days)        Sebastiano Cuniberti
│   ├── sample_request.json              # demo request for /predict, used by the grader (TEMP: demo only)     Daniella Jimenez
│   ├── prune_env.py                     # Docker build: lists the packages serving does not need              Ahsan Shaik
│   ├── fetch_prod_model.py              # release: downloads the W&B version aliased prod (python -m scripts.fetch_prod_model)   Sebastian Gollhofer
│   └── smoke_test.py                    # checks a running API: /health, /predict (24 forecasts), 422 for an unknown field   Sebastian Gollhofer
└── tests/                               # one test file per module (unit and integration), conftest.py with the fake W&B; each module's owner owns its tests
```

## 5. Model card

| Item | Value |
| --- | --- |
| Use | System-wide forecast of rentals for each hour of tomorrow, made at 18:00 with data up to 17:00; the Operations Manager uses it to set crew hours per shift and approves the roster (section 1, Solution) |
| Model | scikit-learn pipeline: feature recipe + `HistGradientBoostingRegressor`, quantile loss at 2/3 (under-forecasts cost twice as much); settings in `config.yaml` |
| Data | UCI Bike Sharing `hour.csv`, January 2011 to December 2012, 17,379 hours plus 165 inserted missing hours (zero rentals, flagged); version: md5 in `data/raw/hour.csv.dvc` |
| Inputs | Calendar (hour, weekday, month, season, holiday, working day) and eight past-demand features that use only data up to 16:00 the day before (leakage test in `tests/test_clean_data.py`); no weather, no `casual` or `registered` |
| Metric and gate | `weighted_mae` (under-forecasts weighted 2x); released only if `weighted_mae_ratio` (model / same hour last week) is at most 0.85 on the validation split (July to September 2012); a failed gate saves and registers nothing |
| Gate result | Validation ratio 0.804: **met** (67.92 vs 84.45 rentals per hour); test split (October to December 2012), scored once: 0.713 |
| Model version in production | `bike_demand_model:v0` (W&B alias `prod`), shipped since release `v1.0.0`; `/health` reports it as `model_version` (section 7) |
| Limits | Trained on 2011 to 2012 only, so recent data is needed before real use; system-wide only (no stations); the demo inference file is built from training-period data and is never out-of-sample evidence; no fallback forecast yet (section 1, Open gaps) |

## 6. Changelog

One entry per release tag. Each entry names the model version it ships.

### [1.0.4] - 2026-12-03
- Business video linked in Live links
- Docker image sets `SSL_CERT_FILE`, so live prediction batches reach W&B without a Render setting
- Changelog and Releases record release `v1.0.3`
- Model unchanged: `bike_demand_model:v0`

### [1.0.3] - 2026-12-03
- README: Render settings for prediction logs, Render's image tag, tracing a live prediction by its correlation ID; Releases table records the unplanned redeploy of 3 December
- Published from `main` before the release pull request was merged, so it does not contain the video link or the image fix; both follow in `1.0.4`
- Model unchanged: `bike_demand_model:v0`

### [1.0.2] - 2026-12-02
- Releases table: release `v1.0.1` and the rollback drill (rollback to `v1.0.0`, then roll forward to `v1.0.1`), with date, reason and the commit `/health` reported each time
- Model unchanged: `bike_demand_model:v0`

### [1.0.1] - 2026-12-02
- Release notes: live links to the Render API, the ghcr.io image and the W&B project; the model card names the production model; changelog and releases table; note on re-running a failed `publish-image` job
- Model unchanged: `bike_demand_model:v0`

### [1.0.0] - 2026-12-02
- First release of the final project, deployed to Render by `deploy.yml`
- Settings in `config.yaml`, logging to console and `logs/pipeline.log`, enforced quality gate, data versioned with DVC on Backblaze B2, W&B tracking and model registry, FastAPI service, Docker image from `conda-lock.yml`, CI on every pull request, release and rollback workflow
- Model: `bike_demand_model:v0` (W&B alias `prod`), validation `weighted_mae_ratio` 0.804 (gate 0.85), test split scored once 0.713

## 7. Releases

Every release is published from `main`; a release deploys its image to Render. A rollback redeploys an earlier image by its tag ([Continuous deployment and releases](#continuous-deployment-and-releases)). One line per release and per rollback.

| Tag | Date | Model version (`prod`) | Note |
| --- | --- | --- | --- |
| `v1.0.0` | 2026-12-02 | `bike_demand_model:v0` | First release; the first deploy stopped as planned until the Render service existed, then the re-run deployed it (live smoke test passed) |
| `v1.0.1` | 2026-12-02 | `bike_demand_model:v0` | Release notes and live links; the release workflow deployed it without manual steps; `/health` reported commit `a59c3d4` |
| `v1.0.0` (rollback) | 2026-12-02 | `bike_demand_model:v0` | **Rollback drill.** Reason: prove an earlier release can be restored in minutes. Actions > "CD - Deploy to Render" > Run workflow with tag `v1.0.0`: the guard passed, CI and the image build were skipped, Render redeployed the existing image `:1.0.0`; `/health` reported commit `846a95d` |
| `v1.0.1` (roll forward) | 2026-12-02 | `bike_demand_model:v0` | Roll forward after the drill: Run workflow with tag `v1.0.1`; `/health` reported commit `a59c3d4` again. `prod` stayed on `v0` throughout, since both releases ship the same model |
| `v1.0.2` | 2026-12-02 | `bike_demand_model:v0` | Records the rollback drill in this table; model unchanged |
| `v1.0.2` (redeploy) | 2026-12-03 | `bike_demand_model:v0` | **Unplanned rollback, fixed.** Reason: adding the W&B and `SSL_CERT_FILE` variables in Render redeployed the image tag stored in Render's settings (`:1.0.0`); `/health` reported commit `846a95d`. Run workflow with tag `v1.0.2` restored the release; `/health` reported `6476291` again and the first prediction batch reached W&B as an `inference` run. Render's Image URL was then set to `:1.0.2` |
| `v1.0.3` | 2026-12-03 | `bike_demand_model:v0` | Render documentation. Published from `main` (`e9f29bd`) before the release pull request was merged, so the video link and the image fix were missing; deployed without problems, `/health` reported commit `e9f29bd` |
| `v1.0.4` | 2026-12-03 | `bike_demand_model:v0` | Final release: business video linked, `SSL_CERT_FILE` built into the image, changelog entry for `v1.0.3`; model unchanged. Render's Image URL set to `:1.0.4` |
