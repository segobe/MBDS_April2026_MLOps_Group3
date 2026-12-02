# Hourly Bike Rental Demand Forecasting

> Capital Bikeshare should fund this MLOps forecasting system because gated releases, drift monitoring and automatic fallback keep tomorrow's crew plans reliable, unlike one-off notebooks.

## Quick start
Setup, tests and the pipeline run: [section 2](#2-setup-test-and-run). Results and evidence: [section 3](#3-results-and-evidence).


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
4. Connect to the team's DagsHub storage. Create a token on DagsHub (**Your settings > Tokens**), then write your own login into `.dvc/config.local` (ignored by Git; never commit it or paste the token anywhere else):
   ```bash
   dvc remote modify dagshub --local auth basic
   dvc remote modify dagshub --local user YOUR_DAGSHUB_USERNAME
   dvc remote modify dagshub --local password YOUR_DAGSHUB_TOKEN
   ```
   `.dvc/config.local.example` shows the resulting file. Check: `dvc remote list` shows `dagshub`.
5. Download the data versioned in `dvc.lock` (`hour.csv` and the demo inference file):
   ```bash
   dvc pull
   ```
   Check: `data/raw/hour.csv` and `data/inference/inference_input.csv` exist. Never open and re-save them (Excel, an editor): that changes their fingerprint and DVC sees new data.

   Only if you change the demo date: the demo file is built from `hour.csv` by `python scripts/make_demo_inference.py --date 2012-12-20 --history-days 29` (the defaults). There is no real "tomorrow" in a fixed 2012 dataset, so the script keeps the 29 days before the date (history up to 16:00 the day before; the 4-week features need it) plus that day's 24 hours with the demand removed. Then run `dvc add data/inference/inference_input.csv` and `dvc push`, and commit the new `.dvc` pointer with `dvc.lock`.
   **TEMP: demo only.** These rows may have appeared in training, so the forecast is a demonstration of the pipeline, never out-of-sample evidence.

6. Optional, only needed once tracking is added: copy `.env.example` to `.env` and fill in your own keys. `.env` stays on your laptop (`.gitignore`); without it the pipeline still runs.

Data, models, reports, logs, `.env` and `.dvc/config.local` are never committed (`.gitignore`); Git holds only the small `.dvc` pointers.

### Test (repo root, `bike-demand` active)
```bash
pytest -vv                                                                   # all tests, none skipped
pytest --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=95  # branch coverage, fails below 95 %
flake8 --max-complexity 10 src tests                                         # style and complexity: no output = clean
```
The tests use small synthetic data only; they need neither `hour.csv`, the demo file nor DagsHub.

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

Every run also writes its log to `logs/pipeline.log` (console and file, same lines); the log states whether the quality gate is met. If it is not, the run stops with an error before saving: no new model and no new forecast are written (files from an earlier run stay as they were), `dvc repro` fails too and `dvc.lock` is not updated. Always start the pipeline from the terminal, not the VS Code Run button. Every setting (paths, cutoff, split, model, gate, log level) lives in `config.yaml`; change values there only, never in the code.

### Configuration and secrets
| Place | Holds | In Git? |
| --- | --- | --- |
| `config.yaml` | Every non-secret setting: paths, target, split, cutoff, features, model, metric, gate, log level | Yes |
| `.env` (from `.env.example`) | Your own keys on your laptop, for example the W&B key once tracking exists | No |
| `.dvc/config.local` (from `.dvc/config.local.example`) | Your DagsHub username and token for `dvc pull` and `dvc push` | No |
| GitHub Secrets and Variables | Keys and names for CI and the release workflow | No |
| Render Environment | Keys the live API needs (prediction logs) | No |

Same key name, separate copies: your laptop, GitHub and Render cannot read each other's settings. `src/config.py` reads `config.yaml` and, if present, `.env`; a value already set in the environment (CI, Render) is never overwritten. `src/logger.py` sets up logging once for the whole run.

### Data versioning
Git keeps the code and two small pointer files; the CSVs themselves live on the team's public DagsHub storage (https://dagshub.com/segobe/MBDS_April2026_MLOps_Group3), the default DVC remote `dagshub` in `.dvc/config`.

| File | In Git | What it records |
| --- | --- | --- |
| `data/raw/hour.csv.dvc`, `data/inference/inference_input.csv.dvc` | Yes | Fingerprint (MD5) and size of each CSV; `dvc pull` downloads exactly that version |
| `dvc.yaml` | Yes | The one stage `pipeline`: command `python -m src.main`, its inputs (`src`, `config.yaml`, both CSVs) and outputs |
| `dvc.lock` | Yes | Fingerprints of every input and output of the last `dvc repro`: which code, settings and data produced the model and forecast |
| The CSVs, `clean.csv`, `model.joblib`, `predictions.csv` | No | Data on DagsHub; the three outputs are rebuilt by `dvc repro` (`cache: false`, never uploaded) |

`dvc.lock` must always match the code, `config.yaml` and the data in the same commit (a stale lock fails the reproducibility check). The pipeline is deterministic, so a fresh clone that runs `dvc pull` and `dvc repro` rebuilds the same files and leaves `git status` clean.

| Change | Then |
| --- | --- |
| `src/` or `config.yaml` (every such pull request) | `dvc repro`, commit the new `dvc.lock` with the change |
| New version of a CSV | `dvc add <file>`, `dvc repro`, `dvc push`, commit the `.dvc` pointer and `dvc.lock` |
| Nothing (check only) | `dvc status` prints `Data and pipelines are up to date` |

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
| Size of the system: modules, tests, branch coverage | 11 modules, 153 tests, 99 % | pytest output |

How the ratio got below the gate, all chosen on the validation split:

| Step | Validation ratio | Evidence |
| --- | --- | --- |
| Original three past-demand features, `max_iter` 622 | 1.296 | `notebooks/max_iter_and_gate.ipynb` |
| Same hour yesterday and last hour before the cutoff added, `max_iter` 300 | 0.927 | `notebooks/max_iter_and_gate.ipynb` |
| Three level and trend features added, smaller trees (7 leaves, `learning_rate` 0.03, `min_samples_leaf` 20, `max_iter` 600) | 0.804 | `notebooks/gate_improvement.ipynb` |

Neither change works alone: the new features with the old trees give 0.933, the small trees without the new features 0.99 to 1.04. `max_iter` 600 sits in the middle of a plateau (0.80 to 0.81 from 500 to 1000 iterations), so the result does not depend on one lucky setting. 2-week versions of the features stay at 0.85 to 0.88, so the 4-week history is needed. The test split was scored only once, in the notebook, for the configuration already chosen, and was never used for choices.

**Value, cost and complexity.** The model now passes the gate: it beats same hour last week by 20 % on validation and by 29 % on the test period, scored once. The safety net makes that number trustworthy: every run validates the data, inserts and flags missing hours, enforces the 17:00 cutoff (a leakage test proves no feature, including the three new ones, reads later data), and reports the gate on hours the model never saw. The cost is small: a full run takes about 7 seconds, far inside the 18:00 to 18:30 window, so the EUR 20 to 100 per month infrastructure estimate is generous. The complexity is the real price: eleven modules, 153 tests and the team rules to maintain, against one notebook. The gate is enforced (a failed gate saves no model); the complexity pays off fully once the release path is built on top of it.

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

Current state after assignment 1. Phase 2 files (marked *planned*) are added by their owners, one pull request per upgrade (order and owners in `TEAM_BRIEF.md`).

```text
.
├── .github/
│   ├── pull_request_template.md
│   └── workflows/                      # planned: ci.yml, deploy.yml, release-guard.yml
├── config.yaml                         # all non-secret settings, read by src/config.py
├── .env.example                        # names of secrets only, never values (copy to .env)
├── logs/pipeline.log                   # written by every run (ignored by Git)
├── environment.yml                     # dependencies, Python 3.12 pinned
├── .flake8 / pytest.ini                # quality tool settings (120 characters, tests in tests/)
├── dvc.yaml                            # one stage: dvc repro runs python -m src.main            Sebastiano Cuniberti
├── dvc.lock                            # fingerprints of code, config, data and outputs of the last run
├── .dvcignore                          # keeps __pycache__ out of the src fingerprint
├── .dvc/
│   ├── config                          # default remote dagshub (DagsHub storage URL, no login)
│   └── config.local.example            # placeholders for your DagsHub login (copy to config.local, ignored)
├── data/                               # CSVs never committed: .dvc pointers in Git, data on DagsHub
│   ├── raw/hour.csv.dvc                # pointer to UCI Bike Sharing hour.csv (dvc pull)
│   ├── inference/inference_input.csv.dvc  # pointer to the TEMP demo file built from hour.csv
│   └── processed/clean.csv             # written by the pipeline
├── scripts/
│   └── make_demo_inference.py          # builds the TEMP demo inference file (--date, --history-days)
├── models/model.joblib                 # written by the pipeline (ignored by Git)
├── reports/predictions.csv             # tomorrow's 24 forecasts (ignored by Git)
├── notebooks/
│   ├── bike_demand_forecast.ipynb      # original notebook, kept frozen for comparison
│   ├── max_iter_and_gate.ipynb         # max_iter, gate sensitivity, runtimes (imports src/)
│   └── gate_improvement.ipynb          # trend features and model settings that pass the gate (imports src/)   Daniel Rodriguez
├── src/
│   ├── main.py          # orchestrates every step, split and quality gate          Sebastian Gollhofer
│   ├── config.py        # reads config.yaml and the optional .env                  Sebastian Gollhofer
│   ├── logger.py        # console and logs/pipeline.log, set up once               Sebastian Gollhofer
│   ├── utils.py         # CSV and model read/write helpers                         Daniel Rodriguez
│   ├── load_data.py     # reads the raw CSV                                         Daniel Rodriguez
│   ├── clean_data.py    # hourly calendar, 17:00 cutoff features, no leakage        Sebastian Gollhofer
│   ├── validate.py      # data quality rules, never fixes data                      Daniella Jimenez
│   ├── features.py      # unfitted feature recipe (calendar + past demand)          Daniel Rodriguez
│   ├── train.py         # fits the pipeline (quantile loss 2/3)                     Ahsan Shaik
│   ├── evaluate.py      # weighted_mae and ratio to same hour last week             Sebastiano Cuniberti
│   └── infer.py         # predictions for tomorrow, clipped at 0                    Daniel Rodriguez
└── tests/               # one test file per module, unit and integration tests
```

Planned in phase 2: `src/tracking.py`, `src/registry.py`, `src/api.py`, `Dockerfile`, `.dockerignore`, `conda-lock.yml`, more `scripts/` (sample request, smoke test, prod model download). Each owner adds their files to this tree in their pull request.
