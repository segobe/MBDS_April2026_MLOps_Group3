# Team brief
Business case: README.md, section 1 (merged into dev on 2026-11-11)
Use case: the Operations Manager decides crew hours per shift the evening before, using a system-wide hourly forecast for tomorrow (README, Solution)
Notebook: notebooks/bike_demand_forecast.ipynb (original, frozen); notebooks/max_iter_and_gate.ipynb (max_iter, gate sensitivity, runtimes); notebooks/gate_improvement.ipynb (trend features and model settings that pass the gate, task 03)

## Data, features and model
Target: cnt | Problem type: regression | ID column: ts (timestamp from dteday + hr, built in clean_data)
Feature groups: calendar: hr, weekday, mnth, season, holiday, workingday -> passthrough (tree model; notebook used raw integers)
Feature groups: past_demand: lag_48, lag_168, mean_168_to_cutoff, lag_24_before_cutoff, last_hour_before_cutoff, same_hour_mean_4w, mean_24_to_cutoff, trend_7_vs_28 -> passthrough (built in clean_data with fixed past-only rules)
Excluded columns: instant (row number), dteday (replaced by ts), yr (not used in notebook), casual and registered (sum to the target), weathersit, temp, atemp, hum, windspeed (unknown the evening before), is_imputed (reveals the target)
Model: HistGradientBoostingRegressor, loss="quantile", quantile=2/3, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=20, early_stopping=False (default shuffles a hold-out and leaks the future; notebook cell 17), max_iter=600 (learning_rate, max_leaf_nodes, min_samples_leaf and max_iter selected on the validation split in notebooks/gate_improvement.ipynb; validation weighted_mae_ratio 0.804)
Metric: weighted_mae (under-forecast weight 2.0), key in evaluate_model output: ["weighted_mae_ratio"] (model / same hour last week), quality gate: <= 0.85 (README, Goal and success metrics)
Split: chronological, no shuffling: test 0.126 and validation 0.126, both of the full dataset (about Q3 2012 validation, Q4 2012 test); random_state 42 (model only)
Validation rules: required columns present; column types as in config.yaml validation.column_types; no duplicate ts; hr in 0..23; cnt non-negative integer; cnt = casual + registered (training mode only); holiday and workingday in {0, 1} (notebook section 1; README risk: data quality)

## Contract details, decisions and owners
README follow-ups: rewrite problem statement for crew scheduling and set the KPI target -> done by Sebastian Gollhofer (README section 1); re-select max_iter and check the 0.85 gate at the 17:00 cutoff in an exploratory notebook, then run the gate at weights 1.5 and 3 -> done by Sebastian Gollhofer (notebooks/max_iter_and_gate.ipynb); crew KPI baselines (first 4 pilot weeks), agreement on the 10 % idle-hour target and batch times -> Sebastian Gollhofer with client
features.py signature: get_feature_preprocessor(calendar_columns, past_demand_columns), settings per group: none (passthrough)
Agreed extra parameters: split_data(time_ordered=False), clean_dataframe(cutoff_hour=17, demand_column="cnt"), evaluate_model(under_weight=2.0, baseline_column=None)
utils.py helpers: load_csv, save_csv, save_model, load_model
Signatures: load_raw_data(raw_data_path); clean_dataframe(df_raw, target_column=None, cutoff_hour=17, demand_column="cnt"); validate_dataframe(df, required_columns, target_column=None, id_column=None, value_ranges=None, allowed_values=None, integer_columns=None, sum_rules=None, column_types=None); split_data(X, y, test_size, val_size, random_state, stratify, time_ordered=False); train_model(X_train, y_train, preprocessor, problem_type, model_params=None, random_state=42); evaluate_model(model, X_eval, y_eval, problem_type, under_weight=2.0, baseline_column=None); run_inference(model, X_infer, include_proba=False); forecast_from_raw(model, df_raw, settings); load_serving_model(cfg); main()
Settings: config.yaml, read by src/config.py into SETTINGS in src/main.py, sections paths, problem (target_column, problem_type, id_column), split (test_size, val_size, random_state, stratify, time_ordered), cleaning (cutoff_hour, demand_column), features, model, evaluation (under_weight, baseline_column), validation, quality_gate (metric_key, comparison, threshold), logging (level), paths.log_file; secrets only from the environment or .env
Environment: environment.yml, Python 3.12: pandas, numpy, scikit-learn, joblib, pyyaml, python-dotenv, wandb, fastapi, uvicorn, pydantic>=2, dvc=3.67.1; dev tools pytest, pytest-cov, flake8, httpx, conda-lock; notebook tools matplotlib and ipykernel (notebooks only, never imported in src/); detect-secrets is not on conda-forge and is installed with pip in CI
Decisions: split -> chronological, SETTINGS passes time_ordered=True (shuffling leaks the future; notebook section 4)
Decisions: missing hours -> inserted in clean_data with cnt, casual and registered 0 and is_imputed 1 (notebook section 2; README Data)
Decisions: lags -> fixed rules relative to 17:00 the day before the target date, in clean_data; training mode drops rows without 4 weeks of history (the 4-week features, task 03)
Decisions: inference input -> 29 days of history up to 17:00 today plus tomorrow's 24 calendar rows (clean_data warns when rows to forecast lack history); main passes only tomorrow's rows (missing demand) to run_inference; demo file data/inference/inference_input.csv built from hour.csv (TEMP: demo only, README Setup)
Decisions: gate -> evaluate_model computes weighted_mae for the model and for lag_168 on the validation split and returns their ratio; main enforces the gate before save_model: not met -> error log and RuntimeError, no model and no predictions written; it never tunes or relaxes the gate
Decisions: negative forecasts -> run_inference and evaluate_model clip predictions at 0 (notebook cells 17 and 20)
Decisions: split boundaries -> approximately Q3/Q4 2012, about a day off after dropping history rows (accepted; README baseline 104.72 is on exact Q4)
Owners (team): utils -> Daniel Rodriguez (@Danielrodgo), branch feature/utils
Owners (team): load_data -> Daniel Rodriguez (@Danielrodgo), branch feature/load-data
Owners (team): clean_data -> Sebastian Gollhofer (@segobe), branch feature/clean-data
Owners (team): validate -> Daniella Jimenez (@danijimenez96), branch feature/validate
Owners (team): features -> Daniel Rodriguez (@Danielrodgo), branch feature/features
Owners (team): train -> Ahsan Shaik (@ahsanshaik-glitch), branch feature/train
Owners (team): evaluate -> Sebastiano Cuniberti (@sebastianocuniberti), branch feature/evaluate
Owners (team): infer -> Daniel Rodriguez (@Danielrodgo), branch feature/infer
Owners (team): main -> Sebastian Gollhofer (@segobe), branch feature/main
## Phase 2: final project (CI/CD release)
Source: course slides "Final project CI/CD guidelines" (pp. 194-225) and the golden repo https://github.com/2026-IE-MLOps-Course/3-mlops-CICD (reference only: read it, build our own version for our case)
Goal: a published release from main serves live, traceable forecasts on Render; only main and the latest release at the deadline are graded
Task files: 00 to 11, shared by the admin outside Git (one per task; attach 00_team_standards.md and your file to your AI helper)
Rehearsal first: every member runs "Golden repo 3 student end-to-end guide" in their own fork and accounts before starting their upgrade (task file 01)
Decisions (phase 2): gate -> enforced (done in task 03): a failed gate raises before save_model, so no model is saved, registered or deployed (replaces the phase-1 "never stops" decision)
Decisions (phase 2): gate threshold -> stays 0.85; the model is improved until validation weighted_mae_ratio <= 0.85 (option A, time-boxed; a threshold change needs a business reason in README and changelog, decided by the admin only)
Decisions (phase 2): tracking -> Weights & Biases (W&B); only src/tracking.py (writes) and src/registry.py (reads) import wandb; WANDB_MODE=disabled must never break the pipeline or the API
Decisions (phase 2): /predict contract -> the request carries raw hourly rows in the hour.csv layout (29 days of history up to 16:00 on D - 1 plus the 24 rows of D with empty demand); the API runs clean_data and validate in inference mode and returns D's 24 forecasts with ts; scripts/sample_request.json is such a request
Decisions (phase 2): settings -> config.yaml (done in task 02: the former SETTINGS keys plus logging, and empty wandb and api sections for tasks 06 and 07); secrets only in .env (laptop), GitHub Secrets/Variables (Actions) and Render Environment (live API)
Decisions (phase 2): logging -> one logger per module; src/logger.py configures console and logs/pipeline.log once, called from main.py and api.py only
Decisions (phase 2): merging -> "Create a merge commit" (no squash), so dev and main stay in step; dev and main protected: pull request required, required checks lint and test-and-build once CI exists
Decisions (phase 2): coverage -> 95 % branch coverage locally and in CI review; CI floor 90 % (course gate)
Decisions (phase 2): data -> DVC with a Backblaze B2 bucket as remote (DagsHub closed registration; Ivan's decision): bucket mlops-group-3, folder dvcstore, S3 endpoint in .dvc/config, dvc-s3 plugin; hour.csv and the demo inference file are tracked by .dvc pointers, never committed; dvc repro runs python -m src.main
Secrets map: WANDB_API_KEY -> .env, GitHub Secret, Render Environment | WANDB_ENTITY -> .env, GitHub Variable, Render Environment | B2 read-only key -> each member's .dvc/config.local, GitHub Secrets B2_KEY_ID and B2_APPLICATION_KEY (CI) | B2 read-write key -> data owner's .dvc/config.local only | RENDER_DEPLOY_HOOK_URL -> GitHub Secret | RENDER_SERVICE_URL -> GitHub Variable
Accounts (admin sets up, members invited): GitHub repo segobe/MBDS_April2026_MLOps_Group3 (public); Backblaze B2 bucket mlops-group-3 (private: the raw data is the public UCI file, so dvc.lock stays reproducible without our keys); W&B team segobe-ie-university, project bike-demand-forecast (public; web address https://forge.coreweave.com/wandb/segobe-ie-university/bike-demand-forecast); Render service and GHCR image (at the first release); everything the grader opens is public by the deadline
Upgrade order (task file numbers): 02 config and logging (done) -> 09 part A basic CI, 03 model and gate, 04 validate hardening, 05 DVC and 06 tracking modules (all start after 02, in parallel) -> 06 wiring into main.py after 03 part B -> 07 API after 06 -> 08 Docker after 07 -> 09 part B full CI after 03 part B, 05 and 08 -> 10 release and deploy -> 11 README, model card and video
Owners (phase 2): 02 config and logging -> Sebastian Gollhofer, branch feature/config-logging, reviewer Sebastiano Cuniberti
Owners (phase 2): 03 model and gate -> Daniel Rodriguez, branches feature/model-improvement then feature/model-gate, reviewer Ahsan Shaik
Owners (phase 2): 04 validate hardening -> Daniella Jimenez, branch feature/validate-types, reviewer Daniel Rodriguez
Owners (phase 2): 05 DVC and Backblaze B2 -> Sebastiano Cuniberti, branches feature/dvc then feature/dvc-b2, reviewer Daniella Jimenez
Owners (phase 2): 06 tracking and registry -> Ahsan Shaik, branch feature/tracking, reviewer Daniel Rodriguez
Owners (phase 2): 07 API -> Daniella Jimenez, branch feature/api, reviewer Ahsan Shaik
Owners (phase 2): 08 Docker and lock file -> Ahsan Shaik, branch feature/docker, reviewer Daniella Jimenez
Owners (phase 2): 09 CI (basic, then full) -> Sebastiano Cuniberti, branches feature/ci-basic and feature/ci-full, reviewer Sebastian Gollhofer
Owners (phase 2): 10 release and deploy -> Sebastian Gollhofer, branch feature/release-deploy, reviewer Sebastiano Cuniberti
Owners (phase 2): 11 README, model card, changelog and video -> whole team, coordinated by Sebastian Gollhofer, branch feature/readme-release, reviewers everyone
Feedback from assignment 1 (9.2/10), fixed in phase 2: no commits straight on dev or main and no leftover branches (version control 8.5); KPI target and a problem section that matches crew scheduling (business case 8.0, fixed in README); repository structure section describes our repo (documentation 9.0, fixed in README); validate checks the input type and column dtypes (error handling 9.0, 04_validate_hardening.md)
