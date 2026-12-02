# data/inference/  [New data to score]

- **Purpose:** new, unlabelled records the trained model has never seen
- **Read by:** `src/main.py`, then passed to `src/infer.py`
- **Rule:** same columns as training data, without the target
- **Git:** the CSV is ignored; `inference_input.csv.dvc` (in Git) points to the version in the Backblaze B2 bucket. Get it with `dvc pull`; rebuild it with `python scripts/make_demo_inference.py` (TEMP demo only)
