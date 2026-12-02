# data/raw/  [Original data, read only]

- **Purpose:** the dataset exactly as received
- **Read by:** `src/load_data.py` (path set in `config.yaml`)
- **Rule:** never edit or overwrite these files. Every run starts from them
- **Git:** the CSV is ignored; `hour.csv.dvc` (in Git) points to the version in the Backblaze B2 bucket. Get it with `dvc pull`, never commit the CSV
