"""Build the demo inference file data/inference/inference_input.csv from hour.csv.

# TEMP: demo only, rows may have appeared in training
The UCI data is a fixed 2011-2012 snapshot with no real "tomorrow", so this script pretends that the
forecast date D is tomorrow: it keeps the history days before D up to the hour before the cutoff on
D - 1, plus the 24 hours of D with the demand columns emptied (README, Setup).
Paths, cutoff and demand columns come from config.yaml; date and history length are command-line arguments.
Usage, from the repo root: python scripts/make_demo_inference.py [--date 2012-12-20] [--history-days 29]
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Fixed column layout of the UCI hour.csv file (also assumed by src/clean_data.py)
DATE_COLUMN = "dteday"
HOUR_COLUMN = "hr"
DEFAULT_DATE = "2012-12-20"
DEFAULT_HISTORY_DAYS = 29  # clean_data.MIN_HISTORY_DAYS: the 4-week features need 29 days before D


def _parse_date(forecast_date: str) -> pd.Timestamp:
    """Turn the forecast date text into a timestamp at midnight.

    Inputs: forecast_date, a date such as "2012-12-20".
    Outputs: the date as a pandas Timestamp.
    Raises: ValueError if the text is not a date.
    Why: a typo in --date should name the bad value, not show a parser traceback.
    """
    try:
        return pd.Timestamp(forecast_date).normalize()
    except ValueError as err:
        raise ValueError(f"forecast_date '{forecast_date}' is not a date. Use the format YYYY-MM-DD.") from err


def _check_inputs(raw: pd.DataFrame, history_days: int, needed: list[str]) -> None:
    """Stop when the history length or the columns cannot give a valid demo file.

    Inputs: raw, the hour.csv frame; history_days, days of history before D; needed, columns used.
    Outputs: none.
    Raises: ValueError if history_days is below 1 or a needed column is missing.
    Why: a wrong argument should fail at once with the name of what to fix.
    """
    if history_days < 1:
        raise ValueError(f"history_days must be at least 1, got {history_days}. Check --history-days.")
    missing = [column for column in needed if column not in raw.columns]
    if missing:
        raise ValueError(f"Columns {missing} are missing from the raw data. Check data/raw/hour.csv.")


def build_demo_inference(
    raw: pd.DataFrame, forecast_date: str, history_days: int, cutoff_hour: int,
    date_column: str, hour_column: str, blank_columns: list[str],
) -> pd.DataFrame:
    """Keep the history before D up to the cutoff on D - 1 plus the 24 hours of D with empty demand.

    Inputs: raw, the hour.csv frame (not modified); forecast_date, day D; history_days, full days before D;
        cutoff_hour, first hour of D - 1 that is not known yet; date_column and hour_column, the date and
        hour columns; blank_columns, the demand columns to empty on D.
    Outputs: a new frame with the same columns as raw.
    Raises: ValueError for a bad date, history length or column, or if D does not have 24 hours.
    Why: mimics the evening-before request (TEAM_BRIEF, inference input) from the fixed UCI snapshot.
    """
    _check_inputs(raw, history_days, [date_column, hour_column, *blank_columns])
    day = _parse_date(forecast_date)
    dates = pd.to_datetime(raw[date_column])
    on_day = dates == day
    if on_day.sum() != 24:
        raise ValueError(f"forecast_date {forecast_date} has {on_day.sum()} hourly rows, not 24. Pick another --date.")
    after_cutoff = (dates == day - pd.Timedelta(days=1)) & (raw[hour_column] >= cutoff_hour)
    keep = (dates >= day - pd.Timedelta(days=history_days)) & (dates <= day) & ~after_cutoff
    demo = raw.loc[keep].copy()
    demo[blank_columns] = demo[blank_columns].astype("float64")
    demo.loc[on_day[keep], blank_columns] = None
    return demo.reset_index(drop=True)


def _parse_args(argv: list[str] | None, paths: dict) -> argparse.Namespace:
    """Read the command-line arguments, with today's demo defaults.

    Inputs: argv, the arguments (None reads sys.argv); paths, config.yaml 'paths' for the default files.
    Outputs: the parsed arguments raw, out, date and history_days.
    Why: the demo date and history length change without editing the script.
    """
    parser = argparse.ArgumentParser(description="Build the TEMP demo inference file from hour.csv.")
    parser.add_argument("--raw", default=str(PROJECT_ROOT / paths["raw_data"]), help="input hour.csv")
    parser.add_argument("--out", default=str(PROJECT_ROOT / paths["inference_data"]), help="output CSV")
    parser.add_argument("--date", default=DEFAULT_DATE, help="forecast date D, YYYY-MM-DD")
    parser.add_argument("--history-days", type=int, default=DEFAULT_HISTORY_DAYS, help="full days before D")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the demo inference file and write it to disk.

    Inputs: argv, command-line arguments (None reads sys.argv).
    Outputs: none; writes the CSV and prints its path and row count.
    Why: one reproducible command replaces the former README one-liner.
    """
    settings = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
    args = _parse_args(argv, settings["paths"])
    target = settings["problem"]["target_column"]
    blank = [*settings["validation"]["sum_rules"].get(target, []), target]
    demo = build_demo_inference(
        pd.read_csv(args.raw), args.date, args.history_days, settings["cleaning"]["cutoff_hour"],
        DATE_COLUMN, HOUR_COLUMN, blank,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(out, index=False)
    print(f"Wrote {len(demo)} rows to {out} (forecast date {args.date})")


if __name__ == "__main__":
    main()
