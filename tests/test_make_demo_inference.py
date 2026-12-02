"""Tests for scripts/make_demo_inference.py: the TEMP demo inference file built from hour.csv.

Every test uses a small synthetic hour.csv layout or tmp_path, never the real data/ folder.
"""
from pathlib import Path

import pandas as pd
import pytest

from scripts.make_demo_inference import build_demo_inference, main

BLANK_COLUMNS = ["casual", "registered", "cnt"]


def _synthetic_hours(start: str = "2012-01-01", days: int = 40) -> pd.DataFrame:
    """Build a gap-free hourly frame in the hour.csv layout.

    Inputs: start, the first date; days, the number of full days.
    Outputs: DataFrame with instant, dteday (text), hr, casual, registered and cnt, 24 rows per day.
    Why: the script only filters by date and hour, so a few columns with known values are enough.
    """
    hours = pd.date_range(start, periods=days * 24, freq="h")
    return pd.DataFrame(
        {
            "instant": range(1, len(hours) + 1),
            "dteday": hours.strftime("%Y-%m-%d"),
            "hr": hours.hour,
            "casual": 1,
            "registered": 2,
            "cnt": 3,
        }
    )


def _build(raw: pd.DataFrame, forecast_date: str = "2012-02-05", history_days: int = 29) -> pd.DataFrame:
    """Call build_demo_inference with the hour.csv column names and a 17:00 cutoff.

    Inputs: raw, the synthetic frame; forecast_date, day D; history_days, days of history before D.
    Outputs: the demo inference frame.
    Why: keeps every test focused on the one argument it changes.
    """
    return build_demo_inference(
        raw, forecast_date, history_days, cutoff_hour=17, date_column="dteday",
        hour_column="hr", blank_columns=BLANK_COLUMNS,
    )


def test_unit_build_demo_inference_row_count_known_value() -> None:
    """29 days of history up to 16:00 on D - 1 plus 24 rows of D: 28 * 24 + 17 + 24 = 713 rows."""
    demo = _build(_synthetic_hours())
    assert len(demo) == 713
    assert list(demo.columns) == list(_synthetic_hours().columns)


def test_unit_build_demo_inference_date_range() -> None:
    """The first row is D - 29 at 00:00 and no row lies after D."""
    demo = _build(_synthetic_hours())
    assert demo["dteday"].min() == "2012-01-07"
    assert demo["dteday"].max() == "2012-02-05"
    assert (demo["dteday"] == "2012-01-06").sum() == 0


def test_unit_build_demo_inference_empty_demand_on_forecast_day() -> None:
    """All 24 rows of D have empty demand columns; every history row keeps its demand."""
    demo = _build(_synthetic_hours())
    day = demo[demo["dteday"] == "2012-02-05"]
    assert sorted(day["hr"]) == list(range(24))
    assert day[BLANK_COLUMNS].isna().all().all()
    assert demo.loc[demo["dteday"] != "2012-02-05", BLANK_COLUMNS].notna().all().all()


def test_unit_build_demo_inference_no_rows_after_cutoff_on_previous_day() -> None:
    """D - 1 keeps hours 0 to 16 only: nothing from 17:00 on, as at the real 17:00 cutoff."""
    demo = _build(_synthetic_hours())
    previous = demo[demo["dteday"] == "2012-02-04"]
    assert sorted(previous["hr"]) == list(range(17))


def test_unit_build_demo_inference_history_days_argument() -> None:
    """history_days=8 gives 7 * 24 + 17 + 24 = 209 rows starting on D - 8."""
    demo = _build(_synthetic_hours(), history_days=8)
    assert len(demo) == 209
    assert demo["dteday"].min() == "2012-01-28"


def test_unit_build_demo_inference_keeps_caller_frame() -> None:
    """The caller's DataFrame is not modified."""
    raw = _synthetic_hours()
    before = raw.copy()
    _build(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_unit_build_demo_inference_rejects_short_history() -> None:
    """history_days below 1 raises ValueError naming the argument."""
    with pytest.raises(ValueError, match="history_days"):
        _build(_synthetic_hours(), history_days=0)


def test_unit_build_demo_inference_rejects_date_without_24_hours() -> None:
    """A forecast date outside the data raises ValueError naming the date."""
    with pytest.raises(ValueError, match="2013-01-01"):
        _build(_synthetic_hours(), forecast_date="2013-01-01")


def test_unit_build_demo_inference_rejects_missing_columns() -> None:
    """A frame without a blank column raises ValueError naming the column."""
    with pytest.raises(ValueError, match="registered"):
        _build(_synthetic_hours().drop(columns="registered"))


def test_unit_build_demo_inference_rejects_invalid_date() -> None:
    """A forecast date that is not a date raises ValueError naming the value."""
    with pytest.raises(ValueError, match="not-a-date"):
        _build(_synthetic_hours(), forecast_date="not-a-date")


def test_integration_main_writes_demo_file(tmp_path: Path) -> None:
    """main reads a raw CSV and writes the demo file at the given output path."""
    raw_path, out_path = tmp_path / "hour.csv", tmp_path / "out" / "inference_input.csv"
    _synthetic_hours().to_csv(raw_path, index=False)
    main(["--raw", str(raw_path), "--out", str(out_path), "--date", "2012-02-05", "--history-days", "8"])
    written = pd.read_csv(out_path)
    assert len(written) == 209
    assert written.loc[written["dteday"] == "2012-02-05", "cnt"].isna().all()
