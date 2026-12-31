"""Build an hourly metrics table for one participant."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "sensorbio-mapper"))

from get_hourly_metrics import (  # noqa: E402
    clean_bbi,
    find_wear_cutoff,
    hourly_hr_rmssd,
    hourly_steps,
    label_minutes_with_beats,
    to_hourly,
)


from loader import load_sleep_intervals, load_sleep_metrics  # noqa: E402

from plots import plot_wear_check, plot_temp_vs_beats



TIMEZONE = "America/Chicago"
TEMP_COL = "temperature_degC"
MIN_PAIRS = 60
WORN_TEMP_C = 28
MIN_WORN_FRAC = 0.75


def find_bbi_temp_file(participant_dir, bbi_dir=None):
    """Find a participant's BBI/temperature CSV, including numbered copy suffixes."""
    participant_dir = Path(participant_dir)
    if bbi_dir is None:
        try:
            bbi_dir = participant_dir.parents[2] / "bbi_and_temp"
        except IndexError:
            return None

    bbi_dir = Path(bbi_dir)
    participant_id = participant_dir.name
    exact = bbi_dir / f"{participant_id}.csv"
    if exact.is_file():
        return exact

    matches = sorted(bbi_dir.glob(f"{participant_id}*.csv"))
    return matches[0] if matches else None


def load_bbi_and_temp(participant_dir, bbi_dir=None):
    """Read beat and temperature samples and convert timestamps to Chicago time."""
    path = find_bbi_temp_file(participant_dir, bbi_dir)
    if path is None:
        return pd.DataFrame(columns=["timestamp", "bbiVal", TEMP_COL])

    frame = pd.read_csv(path)
    required = {"ts(ns)", "bbiVal"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")

    frame["timestamp"] = pd.to_datetime(
        frame["ts(ns)"], unit="ns", utc=True, errors="coerce"
    ).dt.tz_convert(TIMEZONE)
    frame["bbiVal"] = pd.to_numeric(frame["bbiVal"], errors="coerce")
    if TEMP_COL not in frame.columns:
        frame[TEMP_COL] = pd.NA
    frame[TEMP_COL] = pd.to_numeric(frame[TEMP_COL], errors="coerce")
    return frame.dropna(subset=["timestamp"])


def _load_activity(participant_dir):
    """Read and combine a participant's minute-level activity exports."""
    activity_dir = Path(participant_dir) / "activity"
    frames = []
    for path in sorted(activity_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        required = {"date", "minute_of_day", "steps"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )
        frames.append(frame[["date", "minute_of_day", "steps"]])

    if not frames:
        return pd.DataFrame(columns=["date", "minute_of_day", "steps"])
    return pd.concat(frames, ignore_index=True)


def process_person(participant_dir, person_id=None, bbi_dir=None, show_plots=False):
    """Build one row per observed hour from activity, physiology, and sleep data."""
    participant_dir = Path(participant_dir)
    person_id = person_id or participant_dir.name

    
    hourly = load_hourly_activity(participant_dir)
    if hourly.empty:
        hourly = pd.DataFrame(
            {
                "date": pd.Series(dtype=f"datetime64[ns, {TIMEZONE}]"),
                "hour": pd.Series(dtype="int64"),
                "timestamp": pd.Series(dtype=f"datetime64[ns, {TIMEZONE}]"),
                "steps": pd.Series(dtype="float64"),
            }
        )

    if {"date", "hour"}.issubset(hourly.columns):
        hourly["date"] = pd.to_datetime(hourly["date"], format="%Y%m%d", errors="coerce")
        if hourly["date"].dt.tz is None:
            hourly["date"] = hourly["date"].dt.tz_localize(TIMEZONE)
        hourly["hour"] = hourly["timestamp"].dt.hour

    signal = load_bbi_and_temp(participant_dir)
    if not signal.empty:
        signal = clean_bbi(signal)
        physiology = hourly_hr_rmssd(signal)

        temp = signal.dropna(subset=[TEMP_COL])
        if not temp.empty:
            physiology = add_temp_and_wear(
                physiology, temp, TEMP_COL, cutoff=28, min_worn=0.75
            )

        physiology = physiology.reset_index()
        physiology = physiology.rename(columns={"index": "timestamp"})
        physiology = physiology[physiology["n_pairs"] >= 20]
        if "temp" not in physiology.columns:
            physiology["temp"] = pd.NA
        hourly = hourly.merge(
            physiology[["timestamp", "hr", "rmssd", "n_pairs", "temp"]],
            on="timestamp",
            how="left",
        )
    else:
        hourly["hr"] = pd.NA
        hourly["rmssd"] = pd.NA
        hourly["n_pairs"] = pd.NA
        hourly["temp"] = pd.NA


    sleep = load_sleep_metrics(participant_dir)
    hourly = hourly.reset_index()
    if not sleep.empty:
        hourly = pd.merge_asof(
            hourly.sort_values("timestamp"),
            sleep.sort_values("wake_timestamp"),
            left_on="timestamp",
            right_on="wake_timestamp",
            direction="backward",
        )
        hourly["hours_awake"] = (
            hourly["timestamp"] - hourly["wake_timestamp"]
        ).dt.total_seconds() / 3600
        hourly = hourly.drop(columns=["wake_timestamp"])
    else:
        hourly["sleep_hours"] = pd.NA
        hourly["night_hrv"] = pd.NA
        hourly["hours_awake"] = pd.NA

    hourly["asleep"] = False
    mid_hour = hourly["timestamp"] + pd.Timedelta(minutes=30)     # middle of each hour
    for interval in load_sleep_intervals(participant_dir).itertuples(index=False):
        hourly["asleep"] |= mid_hour.between(
        interval.sleep_onset_time,
        interval.wakeup_time,
        inclusive="both",
    )

    hourly.insert(0, "person", person_id)

    hourly["wear_cutoff"] = cutoff if not temperatures.empty else pd.NA
    
    hourly["date"] = hourly["timestamp"].dt.date
    hourly["hour"] = hourly["timestamp"].dt.hour
    for column in (
        "hr", "rmssd", "n_pairs", "steps", "temp", "sleep_hours",
        "night_hrv", "hours_awake",
    ):
        if column in hourly.columns:
            hourly[column] = pd.to_numeric(hourly[column], errors="coerce")

    return hourly.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    DATA_ROOT = Path("/Users/tarunramakrishnan/Downloads/Sensor Bio Data")
    participant_dir = DATA_ROOT / "..." / "..." / "PARTICIPANT_ID"
    p1 = process_person(participant_dir, person_id="P1", show_plots=True)
    print(p1.head())