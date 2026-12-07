from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "sensorbio-mapper"))

from get_hourly_metrics import (
    clean_bbi,
    hourly_hr_rmssd,
    add_temp_and_wear,
)
from loader import load_hourly_activity, load_sleep_intervals, load_sleep_metrics


TEMP_COL = "temperature_degC"
TIMEZONE = "America/Chicago"


def find_bbi_temp_file(participant_dir):
    """Find the combined BBI/temperature CSV for a participant."""
    participant_id = participant_dir.name
    roots = (
        participant_dir.parent.parent.parent / "bbi_and_temp",
        participant_dir.parent / "bbi_and_temp",
        participant_dir / "bbi_and_temp",
    )
    for root in roots:
        exact = root / f"{participant_id}.csv"
        if exact.is_file():
            return exact
        matches = sorted(root.glob(f"{participant_id}*.csv"))
        if matches:
            return matches[0]
    return None


def load_bbi_and_temp(participant_dir):
    path = find_bbi_temp_file(participant_dir)
    if path is None:
        return pd.DataFrame(columns=["timestamp", "bbiVal", TEMP_COL])

    frame = pd.read_csv(path)
    required = {"ts(ns)", "bbiVal"}
    if not required.issubset(frame.columns):
        return pd.DataFrame(columns=["timestamp", "bbiVal", TEMP_COL])

    frame["timestamp"] = pd.to_datetime(
        frame["ts(ns)"], unit="ns", utc=True, errors="coerce"
    ).dt.tz_convert(TIMEZONE)
    frame["bbiVal"] = pd.to_numeric(frame["bbiVal"], errors="coerce")
    if TEMP_COL not in frame.columns:
        frame[TEMP_COL] = pd.NA
    frame[TEMP_COL] = pd.to_numeric(frame[TEMP_COL], errors="coerce")
    return frame.dropna(subset=["timestamp"])


def process_person(participant_dir, person_id=None):
    """Build one participant-hour table from activity, BBI, temperature, and sleep."""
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
            physiology = add_temp_and_wear(physiology, temp, TEMP_COL)

        physiology = physiology.reset_index()
        physiology = physiology.rename(columns={"index": "timestamp"})
        # Too few heartbeats for a trustworthy hour: keep the row, drop the values
        few = physiology["n_pairs"] < 20
        physiology.loc[few, ["hr", "rmssd"]] = float("nan")
        for col in ("temp", "worn", "worn_frac"):
            if col not in physiology.columns:
                physiology[col] = pd.NA
        hourly = hourly.merge(
            physiology[["timestamp", "hr", "rmssd", "n_pairs", "temp", "worn", "worn_frac"]],
            on="timestamp",
            how="left",
        )
    else:
        hourly["hr"] = pd.NA
        hourly["rmssd"] = pd.NA
        hourly["n_pairs"] = pd.NA
        hourly["temp"] = pd.NA
        hourly["worn"] = pd.NA
        hourly["worn_frac"] = pd.NA

    sleep = load_sleep_metrics(participant_dir)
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
    for interval in load_sleep_intervals(participant_dir).itertuples(index=False):
        hourly["asleep"] |= hourly["timestamp"].between(
            interval.sleep_onset_time,
            interval.wakeup_time,
            inclusive="both",
        )

    hourly.insert(0, "person", person_id)
    for column in (
        "sleep_hours",
        "night_hrv",
        "hours_awake",
        "hr",
        "rmssd",
        "n_pairs",
        "temp",
        "steps",
    ):
        if column in hourly.columns:
            hourly[column] = pd.to_numeric(hourly[column], errors="coerce")

    return hourly.sort_values(["timestamp"]).reset_index(drop=True)