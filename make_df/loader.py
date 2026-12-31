from pathlib import Path

import pandas as pd

TIMEZONE = "America/Chicago"


def _activity_timestamps(frame):
    """Build timezone-aware timestamps from the local activity date and minute."""
    local_dates = pd.to_datetime(
        frame["date"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    local_timestamps = local_dates + pd.to_timedelta(
        pd.to_numeric(frame["minute_of_day"], errors="coerce"), unit="m"
    )
    return local_timestamps.dt.tz_localize(TIMEZONE)


def load_activity(participant_dir):
    """Aggregate all minute-level activity CSVs for one participant by date."""
    activity_dir = participant_dir / "activity"
    frames = []

    for path in sorted(activity_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue

        frame = pd.read_csv(path)
        if "date" not in frame.columns:
            continue

        numeric_columns = [
            column
            for column in frame.select_dtypes(include="number").columns
            if column not in ("date", "minute_of_day")
        ]
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        if numeric_columns:
            aggregated = frame.groupby("date", as_index=False)[numeric_columns].sum(
                min_count=1
            )
            frames.append(aggregated)

    if not frames:
        return pd.DataFrame(columns=["date"])

    return pd.concat(frames, ignore_index=True).groupby("date", as_index=False).sum(
        min_count=1
    )


def load_daily_scores(participant_dir):
    """Read and combine each participant's per-day score CSVs."""
    scores_dir = participant_dir / "daily_scores"
    frames = []

    for path in sorted(scores_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue

        frame = pd.read_csv(path)
        if "date" in frame.columns:
            for column in frame.columns:
                if column.lower().endswith("timestamp"):
                    frame[column] = pd.to_datetime(
                        pd.to_numeric(frame[column], errors="coerce"),
                        unit="ms",
                        utc=True,
                        errors="coerce",
                    ).dt.tz_convert(TIMEZONE)
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["date"])

    return pd.concat(frames, ignore_index=True)


def load_per_day_metrics(jid_dir):
    """Create one per-day DataFrame for every participant under a JID directory."""
    jid_dir = Path(jid_dir)
    participant_frames = []

    for participant_dir in sorted(path for path in jid_dir.iterdir() if path.is_dir()):
        activity = load_activity(participant_dir)
        scores = load_daily_scores(participant_dir)

        if activity.empty and scores.empty:
            continue

        participant_id = participant_dir.name
        frames = [frame for frame in (activity, scores) if not frame.empty]
        if len(frames) == 1:
            participant_metrics = frames[0].copy()
        else:
            participant_metrics = frames[0].merge(
                frames[1], on="date", how="outer", suffixes=("_activity", "_score")
            )

        participant_metrics.insert(0, "participant_id", participant_id)
        participant_frames.append(participant_metrics)

    if not participant_frames:
        return pd.DataFrame()

    metrics = pd.concat(participant_frames, ignore_index=True)
    metrics["date"] = pd.to_datetime(
        metrics["date"].astype(str), format="%Y%m%d", errors="coerce"
    ).dt.tz_localize(TIMEZONE)

    for column in metrics.columns:
        if (
            column not in ("participant_id", "date")
            and not pd.api.types.is_datetime64_any_dtype(metrics[column])
        ):
            metrics[column] = pd.to_numeric(
                metrics[column].replace("--", pd.NA), errors="coerce"
            )

    return metrics.sort_values(["participant_id", "date"]).reset_index(drop=True)


def load_hourly_metrics(jid_dir):
    """Create a participant-hour DataFrame from minute-level activity CSVs."""
    jid_dir = Path(jid_dir)
    participant_frames = []

    for participant_dir in sorted(path for path in jid_dir.iterdir() if path.is_dir()):
        frames = []

        for path in sorted((participant_dir / "activity").glob("*.csv")):
            if path.stat().st_size == 0:
                continue

            frame = pd.read_csv(path)
            if not {"date", "minute_of_day"}.issubset(frame.columns):
                continue

            frame["date"] = pd.to_numeric(frame["date"], errors="coerce")
            frame["minute_of_day"] = pd.to_numeric(
                frame["minute_of_day"], errors="coerce"
            )
            frame["timestamp"] = _activity_timestamps(frame)
            frame["hour"] = frame["timestamp"].dt.hour

            numeric_columns = [
                column
                for column in frame.select_dtypes(include="number").columns
                if column not in ("date", "minute_of_day", "hour")
            ]
            for column in numeric_columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

            if numeric_columns:
                frames.append(
                    frame.groupby(["date", "hour"], as_index=False)[
                        numeric_columns
                    ].sum(min_count=1)
                )

        if not frames:
            continue

        hourly = pd.concat(frames, ignore_index=True)
        hourly = hourly.groupby(["date", "hour"], as_index=False).sum(min_count=1)

        scores = load_daily_scores(participant_dir)
        if not scores.empty:
            hourly = hourly.merge(scores, on="date", how="left")

        hourly.insert(0, "participant_id", participant_dir.name)
        participant_frames.append(hourly)

    if not participant_frames:
        return pd.DataFrame()

    metrics = pd.concat(participant_frames, ignore_index=True)
    metrics["date"] = pd.to_datetime(
        metrics["date"].astype(str), format="%Y%m%d", errors="coerce"
    ).dt.tz_localize(TIMEZONE)
    metrics["timestamp"] = metrics["date"] + pd.to_timedelta(
        metrics["hour"].astype("float"), unit="h"
    )

    for column in metrics.columns:
        if (
            column not in ("participant_id", "date", "timestamp", "hour")
            and not pd.api.types.is_datetime64_any_dtype(metrics[column])
        ):
            metrics[column] = pd.to_numeric(
                metrics[column].replace("--", pd.NA), errors="coerce"
            )

    return metrics.sort_values(
        ["participant_id", "timestamp"]
    ).reset_index(drop=True)


def load_hourly_activity(participant_dir):
    """Aggregate minute-level activity CSVs into participant-day-hour totals."""
    participant_dir = Path(participant_dir)
    activity_dir = participant_dir / "activity"
    frames = []

    for path in sorted(activity_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        if not {"date", "minute_of_day"}.issubset(frame.columns):
            continue

        frame["date"] = pd.to_numeric(frame["date"], errors="coerce")
        frame["minute_of_day"] = pd.to_numeric(
            frame["minute_of_day"], errors="coerce"
        )
        frame["timestamp"] = _activity_timestamps(frame)
        frame["hour"] = frame["timestamp"].dt.hour

        numeric_columns = [
            column
            for column in frame.select_dtypes(include="number").columns
            if column not
            in ("date", "minute_of_day", "hour")
        ]
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if numeric_columns:
            frames.append(
                frame.groupby(["date", "hour"], as_index=False)[numeric_columns].sum(
                    min_count=1
                )
            )

    if not frames:
        return pd.DataFrame(columns=["date", "hour", "steps"])

    hourly = (
        pd.concat(frames, ignore_index=True)
        .groupby(["date", "hour"], as_index=False)
        .sum(min_count=1)
        .sort_values(["date", "hour"])
        .reset_index(drop=True)
    )
    local_dates = pd.to_datetime(
        hourly["date"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    ).dt.tz_localize(TIMEZONE)
    hourly["timestamp"] = local_dates + pd.to_timedelta(hourly["hour"], unit="h")
    return hourly


MIN_SESSION_HOURS = 1.0   # sessions shorter than this (dozes) don't reset hours awake
SLEEP_WINDOW_HOURS = 18   # sleep counted toward 'last night' before each wake-up


def load_sleep_metrics(participant_dir):
    """One row per sleep session of at least 1 h (main sleeps AND naps).

    A sleep file can hold several sessions (e.g. 7-8 am, 12:45-3:30 pm, 9-11 pm).
    Reading only the first row made fragmented sleepers look like they slept
    1 h and stayed awake all day. Now:
      wake_timestamp = end of this session (hours_awake restarts here)
      sleep_hours    = hours actually asleep in the 18 h up to this wake-up
                       (18, not 24: yesterday's main sleep would sneak in
                        whenever today's wake-up is a little earlier)
      night_hrv      = average HRV during this session
    """
    sleep_dir = Path(participant_dir) / "sleep"
    wanted = (
        "sleep_onset_time",
        "wakeup_time",
        "total_time_in_bed_minutes",
        "awake_minutes",
        "sleep_avg_hrv(rmssd_ms)",
        "sleep_resting_hrv(rmssd_ms)",
    )
    sessions = []

    for path in sorted(sleep_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        with path.open("r", encoding="utf-8") as source:
            header = source.readline().rstrip("\n").split(",")
            positions = {name: index for index, name in enumerate(header)}
            for line in source:
                values = line.rstrip("\n").split(",")
                row = {
                    name: values[positions[name]]
                    for name in wanted
                    if name in positions and positions[name] < len(values)
                }
                onset = _parse_chicago_timestamp(row.get("sleep_onset_time"), "sleep_onset_time", path)
                wake = _parse_chicago_timestamp(row.get("wakeup_time"), "wakeup_time", path)
                if pd.isna(onset) or pd.isna(wake) or wake <= onset:
                    continue
                in_bed = pd.to_numeric(row.get("total_time_in_bed_minutes"), errors="coerce")
                awake = pd.to_numeric(row.get("awake_minutes"), errors="coerce")
                asleep_hours = (
                    (in_bed - (0 if pd.isna(awake) else awake)) / 60
                    if not pd.isna(in_bed)
                    else (wake - onset).total_seconds() / 3600
                )
                hrv = pd.to_numeric(
                    row.get("sleep_avg_hrv(rmssd_ms)", row.get("sleep_resting_hrv(rmssd_ms)")),
                    errors="coerce",
                )
                sessions.append({"onset": onset, "wake_timestamp": wake,
                                 "asleep_hours": asleep_hours, "night_hrv": hrv})

    columns = ["wake_timestamp", "sleep_hours", "night_hrv"]
    if not sessions:
        return pd.DataFrame(columns=columns)

    table = (
        pd.DataFrame(sessions)
        .drop_duplicates(subset=["onset", "wake_timestamp"])   # same session in two daily files
        .sort_values("wake_timestamp")
        .reset_index(drop=True)
    )
    # Total sleep in the 18 h before each wake-up (naps + main sleep together)
    table["sleep_hours"] = [
        table.loc[
            (table["wake_timestamp"] > wake - pd.Timedelta(hours=SLEEP_WINDOW_HOURS))
            & (table["wake_timestamp"] <= wake),
            "asleep_hours",
        ].sum()
        for wake in table["wake_timestamp"]
    ]
    table = table[table["asleep_hours"] >= MIN_SESSION_HOURS]
    return table[columns].reset_index(drop=True)


def _parse_chicago_timestamp(value, column, path):
    """Convert an offset-bearing text timestamp to America/Chicago."""
    if pd.isna(value) or value == "--":
        return pd.NaT
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{column} in {path} has no timezone offset: {value!r}")
    return timestamp.tz_convert(TIMEZONE)


def load_sleep_intervals(participant_dir):
    """Load every main-sleep and nap onset-to-wakeup interval for one participant."""
    sleep_dir = Path(participant_dir) / "sleep"
    intervals = []

    for path in sorted(sleep_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        with path.open("r", encoding="utf-8") as source:
            header = source.readline().rstrip("\n").split(",")
            positions = {name: index for index, name in enumerate(header)}
            required = ("sleep_onset_time", "wakeup_time")
            missing = [column for column in required if column not in positions]
            if missing:
                raise ValueError(
                    f"{path} is missing sleep interval columns: {', '.join(missing)}"
                )

            for row_number, line in enumerate(source, start=2):
                values = line.rstrip("\n").split(",")
                onset_value = values[positions["sleep_onset_time"]]
                wake_value = values[positions["wakeup_time"]]
                onset = _parse_chicago_timestamp(
                    onset_value, "sleep_onset_time", path
                )
                wake = _parse_chicago_timestamp(wake_value, "wakeup_time", path)
                if pd.isna(onset) or pd.isna(wake):
                    continue
                if wake < onset:
                    raise ValueError(
                        f"Sleep interval in {path} row {row_number} ends before it starts"
                    )
                intervals.append(
                    {
                        "sleep_onset_time": onset,
                        "wakeup_time": wake,
                    }
                )

    if not intervals:
        return pd.DataFrame(
            {
                "sleep_onset_time": pd.Series(dtype=f"datetime64[ns, {TIMEZONE}]"),
                "wakeup_time": pd.Series(dtype=f"datetime64[ns, {TIMEZONE}]"),
            }
        )

    return pd.DataFrame(intervals).sort_values(
        "sleep_onset_time"
    ).reset_index(drop=True)


def load_all_participants(jid_dir):
    """Run process_person once for every participant and combine their frames."""
    from .process_person import process_person

    jid_dir = Path(jid_dir)
    participant_frames = []

    for participant_dir in sorted(path for path in jid_dir.iterdir() if path.is_dir()):
        frame = process_person(participant_dir)
        if not frame.empty:
            participant_frames.append(frame)
        print(f"Processed {participant_dir.name}: {len(frame)} hourly rows")

    if not participant_frames:
        return pd.DataFrame()

    return (
        pd.concat(participant_frames, ignore_index=True)
        .sort_values(["person", "timestamp"])
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Combine participant activity, physiology, and sleep metrics."
    )
    parser.add_argument(
        "jid_dir",
        nargs="?",
        default=str(
            next(
                (
                    path
                    for base_dir in (
                        Path(__file__).resolve().parent,
                        Path(__file__).resolve().parent.parent,
                    )
                    for path in (
                        [*base_dir.glob("JID_*")]
                        + [
                            found
                            for found in base_dir.rglob("JID_*")
                            if found.is_dir()
                        ]
                    )
                    if path.is_dir()
                ),
                Path(__file__).resolve().parent,
            )
        ),
        help="Folder containing the participant folders",
    )
    parser.add_argument(
        "--output",
        help="Optional CSV path for the combined DataFrame",
    )
    parser.add_argument(
        "--hourly",
        action="store_true",
        help="Aggregate activity by hour instead of by day",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Build the full person-hour dataframe with steps, HR, RMSSD, temperature, and sleep",
    )
    args = parser.parse_args()

    if args.combined or not (args.hourly):
        dataframe = load_all_participants(args.jid_dir)
    else:
        dataframe = load_hourly_metrics(args.jid_dir)
    print(dataframe.to_string(index=False))

    if args.output:
        dataframe.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")
