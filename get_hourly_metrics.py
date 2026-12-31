import numpy as np
import pandas as pd

TIMEZONE = "America/Chicago"
WORN_TEMP_C = 28
MIN_WORN_FRAC = 0.75


#flags valid beats and makes annotated columns that help in determining which rows are good for clean pairs and which are not
def clean_bbi(df):
    """Flag valid beats and clean beat-to-beat pairs in a BBI table."""
    df = df.copy()   # don't modify the caller's table by accident

    # Time between this row and the previous row, in ms
    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df["dt_ms"] = timestamps.diff().dt.total_seconds() * 1000
    else:
        df["dt_ms"] = df["ts(ns)"].diff() / 1e6

    # True neighboring beat: the gap matches this IBI (allow 20% slack)
    df["consecutive"] = (df["dt_ms"] - df["bbiVal"]).abs() < 0.2 * df["bbiVal"]

    # Rule 1: physiologically possible (30–200 bpm)
    MIN_BPM, MAX_BPM = 30, 200
    df["in_range"] = df["bbiVal"].between(60_000 / MAX_BPM, 60_000 / MIN_BPM)

    # Rule 2: no sudden jump (>20%) from a true previous beat
    change = df["bbiVal"].diff().abs() / df["bbiVal"].shift()
    df["no_jump"] = ~(df["consecutive"] & (change > 0.2))

    # Valid beat = passes both rules
    df["valid"] = df["in_range"] & df["no_jump"]

    # Clean pair = this beat and the previous one are valid and back-to-back (for RMSSD)
    df["prev_valid"] = df["valid"].shift(fill_value=False)
    df["clean_pair"] = df["valid"] & df["prev_valid"] & df["consecutive"]
    df["delta_bbi"] = df["bbiVal"].diff()

    return df


# make 1 function for resampling into hourly chunks
def to_hourly(df, col, name):
    """Average one column per hour, plus how many samples back each hour.
    Returns a small table with two columns: <name> and n_<name>."""
    by_hour = df.set_index("timestamp")[col].resample("1h")
    return pd.DataFrame({
        name: by_hour.mean(),          # hourly average
        f"n_{name}": by_hour.size(),   # samples in that hour (for trusting the value)
    })


#gets the heart rate and rmmsd(hrv) and puts it in a per hr dataframe
def hourly_hr_rmssd(bbi):
    """Cleaned BBI table → one row per hour with hr, rmssd, n_pairs."""
    # HR: average valid IBI per hour, converted to bpm
    valid_beats = bbi[bbi["valid"]]
    hr = 60000 / valid_beats.set_index("timestamp")["bbiVal"].resample("1h").mean()

    # RMSSD: square root of the mean squared difference, clean pairs only
    pairs = bbi[bbi["clean_pair"]]
    sq = pairs.set_index("timestamp")["delta_bbi"] ** 2
    rmssd = np.sqrt(sq.resample("1h").mean())
    n_pairs = sq.resample("1h").size()

    # Combine into one hourly table, keep hours that have heart data
    hourly = pd.DataFrame({"hr": hr, "rmssd": rmssd, "n_pairs": n_pairs})
    return hourly.dropna(subset=["hr"])


def hourly_steps(act):
    """Minute-level activity table → Series of total steps per hour, indexed by timestamp."""
    required = {"date", "minute_of_day", "steps"}
    missing = required - set(act.columns)
    if missing:
        raise ValueError(f"Activity table is missing columns: {', '.join(sorted(missing))}")
    if act.empty:
        return pd.Series(
            index=pd.DatetimeIndex([], tz=TIMEZONE, name="timestamp"),
            dtype="float64",
            name="steps",
        )

    date_values = pd.to_numeric(act["date"], errors="coerce").astype("Int64")
    dates = pd.to_datetime(
        date_values.astype("string"),
        format="%Y%m%d",
        errors="coerce",
    )
    minutes = pd.to_numeric(act["minute_of_day"], errors="coerce")
    steps = pd.to_numeric(act["steps"], errors="coerce")
    valid = dates.notna() & minutes.notna()
    timestamps = dates[valid] + pd.to_timedelta(minutes[valid], unit="m")
    timestamps = timestamps.dt.tz_localize(TIMEZONE).dt.floor("h")
    totals = steps[valid].groupby(timestamps).sum(min_count=1).sort_index()
    totals.index.name = "timestamp"
    totals.name = "steps"
    return totals


import numpy as np

def label_minutes_with_beats(temp, beats):
    """Mark each temperature reading: did its minute have clean beat pairs?"""
    temp = temp.copy()
    temp["minute"] = temp["timestamp"].dt.floor("min")
    good_minutes = set(beats.loc[beats["clean_pair"], "timestamp"].dt.floor("min"))
    temp["has_beats"] = temp["minute"].isin(good_minutes)
    return temp


def find_wear_cutoff(temp, temp_col, default=WORN_TEMP_C, min_off=60, min_score=0.8):
    """Pick the temperature that best separates beat minutes from no-beat minutes."""
    on = temp.loc[temp["has_beats"], temp_col].dropna()
    off = temp.loc[~temp["has_beats"], temp_col].dropna()

    if len(off) < min_off:                      # too few no-beat readings to learn from
        return default, None

    best_cutoff, best_score = default, 0
    for cutoff in np.unique(temp[temp_col].dropna().round(1)):
        score = ((on > cutoff).mean() + (off <= cutoff).mean()) / 2
        if score > best_score:
            best_cutoff, best_score = cutoff, score

    if best_score < min_score:                  # groups don't separate well
        return default, best_score
    return round(best_cutoff, 1), best_score


#use skin temperature on wrist as a filter

def add_temp_and_wear(hourly, temp, temp_col, cutoff=WORN_TEMP_C, min_worn=MIN_WORN_FRAC):
    """Keep hours the band was worn, and add hourly skin temperature (worn readings only)."""
    temp = temp.copy()
    temp["worn"] = temp[temp_col] > cutoff
    worn_frac = temp.set_index("timestamp")["worn"].resample("1h").mean()

    hourly = hourly.copy()
    hourly["worn_frac"] = worn_frac.reindex(hourly.index)
    hourly["worn"] = hourly["worn_frac"].fillna(0) >= min_worn

    # Temperature feature: hourly mean of worn readings only (actual degrees C)
    hourly = hourly.join(to_hourly(temp[temp["worn"]], temp_col, "temp"))
    off = ~hourly["worn"]
    hourly.loc[off, [c for c in ("hr", "rmssd", "temp") if c in hourly.columns]] = float("nan")
    return hourly
