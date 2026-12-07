import numpy as np
import pandas as pd


# used for ensuring there is data in consecutive rows for calculating HRV
def clean_bbi(df):
    """Flag valid beats and clean beat-to-beat pairs in a BBI table."""
    df = df.copy()   # don't modify the caller's table by accident

    # Time between this row and the previous row, in ms
    df["dt_ms"] = df["ts(ns)"].diff() / 1e6

    # True neighboring beat: the gap matches this IBI (allow 20% slack)
    df["consecutive"] = (df["dt_ms"] - df["bbiVal"]).abs() < 0.2 * df["bbiVal"]

    # Rule 1: physiologically possible (30–200 bpm)
    df["in_range"] = df["bbiVal"].between(300, 2000)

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

#take the imu data and put it in same hourly format
def add_activity(hourly, imu):
    """Add hourly activity (mean ENMO, in g) and its sample count to the hourly table."""
    if imu.empty:                         # e.g. no imu.csv for this person
        hourly["activity"] = np.nan
        hourly["n_activity"] = 0
        return hourly

    imu = imu.copy()

    # Total acceleration magnitude (g), ignoring wrist orientation
    imu["combinedacc"] = np.sqrt(imu["accX"]**2 + imu["accY"]**2 + imu["accZ"]**2)

    # ENMO: movement above gravity (1 g), negatives set to 0
    imu["enmo"] = (imu["combinedacc"] - 1).clip(lower=0)

    # Hourly mean ENMO + sample count, lined up by hour
    return hourly.join(to_hourly(imu, "enmo", "activity"))


# Wear detection from wrist skin temperature.
# On the wrist the band reads ~30-35 C; off the wrist it falls toward room temperature.
WORN_TEMP_C = 28.0      # a reading counts as "on the wrist" above this (sits in the histogram gap)
MIN_WORN_FRAC = 0.75    # an hour counts as worn when at least this share of its readings are


def add_temp_and_wear(hourly, temp, temp_col, cutoff=WORN_TEMP_C, min_worn=MIN_WORN_FRAC):
    """Mark which hours the band was worn, and add hourly skin temperature.

    Adds `worn_frac` (share of the hour's temperature readings above `cutoff`) and
    `worn` (worn_frac >= min_worn; False when the hour has no temperature readings).
    Off-wrist hours keep their row so they can be counted, but their hr, rmssd and
    temp are blanked, so nothing downstream (fit, fatigue, Mapper) uses them.
    """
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
