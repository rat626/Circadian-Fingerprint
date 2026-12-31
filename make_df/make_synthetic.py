"""Make a synthetic hourly table (same columns as loader.py's output).

Eight made-up people with different body clocks, six days each. Broad feature
relationships, missingness, and hourly smoothness match the study; no participant
rows or IDs are reused.

  python -m make_df.make_synthetic synthetic_hourly.csv
"""
import sys

import numpy as np
import pandas as pd

TIMEZONE = "America/Chicago"
# Synthetic participants span a range of HR-low and sleep times.
PEOPLE = {
    "P1": (3.0, 0.0, 8.0),
    "P2": (4.0, 1.2, 9.2),
    "P3": (5.0, 2.5, 10.5),
    "P4": (6.0, 3.8, 11.8),
    "P5": (7.0, 5.3, 13.3),
    "P6": (8.0, 4.7, 12.7),
    "P7": (9.0, 6.5, 14.5),
    "P8": (10.0, 8.2, 16.2),
}


def make(seed=0, days=6):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-30", tz=TIMEZONE)
    rows = []
    for person, (phi, bed, wake) in PEOPLE.items():
        base_hr = rng.uniform(75, 86)
        base_rmssd = rng.uniform(40, 52)
        base_temp = rng.uniform(30.5, 32.0)
        last_wake, last_sleep, was_asleep = None, None, False
        hr_noise = rmssd_noise = temp_noise = 0.0
        nightly = {}                     # one bedtime + sleep length per night, not per hour
        for hour_index in range(days * 24):
            ts = start + pd.Timedelta(hours=hour_index)
            clock = ts.hour + 0.5
            body_clock = (clock - phi) % 24
            night = (ts - pd.Timedelta(hours=wake + 6)).date()   # nights roll over mid-day
            if night not in nightly:
                sleep_len = max(4.5, (wake - bed) % 24 + rng.normal(-1.8, 0.7))
                nightly[night] = (bed + rng.normal(0, 0.5), sleep_len)
            bed_tonight, sleep_len = nightly[night]
            asleep = (clock - bed_tonight) % 24 < sleep_len
            if asleep:
                last_sleep = sleep_len
            elif was_asleep:
                last_wake = ts.floor("h")    # woke up this hour
            was_asleep = asleep
            if asleep or rng.random() < 0.4:
                steps = 0
            else:
                steps = max(0, rng.gamma(2, 430) + (2000 if rng.random() < 0.08 else 0))
            # Correlated deviations keep adjacent synthetic hours physiologically continuous.
            hr_noise = 0.7 * hr_noise + rng.normal(0, 4.5 * np.sqrt(1 - 0.7 ** 2))
            rmssd_noise = 0.35 * rmssd_noise + rng.normal(0, 8 * np.sqrt(1 - 0.35 ** 2))
            temp_noise = 0.5 * temp_noise + rng.normal(0, 1.1 * np.sqrt(1 - 0.5 ** 2))
            hr = base_hr - 9 * np.cos(2 * np.pi * (clock - phi) / 24) + 0.006 * steps + hr_noise
            rmssd = max(8, base_rmssd - (hr - base_hr) + rmssd_noise)
            temp = (
                base_temp
                + 0.6 * np.cos(2 * np.pi * (body_clock - 23) / 24)
                + (0.4 if asleep else 0)
                + temp_noise
            )
            off_wrist = (not asleep) and rng.random() < 0.22
            poor_signal = (not asleep and not off_wrist) and rng.random() < 0.205
            missing_steps = (not asleep) and rng.random() < 0.06
            hours_awake = (
                np.nan
                if asleep or last_wake is None
                else (ts - last_wake).total_seconds() / 3600
            )
            if not asleep and not pd.isna(hours_awake) and rng.random() < 0.06:
                hours_awake = np.nan
            rows.append({
                "person": person,
                "date": ts.normalize(),
                "hour": ts.hour,
                "timestamp": ts,
                "steps": np.nan if missing_steps else round(steps),
                "hr": np.nan if off_wrist or poor_signal else round(hr, 1),
                "rmssd": np.nan if off_wrist or poor_signal else round(rmssd, 1),
                "n_pairs": int(rng.integers(0, 15)) if off_wrist else int(rng.integers(25, 900)),
                "temp": np.nan if off_wrist else round(temp, 2),
                "worn": not off_wrist,
                "worn_frac": round(rng.uniform(0, 0.3), 2) if off_wrist else 1.0,
                "sleep_hours": round(last_sleep, 2) if last_sleep else np.nan,
                "night_hrv": round(rng.normal(60, 10), 1),
                "hours_awake": hours_awake,
                "asleep": bool(asleep),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "synthetic_hourly.csv"
    make().to_csv(path, index=False)
    print(f"Saved synthetic hourly table to {path}")
