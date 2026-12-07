"""Make a fake hourly table (same columns as loader.py's output) for testing.

Six made-up people with different body clocks, six days each. No real data.

  python scripts/make_synthetic.py synthetic_hourly.csv
"""
import sys

import numpy as np
import pandas as pd

TIMEZONE = "America/Chicago"
# person: (HR low clock hour, usual bedtime, usual wake time) — early birds to night owls
PEOPLE = {
    "P1": (3.0, 22.5, 6.5),
    "P2": (4.0, 23.5, 7.5),
    "P3": (5.0, 0.5, 8.5),
    "P4": (6.0, 1.5, 9.5),
    "P5": (7.0, 2.5, 10.5),
    "P6": (8.0, 3.5, 11.5),
}


def make(seed=0, days=6):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-30", tz=TIMEZONE)
    rows = []
    for person, (phi, bed, wake) in PEOPLE.items():
        base_hr = rng.uniform(62, 75)
        last_wake, last_sleep, was_asleep = None, None, False
        nightly = {}                     # one bedtime + sleep length per night, not per hour
        for hour_index in range(days * 24):
            ts = start + pd.Timedelta(hours=hour_index)
            clock = ts.hour + 0.5
            night = (ts - pd.Timedelta(hours=wake + 6)).date()   # nights roll over mid-day
            if night not in nightly:
                nightly[night] = (bed + rng.normal(0, 0.5), (wake - bed) % 24 + rng.normal(0, 0.7))
            bed_tonight, sleep_len = nightly[night]
            asleep = (clock - bed_tonight) % 24 < sleep_len
            if asleep:
                last_sleep = sleep_len
            elif was_asleep:
                last_wake = ts.floor("h")    # woke up this hour
            was_asleep = asleep
            steps = 0 if asleep else max(0, rng.gamma(2, 250) + (2500 if rng.random() < 0.05 else 0))
            hr = base_hr - 9 * np.cos(2 * np.pi * (clock - phi) / 24) + 0.004 * steps + rng.normal(0, 3)
            rmssd = max(8, 55 + (15 if asleep else 0) - 0.15 * (hr - base_hr) * 3 + rng.normal(0, 8))
            # ~3% of awake hours the band is off the wrist (charging, shower):
            # skin temp falls to room temperature and there's no heart signal
            off_wrist = (not asleep) and rng.random() < 0.03
            rows.append({
                "person": person,
                "date": ts.normalize(),
                "hour": ts.hour,
                "timestamp": ts,
                "steps": round(steps),
                "hr": np.nan if off_wrist else round(hr, 1),
                "rmssd": np.nan if off_wrist else round(rmssd, 1),
                "n_pairs": int(rng.integers(0, 15)) if off_wrist else int(rng.integers(25, 900)),
                "temp": np.nan if off_wrist else round(33.5 + (1.0 if asleep else 0) + rng.normal(0, 0.6), 2),
                "worn": not off_wrist,
                "worn_frac": round(rng.uniform(0, 0.3), 2) if off_wrist else 1.0,
                "sleep_hours": round(last_sleep, 2) if last_sleep else np.nan,
                "night_hrv": round(rng.normal(60, 10), 1),
                "hours_awake": np.nan if asleep or last_wake is None
                else (ts - last_wake).total_seconds() / 3600,
                "asleep": bool(asleep),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "synthetic_hourly.csv"
    make().to_csv(path, index=False)
    print(f"Saved synthetic hourly table to {path}")
