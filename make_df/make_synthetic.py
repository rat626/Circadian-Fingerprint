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
HR_LOW_TIMES = (3.5, 4.3, 4.5, 5.4, 5.7, 6.2, 6.5, 10.0)
PEOPLE = {
    f"P{index + 1}": (low, (low - 3.5) % 24, (low + 4) % 24)
    for index, low in enumerate(HR_LOW_TIMES)
}


def make(seed=0, days=6):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-30", tz=TIMEZONE)
    rows = []
    for person, (phi, bed, wake) in PEOPLE.items():
        base_hr = rng.uniform(68, 90)
        amplitude = rng.uniform(6, 12)
        base_rmssd = rng.uniform(28, 70)
        base_temp = rng.uniform(30.4, 31.6)
        night_hrv_base = rng.uniform(25, 90)
        last_wake, last_sleep, was_asleep = None, None, False
        last_night_hrv = None
        hr_noise = rmssd_log_noise = temp_noise = 0.0
        nightly = {}                     # One jittered bed time and night metrics per night.
        for hour_index in range(days * 24):
            ts = start + pd.Timedelta(hours=hour_index)
            clock = ts.hour + 0.5
            night = (ts - pd.Timedelta(hours=wake + 6)).date()   # nights roll over mid-day
            if night not in nightly:
                sleep_len = float(np.clip(rng.normal(6.4, 1.6), 2.5, 10.0))
                night_hrv = night_hrv_base * np.exp(rng.normal(0, 0.15))
                nightly[night] = (bed + rng.normal(0, 0.5), sleep_len, night_hrv)
            bed_tonight, sleep_len, night_hrv = nightly[night]
            asleep = (clock - bed_tonight) % 24 < (wake - bed) % 24
            if asleep:
                last_sleep = sleep_len
                last_night_hrv = night_hrv
            elif was_asleep:
                last_wake = ts.floor("h")    # woke up this hour
            was_asleep = asleep
            if asleep or rng.random() < 0.25:
                steps = 0
            else:
                steps = rng.gamma(1.2, 600)
                if rng.random() < 0.08:
                    steps += 2500
            # Correlated deviations keep adjacent synthetic hours physiologically continuous.
            hr_noise = 0.7 * hr_noise + rng.normal(0, 4.5 * np.sqrt(1 - 0.7 ** 2))
            rmssd_log_noise = (
                0.35 * rmssd_log_noise
                + rng.normal(0, 0.2 * np.sqrt(1 - 0.35 ** 2))
            )
            temp_noise = 0.5 * temp_noise + rng.normal(0, 0.7 * np.sqrt(1 - 0.5 ** 2))
            hr = (
                base_hr
                - amplitude * np.cos(2 * np.pi * (clock - phi) / 24)
                + 0.006 * steps
                + hr_noise
                - (5 if asleep else 0)
            )
            rmssd = base_rmssd * np.exp(-0.02 * (hr - base_hr) + rmssd_log_noise)
            temp = base_temp + (3.0 if asleep else 0) + temp_noise
            off_wrist = rng.random() < 0.12
            poor_signal_chance = 0.12 + 0.65 * min(1, steps / 2500)
            poor_signal = (
                not asleep and not off_wrist and rng.random() < poor_signal_chance
            )
            missing_steps = (not asleep) and rng.random() < 0.06
            hours_awake = (
                np.nan
                if last_wake is None
                else (ts - last_wake).total_seconds() / 3600
            )
            if off_wrist or poor_signal:
                n_pairs = int(rng.integers(0, 20))
            elif asleep:
                n_pairs = int(rng.integers(900, 2201))
            else:
                n_pairs = int(rng.integers(20, 400))
            rows.append({
                "person": person,
                "date": ts.normalize(),
                "hour": ts.hour,
                "timestamp": ts,
                "steps": np.nan if missing_steps else round(steps),
                "hr": np.nan if off_wrist or poor_signal else round(hr, 1),
                "rmssd": np.nan if off_wrist or poor_signal else round(rmssd, 1),
                "n_pairs": n_pairs,
                "temp": np.nan if off_wrist else round(temp, 2),
                "worn": not off_wrist,
                "worn_frac": round(rng.uniform(0, 0.3), 2) if off_wrist else 1.0,
                "sleep_hours": round(last_sleep, 2) if last_sleep is not None else np.nan,
                "night_hrv": round(last_night_hrv, 1) if last_night_hrv is not None else np.nan,
                "hours_awake": hours_awake,
                "asleep": bool(asleep),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "synthetic_hourly.csv"
    make().to_csv(path, index=False)
    print(f"Saved synthetic hourly table to {path}")
