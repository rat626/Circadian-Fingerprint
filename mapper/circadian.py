# cos = how close to your HR low (+1) vs. your peak (-1); sin = rising (+) or falling (-) half
# together they place every hour on a circle (the unit circle), so 23 h and 0 h are neighbours
"""Circadian fit per person (cosinor + activity, after Lee, Kim, Walch & Forger)
and body-clock features for each hour."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def hr_model(X, baseline, amp, phi, d):
    """Predicted HR = baseline - amp*cos(2π(t - phi)/24) + d*steps.
    phi = clock hour of the daily HR low; d = extra bpm per step."""
    t, steps = X
    return baseline - amp * np.cos(2 * np.pi * (t - phi) / 24) + d * steps


def fit_circadian(person_df):
    """Fit one person's HR rhythm using ALL their hours (sleep included).
    Returns baseline (bpm), amp (bpm), phi (clock hour), d (bpm/step), n_hours."""
    df = person_df.dropna(subset=["hr", "steps"])
    t = df["hour"].values + 0.5                    # mid-hour, local clock time
    steps = df["steps"].values

    guess = [df["hr"].mean(), 5, 4, 0]             # baseline, amp, low ~4 am, no step effect
    bounds = ([30, 0, 0, -0.1], [150, 40, 24, 0.1])

    params, _ = curve_fit(hr_model, (t, steps), df["hr"].values,
                          p0=guess, bounds=bounds, maxfev=10000)
    baseline, amp, phi, d = params
    return {"baseline": baseline, "amp": amp, "phi": phi, "d": d, "n_hours": len(df)}


def fit_all(table):
    """Fit every person; one row per person."""
    fits = {person: fit_circadian(group) for person, group in table.groupby("person")}
    return pd.DataFrame(fits).T


def add_body_clock(table, fit_df):
    """Add body_clock (hours since own HR low) and its circle encoding to every hour."""
    table = table.copy()
    missing_people = set(table["person"].dropna()) - set(fit_df.index)
    if missing_people:
        raise ValueError(f"No circadian fit found for: {', '.join(sorted(missing_people))}")

    phi = table["person"].map(fit_df["phi"].astype(float))
    table["body_clock"] = (table["hour"] + 0.5 - phi) % 24
    table["clock_cos"] = np.cos(2 * np.pi * table["body_clock"] / 24)  # +1 at low, −1 at peak
    table["clock_sin"] = np.sin(2 * np.pi * table["body_clock"] / 24)  # + rising, − falling
    return table


def add_hr_excess(table, fit_df):
    """hr_excess = actual HR - what this person's clock + steps predict.
    Positive = heart working harder than time of day and movement explain
    (stress, caffeine, poor sleep, getting sick...)."""
    table = table.copy()
    fits = fit_df.astype(float)
    p = {name: table["person"].map(fits[name]) for name in ["baseline", "amp", "phi", "d"]}
    t = table["hour"] + 0.5
    predicted = hr_model((t, table["steps"]), p["baseline"], p["amp"], p["phi"], p["d"])
    table["hr_predicted"] = predicted
    table["hr_excess"] = table["hr"] - predicted
    return table


def phi_to_clock(phi):
    """Clock hour (e.g. 5.08) -> '5:05 AM'."""
    minutes = int(round(float(phi) * 60)) % (24 * 60)
    h, m = divmod(minutes, 60)
    return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Fit per-person circadian rhythms and add body-clock features."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=str(root / "combined_hourly_metrics.csv"),
        help="Combined participant-hour CSV",
    )
    parser.add_argument(
        "--output",
        default=str(root / "hourly_with_clock.csv"),
        help="Path for hourly rows with body_clock, clock_cos, and clock_sin",
    )
    parser.add_argument(
        "--fits",
        default=str(root / "circadian_fits.csv"),
        help="Path for per-person fitted parameters",
    )
    args = parser.parse_args()

    hourly = pd.read_csv(args.input_csv)
    fit_df = fit_all(hourly)
    hourly_with_clock = add_hr_excess(add_body_clock(hourly, fit_df), fit_df)
    hourly_with_clock.to_csv(args.output, index=False)
    fit_df.to_csv(args.fits, index_label="person")

    print(f"Saved {len(hourly_with_clock)} rows with circadian features to {args.output}")
    print(f"Saved fits for {len(fit_df)} participants to {args.fits}")
    print(fit_df.to_string())