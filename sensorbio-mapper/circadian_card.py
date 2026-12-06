"""Circadian card: one figure per person.

Top:    their fitted HR rhythm (steps = 0) over clock time, real hourly HR as dots,
        and the HR low marked — "your heart rate bottoms out around 5:05 AM".
Bottom: one day of fatigue risk = sleep pressure + body clock, with the 1.0 line.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from circadian import hr_model, phi_to_clock
from fatigue import RISK_THRESHOLD

TIMEZONE = "America/Chicago"
TWILIGHT = plt.get_cmap("twilight")


def _hour_ticks(axis):
    axis.set_xlim(0, 24)
    axis.set_xticks(range(0, 25, 3))
    axis.set_xticklabels(["12a", "3a", "6a", "9a", "12p", "3p", "6p", "9p", "12a"])


def draw_card(person, rows, fit, day=None):
    """Return a matplotlib figure for one person. rows = their hourly table."""
    phi = float(fit["phi"])
    rows = rows.copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    rows["date"] = rows["timestamp"].dt.date
    # Default: the day with the most waking hours (the last day is often cut short)
    day = day or rows.dropna(subset=["fatigue_risk"])["date"].value_counts().idxmax()
    today = rows[rows["date"] == day].sort_values("hour")

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 6.5), height_ratios=[3, 2], sharex=True
    )

    # --- Top: HR rhythm -------------------------------------------------------
    t = np.linspace(0, 24, 241)
    curve = hr_model((t, 0), fit["baseline"], fit["amp"], phi, fit["d"])
    top.plot(t, curve, color="#534AB7", lw=2, label="your fitted rhythm (at rest)")

    asleep = rows["asleep"].astype(str).str.lower().isin(["true", "1"])
    hr_ok = rows["hr"].notna()
    for mask, color, label in [(~asleep & hr_ok, "#888780", "awake hours (all days)"),
                               (asleep & hr_ok, "#B5D4F4", "asleep hours")]:
        top.scatter(rows.loc[mask, "hour"] + 0.5, rows.loc[mask, "hr"],
                    s=12, color=color, alpha=0.6, label=label, zorder=2)

    low_hr = fit["baseline"] - fit["amp"]
    top.axvline(phi, color="#2f1436", ls="--", lw=1)
    top.scatter([phi], [low_hr], marker="v", s=120, color="#2f1436", zorder=3)
    top.annotate(f"HR low ≈ {phi_to_clock(phi)}", (phi, low_hr),
                 xytext=(8, -18), textcoords="offset points", fontsize=10)
    top.set_ylabel("heart rate (bpm)")
    top.set_title(f"{person}: your heart rate bottoms out around {phi_to_clock(phi)}",
                  loc="left", fontsize=12)
    top.legend(loc="upper left", fontsize=8, frameon=False)

    # Twilight strip under the curve: color = body clock at each clock hour
    body_clock = (t - phi) % 24
    y0 = top.get_ylim()[0]
    top.scatter(t, np.full_like(t, y0), c=body_clock, cmap=TWILIGHT,
                vmin=0, vmax=24, marker="s", s=18, clip_on=False, zorder=1)

    # --- Bottom: one day of fatigue risk -------------------------------------
    # Reindex to all 24 hours so asleep hours become gaps instead of joined lines
    day_table = today.set_index("hour").reindex(range(24))
    x = np.arange(24) + 0.5
    push = day_table["circadian_push"].to_numpy(dtype=float)
    bottom.fill_between(x, 0, push, where=push > 0, color="#a03a4c", alpha=0.35,
                        step="mid", label="body clock pushing toward sleep")
    bottom.fill_between(x, 0, push, where=push < 0, color="#6d8fc5", alpha=0.35,
                        step="mid", label="body clock keeping you up")
    bottom.plot(x, day_table["sleep_pressure"], color="#888780", lw=1.5,
                label="sleep pressure (hours awake)")
    bottom.plot(x, day_table["fatigue_risk"], "o-", color="#2C2C2A", ms=3, lw=1.5,
                label="fatigue risk = sum")
    flagged = day_table["fatigue_risk"] > RISK_THRESHOLD
    bottom.scatter(x[flagged], day_table.loc[flagged, "fatigue_risk"],
                   color="#E24B4A", s=30, zorder=3)
    bottom.axhline(RISK_THRESHOLD, color="#E24B4A", ls="--", lw=1)
    bottom.axhline(0, color="#B4B2A9", lw=0.5)
    bottom.set_ylabel("fatigue risk")
    bottom.set_title(f"{day}: sleep pressure + body clock (red dots = flagged, "
                     "gaps = asleep)", loc="left", fontsize=10)
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4,
                  fontsize=8, frameon=False)
    _hour_ticks(bottom)
    bottom.set_xlabel("clock time")

    figure.tight_layout()
    return figure


def save_cards(hourly, fits, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for person, rows in hourly.groupby("person"):
        if person not in fits.index:
            continue
        figure = draw_card(person, rows, fits.loc[person].astype(float))
        path = output_dir / f"{person}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        print(f"Saved {path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Draw a circadian card per person.")
    parser.add_argument("input_csv", nargs="?", default=str(root / "hourly_with_risk.csv"))
    parser.add_argument("--fits", default=str(root / "circadian_fits.csv"))
    parser.add_argument("--output-dir", default=str(root / "sensorbio-mapper" / "cards"))
    args = parser.parse_args()

    save_cards(pd.read_csv(args.input_csv),
               pd.read_csv(args.fits, index_col="person"),
               args.output_dir)
