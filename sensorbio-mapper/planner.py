"""Calendar planner: check .ics events against each person's body clock.

For every event:
  1. clock time -> that person's body clock (hours since their HR low)
  2. hours awake by then (from their usual wake time) + last night's sleep debt
  3. fatigue risk = sleep pressure + body clock (see fatigue.py), max over the event
  4. if risk > 1.0, suggest the lowest-risk start time that same day

Same 9 am event, two people, different advice: that's the point.

Usage:
  python sensorbio-mapper/planner.py my_calendar.ics --person P1 --person P2
  python sensorbio-mapper/planner.py my_calendar.ics --person P1 --sleep-hours 5.5
"""
import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from circadian import phi_to_clock
from fatigue import CRITICAL_WAKE_HOURS, RISK_THRESHOLD, SLEEP_NEED_HOURS, fatigue_risk

TIMEZONE = "America/Chicago"
STEP_MIN = 15      # how finely to sample an event / candidate start times


# --- Reading .ics ------------------------------------------------------------
def _unfold(text):
    """ICS wraps long lines: a line starting with a space continues the previous one."""
    return re.sub(r"\r?\n[ \t]", "", text).splitlines()


def _parse_dt(key, value):
    """DTSTART/DTEND value -> tz-aware Chicago timestamp, or None for all-day."""
    if "VALUE=DATE" in key and "T" not in value:
        return None                                      # all-day event: skip
    tzid = re.search(r"TZID=([^;:]+)", key)
    stamp = pd.Timestamp(datetime.strptime(value.rstrip("Z"), "%Y%m%dT%H%M%S"))
    if value.endswith("Z"):
        return stamp.tz_localize("UTC").tz_convert(TIMEZONE)
    return stamp.tz_localize(tzid.group(1) if tzid else TIMEZONE).tz_convert(TIMEZONE)


def read_ics(path):
    """Events as a table: summary, start, end. Repeating rules (RRULE) are not
    expanded: only the first occurrence is read."""
    events, current = [], None
    for line in _unfold(Path(path).read_text(encoding="utf-8")):
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            if current.get("start") is not None:
                current.setdefault("end", current["start"] + timedelta(hours=1))
                events.append(current)
            current = None
        elif current is not None and ":" in line:
            key, value = line.split(":", 1)
            if key.startswith("DTSTART"):
                current["start"] = _parse_dt(key, value)
            elif key.startswith("DTEND"):
                current["end"] = _parse_dt(key, value)
            elif key.startswith("SUMMARY"):
                current["summary"] = value.replace("\\,", ",")
    table = pd.DataFrame(events, columns=["summary", "start", "end"])
    return table.dropna(subset=["start"]).sort_values("start").reset_index(drop=True)


# --- Each person's profile ---------------------------------------------------
def _circular_mean_hour(hours):
    angles = np.asarray(hours, dtype=float) * 2 * np.pi / 24
    return float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) % (2 * np.pi) * 24 / (2 * np.pi))


def person_profile(rows, fit):
    """phi from the circadian fit; usual wake time and sleep length from their data."""
    rows = rows.dropna(subset=["hours_awake"]).copy()
    stamps = pd.to_datetime(rows["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    wake = (stamps - pd.to_timedelta(rows["hours_awake"], unit="h")).dt.floor("15min").unique()
    wake_hours = [w.hour + w.minute / 60 for w in pd.DatetimeIndex(wake)]
    return {
        "phi": float(fit["phi"]),
        "wake_hour": _circular_mean_hour(wake_hours),
        "sleep_hours": float(rows["sleep_hours"].median()),
    }


def risk_at(clock_hour, profile, sleep_hours=None):
    """Fatigue risk at a clock hour (float, 0-24), assuming a usual wake time.
    NaN when this person is normally asleep then."""
    sleep = profile["sleep_hours"] if sleep_hours is None else sleep_hours
    hours_awake = (clock_hour - profile["wake_hour"]) % 24
    if hours_awake > 24 - sleep:
        return np.nan                                    # normally asleep at this time
    eff = hours_awake + max(0.0, SLEEP_NEED_HOURS - sleep)
    body_clock = (clock_hour - profile["phi"]) % 24
    return float(fatigue_risk(eff, np.cos(2 * np.pi * body_clock / 24)))


def _event_risk(start_hour, duration_h, profile, sleep_hours):
    """Highest risk at any point during the event."""
    samples = np.arange(0, duration_h + 1e-9, STEP_MIN / 60)
    values = [risk_at((start_hour + s) % 24, profile, sleep_hours) for s in samples]
    return np.nanmax(values) if not np.all(np.isnan(values)) else np.nan


def best_start(duration_h, profile, sleep_hours):
    """Lowest-risk start time while normally awake. Returns (hour, risk)."""
    candidates = []
    for offset in np.arange(0, 24, STEP_MIN / 60):
        start = (profile["wake_hour"] + offset) % 24
        risk = _event_risk(start, duration_h, profile, sleep_hours)
        if not np.isnan(risk):
            candidates.append((risk, start))
    risk, start = min(candidates)
    return start, risk


def risk_level(risk):
    """Words instead of raw numbers (risk can dip below 0 at your alert peak)."""
    if np.isnan(risk):
        return "asleep"
    if risk > RISK_THRESHOLD:
        return "high"
    return "moderate" if risk > 0.5 else "low"


def plan(events, profile, sleep_hours=None):
    """One row per event with body clock, risk and a suggestion."""
    out = []
    for event in events.itertuples(index=False):
        start_h = event.start.hour + event.start.minute / 60
        duration = max((event.end - event.start).total_seconds() / 3600, STEP_MIN / 60)
        risk = _event_risk(start_h, duration, profile, sleep_hours)
        row = {
            "event": event.summary,
            "start": event.start.strftime("%a %b %d %I:%M %p"),
            "body_clock": round((start_h - profile["phi"]) % 24, 1),
            "risk": round(risk, 2) if not np.isnan(risk) else None,
            "level": risk_level(risk),
            "flag": bool(risk > RISK_THRESHOLD) if not np.isnan(risk) else True,
            "suggestion": "",
        }
        if np.isnan(risk):
            row["suggestion"] = "you're normally asleep then"
        if row["flag"]:
            best, best_risk = best_start(duration, profile, sleep_hours)
            row["suggestion"] = (row["suggestion"] + "; " if row["suggestion"] else "") + \
                f"best window starts {phi_to_clock(best)} ({risk_level(best_risk)})"
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Check calendar events against body clocks.")
    parser.add_argument("ics")
    parser.add_argument("--person", action="append", required=True,
                        help="Person ID (repeat to compare people)")
    parser.add_argument("--hourly", default=str(root / "hourly_with_risk.csv"))
    parser.add_argument("--fits", default=str(root / "circadian_fits.csv"))
    parser.add_argument("--sleep-hours", type=float, default=None,
                        help="Last night's sleep; default = the person's usual")
    args = parser.parse_args()

    hourly = pd.read_csv(args.hourly)
    fits = pd.read_csv(args.fits, index_col="person")
    events = read_ics(args.ics)
    print(f"{len(events)} events read from {args.ics}\n")

    for person in args.person:
        profile = person_profile(hourly[hourly["person"] == person], fits.loc[person])
        print(f"== {person} | HR low {phi_to_clock(profile['phi'])} | usually up at "
              f"{phi_to_clock(profile['wake_hour'])} | sleeps ~{profile['sleep_hours']:.1f} h "
              f"| flag when risk > {RISK_THRESHOLD} (critical wake {CRITICAL_WAKE_HOURS} h)")
        result = plan(events, profile, args.sleep_hours)
        print(result.to_string(index=False), "\n")
        result.to_csv(root / f"plan_{person}.csv", index=False)
