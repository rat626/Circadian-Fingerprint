"""Two-process fatigue risk: sleep pressure (S) + body clock (C).

Borbély's two-process model: alertness depends on how long you've been awake
(Process S) AND where you are in your circadian cycle (Process C).

    S = effective_awake / 15.84          (1.0 = at Van Dongen's critical wake period)
    C = clock_cos                        (+1 at your HR low, -1 at your daytime peak)
    fatigue_risk = S + CIRCADIAN_WEIGHT * C

Two people both 15 h awake at 11 pm:
    early sleeper (HR low 3 am): body_clock 20, C = +0.50 -> risk 1.20 (flag)
    night owl     (HR low 8 am): body_clock 15, C = -0.71 -> risk 0.60 (fine)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Van Dongen et al. 2003 (Sleep 26:117-126): lapses rise once cumulative
# wakefulness passes 15.84 h; the matching sleep need is 24 - 15.84 = 8.16 h.
CRITICAL_WAKE_HOURS = 15.84
SLEEP_NEED_HOURS = 8.16

# Ours, not from a paper. Uncalibrated until we have sleepiness ratings (KSS).
CIRCADIAN_WEIGHT = 0.5
RISK_THRESHOLD = 1.0


def effective_awake(hours_awake, sleep_hours):
    """Hours awake + last night's shortfall against the 8.16 h sleep need."""
    debt = (SLEEP_NEED_HOURS - sleep_hours).clip(lower=0).fillna(0)
    return hours_awake + debt


def fatigue_risk(eff_awake, clock_cos, weight=CIRCADIAN_WEIGHT):
    """Sleep pressure + weighted circadian push. Works on numbers or Series."""
    return eff_awake / CRITICAL_WAKE_HOURS + weight * clock_cos


def add_fatigue_risk(table):
    """Add sleep_pressure, circadian_push, fatigue_risk and a flag to every
    waking hour. Asleep hours get NaN (no risk while asleep)."""
    table = table.copy()
    eff = effective_awake(table["hours_awake"], table["sleep_hours"])

    table["effective_awake"] = eff
    table["sleep_pressure"] = eff / CRITICAL_WAKE_HOURS
    table["circadian_push"] = CIRCADIAN_WEIGHT * table["clock_cos"]
    table["fatigue_risk"] = fatigue_risk(eff, table["clock_cos"])

    if "asleep" in table.columns:
        asleep = table["asleep"].astype(bool)
        cols = ["effective_awake", "sleep_pressure", "circadian_push", "fatigue_risk"]
        table.loc[asleep, cols] = np.nan

    table["fatigue_flag"] = table["fatigue_risk"] > RISK_THRESHOLD
    return table


def sleep_only_flag(table):
    """Baseline that ignores the body clock: flag once effective_awake >= 15.84 h.
    Compare against fatigue_flag to see what the circadian term changes."""
    eff = effective_awake(table["hours_awake"], table["sleep_hours"])
    flag = eff >= CRITICAL_WAKE_HOURS
    if "asleep" in table.columns:
        flag &= ~table["asleep"].astype(bool)
    return flag


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Add two-process fatigue risk.")
    parser.add_argument("input_csv", nargs="?", default=str(root / "hourly_with_clock.csv"))
    parser.add_argument("--output", default=str(root / "hourly_with_risk.csv"))
    args = parser.parse_args()

    hourly = add_fatigue_risk(pd.read_csv(args.input_csv))
    hourly["sleep_only_flag"] = sleep_only_flag(hourly)
    hourly.to_csv(args.output, index=False)

    awake = hourly[hourly["fatigue_risk"].notna()]
    changed = (awake["fatigue_flag"] != awake["sleep_only_flag"]).sum()
    print(f"Saved {len(hourly)} rows to {args.output}")
    print(f"Waking hours: {len(awake)} | flagged: {awake['fatigue_flag'].sum()} "
          f"| sleep-only flagged: {awake['sleep_only_flag'].sum()} "
          f"| changed by the body clock: {changed}")
