"""Live: put the band's newest hour on the map.

Every few minutes:
  1. fetch the wearer's last 3 days from the Sensor Bio API (heart rate + HRV
     every 5-10 min, hourly steps, sleep sessions)
  2. build hourly rows the same way as the pipeline (hours awake, sleep, asleep)
  3. fit THEIR circadian rhythm -> their low point (phi) and body clock
  4. place the newest awake hour on the map: nodes at a similar body clock,
     then the closest match on the z-scores the API can give (the API has no
     skin temperature, so temp is left out of the match)
  5. write live.json next to the website; the page picks it up within a minute

Needs SENSORBIO_API_KEY (environment or .env at the repo root): the organization
API key from the Sensor Bio dashboard (Developers). Never printed or written.

  python -m application.live --participant you@utexas.edu            # every 2 min
  python -m application.live --participant "Tarun" --once
  python -m application.live --participant <user id from the dashboard>
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from mapper.circadian import fit_circadian, phi_to_clock
from mapper.fatigue import RISK_THRESHOLD, effective_awake, fatigue_risk
from .sensorbio_api import (
    SensorBioClient,
    fill_missing_hours,
    local_dates,
    parse_biometrics,
    parse_sleep,
    parse_step_details,
    parse_users,
    to_ms,
)

TIMEZONE = "America/Chicago"
ROOT = Path(__file__).resolve().parent.parent
LOOKBACK_HOURS = 72
MIN_SESSION_HOURS = 1.0          # same rules as make_df/loader.py
SLEEP_WINDOW_HOURS = 18
MIN_FIT_HOURS = 24               # below this, use the group's typical low point
LIVE_FEATURES = ["hr", "rmssd", "steps", "hours_awake", "sleep_hours"]   # no temp from the API


# ---------- settings ------------------------------------------------------------
def api_key():
    key = os.environ.get("SENSORBIO_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("SENSORBIO_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("Set SENSORBIO_API_KEY (environment or .env at the repo root).")
    return key


def find_member(members, query):
    """Match by id, email or name (case-insensitive); with no query, the only member."""
    members = parse_users(members)
    q = (query or "").strip().casefold()
    if not q:
        if len(members) == 1:
            return members[0]
        raise SystemExit(f"{len(members)} people in the organization: pass --participant (name, email or id).")
    for field in ("id", "email", "name"):
        hits = [m for m in members if m[field].strip().casefold() == q]
        if len(hits) == 1:
            return hits[0]
    hits = [m for m in members if q in m["name"].casefold()]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"No single member matches {query!r} ({len(hits)} partial matches). "
                     "Run with --list to see who is in this API key's organization.")


# ---------- API -> hourly rows ---------------------------------------------------
def fetch(client, user_id, now):
    start = now - pd.Timedelta(hours=LOOKBACK_HOURS)
    samples = parse_biometrics(client.biometrics(user_id, to_ms(start), to_ms(now)))
    steps, sleeps = [], []
    for date in local_dates(start, now, TIMEZONE):
        steps.append(fill_missing_hours(parse_step_details(client.step_details(user_id, date), TIMEZONE), date, TIMEZONE))
        sleeps.append(parse_sleep(client.sleep(user_id, date)))
    steps = pd.concat([s for s in steps if s is not None and len(s)], ignore_index=True) if any(len(s) for s in steps if s is not None) \
        else pd.DataFrame(columns=["ts", "steps"])
    sleeps = pd.concat(sleeps, ignore_index=True).drop_duplicates(["onset", "wake"]) if sleeps else pd.DataFrame(columns=["onset", "wake", "night_hrv"])
    return samples, steps, sleeps


def hourly_rows(samples, steps, sleeps, now):
    """One row per local hour: hr, rmssd, steps, asleep, hours_awake, sleep_hours."""
    end = pd.Timestamp(now).tz_convert(TIMEZONE).floor("h")
    hours = pd.date_range(end - pd.Timedelta(hours=LOOKBACK_HOURS - 1), end, freq="h")
    table = pd.DataFrame(index=hours)
    if len(samples):
        s = samples.assign(ts=samples["ts"].dt.tz_convert(TIMEZONE)).set_index("ts")
        table["hr"] = s["hr"].resample("1h").mean().reindex(hours)
        table["rmssd"] = s["rmssd"].resample("1h").mean().reindex(hours)
        table["last_reading"] = s["hr"].dropna().index.to_series().resample("1h").max().reindex(hours)
    else:
        table["hr"] = table["rmssd"] = np.nan
        table["last_reading"] = pd.NaT
    if len(steps):
        st = steps.assign(ts=pd.to_datetime(steps["ts"], utc=True).dt.tz_convert(TIMEZONE)).groupby("ts")["steps"].sum()
        table["steps"] = st.reindex(hours)
    else:
        table["steps"] = np.nan

    sl = sleeps.copy()
    if len(sl):
        sl["onset"] = pd.to_datetime(sl["onset"], utc=True).dt.tz_convert(TIMEZONE)
        sl["wake"] = pd.to_datetime(sl["wake"], utc=True).dt.tz_convert(TIMEZONE)
        sl["asleep_h"] = (sl["wake"] - sl["onset"]).dt.total_seconds() / 3600
        sl = sl.sort_values("wake")
    mid = hours + pd.Timedelta(minutes=30)
    table["asleep"] = [bool(len(sl)) and bool(((sl["onset"] <= m) & (m < sl["wake"])).any()) for m in mid]

    real = sl[sl["asleep_h"] >= MIN_SESSION_HOURS] if len(sl) else sl
    awake_h, slept_h, night_hrv = [], [], []
    for h in hours:
        before = real[real["wake"] <= h] if len(real) else real
        if not len(before):
            awake_h.append(np.nan); slept_h.append(np.nan); night_hrv.append(np.nan); continue
        last = before.iloc[-1]
        awake_h.append((h - last["wake"]).total_seconds() / 3600)
        window = sl[(sl["wake"] > last["wake"] - pd.Timedelta(hours=SLEEP_WINDOW_HOURS)) & (sl["wake"] <= last["wake"])]
        slept_h.append(float(window["asleep_h"].sum()))
        night_hrv.append(last.get("night_hrv", np.nan))
    table["hours_awake"], table["sleep_hours"], table["night_hrv"] = awake_h, slept_h, night_hrv
    table["hour"] = table.index.hour
    table["timestamp"] = table.index
    table.loc[table["asleep"], "hours_awake"] = np.nan
    return table.reset_index(drop=True)


# ---------- body clock + placement ------------------------------------------------
def body_clock_fit(rows, web):
    """Fit this person's rhythm; fall back to the group's typical low point."""
    usable = rows.dropna(subset=["hr", "steps"])
    group = {k: float(np.median([p[k] for p in web["people"].values()])) for k in ["phi", "baseline", "amp", "d"]}
    if len(usable) >= MIN_FIT_HOURS:
        try:
            fit = fit_circadian(usable)
            if fit["amp"] > 1:                           # a flat curve has no low point
                return {k: float(fit[k]) for k in ["phi", "baseline", "amp", "d"]}, "fit", int(len(usable))
        except Exception:                                  # curve_fit can fail on odd data
            pass
    return group, "group", int(len(usable))


def place(row, rows, phi, web):
    """Nodes within 1.5 h of this body clock, then closest on the live z-scores."""
    bc = (row["hour"] + 0.5 - phi) % 24
    z = {}
    for f in LIVE_FEATURES:
        col = rows[f].astype(float)
        if f == "hours_awake" or f == "sleep_hours":
            col = col[~rows["asleep"]]
        sd = col.std()
        if pd.notna(row[f]) and pd.notna(sd) and sd > 0:
            z[f] = (row[f] - col.mean()) / sd
    gap = lambda n: abs((n["body_clock"] - bc + 12) % 24 - 12)
    near = [n for n in web["nodes"] if gap(n) <= 1.5] or sorted(web["nodes"], key=gap)[:3]
    dist = lambda n: sum((z[f] - n["z"].get(f, 0)) ** 2 for f in z) if z else gap(n)
    best = min(near, key=dist)
    return bc, best, z


def snapshot(rows, web, now):
    fit, source, n_fit = body_clock_fit(rows, web)
    phi = fit["phi"]
    awake = rows[(~rows["asleep"]) & rows["hr"].notna()]
    latest = rows.iloc[-1]
    wakes = rows.dropna(subset=["hours_awake"])
    wake_hour = float(((wakes["timestamp"] - pd.to_timedelta(wakes["hours_awake"], unit="h")).dt.hour
                       + (wakes["timestamp"] - pd.to_timedelta(wakes["hours_awake"], unit="h")).dt.minute / 60).median()) \
        if len(wakes) else float(np.median([p["wake_hour"] for p in web["people"].values()]))
    sleep_hours = float(rows["sleep_hours"].dropna().median()) if rows["sleep_hours"].notna().any() \
        else float(np.median([p["sleep_hours"] for p in web["people"].values()]))
    out = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alias": "You (live)", "fit_source": source, "fit_hours": n_fit,
        "phi": round(phi, 3), "phi_label": phi_to_clock(phi),
        "baseline": round(fit["baseline"], 2), "amp": round(fit["amp"], 2), "d": round(fit["d"], 5),
        "wake_hour": round(wake_hour, 2), "wake_label": phi_to_clock(wake_hour), "sleep_hours": round(sleep_hours, 2),
        "now": None, "path": [],
    }
    reading = rows["last_reading"].dropna()
    if len(reading):
        out["reading_time"] = reading.iloc[-1].isoformat()
        out["reading_age_min"] = round((pd.Timestamp(now) - reading.iloc[-1]).total_seconds() / 60, 1)
    if bool(latest["asleep"]):
        out["now"] = {"asleep": True, "hour": int(latest["hour"]), "body_clock": round((latest["hour"] + 0.5 - phi) % 24, 2)}
    elif len(awake):
        row = awake.iloc[-1]
        bc, node, z = place(row, rows, phi, web)
        eff = effective_awake(pd.Series([row["hours_awake"]]), pd.Series([row["sleep_hours"]])).iloc[0]
        risk = float(fatigue_risk(eff, np.cos(2 * np.pi * bc / 24))) if pd.notna(eff) else None
        # The API only reports a sleep after it ends, so an old "latest awake hour"
        # usually means they've been asleep since. Flag it instead of calling it "now".
        stale = (rows["timestamp"].iloc[-1] - row["timestamp"]).total_seconds() / 3600
        # Heart rate keeps arriving during sleep, but the sleep session only shows up
        # after waking. Still + heart rate at their sleeping level = probably asleep.
        sleeping_hr = rows.loc[rows["asleep"], "hr"].mean()
        probably_asleep = bool(pd.notna(sleeping_hr) and pd.notna(row["hr"])
                               and (pd.isna(row["steps"]) or row["steps"] < 50)
                               and row["hr"] <= sleeping_hr + 3
                               and (pd.isna(row["hours_awake"]) or row["hours_awake"] > 14))
        out["now"] = {
            "asleep": False, "stale_hours": round(stale, 1), "probably_asleep": probably_asleep,
            "hour": int(row["hour"]), "timestamp": row["timestamp"].isoformat(),
            "body_clock": round(bc, 2), "hr": round(float(row["hr"]), 1),
            "rmssd": None if pd.isna(row["rmssd"]) else round(float(row["rmssd"]), 1),
            "steps": None if pd.isna(row["steps"]) else int(row["steps"]),
            "hours_awake": None if pd.isna(row["hours_awake"]) else round(float(row["hours_awake"]), 1),
            "risk": None if risk is None else round(risk, 2),
            "level": None if risk is None else ("high" if risk > RISK_THRESHOLD else "moderate" if risk > 0.5 else "low"),
            "node": node["id"], "region": node["region"], "z": {k: round(float(v), 2) for k, v in z.items()},
        }
        for _, r in awake.tail(12).iterrows():                     # recent path on the map
            b, n, _ = place(r, rows, phi, web)
            out["path"].append({"hour": int(r["hour"]), "body_clock": round(b, 2), "node": n["id"]})
    return out


def load_web(site_dir):
    text = (Path(site_dir) / "data.js").read_text()
    return json.loads(text[len("window.DATA = "):].rstrip().rstrip(";"))


def run_once(client, user_id, site_dirs):
    now = pd.Timestamp.now(tz="UTC")
    samples, steps, sleeps = fetch(client, user_id, now)
    rows = hourly_rows(samples, steps, sleeps, now)
    web = load_web(site_dirs[0])
    snap = snapshot(rows, web, now)
    for d in site_dirs:
        (Path(d) / "live.json").write_text(json.dumps(snap))
    return snap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participant", default=os.environ.get("LIVE_PARTICIPANT", ""),
                        help="Wearer's name, email or user id as in the Sensor Bio organization")
    parser.add_argument("--site", action="append", help="Website folder(s) to write live.json into (default output/web)")
    parser.add_argument("--every", type=int, default=120, help="Seconds between updates")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--list", action="store_true", help="List the organization's members and exit")
    args = parser.parse_args()
    sites = args.site or [str(ROOT / "output" / "web")]

    with SensorBioClient(api_key()) as client:
        members = client.users()
        if args.list:
            people = parse_users(members)
            print(f"This API key's organization has {len(people)} member(s):")
            for m in sorted(people, key=lambda m: m["name"].casefold()):
                user, _, domain = m["email"].partition("@")
                masked = (user[:2] + "***@" + domain) if domain else "(no email)"
                print(f"  {m['name'] or '(no name)':30} {masked:28} id ...{m['id'][-4:]}")
            if not people:
                print("  (none: is this the hackathon organization's key?)")
            raise SystemExit(0)
        q = (args.participant or "").strip()
        if not members and q and "@" not in q and " " not in q:
            # The member list can come back empty even when the key can read a user's
            # data; with a user id (shown in the dashboard) we go straight to it.
            member = {"id": q, "name": "", "email": ""}
        else:
            member = find_member(members, args.participant)
        print(f"Live wearer: id ...{member['id'][-4:]}. Writing live.json to: {', '.join(sites)}")
        while True:
            try:
                snap = run_once(client, member["id"], sites)
                now = snap.get("now") or {}
                print(f"{datetime.now():%H:%M:%S}  low point {snap['phi_label']} ({snap['fit_source']}), "
                      f"reading {snap.get('reading_age_min', '?')} min old, "
                      + ("asleep" if now.get("asleep") else f"body clock {now.get('body_clock')} h, {now.get('region')}, {now.get('level')}"))
            except Exception as err:                                # keep the loop alive through hiccups
                print(f"{datetime.now():%H:%M:%S}  update failed: {err}")
            if args.once:
                break
            time.sleep(args.every)
