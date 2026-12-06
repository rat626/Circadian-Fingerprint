"""A fake Sensor Bio API with the response shapes recorded in the feed package."""
import json, sys
import numpy as np, pandas as pd, httpx
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "sensorbio-mapper"))
TZ = "America/Chicago"

def make_transport(now, phi=5.0, bed=1.5, wake=9.5, seed=0):
    rng = np.random.default_rng(seed)
    start = now - pd.Timedelta(hours=80)
    ts = pd.date_range(start, now - pd.Timedelta(minutes=7), freq="10min")
    loc = ts.tz_convert(TZ); clock = loc.hour + loc.minute / 60
    asleep = ((clock - bed) % 24) < ((wake - bed) % 24)
    bpm = 66 - 9 * np.cos(2 * np.pi * (clock - phi) / 24) + np.where(asleep, -4, 4) + rng.normal(0, 3, len(ts))
    bio = [{"timestamp": int(t.timestamp() * 1000), "bpm": float(b), "hrv": float(max(0, rng.normal(45, 12)))} for t, b in zip(ts, bpm)]
    def sleeps_ending(date):
        d = pd.Timestamp(date).tz_localize(TZ)
        on, off = d + pd.Timedelta(hours=bed), d + pd.Timedelta(hours=wake)
        return [] if off > now else [{"sleep_onset": int(on.timestamp() * 1000), "wakeup_time": int(off.timestamp() * 1000), "biometrics": {"hrv": 55}}]
    def steps_for(date):
        d = pd.Timestamp(date)
        pts = []
        for h in range(24):
            wall = d + pd.Timedelta(hours=h)
            if wall.tz_localize(TZ) > now: break
            c = h + 0.5
            awake_ = ((c - bed) % 24) >= ((wake - bed) % 24)
            pts.append({"time": wall.strftime("%Y-%m-%dT%H:%M:%SZ"), "value": int(rng.gamma(2, 250)) if awake_ else 0})
        return {"metrics": [{"name": "steps", "timeseries": pts}]}
    def handler(request):
        p, q = request.url.path, dict(request.url.params)
        if p == "/v1/organizations/users":
            return httpx.Response(200, json={"users": [{"id": "user-abc-1234", "name": "Test Wearer", "email": "t@x.edu"}], "pagination": {"available_pages": 1}})
        if p == "/v1/biometrics":
            cur, lim = int(q["last-timestamp"]), int(q["limit"])
            page = [r for r in bio if r["timestamp"] > cur][:lim]
            return httpx.Response(200, json={"data": page}) if page else httpx.Response(204)
        if p == "/v1/step/details":
            return httpx.Response(200, json=steps_for(q["date"]))
        if p == "/v1/sleep":
            return httpx.Response(200, json={"data": sleeps_ending(q["date"])})
        return httpx.Response(404)
    return httpx.MockTransport(handler)
