"""Sensor Bio REST API: client and response parsers.

Copied from the teammate's feed package (SensorBio-Activity_Fingerprint/feed:
api_client.py and api_source.py), which was checked against the live API on
Dec 5 2026. Auth: ``Authorization: APIKey <organization key>``; the key is never
printed. Heart rate and HRV arrive every 5-10 minutes, steps as hourly totals,
sleep as sessions; there is no skin temperature endpoint.
"""
from __future__ import annotations

import time

import httpx

DEFAULT_TIMEOUT = 30.0
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_PAGES = 400


class ApiError(RuntimeError):
    def __init__(self, status: int, path: str, detail: str = ""):
        self.status = status
        self.path = path
        hint = {
            401: "the API key was rejected",
            403: "the key cannot see this user or endpoint",
            464: "the server wants HTTP/2; install httpx[http2]",
        }.get(status, "")
        message = f"Sensor Bio API {status} on {path}"
        if hint:
            message += f" ({hint})"
        if detail:
            message += f": {detail[:200]}"
        super().__init__(message)


def _make_http(api_key: str, base_url: str, transport=None) -> httpx.Client:
    kwargs = dict(
        base_url=base_url,
        headers={"Authorization": f"APIKey {api_key}", "Accept": "application/json"},
        timeout=DEFAULT_TIMEOUT,
    )
    if transport is not None:
        return httpx.Client(transport=transport, **kwargs)
    try:
        return httpx.Client(http2=True, **kwargs)
    except ImportError:  # h2 not installed; plain HTTP also works today
        return httpx.Client(**kwargs)


class SensorBioClient:
    def __init__(self, api_key: str, base_url: str = "https://api.sensorbio.com", transport=None, sleep=time.sleep):
        if not api_key:
            raise ValueError("an API key is required")
        self._http = _make_http(api_key, base_url, transport)
        self._sleep = sleep

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- low level ---------------------------------------------------------
    def get(self, path: str, params: dict | None = None):
        """GET a path and return parsed JSON, or None when there is no data."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        last_error = None
        for attempt in range(4):
            try:
                response = self._http.get(path, params=params)
            except httpx.TransportError as error:
                last_error = ApiError(0, path, type(error).__name__)
                self._sleep(2**attempt)
                continue
            if response.status_code in RETRY_STATUS:
                last_error = ApiError(response.status_code, path)
                self._sleep(2**attempt)
                continue
            if response.status_code >= 400:          # check errors first: a 464 has an empty body
                raise ApiError(response.status_code, path, _error_detail(response))
            if response.status_code == 204 or not response.content.strip():
                return None
            return response.json()
        raise last_error

    def _paged_by_timestamp(self, path: str, user_id: str, since_ms: int, until_ms: int | None, limit: int) -> list[dict]:
        rows: list[dict] = []
        cursor = int(since_ms)
        for _ in range(MAX_PAGES):
            body = self.get(path, {"user_id": user_id, "last-timestamp": cursor, "limit": limit})
            page = (body or {}).get("data") or []
            if not page:
                break
            rows.extend(page)
            newest = max(int(row.get("timestamp") or 0) for row in page)
            if newest <= cursor or (until_ms is not None and newest >= until_ms):
                break
            cursor = newest
            if len(page) < limit and not ((body.get("links") or {}).get("next")):
                break
        if until_ms is not None:
            rows = [row for row in rows if int(row.get("timestamp") or 0) <= until_ms]
        return rows

    # -- endpoints ---------------------------------------------------------
    def users(self, items_per_page: int = 100) -> list[dict]:
        """Every member of the organization the key belongs to."""
        members: list[dict] = []
        page = 1
        while page <= MAX_PAGES:
            body = self.get("/v1/organizations/users", {"page": page, "items_per_page": items_per_page}) or {}
            batch = body.get("users") or []
            members.extend(batch)
            pagination = body.get("pagination") or {}
            pages = pagination.get("available_pages") or pagination.get("availabe_pages") or 1
            if not batch or page >= int(pages):
                break
            page += 1
        return members

    def biometrics(self, user_id: str, since_ms: int, until_ms: int | None = None, limit: int = 500) -> list[dict]:
        return self._paged_by_timestamp("/v1/biometrics", user_id, since_ms, until_ms, limit)

    def activities(self, user_id: str, since_ms: int, until_ms: int | None = None, limit: int = 100) -> list[dict]:
        return self._paged_by_timestamp("/v1/activities", user_id, since_ms, until_ms, limit)

    def step_details(self, user_id: str, date: str) -> dict | None:
        """Hourly step buckets for one local date (YYYY-MM-DD)."""
        return self.get("/v1/step/details", {"user_id": user_id, "date": date, "granularity": "day"})

    def sleep(self, user_id: str, date: str) -> list[dict]:
        """Sleep sessions that ended on one local date (YYYY-MM-DD)."""
        body = self.get("/v1/sleep", {"user_id": user_id, "date": date}) or {}
        return body.get("data") or []

    def device_info(self, user_id: str) -> list[dict]:
        body = self.get("/v1/device-info", {"user_id": user_id}) or {}
        return body.get("devices") or []


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    if isinstance(body, dict):
        return str(body.get("detail") or body.get("title") or "")
    return ""


# ---- response parsers ----
import datetime as dt
import pandas as pd


def ms_to_ts(value):
    """Epoch milliseconds (or seconds, for older fields) -> UTC timestamp."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return pd.NaT
    if number <= 0:
        return pd.NaT
    if number < 1e11:  # seconds
        number *= 1000
    return pd.Timestamp(int(number), unit="ms", tz="UTC")
def to_ms(moment) -> int:
    return int(pd.Timestamp(moment).tz_convert("UTC").timestamp() * 1000)
def parse_users(members) -> list[dict]:
    """Keep the fields used to find a participant. Never written to disk."""
    out = []
    for member in members or []:
        if member.get("id"):
            out.append(
                {"id": str(member["id"]), "name": member.get("name") or "", "email": member.get("email") or ""}
            )
    return out
def parse_biometrics(rows) -> pd.DataFrame:
    """Biometric readings -> samples[ts, hr, rmssd]; zero means no value."""
    records = []
    for row in rows or []:
        ts = ms_to_ts(row.get("timestamp"))
        if pd.isna(ts):
            continue
        hr = _positive(row.get("bpm"))
        rmssd = _positive(row.get("hrv"))
        if hr is None and rmssd is None:
            continue
        records.append({"ts": ts, "hr": hr, "rmssd": rmssd})
    frame = pd.DataFrame(records, columns=["ts", "hr", "rmssd"])
    return frame.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
def parse_step_details(body, tz: str) -> pd.DataFrame:
    """Hourly step buckets -> steps[ts, steps].

    The ``time`` strings end in Z but hold the user's local wall-clock hour,
    so only the wall-clock part is used and it is read in ``tz``.
    """
    records = []
    for metric in (body or {}).get("metrics") or []:
        label = str(metric.get("name") or metric.get("type") or "").lower()
        if label != "steps":
            continue
        for point in metric.get("timeseries") or []:
            raw = point.get("time") or point.get("date")
            if not raw:
                continue
            try:
                wall = pd.Timestamp(raw).tz_localize(None)
                ts = wall.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
            except (ValueError, TypeError):
                continue
            if pd.isna(ts):
                continue
            records.append({"ts": ts.floor("h").tz_convert("UTC"), "steps": float(point.get("value") or 0)})
    return pd.DataFrame(records, columns=["ts", "steps"])
def fill_missing_hours(steps: pd.DataFrame, date: str, tz: str) -> pd.DataFrame:
    """Give every hour of a returned day a bucket; an hour the API left out is 0 steps.

    The current hour's bucket is often absent until the first steps of the
    hour sync. A day with no response at all stays empty (unknown, not zero).
    """
    if steps is None or steps.empty:
        return steps
    day = pd.Timestamp(date).tz_localize(tz)
    hours = pd.date_range(day, day + pd.Timedelta(days=1), freq="h", inclusive="left").tz_convert("UTC")
    totals = steps.groupby("ts")["steps"].sum().reindex(hours, fill_value=0.0)
    return pd.DataFrame({"ts": totals.index, "steps": totals.to_numpy()})
def parse_sleep(sessions) -> pd.DataFrame:
    """Sleep sessions -> sleeps[onset, wake, night_hrv]."""
    records = []
    for session in sessions or []:
        onset = ms_to_ts(session.get("sleep_onset") or session.get("start_timestamp"))
        wake = ms_to_ts(session.get("wakeup_time") or session.get("end_timestamp"))
        if pd.isna(onset) or pd.isna(wake) or wake <= onset:
            continue
        hrv = _positive((session.get("biometrics") or {}).get("hrv"))
        records.append({"onset": onset, "wake": wake, "night_hrv": hrv})
    return pd.DataFrame(records, columns=["onset", "wake", "night_hrv"])
def parse_last_upload(devices):
    """Newest ``last_data_uploaded_at_ts`` across a user's devices, or NaT."""
    stamps = [ms_to_ts(device.get("last_data_uploaded_at_ts")) for device in devices or []]
    stamps = [stamp for stamp in stamps if not pd.isna(stamp)]
    return max(stamps) if stamps else pd.NaT
def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
def local_dates(start, end, tz: str) -> list[str]:
    """Local calendar dates (YYYY-MM-DD) touched by [start, end]."""
    first = pd.Timestamp(start).tz_convert(tz).date()
    last = pd.Timestamp(end).tz_convert(tz).date()
    days = (last - first).days
    return [(first + dt.timedelta(days=offset)).isoformat() for offset in range(days + 1)]
