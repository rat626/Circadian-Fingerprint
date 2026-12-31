"""Tests on synthetic data only (scripts/make_synthetic.py). Run: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sensorbio-mapper"))
sys.path.insert(0, str(ROOT / "scripts"))

from circadian import add_body_clock, add_hr_excess, fit_all, phi_to_clock  # noqa: E402
from fatigue import add_fatigue_risk, fatigue_risk, sleep_only_flag  # noqa: E402
from make_synthetic import PEOPLE, make  # noqa: E402
from planner import person_profile, plan, read_ics  # noqa: E402


@pytest.fixture(scope="module")
def table():
    hourly = make(seed=1)
    fits = fit_all(hourly)
    hourly = add_fatigue_risk(add_hr_excess(add_body_clock(hourly, fits), fits))
    return hourly, fits


def test_fit_recovers_each_persons_hr_low(table):
    _, fits = table
    for person, (true_phi, _, _) in PEOPLE.items():
        error = abs((fits.loc[person, "phi"] - true_phi + 12) % 24 - 12)
        assert error < 0.75, f"{person}: fitted {fits.loc[person, 'phi']:.2f}, true {true_phi}"


def test_body_clock_is_zero_at_hr_low(table):
    hourly, fits = table
    row = hourly.iloc[0]
    expected = (row["hour"] + 0.5 - fits.loc[row["person"], "phi"]) % 24
    assert row["body_clock"] == pytest.approx(expected)
    assert -1 <= hourly["clock_cos"].min() and hourly["clock_cos"].max() <= 1


def test_hr_excess_centres_near_zero(table):
    hourly, _ = table
    assert abs(hourly["hr_excess"].mean()) < 1.0


def test_early_sleeper_vs_night_owl_example():
    # Both 15 h awake at 11 pm, no sleep debt
    early = fatigue_risk(15, np.cos(2 * np.pi * 20 / 24))   # HR low 3 am -> body clock 20
    owl = fatigue_risk(15, np.cos(2 * np.pi * 15 / 24))     # HR low 8 am -> body clock 15
    assert early == pytest.approx(1.20, abs=0.01) and early > 1.0
    assert owl == pytest.approx(0.59, abs=0.01) and owl < 1.0


def test_no_risk_while_asleep(table):
    hourly, _ = table
    assert hourly.loc[hourly["asleep"], "fatigue_risk"].isna().all()
    assert not sleep_only_flag(hourly)[hourly["asleep"]].any()


def test_body_clock_changes_some_flags(table):
    hourly, _ = table
    awake = hourly[hourly["fatigue_risk"].notna()]
    assert (awake["fatigue_flag"] != sleep_only_flag(awake)).sum() > 0


def test_read_ics_handles_timezones_and_skips_all_day(tmp_path):
    ics = tmp_path / "cal.ics"
    ics.write_text(
        "BEGIN:VCALENDAR\n"
        "BEGIN:VEVENT\nSUMMARY:Local\nDTSTART;TZID=America/Chicago:20261207T090000\n"
        "DTEND;TZID=America/Chicago:20261207T100000\nEND:VEVENT\n"
        "BEGIN:VEVENT\nSUMMARY:UTC long\n  name\nDTSTART:20261207T150000Z\nEND:VEVENT\n"
        "BEGIN:VEVENT\nSUMMARY:All day\nDTSTART;VALUE=DATE:20261207\nEND:VEVENT\n"
        "END:VCALENDAR\n"
    )
    events = read_ics(ics)
    assert list(events["summary"]) == ["Local", "UTC long name"]
    assert events.loc[1, "start"].hour == 9                     # 15:00Z = 9 am Chicago
    assert (events.loc[1, "end"] - events.loc[1, "start"]).total_seconds() == 3600


def test_same_event_different_advice(table):
    hourly, fits = table
    events = read_ics(ROOT / "examples" / "sample_calendar.ics")
    exam = events["summary"] == "Organic chem exam"
    early = plan(events, person_profile(hourly[hourly.person == "P1"], fits.loc["P1"]))
    owl = plan(events, person_profile(hourly[hourly.person == "P6"], fits.loc["P6"]))
    assert not early.loc[exam, "flag"].item()      # 9 am is fine for the early bird
    assert owl.loc[exam, "flag"].item()            # ...but the night owl is normally asleep


def test_phi_to_clock():
    assert phi_to_clock(5.0833) == "5:05 AM"
    assert phi_to_clock(13.5) == "1:30 PM"
    assert phi_to_clock(0) == "12:00 AM"


def test_website_export_full_and_public(table, tmp_path):
    from app.export_web import build_web_data, write_site
    from mapper import run_mapper
    hourly, fits = table
    prepared, graph, summary = run_mapper(hourly.copy(), None, tmp_path / "mapper")
    full = build_web_data(hourly, fits, prepared, graph, summary)
    public = build_web_data(hourly, fits, prepared, graph, summary, public=True, sample=True)

    assert len(full["nodes"]) == len(graph["nodes"])               # the real Mapper nodes, all of them
    assert all(set(n["z"]) == set(full["mapper"]["features"]) for n in full["nodes"])
    assert sum(len(p["hours"]) for p in full["people"].values()) == len(hourly)
    assert sum(len(p["hours"]) for p in public["people"].values()) == 0   # nothing hour-by-hour goes public
    assert public["public"] and public["sample"]
    page = write_site(public, tmp_path / "site")
    assert (page.parent / "data.js").exists() and page.exists()


def test_wear_check_from_skin_temperature():
    from get_hourly_metrics import add_temp_and_wear
    idx = pd.date_range("2026-11-30 09:00", periods=3, freq="h", tz="America/Chicago")
    hourly = pd.DataFrame({"hr": [70.0, 72.0, 74.0], "rmssd": [50.0, 48.0, 46.0], "n_pairs": [600, 600, 600]}, index=idx)
    # hour 1: on the wrist; hour 2: off (room temperature); hour 3: half on, half off
    stamps = pd.date_range("2026-11-30 09:00", periods=180, freq="min", tz="America/Chicago")
    temps = [33.0] * 60 + [24.0] * 60 + [33.0] * 30 + [24.0] * 30
    temp = pd.DataFrame({"timestamp": stamps, "t": temps})
    out = add_temp_and_wear(hourly, temp, "t")
    assert out["worn"].tolist() == [True, False, False]
    assert out["worn_frac"].round(2).tolist() == [1.0, 0.0, 0.5]
    assert out["hr"].isna().tolist() == [False, True, True]          # off-wrist hours lose their values
    assert out["temp"].iloc[0] == pytest.approx(33.0)


def test_off_wrist_hours_never_reach_the_mapper():
    from mapper import prepare
    hourly = make(seed=1)
    fits = fit_all(hourly)
    hourly = add_body_clock(hourly, fits)
    assert (~hourly["worn"]).sum() > 0                               # the sample has some off-wrist hours
    with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
        prepared = prepare(hourly)
    assert prepared["worn"].all()
