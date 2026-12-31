"""Tests on synthetic data only (make_df/make_synthetic.py). Run: python -m pytest"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent

from make_df.make_synthetic import PEOPLE, make
from make_df.get_hourly_metrics import add_temp_and_wear
from mapper.circadian import add_body_clock, add_hr_excess, fit_all, phi_to_clock
from mapper.fatigue import add_fatigue_risk, fatigue_risk, sleep_only_flag
from mapper.mapper import (
    add_body_clock as add_mapper_body_clock,
    clean_and_scale,
    fit_cosinor,
    node_colors,
)
from mapper.planner import person_profile, plan, read_ics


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


def test_mapper_cosinor_adds_prediction_and_body_clock():
    hourly = make(seed=1)
    person = hourly.loc[hourly["person"] == "P1"]
    fit = fit_cosinor(person)
    mapped = add_mapper_body_clock(person, fit)

    assert 0 <= fit["c"] < 24
    assert mapped["hr_pred"].notna().any()
    assert np.allclose(
        mapped["hr_excess"],
        mapped["hr"] - mapped["hr_pred"],
        equal_nan=True,
    )
    assert mapped["body_clock"].between(0, 24, inclusive="left").all()


def test_clean_and_scale_excludes_sleep_and_returns_per_person_z_scores():
    hourly = make(seed=1)
    complete = hourly[["person", "hr", "rmssd", "temp", "steps", "hours_awake"]].notna().all(axis=1)
    sleep_row = hourly.index[complete][0]
    hourly.loc[sleep_row, "asleep"] = True
    sleep_person = hourly.loc[sleep_row, "person"]
    sleep_timestamp = hourly.loc[sleep_row, "timestamp"]
    mapper_df = clean_and_scale(hourly)
    z_features = ["z_hr", "z_ln_rmssd", "z_temp"]

    assert not mapper_df["asleep"].astype(bool).any()
    assert not (
        (mapper_df["person"] == sleep_person)
        & (mapper_df["timestamp"] == sleep_timestamp)
    ).any()
    assert mapper_df[z_features].notna().all().all()
    assert mapper_df.groupby("person")[z_features].mean().abs().to_numpy().max() < 1e-10


def test_synthetic_mapper_features_follow_actual_directional_patterns():
    hourly = make(seed=1)
    with_clock = pd.concat(
        [
            add_mapper_body_clock(rows, fit_cosinor(rows))
            for _, rows in hourly.groupby("person")
        ],
        ignore_index=True,
    )
    mapper_df = clean_and_scale(with_clock)
    z_features = ["z_hr", "z_ln_rmssd", "z_temp"]
    phase = mapper_df.assign(
        phase=(mapper_df["body_clock"] // 6).astype(int)
    ).groupby("phase")[z_features].mean()

    assert mapper_df["person"].nunique() == 8
    assert mapper_df[z_features].corr().loc["z_hr", "z_ln_rmssd"] < -0.6
    assert phase.loc[1, "z_hr"] > phase.loc[0, "z_hr"]
    assert phase.loc[1, "z_hr"] > phase.loc[3, "z_hr"]
    assert phase.loc[1, "z_ln_rmssd"] < phase.loc[3, "z_ln_rmssd"]
    assert phase.loc[1, "z_temp"] < phase.loc[3, "z_temp"]

    for feature, minimum in [("z_hr", 0.45), ("z_ln_rmssd", 0.3), ("z_temp", 0.25)]:
        pairs = []
        for _, rows in mapper_df.groupby("person"):
            rows = rows.sort_values("timestamp")
            previous = rows[feature].shift()
            adjacent = rows["timestamp"].diff().eq(pd.Timedelta(hours=1))
            pairs.extend(
                zip(rows.loc[adjacent, feature], previous.loc[adjacent])
            )
        current, previous = zip(*pairs)
        assert pd.Series(current).corr(pd.Series(previous)) > minimum


def test_node_colors_provide_the_four_requested_colorings():
    mapper_df = clean_and_scale(make(seed=1))
    colors, names = node_colors(mapper_df)

    assert colors.shape == (len(mapper_df), 4)
    assert names == ["log1p(steps)", "hours awake", "sleep pressure S", "person"]
    assert np.allclose(colors[:, 0], np.log1p(mapper_df["steps"]))


def test_website_export_full_and_public(table, tmp_path):
    from application.export_web import build_web_data, write_site
    from mapper.mapper import run_mapper
    hourly, fits = table
    prepared = clean_and_scale(hourly.copy())
    graph = run_mapper(prepared, path=tmp_path / "mapper.html")
    full = build_web_data(hourly, fits, prepared, graph)
    public = build_web_data(hourly, fits, prepared, graph, public=True, sample=True)

    assert len(full["nodes"]) == len(graph["nodes"])               # the real Mapper nodes, all of them
    assert all(set(n["z"]) == set(full["mapper"]["features"]) for n in full["nodes"])
    assert sum(len(p["hours"]) for p in full["people"].values()) == len(hourly)
    assert sum(len(p["hours"]) for p in public["people"].values()) == 0   # nothing hour-by-hour goes public
    assert public["public"] and public["sample"]
    page = write_site(public, tmp_path / "site")
    assert (page.parent / "data.js").exists() and page.exists()


def test_wear_check_from_skin_temperature():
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


def test_clean_and_scale_can_include_sleep_when_requested():
    hourly = make(seed=1)
    complete = hourly[["person", "hr", "rmssd", "temp", "steps", "hours_awake"]].notna().all(axis=1)
    sleep_row = hourly.index[complete][0]
    hourly.loc[sleep_row, "asleep"] = True
    waking = clean_and_scale(hourly)
    all_hours = clean_and_scale(hourly, include_sleep=True)

    assert len(all_hours) > len(waking)
    assert all_hours.loc[all_hours["person"] == hourly.loc[sleep_row, "person"], "asleep"].any()
