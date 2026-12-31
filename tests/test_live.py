"""Live mode against a fake Sensor Bio API (same response shapes as the real one)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sensorbio-mapper"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("httpx")
from fake_sensorbio_api import make_transport  # noqa: E402
import live  # noqa: E402
from sensorbio_api import SensorBioClient  # noqa: E402


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    from circadian import add_body_clock, add_hr_excess, fit_all
    from app.export_web import build_web_data
    from fatigue import add_fatigue_risk
    from make_synthetic import make
    from mapper import clean_and_scale, run_mapper
    hourly = make(seed=2)
    fits = fit_all(hourly)
    hourly = add_fatigue_risk(add_hr_excess(add_body_clock(hourly, fits), fits))
    prepared = clean_and_scale(hourly.copy())
    graph = run_mapper(prepared, path=tmp_path_factory.mktemp("m") / "mapper.html")
    return build_web_data(hourly, fits, prepared, graph, public=True, sample=True)


def snap_at(local_time, web):
    now = pd.Timestamp(local_time, tz="America/Chicago").tz_convert("UTC")
    client = SensorBioClient("FAKE", transport=make_transport(now, phi=5.0), sleep=lambda s: None)
    member = live.find_member(client.users(), "test wearer")
    rows = live.hourly_rows(*live.fetch(client, member["id"], now), now)
    return live.snapshot(rows, web, now)


def test_live_fits_the_wearers_own_low_point(web):
    snap = snap_at("2026-12-06 14:20", web)
    assert snap["fit_source"] == "fit"
    assert abs(snap["phi"] - 5.0) < 0.75                 # fake wearer's true low point is 5 AM
    assert snap["now"]["region"] == "plateau" and snap["now"]["level"] == "low"
    assert snap["now"]["node"] in {n["id"] for n in web["nodes"]}


def test_live_flags_probable_sleep_before_the_api_reports_it(web):
    snap = snap_at("2026-12-07 04:10", web)              # asleep, but the session hasn't ended yet
    assert snap["now"]["probably_asleep"] is True


def test_live_just_woke_up(web):
    now = snap_at("2026-12-07 11:05", web)["now"]
    assert now["probably_asleep"] is False and now["hours_awake"] < 2
