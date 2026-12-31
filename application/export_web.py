"""Turn pipeline results into output/web/data.js for the website (application/web/index.html).

What the page needs:
  nodes   - Mapper nodes with a ring layout, region label, twilight color, averages,
            and how many hours each person has in each node
  links   - Mapper edges
  regions - named parts of the day, placed where their nodes sit
  people  - each person's circadian fit, usual wake/sleep, and every hour
            (HR, asleep, body clock, fatigue risk, which node it landed in)

data.js holds participant data (aliased). It lives in output/, which is git-ignored.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

from make_df.get_hourly_metrics import MIN_WORN_FRAC, WORN_TEMP_C
from mapper.circadian import phi_to_clock
from mapper.fatigue import CIRCADIAN_WEIGHT, CRITICAL_WAKE_HOURS, RISK_THRESHOLD, SLEEP_NEED_HOURS
from mapper.mapper import EPS, FEATURES, MIN_SAMPLES, N_CUBES, PERC_OVERLAP
from mapper.planner import person_profile

TIMEZONE = "America/Chicago"
TWILIGHT = matplotlib.colormaps["twilight"]
WEB_SOURCE = Path(__file__).resolve().parent / "web" / "index.html"

# Website regions use body-clock time; high-step nodes form the workout branch.
REGIONS = [
    {"key": "workout", "name": "Workout branch",
     "desc": "Working out: lots of steps, heart rate up, recovery (HRV) down."},
    {"key": "ramp", "name": "Post-wake ramp", "range": (0, 7),
     "desc": "Just woke up. Your heart is working harder than your body clock expects while you get going."},
    {"key": "plateau", "name": "Midday plateau", "range": (7, 13),
     "desc": "Your steadiest stretch: heart rate at or below what your body clock expects, and the lowest tiredness of the day."},
    {"key": "winddown", "name": "Afternoon wind-down", "range": (13, 18),
     "desc": "You've been up a while and you're moving less. Tiredness starts building."},
    {"key": "late", "name": "Late night", "range": (18, 24),
     "desc": "Long day plus your body clock heading for sleep: the most tiring hours."},
]
WORKOUT_STEPS = 1000


def _hex(rgba):
    return "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in rgba[:3]))


def _circ_diff(a, b):
    """Smallest gap between two clock-like hours (0-24)."""
    return np.abs((np.asarray(a) - b + 12) % 24 - 12)


def _circular_mean_hours(hours):
    """Find a mean clock hour without averaging across the 24-to-0 boundary."""
    angles = np.asarray(hours, dtype=float) * (2 * np.pi / 24)
    mean_angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    return float((mean_angle % (2 * np.pi)) * 24 / (2 * np.pi))


def region_for(node):
    if node["steps"] >= WORKOUT_STEPS:
        return "workout"
    for region in REGIONS[1:]:
        low, high = region["range"]
        if low <= node["body_clock"] < high:
            return region["key"]
    return "late"


def ring_layout(graph, node_summary):
    """Start every node on a circle at its body-clock angle (HR low at the top,
    clockwise), then let a short spring layout pull connected nodes together.
    Branches stick out from the ring instead of being hidden."""
    network = nx.Graph()
    network.add_nodes_from(graph["nodes"])
    for source, targets in graph["links"].items():
        network.add_edges_from((source, t) for t in targets)

    clock = node_summary.set_index("node")["body_clock"]
    start = {}
    for node in network.nodes:
        angle = 2 * np.pi * clock[node] / 24
        start[node] = np.array([np.sin(angle), np.cos(angle)])
    pos = nx.spring_layout(network, pos=start, k=0.18, iterations=25, seed=0)

    # Keep the ring readable: blend 60% ring position, 40% spring position
    return {n: 0.6 * start[n] + 0.4 * pos[n] for n in network.nodes}


def _node_summary(prepared, graph):
    """Summarize node members for the website's ring and node details."""
    labels = {
        "hr": "HR",
        "ln_rmssd": "RMSSD (beat-to-beat variability)",
        "temp": "temp",
    }
    records = []
    for node, members in graph["nodes"].items():
        rows = prepared.iloc[members]
        z_means = {
            feature: rows[f"z_{feature}"].mean()
            for feature in FEATURES
        }
        strongest = sorted(FEATURES, key=lambda feature: abs(z_means[feature]),
                           reverse=True)[:2]
        state = ", ".join(
            f"{'high' if z_means[feature] >= 0 else 'low'} {labels[feature]}"
            for feature in strongest
        )
        record = {
            "node": node,
            "body_clock": _circular_mean_hours(rows["body_clock"]),
            "n_hours": len(rows),
            "n_people": rows["person"].nunique(),
            "state": state,
        }
        for column in [
            "hr", "rmssd", "steps", "temp", "hours_awake", "sleep_hours",
            "hr_excess", "fatigue_risk",
        ]:
            if column in rows:
                record[column] = rows[column].mean()
        records.append(record)

    columns = [
        "num", "node", "body_clock", "n_hours", "n_people", "state",
        "hr", "rmssd", "steps", "temp", "hours_awake", "sleep_hours",
        "hr_excess", "fatigue_risk",
    ]
    summary = pd.DataFrame(records)
    if summary.empty:
        return pd.DataFrame(columns=columns)
    summary = summary.sort_values(["body_clock", "node"]).reset_index(drop=True)
    summary.insert(0, "num", range(len(summary)))
    return summary


def assign_hours_to_nodes(prepared, graph):
    """Each prepared row can sit in 2 overlapping nodes; keep the one whose
    average body clock is closest to that hour's."""
    clock_of = {}
    for node, members in graph["nodes"].items():
        angles = prepared["body_clock"].iloc[members].to_numpy() * 2 * np.pi / 24
        mean = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
        clock_of[node] = (mean % (2 * np.pi)) * 24 / (2 * np.pi)

    best = {}
    for node, members in graph["nodes"].items():
        for i in members:
            gap = _circ_diff(prepared["body_clock"].iloc[i], clock_of[node])
            if i not in best or gap < best[i][1]:
                best[i] = (node, gap)
    return {i: node for i, (node, _) in best.items()}


def build_web_data(hourly, fits, prepared, graph, public=False, sample=False):
    """public=True drops every person's hour-by-hour rows (HR, sleep, path) and keeps
    only group averages per node plus each person's fitted rhythm and usual wake/sleep.
    sample=True marks the data as made-up participants (shown as a banner)."""
    # --- nodes -----------------------------------------------------------
    z_scored = prepared[[f"z_{feature}" for feature in FEATURES]].rename(
        columns={f"z_{feature}": feature for feature in FEATURES}
    )
    node_summary = _node_summary(prepared, graph)
    layout = ring_layout(graph, node_summary)
    hour_node = assign_hours_to_nodes(prepared, graph)
    summary = node_summary.set_index("node")
    nodes = []
    for node, members in graph["nodes"].items():
        row = summary.loc[node]
        who = prepared["person"].iloc[members].value_counts()
        record = {
            "id": node,
            "num": int(row["num"]),
            "x": round(float(layout[node][0]), 4),
            "y": round(float(layout[node][1]), 4),
            "body_clock": round(float(row["body_clock"]), 2),
            "color": _hex(TWILIGHT(row["body_clock"] / 24)),
            "n_hours": int(row["n_hours"]),
            "n_people": int(row["n_people"]),
            "state": row["state"],
            "by_person": {p: int(c) for p, c in who.items()},
            # mean z-score per feature: how this group differs from each person's own average
            "z": {f: round(float(v), 2) for f, v in z_scored.iloc[members].mean().items()},
        }
        for col in ["hr", "rmssd", "steps", "temp", "hours_awake", "sleep_hours",
                    "hr_excess", "fatigue_risk"]:
            if col in row and pd.notna(row[col]):
                record[col] = round(float(row[col]), 2)
        record["region"] = region_for(record)
        if record["region"] == "workout":          # pull inside the ring: a visible branch
            record["x"] = round(record["x"] * 0.62, 4)
            record["y"] = round(record["y"] * 0.62, 4)
        nodes.append(record)

    links = [[s, t] for s, targets in graph["links"].items() for t in targets]

    # --- region labels, placed at the middle of their nodes, pushed outward
    regions = []
    for region in REGIONS:
        mine = [n for n in nodes if n["region"] == region["key"]]
        if not mine:
            continue
        x = np.mean([n["x"] for n in mine])
        y = np.mean([n["y"] for n in mine])
        radius = max(np.hypot(x, y), 1e-6)
        # ring regions: label just outside their nodes; workout: just inside
        offset = -0.22 if region["key"] == "workout" else 0.3
        scale = (radius + offset) / radius
        clock = np.mean([n["body_clock"] for n in mine])
        # Real averages for the legend: weighted by hours in each node
        weights = np.array([n["n_hours"] for n in mine], dtype=float)
        stats = {}
        for col in ["hr", "rmssd", "steps", "hours_awake", "hr_excess", "fatigue_risk"]:
            values = np.array([n.get(col, np.nan) for n in mine], dtype=float)
            ok = ~np.isnan(values)
            if ok.any():
                stats[col] = round(float(np.average(values[ok], weights=weights[ok])), 2)
        people_here = set().union(*[n["by_person"].keys() for n in mine])
        regions.append({**region,
                        "x": round(float(x * scale), 3), "y": round(float(y * scale), 3),
                        "color": _hex(TWILIGHT(clock / 24)),
                        "n_nodes": len(mine), "n_hours": int(weights.sum()),
                        "n_people": len(people_here), "stats": stats})
    # The gap at the top of the ring is sleep (asleep hours are filtered out)
    regions.append({"key": "asleep", "name": "Asleep", "x": 0.0, "y": 1.12,
                    "color": _hex(TWILIGHT(0.0)), "n_nodes": 0,
                    "desc": "Sleep hours aren't on the map, so the ring has a gap here, at your body's low point."})

    # --- people ----------------------------------------------------------
    people = {}
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    prep_ts = pd.to_datetime(prepared["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    prepared_key = {(p, t.isoformat()): hour_node.get(i)
                    for i, (p, t) in enumerate(zip(prepared["person"], prep_ts))}

    for person, rows in hourly.groupby("person"):
        if person not in fits.index:
            continue
        fit = fits.loc[person].astype(float)
        profile = person_profile(rows, fit)
        asleep = rows["asleep"].astype(str).str.lower().isin(["true", "1"])
        hours = []
        for (_, r), is_asleep in zip(rows.sort_values("timestamp").iterrows(),
                                     asleep.loc[rows.sort_values("timestamp").index]):
            hours.append({
                "t": r["timestamp"].isoformat(),
                "date": r["timestamp"].strftime("%Y-%m-%d"),
                "hour": int(r["timestamp"].hour),
                "hr": None if pd.isna(r["hr"]) else round(float(r["hr"]), 1),
                "asleep": bool(is_asleep),
                "body_clock": round(float(r["body_clock"]), 2),
                "risk": None if pd.isna(r.get("fatigue_risk")) else round(float(r["fatigue_risk"]), 2),
                "node": prepared_key.get((person, r["timestamp"].isoformat())),
            })
        wear = None
        if "worn" in rows.columns and rows["worn"].notna().any():
            checked = rows["worn"].notna()
            worn = rows.loc[checked, "worn"].astype(bool)
            wear = {"checked": int(checked.sum()), "worn": int(worn.sum()), "off": int((~worn).sum())}
        people[person] = {
            "phi": round(float(fit["phi"]), 3),
            "phi_label": phi_to_clock(fit["phi"]),
            "baseline": round(float(fit["baseline"]), 2),
            "amp": round(float(fit["amp"]), 2),
            "d": round(float(fit["d"]), 5),
            "wake_hour": round(profile["wake_hour"], 2),
            "wake_label": phi_to_clock(profile["wake_hour"]),
            "sleep_hours": round(profile["sleep_hours"], 2),
            "wear": wear,                          # counts only, so it's safe in the public build
            "hours": [] if public else hours,
        }

    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "mapper": {"features": list(FEATURES), "n_cubes": N_CUBES,
                   "overlap": PERC_OVERLAP, "eps": EPS,
                   "min_samples": MIN_SAMPLES, "rows": int(len(prepared)),
                   "lens": ["clock_cos", "clock_sin"]},
        "public": public,
        "sample": sample,
        "settings": {"critical_wake": CRITICAL_WAKE_HOURS, "sleep_need": SLEEP_NEED_HOURS,
                     "circadian_weight": CIRCADIAN_WEIGHT, "risk_threshold": RISK_THRESHOLD,
                     "worn_temp_c": WORN_TEMP_C, "min_worn_frac": MIN_WORN_FRAC},
        "twilight": [_hex(TWILIGHT(i / 24)) for i in range(25)],
        "nodes": nodes,
        "links": links,
        "regions": regions,
        "people": people,
    }


def write_site(data, out_dir):
    """output/web/index.html + data.js. Open with: python application/serve.py"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data.js").write_text("window.DATA = " + json.dumps(data) + ";\n")
    for page_file in WEB_SOURCE.parent.iterdir():          # index.html, ring.js, ...
        if page_file.is_file():
            shutil.copy(page_file, out_dir / page_file.name)
    # Bundle Plotly so the demo works without internet (falls back to the CDN otherwise)
    try:
        import plotly
        bundled = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        shutil.copy(bundled, out_dir / "plotly.min.js")
    except (ImportError, FileNotFoundError):
        print("  (plotly not installed: the page will load Plotly from the internet)")
    return out_dir / "index.html"
