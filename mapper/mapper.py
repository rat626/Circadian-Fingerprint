"""Fit each person's HR rhythm and map their waking-hour physiology."""
from pathlib import Path

import kmapper as km
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.cluster import DBSCAN


TIMEZONE = "America/Chicago"
FEATURES = ("hr", "ln_rmssd", "temp")
Z_FEATURES = tuple(f"z_{feature}" for feature in FEATURES)

N_CUBES = 8
PERC_OVERLAP = 0.3
EPS = 0.8
MIN_SAMPLES = 4


# --- Fit the heart-rate rhythm -----------------------------------------------

def hr_model(X, a, b, c, d):
    """Predict HR from clock hour, HR-low time, and steps."""
    t, steps = X
    return a - b * np.cos(np.pi / 12 * (t - c)) + d * steps


def fit_cosinor(person):
    """Fit one person's HR rhythm and return a, b, c, d, and RMSE."""
    person = person.copy()
    person["timestamp"] = pd.to_datetime(
        person["timestamp"], utc=True
    ).dt.tz_convert(TIMEZONE)
    rows = person.dropna(subset=["timestamp", "hr", "steps"])
    if len(rows) < 4:
        raise ValueError("Need at least four valid HR, step, and timestamp rows to fit.")

    t = rows["timestamp"].dt.hour.to_numpy(dtype=float) + 0.5
    steps = rows["steps"].to_numpy(dtype=float)
    hr = rows["hr"].to_numpy(dtype=float)
    hourly_mean = rows.groupby(rows["timestamp"].dt.hour)["hr"].mean()

    guess = [
        float(hr.mean()),
        float((hr.max() - hr.min()) / 4),
        float(hourly_mean.idxmin() + 0.5),
        0.0,
    ]
    params, _ = curve_fit(
        hr_model,
        (t, steps),
        hr,
        p0=guess,
        bounds=([0, 0, -np.inf, -1], [250, 100, np.inf, 1]),
        maxfev=10000,
    )
    a, b, c, d = (float(value) for value in params)
    c %= 24
    rmse = float(np.sqrt(np.mean((hr - hr_model((t, steps), a, b, c, d)) ** 2)))
    return {"a": a, "b": b, "c": c, "d": d, "rmse": rmse}


def add_body_clock(person, fit=None):
    """Add fitted HR, residual, and body-clock columns to one person's rows."""
    person = person.copy()
    person["timestamp"] = pd.to_datetime(
        person["timestamp"], utc=True
    ).dt.tz_convert(TIMEZONE)
    fit = fit_cosinor(person) if fit is None else fit

    a, b, c, d = fit["a"], fit["b"], fit["c"] % 24, fit["d"]
    t = person["timestamp"].dt.hour.astype(float) + 0.5

    person["hr_pred"] = hr_model((t, person["steps"]), a, b, c, d)
    person["hr_excess"] = person["hr"] - person["hr_pred"]
    person["body_clock"] = (t - c) % 24

    angle = 2 * np.pi * person["body_clock"] / 24
    person["clock_cos"] = np.cos(angle)
    person["clock_sin"] = np.sin(angle)
    person["time_of_hr_low"] = c
    return person


# --- Prepare per-person Mapper features --------------------------------------

def clean_and_scale(df, features=FEATURES, include_sleep=False):
    """Keep complete rows and z-score features within each person."""
    required = {
        "person",
        "rmssd",
        "steps",
        "hours_awake",
        "sleep_hours",
        *(set(features) - {"ln_rmssd"}),
    }
    if not include_sleep:
        required.add("asleep")
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns for Mapper scaling: {', '.join(missing)}")

    result = df.copy()
    rmssd = pd.to_numeric(result["rmssd"], errors="coerce")
    result["ln_rmssd"] = np.log(rmssd.where(rmssd > 0))
    result[list(features)] = result[list(features)].apply(
        pd.to_numeric, errors="coerce"
    )

    keep = (
        result["person"].notna()
        & result["steps"].notna()
        & result["hours_awake"].notna()
        & np.isfinite(result[list(features)]).all(axis=1)
    )
    if not include_sleep:
        asleep = result["asleep"].astype("string").str.strip().str.lower().isin(
            ["true", "1", "yes"]
        )
        keep &= ~asleep
    result = result.loc[keep].copy()

    grouped = result.groupby("person")[list(features)]
    means = grouped.transform("mean")
    stds = grouped.transform("std").replace(0, np.nan)
    z_scored = ((result[list(features)] - means) / stds).fillna(0)
    for feature in features:
        result[f"z_{feature}"] = z_scored[feature]
    return result.reset_index(drop=True)


def node_colors(mapper_df):
    """Return Mapper coloring columns: steps, awake time, sleep pressure, person."""
    required = {"steps", "hours_awake", "sleep_hours", "person"}
    missing = sorted(required - set(mapper_df.columns))
    if missing:
        raise ValueError(f"Missing columns for Mapper colors: {', '.join(missing)}")

    steps = pd.to_numeric(mapper_df["steps"], errors="coerce")
    hours_awake = pd.to_numeric(mapper_df["hours_awake"], errors="coerce")
    sleep_hours = pd.to_numeric(mapper_df["sleep_hours"], errors="coerce")
    sleep_debt = (8.16 - sleep_hours).clip(lower=0).fillna(0)
    sleep_pressure = (hours_awake + sleep_debt) / 15.84
    person_code = pd.Categorical(mapper_df["person"]).codes

    colors = np.column_stack(
        [np.log1p(steps), hours_awake, sleep_pressure, person_code]
    )
    if not np.isfinite(colors).all():
        raise ValueError("Mapper color columns contain missing or non-finite values.")
    names = ["log1p(steps)", "hours awake", "sleep pressure S", "person"]
    return colors, names


# --- Build the Mapper graph ---------------------------------------------------

def run_mapper(
    mapper_df,
    n_cubes=N_CUBES,
    perc_overlap=PERC_OVERLAP,
    eps=EPS,
    min_samples=MIN_SAMPLES,
    path="output/mapper.html",
):
    """Build and save a Mapper graph using body-clock lens and z-scored features."""
    required = {"clock_cos", "clock_sin", *Z_FEATURES}
    missing = sorted(required - set(mapper_df.columns))
    if missing:
        raise ValueError(f"Missing columns for Mapper: {', '.join(missing)}")
    if mapper_df.empty:
        raise ValueError("No rows are available for Mapper.")

    lens = mapper_df[["clock_cos", "clock_sin"]].to_numpy(dtype=float)
    features = mapper_df[list(Z_FEATURES)].to_numpy(dtype=float)
    colors, color_names = node_colors(mapper_df)
    if not np.isfinite(lens).all() or not np.isfinite(features).all():
        raise ValueError("Mapper lens and feature columns must be finite.")

    mapper = km.KeplerMapper(verbose=0)
    graph = mapper.map(
        lens,
        features,
        cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap),
        clusterer=DBSCAN(eps=eps, min_samples=min_samples),
    )

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapper.visualize(
        graph,
        path_html=str(output_path),
        title="Circadian Mapper",
        color_values=colors,
        color_function_name=color_names,
        lens=lens,
        X=features,
        X_names=list(Z_FEATURES),
        lens_names=["clock_cos", "clock_sin"],
    )
    link_count = sum(len(targets) for targets in graph["links"].values())
    print(f"{len(graph['nodes'])} nodes, {link_count} links")
    return graph
