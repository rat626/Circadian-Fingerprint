"""Build a Mapper graph from participant-hour physiology and sleep sessions."""
import argparse
from pathlib import Path

import kmapper as km
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN


TIMEZONE = "America/Chicago"
FEATURES = [
    "hr",
    "rmssd",
    "steps",
    "temp",
    "sleep_hours",
    "night_hrv",
    "hours_awake",
]

# Lens = clock_cos, clock_sin. Filters = asleep, hr, n_pairs. Never cluster on
# hour / body_clock (time is already in the lens) or n_pairs (data quality).
EXTRA_SUMMARY = ["hr_excess", "fatigue_risk"]

N_CUBES = 6
OVERLAP = 0.4
EPS = 1.8
MIN_SAMPLES = 3


def _plotly_colorscale(cmap):
    """Convert a Matplotlib colormap to KeplerMapper's Plotly format."""
    positions = np.linspace(0, 1, 256)
    colors = cmap(positions)
    return [
        [
            float(position),
            "rgb({}, {}, {})".format(*(np.rint(color[:3] * 255).astype(int))),
        ]
        for position, color in zip(positions, colors)
    ]


TWILIGHT_COLORSCALE = _plotly_colorscale(plt.get_cmap("twilight"))


def find_sleep_dir():
    """Find the JID folder containing per-person sleep-session CSVs."""
    base_dir = Path(__file__).resolve().parent / "calculated_metrics"
    candidates = sorted(path for path in base_dir.glob("JID_*") if path.is_dir())
    if len(candidates) != 1:
        raise ValueError(
            "Pass --sleep-dir with the JID folder containing participant sleep CSVs; "
            f"found {len(candidates)} candidates under {base_dir}."
        )
    return candidates[0]


def _to_chicago_timestamp(value):
    """Convert an offset-bearing sleep timestamp to America/Chicago."""
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return pd.NaT
    return timestamp.tz_convert(TIMEZONE)


def load_sleep_sessions(sleep_dir):
    """Read all sleep intervals, including multiple sessions and naps per file."""
    sleep_dir = Path(sleep_dir)
    sessions = []

    for participant_dir in sorted(path for path in sleep_dir.iterdir() if path.is_dir()):
        for path in sorted((participant_dir / "sleep").glob("*.csv")):
            if path.stat().st_size == 0:
                continue

            with path.open("r", encoding="utf-8") as source:
                header = source.readline().rstrip("\n").split(",")
                positions = {name: index for index, name in enumerate(header)}
                required = ("sleep_onset_time", "wakeup_time")
                missing = [column for column in required if column not in positions]
                if missing:
                    raise ValueError(
                        f"{path} is missing sleep columns: {', '.join(missing)}"
                    )

                for row_number, line in enumerate(source, start=2):
                    values = line.rstrip("\n").split(",")
                    onset_index = positions["sleep_onset_time"]
                    wake_index = positions["wakeup_time"]
                    if max(onset_index, wake_index) >= len(values):
                        raise ValueError(
                            f"Missing sleep timestamps in {path}, row {row_number}"
                        )

                    onset = _to_chicago_timestamp(values[onset_index])
                    wake = _to_chicago_timestamp(values[wake_index])
                    if pd.isna(onset) or pd.isna(wake):
                        continue
                    if wake < onset:
                        raise ValueError(
                            f"Sleep interval in {path}, row {row_number}, "
                            "ends before it starts."
                        )
                    sessions.append(
                        {
                            "person": participant_dir.name,
                            "sleep_onset_time": onset,
                            "wakeup_time": wake,
                        }
                    )

    return pd.DataFrame(
        sessions,
        columns=["person", "sleep_onset_time", "wakeup_time"],
    )


def add_asleep_flag(df, sleep_sessions):
    """Mark each hourly midpoint asleep when it falls in a person's session."""
    result = df.copy()
    result["timestamp"] = pd.to_datetime(
        result["timestamp"], utc=True
    ).dt.tz_convert(TIMEZONE)
    midpoint = result["timestamp"] + pd.Timedelta(minutes=30)
    result["asleep"] = False

    for session in sleep_sessions.itertuples(index=False):
        person_rows = result["person"] == session.person
        asleep_rows = midpoint.between(
            session.sleep_onset_time,
            session.wakeup_time,
            inclusive="both",
        )
        result.loc[person_rows & asleep_rows, "asleep"] = True

    return result


def prepare(df):
    """Apply the requested sequential data-quality and waking-hour filters."""
    required = [
        "person",
        "timestamp",
        "hour",
        "n_pairs",
        "asleep",
        "body_clock",
        "clock_cos",
        "clock_sin",
        *FEATURES,
    ]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Input dataframe is missing columns: {', '.join(missing)}")

    print(f"Rows before prepare filters: {len(df)}")
    df = df.loc[~df["asleep"]].copy()
    print(f"After excluding asleep hours: {len(df)}")
    if "worn" in df.columns:                                  # skin-temperature wear check
        df = df.loc[df["worn"].astype("boolean").fillna(True)].copy()
        print(f"After excluding off-wrist hours: {len(df)}")
    df = df.loc[df["hr"] < 150].copy()
    print(f"After requiring hr < 150: {len(df)}")
    df = df.loc[df["n_pairs"] >= 20].copy()
    print(f"After requiring n_pairs >= 20: {len(df)}")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    print(f"After dropping NaN FEATURES: {len(df)}")
    return df


def zscore_per_person(df):
    """Standardize each Mapper feature within each person's own rows."""
    z_scored = df.groupby("person")[FEATURES].transform(
        lambda column: (column - column.mean()) / column.std()
    )
    return z_scored.fillna(0)


def _circular_mean_hours(hours):
    """Return the circular mean of clock hours in the 0-to-24 range."""
    angles = np.asarray(hours, dtype=float) * (2 * np.pi / 24)
    mean_angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    return float((mean_angle % (2 * np.pi)) * 24 / (2 * np.pi))


def _state_label(z_means):
    """Describe the two features with the largest absolute mean z-score."""
    labels = {
        "hr": "HR",
        "rmssd": "RMSSD",
        "steps": "steps",
        "temp": "temp",
        "sleep_hours": "sleep",
        "night_hrv": "night HRV",
        "hours_awake": "hours awake",
    }
    top_features = sorted(FEATURES, key=lambda feature: abs(z_means[feature]))[-2:]
    top_features.reverse()
    return ", ".join(
        f"{'high' if z_means[feature] >= 0 else 'low'} {labels[feature]}"
        for feature in top_features
    )


def build_node_summary(graph, raw_df, z_scored):
    """Summarize node membership, circular body clock, state, and raw means."""
    # Not clustered on, but useful to read per node if circadian/fatigue ran first
    extras = [col for col in EXTRA_SUMMARY if col in raw_df.columns]
    records = []
    for node, member_indices in graph["nodes"].items():
        raw_members = raw_df.iloc[member_indices]
        z_means = z_scored.iloc[member_indices].mean()
        records.append(
            {
                "node": node,
                "body_clock": _circular_mean_hours(raw_members["body_clock"]),
                "n_hours": len(raw_members),
                "n_people": raw_members["person"].nunique(),
                "state": _state_label(z_means),
                **{
                    feature: raw_members[feature].mean()
                    for feature in FEATURES + extras
                },
            }
        )

    records.sort(key=lambda row: (row["body_clock"], row["node"]))
    for num, record in enumerate(records):
        record["num"] = num

    columns = [
        "num",
        "node",
        "body_clock",
        "n_hours",
        "n_people",
        "state",
        *FEATURES,
        *extras,
    ]
    return pd.DataFrame(records, columns=columns)


def save_static_plot(graph, node_summary, rows_used, output_path):
    """Draw the Mapper graph with nodes colored by circular mean body clock."""
    network = nx.Graph()
    summary = node_summary.set_index("node")
    for node, members in graph["nodes"].items():
        network.add_node(
            node,
            n_hours=len(members),
            body_clock=summary.loc[node, "body_clock"],
            num=int(summary.loc[node, "num"]),
        )
    for source, targets in graph["links"].items():
        for target in targets:
            network.add_edge(source, target)

    figure, axis = plt.subplots(figsize=(12, 8))
    positions = nx.spring_layout(network, seed=0)
    nodes = list(network.nodes)
    colors = [network.nodes[node]["body_clock"] for node in nodes]
    sizes = [network.nodes[node]["n_hours"] * 40 for node in nodes]
    collection = nx.draw_networkx_nodes(
        network,
        pos=positions,
        ax=axis,
        node_color=colors,
        cmap="twilight",
        vmin=0,
        vmax=24,
        node_size=sizes,
    )
    nx.draw_networkx_edges(network, pos=positions, ax=axis)
    nx.draw_networkx_labels(
        network,
        pos=positions,
        labels={node: str(network.nodes[node]["num"]) for node in nodes},
        ax=axis,
    )
    colorbar = figure.colorbar(collection, ax=axis)
    colorbar.set_label("body clock (h after HR low)")
    axis.set_title(
        f"Mapper: {rows_used} rows, {len(nodes)} nodes, EPS={EPS}"
    )
    axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_mapper(df, sleep_sessions, output_dir):
    """Add sleep flags, filter and z-score data, then save Mapper outputs.
    sleep_sessions=None reuses the asleep column process_person already made."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if sleep_sessions is not None:
        df = add_asleep_flag(df, sleep_sessions)
    elif "asleep" not in df.columns:
        raise ValueError("No asleep column and no sleep sessions; pass --sleep-dir.")
    df["asleep"] = df["asleep"].astype(str).str.lower().isin(["true", "1"])
    prepared = prepare(df)
    if prepared.empty:
        raise ValueError("No rows remain after the requested Mapper filters.")

    z_scored = zscore_per_person(prepared)
    lens = prepared[["clock_cos", "clock_sin"]].to_numpy(dtype=float)
    feature_matrix = z_scored.to_numpy(dtype=float)

    mapper = km.KeplerMapper(verbose=0)
    graph = mapper.map(
        lens=lens,
        X=feature_matrix,
        cover=km.Cover(n_cubes=N_CUBES, perc_overlap=OVERLAP),
        clusterer=DBSCAN(eps=EPS, min_samples=MIN_SAMPLES),
    )

    node_summary = build_node_summary(graph, prepared, z_scored)
    node_summary.to_csv(output_dir / "node_summary.csv", index=False)
    print("\nNode summary:")
    print(node_summary.to_string(index=False))

    z_scored_output = prepared.copy()
    z_scored_output[FEATURES] = z_scored
    z_scored_output.to_csv(output_dir / "zscored_hourly.csv", index=False)
    save_static_plot(
        graph,
        node_summary,
        len(prepared),
        output_dir / "mapper_graph.png",
    )

    # Show BOTH clocks: same body clock, different clock times = the alignment working
    tooltips = np.array(
        [
            f"{person} | clock {hour:02d}:00 | body clock {clock:.1f} h after HR low; "
            for person, hour, clock in zip(
                prepared["person"], prepared["hour"].astype(int), prepared["body_clock"]
            )
        ]
    )
    mapper.visualize(
        graph,
        color_values=prepared["body_clock"].to_numpy(dtype=float),
        color_function_name="body clock",
        lens=lens,
        X=feature_matrix,
        X_names=FEATURES,                 # panel shows "hr", "rmssd"... instead of f_0, f_1...
        lens_names=["clock_cos", "clock_sin"],
        custom_tooltips=tooltips,
        colorscale=TWILIGHT_COLORSCALE,
        path_html=str(output_dir / "mapper.html"),
    )

    network = nx.Graph()
    network.add_nodes_from(graph["nodes"])
    for source, targets in graph["links"].items():
        network.add_edges_from((source, target) for target in targets)
    singleton_nodes = sum(len(members) == 1 for members in graph["nodes"].values())
    print(
        f"\nRows used: {len(prepared)}\n"
        f"Number of nodes: {len(graph['nodes'])}\n"
        f"Number of edges: {network.number_of_edges()}\n"
        f"Number of singleton nodes (one member row): {singleton_nodes}"
    )
    return prepared, graph, node_summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a Mapper graph from hourly_with_clock.csv and sleep sessions."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=str(root / "hourly_with_clock.csv"),
        help="Combined hourly CSV produced by the main pipeline",
    )
    parser.add_argument(
        "--sleep-dir",
        default=None,
        help="JID folder containing participant sleep-session CSVs",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "sensorbio-mapper" / "mapper_output"),
        help="Directory for Mapper outputs",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    print(df.columns)
    print(df.shape)
    print(df["person"].value_counts())

    if args.sleep_dir:
        sessions = load_sleep_sessions(Path(args.sleep_dir))
    elif "asleep" in df.columns:
        sessions = None                  # reuse the asleep flag from process_person
    else:
        sessions = load_sleep_sessions(find_sleep_dir())
    run_mapper(df, sessions, args.output_dir)
