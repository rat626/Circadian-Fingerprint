"""Colour our Mapper graph by Vigil's rule-based states.

Each node becomes a small pie: the share of its hours that Vigil's rules would call
Rested, Active, Recovering or Fatigued. The Mapper itself is unchanged (per-person
z-scores, body-clock lens); only the colouring changes.

Run from the repo root after run_pipeline.py:
    .venv/bin/python scripts/vigil_states_on_mapper.py
Writes output/mapper/vigil_states_on_mapper.png
"""
import io
import contextlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sensorbio-mapper"))
from mapper import run_mapper  # noqa: E402

COLORS = {"Rested": "#4c9f70", "Active": "#3b82c4", "Recovering": "#d9a441",
          "Fatigued": "#c0504d"}
ASSUMED_AGE = 25  # Vigil assumes 25 when age is not set


def vigil_state(df):
    """Vigil's rules, scored against each person's own averages."""
    g = df.groupby("person")
    z = lambda c: (df[c] - g[c].transform("mean")) / g[c].transform("std")
    resting = g["hr"].transform(lambda s: s.quantile(0.05))
    hr_max = 220 - ASSUMED_AGE
    active = (df["steps"] >= 1000) | (df["hr"] >= resting + 0.4 * (hr_max - resting))
    low_hrv = z("rmssd") <= -0.5
    raised_hr = z("hr_excess") >= 0.5
    recovering = low_hrv & raised_hr
    # Vigil also needs predicted sleepiness >= 7; we only have the hours-awake half here.
    fatigued = recovering & (df["effective_awake"] >= 15.84)
    rested = (z("rmssd") >= 0) & (z("hr") <= 0)
    out = np.select([active, fatigued, recovering, rested],
                    ["Active", "Fatigued", "Recovering", "Rested"], "Unlabelled")
    return pd.Series(out, index=df.index)


def main():
    hourly = pd.read_csv(ROOT / "output" / "hourly_with_risk.csv")
    hourly["asleep"] = hourly["asleep"].astype(str).str.lower() == "true"
    with contextlib.redirect_stdout(io.StringIO()):
        prepared, graph, _ = run_mapper(hourly, None, ROOT / "output" / "mapper")
    prepared["vigil"] = vigil_state(prepared)

    G = nx.Graph()
    for node, rows in graph["nodes"].items():
        G.add_node(node, rows=rows)
    for a, bs in graph["links"].items():
        for b in bs:
            G.add_edge(a, b)
    # Lay out the connected pieces; park any loose single nodes in a row underneath.
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    pos = {}
    for c in comps:
        if len(c) > 1:
            sub = nx.kamada_kawai_layout(G.subgraph(c), scale=1.0)
            shift = np.array([2.6 * len([1 for d in comps if len(d) > 1 and comps.index(d) < comps.index(c)]), 0])
            pos.update({n: p + shift for n, p in sub.items()})
    singles = [n for c in comps if len(c) == 1 for n in c]
    for i, n in enumerate(singles):
        pos[n] = np.array([-0.9 + 0.25 * i, -1.35])

    fig, ax = plt.subplots(figsize=(11, 8), dpi=220)
    fig.patch.set_facecolor("#f9f9f9"); ax.set_facecolor("#f9f9f9")
    for a, b in G.edges():
        ax.plot(*zip(pos[a], pos[b]), color="#9a9aa0", lw=1.6, zorder=1)
    sizes = {n: len(G.nodes[n]["rows"]) for n in G}
    smax = max(sizes.values())
    for n in G:
        mix = prepared.loc[G.nodes[n]["rows"], "vigil"].value_counts()
        shares = [mix.get(k, 0) for k in COLORS]  # labelled hours only
        r = 0.035 + 0.045 * np.sqrt(sizes[n] / smax)
        if sum(shares) == 0:
            ax.add_patch(plt.Circle(pos[n], r, color="#d3d6dc", zorder=3))
            continue
        x, y = pos[n]
        wedges, _ = ax.pie(shares, colors=list(COLORS.values()), radius=r, center=(x, y),
                           startangle=90, wedgeprops=dict(edgecolor="white", linewidth=0.8))
        for w in wedges:
            w.set_zorder(3)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=11, color=c, label=k) for k, c in COLORS.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", ms=11, color="#d3d6dc", label="No rule fits"))
    ax.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=12,
              bbox_to_anchor=(0.5, -0.06))
    xs, ys = zip(*pos.values())
    ax.set_xlim(min(xs) - 0.15, max(xs) + 0.15); ax.set_ylim(min(ys) - 0.15, max(ys) + 0.15)
    ax.set_aspect("equal"); ax.axis("off")
    out = ROOT / "output" / "mapper" / "vigil_states_on_mapper.png"
    plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    share = prepared["vigil"].value_counts(normalize=True).round(3)
    print(f"Saved {out}\nState mix across all awake hours:\n{share.to_string()}")


if __name__ == "__main__":
    main()
