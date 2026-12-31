

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def plot_temperature_distribution(temps, output_path, temp_cutoff=28):
    """Save a histogram of one participant's raw temperature readings."""
    values = temps["temperature_degC"].dropna()
    if values.empty:
        raise ValueError("No temperature readings are available to plot")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=60)
    ax.axvline(
        temp_cutoff,
        color="red",
        linestyle="--",
        label=f"{temp_cutoff} °C cutoff",
    )
    ax.set_xlabel("Skin temperature (°C)")
    ax.set_ylabel("Number of readings")
    ax.set_title("Temperature distribution")
    ax.legend()
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_wear_check(
    temps,
    hourly,
    temp_cutoff=28,
    frac_cutoff=0.75,
    output_path=None,
):
    """Plot temperature distribution, hourly temperature, and wear distribution."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4))

    ax1.hist(temps["temperature_degC"].dropna(), bins=60)
    ax1.axvline(temp_cutoff, color="red", linestyle="--", label=f"{temp_cutoff} °C cutoff")
    ax1.set_xlabel("Skin temperature (°C)")
    ax1.set_ylabel("Number of readings")
    ax1.set_title("Temperature readings")
    ax1.legend()

    hourly_temp = (
        temps.set_index("timestamp")["temperature_degC"]
        .resample("1h")
        .mean()
        .dropna()
    )
    ax2.bar(hourly_temp.index, hourly_temp.values, width=0.035)
    ax2.axhline(temp_cutoff, color="red", linestyle="--", label=f"{temp_cutoff} °C cutoff")
    ax2.set_xlabel("Date and hour")
    ax2.set_ylabel("Mean skin temperature (°C)")
    ax2.set_title("Hourly temperature")
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax2.xaxis.get_major_locator()))
    ax2.tick_params(axis="x", labelrotation=30)
    ax2.legend()

    ax3.hist(hourly["worn_frac"].dropna(), bins=20)
    ax3.axvline(frac_cutoff, color="red", linestyle="--", label=f"{frac_cutoff} cutoff")
    ax3.set_xlabel("worn_frac (share of readings above cutoff)")
    ax3.set_ylabel("Number of hours")
    ax3.set_title("Wear per hour")
    ax3.legend()

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()


#this graphs the temperature during clean pairs and where there aren't clean_pairs - helps in finding a difference
def plot_temp_vs_beats(temperatures, beats, person_id="", temp_col="temperature_degC",
                       cutoff=28, output_path=None):
    """Temperature readings split by whether that minute had clean beats."""
    temps = temperatures.copy()          # copy so we don't change the original table
    temps["minute"] = temps["timestamp"].dt.floor("min")

    clean = beats[beats["clean_pair"]]
    good_minutes = set(clean["timestamp"].dt.floor("min"))
    temps["has_beats"] = temps["minute"].isin(good_minutes)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = 60
    ax.hist(temps.loc[temps["has_beats"], temp_col], bins=bins, alpha=0.6, label="clean beats that minute")
    ax.hist(temps.loc[~temps["has_beats"], temp_col], bins=bins, alpha=0.6, label="no clean beats")
    ax.axvline(cutoff, color="red", linestyle="--", label=f"{cutoff} °C cutoff")
    ax.set_xlabel("Skin temperature (°C)")
    ax.set_ylabel("Number of readings")
    ax.set_title(f"{person_id}: temperature vs beat data")
    ax.legend()
    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()

    # quick numbers: of readings below the cutoff, how many still had beats?
    below = temps[temps[temp_col] <= cutoff]
    if len(below):
        print(f"{person_id}: {len(below)} readings ≤ {cutoff} °C, "
              f"{below['has_beats'].mean():.0%} of them had clean beats")