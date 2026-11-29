"""Report versions of the EDA and feature-engineering plots.

Reads Alexander's datasets (read-only) and writes new figures to
Mia_work_folder/Report_plots/figures/. Nothing in the other folders is changed.

Differences from the original plots: no titles (use the LaTeX caption), figures
are created at the width of one report column so the text stays readable,
and they are saved as PDF (for LaTeX) and PNG (for preview).
The time-based plots group by Norwegian time (the originals use UTC), matching
the calendar columns in the cleaned dataset.

Run from anywhere:
    python Mia_work_folder/Report_plots/make_report_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
ALEX = ROOT / "Alexander_work_folder"

RAW_DATA = ROOT / "Merge_data" / "NO1_energy_weather_2019_2025.csv"
CLEAN_DATA = ALEX / "EDA_final_data" / "Final_dataset" / "NO1_ML_dataset_2019_2025.csv"
FEATURE_DATA = (
    ALEX / "Feature_eng" / "Feature_eng_dataset" / "NO1_ML_dataset_2019_2025_feature_eng.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "figures"

COLUMN_WIDTH = 252 / 72.27  # \columnwidth of 252 pt, converted to inches
FONT_SIZE = 7  # pt, same as the figure captions
SMALL_SIZE = 6  # pt, tick labels and numbers inside the plots
PLOT_HEIGHT = 1.7  # inches, line, bar and box plots
PRICE_LABEL = "Price (EUR/MWh)"

LABELS = {
    "day_ahead_price": "Day-ahead price",
    "load_forecast": "Load forecast",
    "actual_load": "Actual load",
    "wind_forecast": "Wind forecast",
    "hydro_run_of_river": "Run-of-river hydro",
    "hydro_reservoir": "Reservoir hydro",
    "mean_temperature_NO1": "Mean temperature",
    "temperature_oslo_blindern": "Temp. Oslo",
    "temperature_hamar_ii": "Temp. Hamar",
    "temperature_lillehammer_saetherengen": "Temp. Lillehammer",
    "temperature_kongsvinger": "Temp. Kongsvinger",
    "temperature_fagernes": "Temp. Fagernes",
    "residual_electricity_demand": "Residual demand",
    "historical_price_average": "Hist. price average",
    "historical_price_volatility": "Hist. price volatility",
    "hydropower_generation_share_168h_lag": "Hydro share (168 h lag)",
    "heating_degree_indicator": "Heating degree",
}

PREDICTORS = [
    "day_ahead_price",
    "load_forecast",
    "actual_load",
    "wind_forecast",
    "hydro_run_of_river",
    "hydro_reservoir",
    "mean_temperature_NO1",
]

NEW_FEATURES = [
    "day_ahead_price",
    "residual_electricity_demand",
    "historical_price_average",
    "historical_price_volatility",
    "hydropower_generation_share_168h_lag",
    "heating_degree_indicator",
]


def set_style():
    plt.rcParams.update(
        {
            "font.family": "serif",  # Times, as in the report text
            "font.serif": ["Times New Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": SMALL_SIZE,
            "ytick.labelsize": SMALL_SIZE,
            "legend.fontsize": SMALL_SIZE,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#e5e5e3",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,  # embed fonts as TrueType
        }
    )


def new_figure(height=PLOT_HEIGHT):
    return plt.subplots(figsize=(COLUMN_WIDTH, height), layout="constrained")


def save(fig, name):
    # No bbox_inches="tight": it would change the width and so the font size in LaTeX.
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}")


def load(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


def to_norwegian_time(df):
    """Convert the UTC index to Norwegian time and keep the years 2019-2025."""
    local = df.tz_convert("Europe/Oslo")
    # The last UTC hour of 2025 is already 2026 in Norway.
    return local[local.index.year <= 2025]


def plot_missing_values(raw):
    missing = raw.isna().sum()
    # Lagged columns are derived from the original ones, so they are left out.
    missing = missing[(missing > 0) & ~missing.index.str.contains("lag")]
    missing = missing.sort_values()

    fig, ax = new_figure(1.9)
    # Reversed so the largest bar is darkest, as in the original plot.
    colors = sns.color_palette("viridis", len(missing))[::-1]
    bars = ax.barh([LABELS.get(c, c) for c in missing.index], missing.values, color=colors)
    ax.bar_label(bars, padding=2, fontsize=SMALL_SIZE)
    ax.set_xlim(0, missing.max() * 1.15)
    ax.set_xlabel("Number of missing values")
    save(fig, "missing_values")


def plot_monthly_average(df):
    monthly = df["day_ahead_price"].resample("MS").mean()

    fig, ax = new_figure()
    ax.plot(monthly.index.tz_localize(None), monthly.values, color="blue", linewidth=0.7)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year")
    ax.set_ylabel(PRICE_LABEL)
    ax.grid(axis="y")
    save(fig, "monthly_average_price")


def plot_yearly_distribution(df):
    years = sorted(df.index.year.unique())
    values = [df.loc[df.index.year == y, "day_ahead_price"].dropna() for y in years]

    fig, ax = new_figure()
    ax.boxplot(
        values,
        tick_labels=[str(y) for y in years],
        widths=0.6,
        patch_artist=True,
        boxprops={"facecolor": "#3274a1", "edgecolor": "#3f3f3f", "linewidth": 0.6},
        medianprops={"color": "#3f3f3f", "linewidth": 1},
        whiskerprops={"color": "#3f3f3f", "linewidth": 0.6},
        capprops={"color": "#3f3f3f", "linewidth": 0.6},
        flierprops={"marker": "o", "markersize": 1.5, "markeredgewidth": 0.3, "markeredgecolor": "#3f3f3f"},
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(PRICE_LABEL)
    ax.grid(axis="y")
    save(fig, "yearly_price_distribution")


def plot_average_by_hour(df):
    hourly = df["day_ahead_price"].groupby(df.index.hour).mean()

    fig, ax = new_figure()
    ax.bar(hourly.index, hourly.values, color="skyblue", width=0.75)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.7, 23.7)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel(PRICE_LABEL)
    ax.grid(axis="y")
    save(fig, "average_price_by_hour")


def plot_average_by_month(df):
    monthly = df["day_ahead_price"].groupby(df.index.month).mean()
    names = pd.to_datetime(monthly.index, format="%m").strftime("%b")

    fig, ax = new_figure()
    ax.bar(names, monthly.values, color="salmon", width=0.75)
    ax.set_xlabel("Month")
    ax.set_ylabel(PRICE_LABEL)
    ax.grid(axis="y")
    save(fig, "average_price_by_month")


def plot_correlation(df, columns, method, name):
    corr = df[columns].corr(method=method).rename(index=LABELS, columns=LABELS)

    fig, ax = new_figure(2.45)
    sns.heatmap(
        corr,
        ax=ax,
        cmap="coolwarm",  # colour range follows the data, as in the original
        annot=True,
        fmt=".2f",
        annot_kws={"size": SMALL_SIZE},
        square=True,
        cbar_kws={"shrink": 0.7},
    )
    ax.tick_params(length=0)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    colorbar = ax.collections[0].colorbar
    colorbar.outline.set_visible(False)
    save(fig, name)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    set_style()

    raw = load(RAW_DATA)
    clean = load(CLEAN_DATA)
    features = load(FEATURE_DATA)

    plot_missing_values(raw)
    local = to_norwegian_time(clean)
    plot_monthly_average(local)
    plot_yearly_distribution(local)
    plot_average_by_hour(local)
    plot_average_by_month(local)

    for method in ("pearson", "spearman"):
        plot_correlation(clean, PREDICTORS, method, f"{method}_correlation_predictors")
        plot_correlation(features, NEW_FEATURES, method, f"{method}_correlation_new_features")


if __name__ == "__main__":
    main()
