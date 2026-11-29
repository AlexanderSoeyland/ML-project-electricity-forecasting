"""Report versions of the model result plots (run without 2022).

Uses Alexander's dataset and model code (read-only), refits the models with 2022
removed, and writes the figures to Mia_work_folder/Report_plots/figures/.
The scores are printed so they can be compared with the table in the report.
The predictions are saved to Mia_work_folder/Report_plots/results/.

Run from anywhere:
    python Mia_work_folder/Report_plots/make_model_plots.py
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not create cache files in Alexander's folder

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from make_report_plots import COLUMN_WIDTH, LABELS, OUT_DIR, PLOT_HEIGHT, set_style

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Alexander_work_folder" / "Models"))

from Baseline.baseline import naive_predictions
from Gradient_boosting.gradient_boosting import build_gradient_boosting, feature_importance
from Linear_models.linear_models import build_linear, coefficients
from model_utils import FEATURES, TARGET, load_data, remove_2022, results_table, split_data

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Best settings from Alexander's tuning grids on the 2024 validation set, without 2022
RIDGE_ALPHA = 0.01
LASSO_ALPHA = 0.01
GB_PARAMS = {
    "loss": "absolute_error",
    "learning_rate": 0.03,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
}

# Same colours as in the original plots
MODELS = {
    "daily_naive": ("Daily naive", "C0", "parity_daily_naive"),
    "ridge": ("Ridge", "C1", "parity_ridge"),
    "lasso": ("Lasso", "C2", "parity_lasso"),
    "gradient_boosting": ("Gradient boosting", "C3", "parity_GB"),
}
PRICE_LABEL = "Day-ahead price (EUR/MWh)"

FEATURE_LABELS = {
    **LABELS,
    "price_lag_24h": "Price (24 h lag)",
    "price_lag_48h": "Price (48 h lag)",
    "price_lag_168h": "Price (168 h lag)",
    "actual_load_lag_24h": "Actual load (24 h lag)",
    "actual_load_lag_168h": "Actual load (168 h lag)",
    "hydro_run_of_river_lag_24h": "Run-of-river hydro (24 h lag)",
    "hydro_run_of_river_lag_168h": "Run-of-river hydro (168 h lag)",
    "hydro_reservoir_lag_24h": "Reservoir hydro (24 h lag)",
    "hydro_reservoir_lag_168h": "Reservoir hydro (168 h lag)",
    "temperature_lag_24h": "Temperature (24 h lag)",
    "temperature_lag_48h": "Temperature (48 h lag)",
    "temperature_lag_168h": "Temperature (168 h lag)",
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "month": "Month",
}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def coefficient_label(name):
    kind, feature = name.split("__")
    if kind == "numeric":
        return FEATURE_LABELS[feature]
    group, value = feature.rsplit("_", 1)
    if group == "day_of_week":
        return f"Day: {DAYS[int(value)]}"
    if group == "month":
        return f"Month: {MONTHS[int(value) - 1]}"
    return f"Hour: {int(value):02d}"


def save(fig, name):
    # dpi only affects the rasterized scatter points in the PDF
    fig.savefig(OUT_DIR / f"{name}.pdf", dpi=600)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}")


def fit_models():
    train, val, test = split_data(remove_2022(load_data()))
    models = {
        "ridge": build_linear("ridge", RIDGE_ALPHA),
        "lasso": build_linear("lasso", LASSO_ALPHA),
        "gradient_boosting": build_gradient_boosting(**GB_PARAMS),
    }
    for model in models.values():
        model.fit(train[FEATURES], train[TARGET])

    sets = {"train": train, "validation": val, "test": test}
    predictions = {}
    for name, data in sets.items():
        predicted = naive_predictions(data)[["daily_naive"]].copy()
        for key, model in models.items():
            predicted[key] = model.predict(data[FEATURES])
        predictions[name] = predicted
        print(f"\n{name}")
        print(results_table(data[TARGET], predicted)[["MAE", "RMSE", "R2"]].round(3))

    RESULTS_DIR.mkdir(exist_ok=True)
    for name in ("validation", "test"):
        table = pd.concat([sets[name][["timestamp", TARGET]], predictions[name]], axis=1)
        table.to_csv(RESULTS_DIR / f"predictions_{name}_without_2022.csv", index=False)

    return models, sets, predictions


def plot_parity(y_true, predictions):
    low = min(y_true.min(), predictions.min().min())
    high = max(y_true.max(), predictions.max().max())
    size = (COLUMN_WIDTH, 2.2)  # full column width, low height

    for key, (label, _, filename) in MODELS.items():
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.scatter(
            y_true, predictions[key], s=3, alpha=0.5, color="royalblue",
            linewidths=0, label=label, rasterized=True,
        )
        ax.plot([low, high], [low, high], color="red", linestyle="--", linewidth=0.6,
                label="Perfect prediction")
        ax.set(xlim=(low, high), ylim=(low, high),
               xlabel="Actual price (EUR/MWh)", ylabel="Predicted price (EUR/MWh)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid()
        ax.legend(loc="upper left", markerscale=2, handlelength=1.2, frameon=False)
        save(fig, filename)


def plot_time_series(data, predictions, start, end, filename):
    local = data["timestamp"].dt.tz_convert("Europe/Oslo")
    mask = (local >= pd.Timestamp(start, tz="Europe/Oslo")) & (
        local < pd.Timestamp(end, tz="Europe/Oslo")
    )
    time = local[mask].dt.tz_localize(None)

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9), layout="constrained")
    ax.plot(time, data.loc[mask, TARGET], color="black", linewidth=0.9, label="Actual price")
    for key, (label, color, _) in MODELS.items():
        ax.plot(time, predictions.loc[mask, key], color=color, linewidth=0.5, label=label)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Time")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.grid()
    fig.legend(loc="outside upper center", ncols=3, frameon=False)
    save(fig, filename)


def plot_residuals(y_true, predictions):
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.2), layout="constrained")
    for key, (label, color, _) in MODELS.items():
        residuals = y_true - predictions[key]
        axes[0].hist(residuals, bins=200, range=(-100, 100), histtype="step",
                     linewidth=0.45, color=color, label=label)
        axes[1].scatter(predictions[key], residuals, s=1, alpha=0.3, color=color,
                        linewidths=0, rasterized=True)
    axes[0].set_xlabel("Residual (EUR/MWh)")
    axes[0].set_ylabel("Number of hours")
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set_xlabel("Predicted price (EUR/MWh)")
    axes[1].set_ylabel("Residual (EUR/MWh)")
    for ax, panel in zip(axes, ["(a)", "(b)"]):
        ax.grid()
        ax.text(0.02, 0.95, panel, transform=ax.transAxes, va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=4, frameon=False, handlelength=1.2, columnspacing=1)
    save(fig, "Residual_distribution_residual_vs_predicted")


def plot_error_by_group(data, predictions):
    errors = predictions.rsub(data[TARGET], axis=0).abs()
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.2), layout="constrained")
    for ax, group, panel in zip(axes, ["hour", "month"], ["(a)", "(b)"]):
        mean_error = errors.groupby(data[group]).mean()
        for key, (label, color, _) in MODELS.items():
            ax.plot(mean_error.index, mean_error[key], marker="o", markersize=1.5,
                    linewidth=0.5, color=color, label=label)
        ax.set_ylabel("MAE (EUR/MWh)")
        ax.grid()
        ax.text(0.98, 0.95, panel, transform=ax.transAxes, va="top", ha="right")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_xlabel("Hour of day")
    axes[1].set_xticks(range(1, 13), MONTHS)
    axes[1].set_xlabel("Month")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=4, frameon=False, handlelength=1.2, columnspacing=1)
    save(fig, "error_plot")


def plot_coefficients(models):
    coefs = pd.DataFrame({k: coefficients(models[k]) for k in ("ridge", "lasso")})
    coefs = coefs.loc[coefs["ridge"].abs().sort_values(ascending=False).index]
    top = coefs.head(25)[::-1].rename(index=coefficient_label, columns={"ridge": "Ridge", "lasso": "Lasso"})

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.4), layout="constrained")
    top.plot.barh(ax=ax, width=0.75, color=["C0", "C1"])
    ax.set_xlabel("Coefficient (EUR/MWh)")
    ax.grid()
    ax.legend(loc="lower right")
    save(fig, "ridge_lasso_feature_importance")


def plot_permutation_importance(model, val):
    importance = feature_importance(model, val)[::-1]

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.8), layout="constrained")
    ax.barh([FEATURE_LABELS[f] for f in importance.index], importance["MAE_increase"],
            xerr=importance["std"], error_kw={"linewidth": 0.6})
    ax.set_xlabel("Increase in MAE when shuffled (EUR/MWh)")
    ax.grid()
    save(fig, "GB_feature_importance")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    set_style()

    models, sets, predictions = fit_models()
    test, test_predictions = sets["test"], predictions["test"]

    plot_parity(test[TARGET], test_predictions)
    plot_time_series(test, test_predictions, "2025-03-20", "2025-03-25",
                     "Test_march_predicted_vs_actual")
    plot_time_series(test, test_predictions, "2025-11-05", "2025-11-10",
                     "Test_november_predicted_vs_actual")
    plot_residuals(test[TARGET], test_predictions)
    plot_error_by_group(test, test_predictions)
    plot_coefficients(models)
    plot_permutation_importance(models["gradient_boosting"], sets["validation"])


if __name__ == "__main__":
    main()
