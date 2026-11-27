"""
Model comparison with statistical significance (Diebold-Mariano test).

Self-contained: only needs numpy, pandas, scipy and matplotlib.

=========================================================================
HOW TO USE IT IN Alexander_work_folder/Models/RUN.ipynb
=========================================================================
1. Copy this file (model_comparison.py) into Alexander_work_folder/Models
   (the same folder as RUN.ipynb and model_utils.py).
2. Run RUN.ipynb from the top, at least down to and including the
   "Comparison: all models" cell. That cell creates `pred_test`
   (daily_naive, hybrid_naive, ridge, lasso, gradient_boosting on 2025).
3. Add ONE new cell at the end of the notebook and paste everything
   between the two "----- PASTE" lines below. Nothing else is changed.
   Edit REFERENCE / MODELS to choose what is compared.

# ----- PASTE FROM HERE -----
# Statistical significance on the 2025 test set: Diebold-Mariano test (model_comparison.py)
import importlib
import model_comparison
importlib.reload(model_comparison)
from model_comparison import compare_models, dm_matrix, plot_dm_matrix, bootstrap_ci

REFERENCE = "daily_naive"                                          # every model is tested against this one
MODELS = ["hybrid_naive", "ridge", "lasso", "gradient_boosting"]   # columns of pred_test to compare
SAVE_FIGURES = False                                               # True: save the heatmap as a png here

y_test, ts_test = test[TARGET], test["timestamp"]

# 1. Final results table: metrics + one-sided DM test of each model against REFERENCE
#    DM < 0 and p_holm < 0.05: the model is significantly more accurate than REFERENCE
dm_table = compare_models(y_test, pred_test, ts_test, reference=REFERENCE, models=MODELS)
print(dm_table.attrs["note"])
display(dm_table.round({"MAE": 3, "RMSE": 3, "R2": 3, "rMAE": 3, "DM": 3}))  # p-values left unrounded

# 2. All pairs of models. Cell (row A, column B): p-value for "B is more accurate than A"
dm_pairs = dm_matrix(y_test, pred_test, ts_test, models=[REFERENCE] + MODELS)
plot_dm_matrix(dm_pairs, "DM test p-values, absolute loss (test 2025)",
               save_path="dm_pvalues_abs.png" if SAVE_FIGURES else None)
display(dm_pairs)

# 3. Robustness: p-values vs REFERENCE with squared loss (RMSE) and different Newey-West lags
robustness = pd.DataFrame({
    f"{loss}, lags={lag}": compare_models(y_test, pred_test, ts_test, reference=REFERENCE, models=MODELS,
                                          loss=loss, max_lag=lag)["p_value"]
    for loss in ["abs", "squared"] for lag in [0, 7]
}).drop(index=REFERENCE)
display(robustness)

# 4. 95% block-bootstrap confidence interval for MAE(model) - MAE(REFERENCE)
display(bootstrap_ci(y_test, pred_test, ts_test, reference=REFERENCE, models=MODELS).round(3))
# ----- PASTE TO HERE -----

=========================================================================
GENERAL USE
=========================================================================
Works on the same `predictions` DataFrame you already pass to
`results_table`: one column per model, one row per hour, same rows as
y_true and timestamps.

    from model_comparison import compare_models

    table = compare_models(
        y_true=test["day_ahead_price"],
        predictions=pred_test,               # DataFrame, one column per model
        timestamps=test["timestamp"],        # UTC timestamps of the rows
        reference="daily_naive",             # model everything is tested against
        models=["ridge", "lasso", "gradient_boosting"],   # None = all columns
    )
    table.round(3)

The result has the usual metrics (MAE, RMSE, RSS, R2, rMAE) plus, for every
model, a one-sided DM test against the reference:
    DM          negative when the model is more accurate than the reference
    p_value     H0: equal accuracy, H1: model is more accurate than reference
    p_holm      Holm-adjusted p-value (several models are tested at once)
    significant p_holm < alpha

Other helpers: dm_test, dm_matrix + plot_dm_matrix (pairwise heatmap as in
Lago et al. 2021, Fig. 5) and bootstrap_ci (block-bootstrap CI of the MAE
difference). The method is explained in Marius_test_notebook.ipynb.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

LOCAL_TZ = "Europe/Oslo"


# ---------------------------------------------------------
# INPUT HANDLING
# ---------------------------------------------------------

def _prepare(y_true, predictions, timestamps, models):
    # Put everything on one positional index and drop hours where any compared model is missing

    predictions = pd.DataFrame(predictions)
    models = list(predictions.columns) if models is None else list(models)

    missing = [m for m in models if m not in predictions.columns]
    if missing:
        raise KeyError(f"Models not found in predictions: {missing}. Available: {list(predictions.columns)}")

    y = np.asarray(y_true, dtype=float)
    ts = pd.DatetimeIndex(pd.to_datetime(np.asarray(timestamps), utc=True))
    preds = predictions[models].reset_index(drop=True).astype(float)

    if not (len(y) == len(ts) == len(preds)):
        raise ValueError(
            f"y_true ({len(y)}), timestamps ({len(ts)}) and predictions ({len(preds)}) must have the same length"
        )

    keep = preds.notna().all(axis=1).values & ~np.isnan(y)
    if not keep.all():
        warnings.warn(f"Dropping {(~keep).sum()} hours with missing values in y_true or predictions")

    return y[keep], preds[keep].reset_index(drop=True), ts[keep], models


# ---------------------------------------------------------
# METRICS (same definitions as model_utils.evaluate)
# ---------------------------------------------------------

def metrics(y_true, y_pred, y_reference=None):
    errors = np.asarray(y_true) - np.asarray(y_pred)
    rss = np.sum(errors ** 2)
    scores = {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "RSS": rss,
        "R2": 1 - rss / np.sum((np.asarray(y_true) - np.mean(y_true)) ** 2),
    }
    if y_reference is not None:
        scores["rMAE"] = scores["MAE"] / np.mean(np.abs(np.asarray(y_true) - np.asarray(y_reference)))
    return scores


# ---------------------------------------------------------
# DIEBOLD-MARIANO TEST
# ---------------------------------------------------------

def daily_loss(y_true, y_pred, timestamps, loss="abs"):
    # Mean loss per local (Europe/Oslo) calendar day, so 23/25-hour DST days are handled
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    if loss == "abs":
        hourly = np.abs(errors)
    elif loss == "squared":
        hourly = errors ** 2
    else:
        raise ValueError("loss must be 'abs' or 'squared'")
    local_day = pd.DatetimeIndex(timestamps).tz_convert(LOCAL_TZ).date
    return pd.Series(hourly, index=local_day).groupby(level=0).mean()


def newey_west_variance(d, max_lag):
    # Long-run variance with Bartlett weights (always non-negative)
    d = np.asarray(d, dtype=float)
    n = len(d)
    d_c = d - d.mean()
    var = np.sum(d_c ** 2) / n
    for k in range(1, max_lag + 1):
        var += 2 * (1 - k / (max_lag + 1)) * np.sum(d_c[k:] * d_c[:-k]) / n
    return var


def dm_test(y_true, pred_a, pred_b, timestamps, loss="abs", max_lag=7, horizon=1):
    # Multivariate DM test (Lago et al., 2021) on daily loss differentials,
    # Newey-West variance and Harvey-Leybourne-Newbold small-sample correction.
    # One-sided. H0: equal accuracy, H1: model A is more accurate than model B.
    # Returns (DM statistic, p-value). DM is negative when A is better.
    timestamps = pd.DatetimeIndex(pd.to_datetime(np.asarray(timestamps), utc=True))
    d = (daily_loss(y_true, pred_a, timestamps, loss) - daily_loss(y_true, pred_b, timestamps, loss)).values
    n = len(d)
    var = newey_west_variance(d, max_lag)
    if var <= 0:  # identical forecasts
        return 0.0, 0.5
    dm = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    dm_corrected = hln * dm
    return dm_corrected, stats.t.cdf(dm_corrected, df=n - 1)


def holm(p_values):
    # Holm-Bonferroni adjusted p-values
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


# ---------------------------------------------------------
# MAIN TABLE
# ---------------------------------------------------------

def compare_models(y_true, predictions, timestamps, reference="daily_naive", models=None,
                   loss="abs", max_lag=7, alpha=0.05):
    """
    Metrics table + DM test of every model against `reference`.

    y_true      : actual prices (Series/array), one value per hour
    predictions : DataFrame, one column per model, rows aligned with y_true
    timestamps  : UTC timestamps of the rows (e.g. test["timestamp"])
    reference   : column in `predictions` that all models are tested against
    models      : which columns to include (None = all). The reference is always included.
    loss        : "abs" (matches MAE) or "squared" (matches RMSE)
    max_lag     : Newey-West lags in days (0 = plain DM as in Lago et al.)
    alpha       : significance level for the `significant` column
    """
    models = list(pd.DataFrame(predictions).columns) if models is None else list(models)
    if reference not in models:
        models = [reference] + models

    y, preds, ts, models = _prepare(y_true, predictions, timestamps, models)

    rows = []
    for model in models:
        row = {"model": model, **metrics(y, preds[model], preds[reference])}
        if model == reference:
            row.update(DM=np.nan, p_value=np.nan)
        else:
            row["DM"], row["p_value"] = dm_test(y, preds[model], preds[reference], ts, loss=loss, max_lag=max_lag)
        rows.append(row)

    table = pd.DataFrame(rows).set_index("model")

    tested = table.index != reference
    table["p_holm"] = np.nan
    table.loc[tested, "p_holm"] = holm(table.loc[tested, "p_value"])
    table["significant"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    table.loc[tested, "significant"] = table.loc[tested, "p_holm"] < alpha

    table.attrs["note"] = (
        f"DM test vs '{reference}', loss={loss}, Newey-West lags={max_lag}, "
        f"{len(np.unique(ts.tz_convert(LOCAL_TZ).date))} days, one-sided (H1: model better than reference)"
    )
    return table


# ---------------------------------------------------------
# PAIRWISE HEATMAP AND BOOTSTRAP
# ---------------------------------------------------------

def dm_matrix(y_true, predictions, timestamps, models=None, loss="abs", max_lag=7):
    # Cell (row A, column B): p-value for H1 "column model B is more accurate than row model A"
    y, preds, ts, models = _prepare(y_true, predictions, timestamps, models)
    p = pd.DataFrame(np.nan, index=models, columns=models)
    for row in models:
        for col in models:
            if row != col:
                p.loc[row, col] = dm_test(y, preds[col], preds[row], ts, loss=loss, max_lag=max_lag)[1]
    return p


def plot_dm_matrix(p, title="DM test p-values", save_path=None):
    # Green (p near 0) to yellow to red (p = 0.10), black for p >= 0.10, as in Lago et al. (2021)
    cmap = LinearSegmentedColormap.from_list("dm", ["#00a000", "#ffff00", "#ff0000"], N=256)
    cmap.set_over("black")
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(p.values.astype(float), cmap=cmap, vmin=0, vmax=0.1)
    ax.set_xticks(range(len(p.columns)), p.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(p.index)), p.index)
    for i in range(len(p.index)):
        for j in range(len(p.columns)):
            v = p.values[i, j]
            if not np.isnan(v) and v < 0.1:
                ax.text(j, i, "<0.001" if v < 0.001 else f"{v:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, extend="max", label="p-value")
    ax.set_xlabel("Model B (H1: B is more accurate than A)")
    ax.set_ylabel("Model A")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def bootstrap_ci(y_true, predictions, timestamps, reference="daily_naive", models=None,
                 block_days=7, n_boot=2000, level=0.95, seed=42):
    # Moving-block bootstrap CI for MAE(model) - MAE(reference), resampling whole weeks of days
    models = list(pd.DataFrame(predictions).columns) if models is None else list(models)
    if reference not in models:
        models = [reference] + models
    y, preds, ts, models = _prepare(y_true, predictions, timestamps, models)

    loss_ref = daily_loss(y, preds[reference], ts)
    rows = []
    for model in models:
        if model == reference:
            continue
        rng = np.random.default_rng(seed)  # same resamples for every model
        d =(daily_loss(y, preds[model], ts) - loss_ref).values
        n = len(d)
        n_blocks = int(np.ceil(n / block_days))
        boot = np.empty(n_boot)
        for b in range(n_boot):
            starts = rng.integers(0, n - block_days + 1, n_blocks)
            boot[b] = d[(starts[:, None] + np.arange(block_days)).ravel()[:n]].mean()
        lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
        rows.append({"model": model, "MAE_diff": d.mean(), "CI_low": lo, "CI_high": hi})
    return pd.DataFrame(rows).set_index("model")
