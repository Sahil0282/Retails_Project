"""
Model evaluation – metrics, comparison table, per-family breakdown, and
feature importance.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import log as _log
from src.config import OUTPUT_DIR, FIG_DIR


def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE ignoring zero actuals (many store×family days have zero sales)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_metrics(y_true, y_pred):
    """Return the four headline metrics as a plain dict of floats."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(y_true, y_pred, model_name):
    """Compute metrics and return as a rounded dict tagged with the model name."""
    m = compute_metrics(y_true, y_pred)
    return {"Model": model_name, **{k: round(v, 4) for k, v in m.items()}}


def create_comparison_table(results, path=OUTPUT_DIR, logger=None):
    """Build a model comparison table, highlight best (lowest RMSE), save CSV."""
    df = pd.DataFrame(results)
    _log(logger, "\n" + "=" * 60 + "\nMODEL COMPARISON\n" + "=" * 60)
    _log(logger, "\n" + df.to_string(index=False))

    best_idx = df["RMSE"].idxmin()
    best_name = df.loc[best_idx, "Model"]
    _log(logger, f"\n* Best Model: {best_name} (lowest RMSE)")

    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, "model_comparison.csv"), index=False)
    return df, best_name


def per_family_metrics(y_true, y_pred, family_labels, model_name,
                       path=OUTPUT_DIR, top_n=None, logger=None):
    """
    Per-family error table. Pooled metrics are dominated by high-volume
    families, so we also report error *within* each family.
    ``family_labels`` are the decoded family names aligned with y_true/y_pred.
    """
    _log(logger, f"Computing per-family metrics for {model_name}...")
    df = pd.DataFrame({
        "family": np.asarray(family_labels),
        "y_true": np.asarray(y_true, dtype=np.float64),
        "y_pred": np.asarray(y_pred, dtype=np.float64),
    })

    rows = []
    for fam, g in df.groupby("family"):
        m = compute_metrics(g["y_true"], g["y_pred"])
        rows.append({
            "family": fam, "n": len(g), "mean_sales": round(g["y_true"].mean(), 2),
            **{k: round(v, 4) for k, v in m.items()},
        })
    out = pd.DataFrame(rows).sort_values("mean_sales", ascending=False).reset_index(drop=True)

    os.makedirs(path, exist_ok=True)
    out.to_csv(os.path.join(path, "per_family_metrics.csv"), index=False)
    _log(logger, f"  Saved per_family_metrics.csv ({len(out)} families)")
    if top_n:
        _log(logger, "\n" + out.head(top_n).to_string(index=False))
    return out


def plot_feature_importance(model, feature_names, model_name,
                            fig_dir=FIG_DIR, csv_dir=OUTPUT_DIR, logger=None):
    """Plot top-20 feature importances and export the full ranking to CSV."""
    if not hasattr(model, "feature_importances_"):
        _log(logger, f"  {model_name} has no feature_importances_ – skipping.")
        return None

    _log(logger, f"Plotting feature importance: {model_name}")
    df_imp = (
        pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    os.makedirs(csv_dir, exist_ok=True)
    df_imp.to_csv(os.path.join(csv_dir, f"feature_importance_{model_name.lower()}.csv"), index=False)

    top20 = df_imp.head(20)
    plt.figure(figsize=(10, 8))
    sns.barplot(x="Importance", y="Feature", data=top20, palette="viridis",
                hue="Feature", legend=False)
    plt.title(f"Top 20 Features – {model_name}")
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, f"feature_importance_{model_name.lower()}.png"),
                bbox_inches="tight")
    plt.close()
    return df_imp
