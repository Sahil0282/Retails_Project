"""
Forecast visualisation and model persistence.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import log as _log
from src.config import FIG_DIR, MODEL_DIR


def plot_forecast_results(y_true, y_pred, dates, model_name, logger=None,
                          lower=None, upper=None):
    """Plot Actual vs Predicted daily-aggregate sales, optionally with a band."""
    _log(logger, f"Plotting forecast: {model_name}")
    if len(y_true) != len(dates) or len(y_pred) != len(dates):
        _log(logger, f"  ERROR: Length mismatch! dates:{len(dates)} vs y:{len(y_true)}")
        return

    df = pd.DataFrame({"Date": dates, "Actual": y_true, "Predicted": y_pred})
    if lower is not None and upper is not None:
        df["Lower"], df["Upper"] = lower, upper
    daily = df.groupby("Date").sum().reset_index()

    plt.figure(figsize=(15, 6))
    plt.plot(daily["Date"], daily["Actual"], label="Actual", alpha=0.85, color="steelblue")
    plt.plot(daily["Date"], daily["Predicted"], label="Predicted", alpha=0.85, color="darkorange")
    if "Lower" in daily.columns:
        plt.fill_between(daily["Date"], daily["Lower"], daily["Upper"],
                         color="darkorange", alpha=0.15, label="P10–P90 band")
    plt.title(f"Actual vs Predicted Sales (Daily Aggregate) – {model_name}")
    plt.xlabel("Date"); plt.ylabel("Total Sales"); plt.legend(); plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, f"forecast_actual_vs_predicted_{model_name.lower()}.png"))
    plt.close()


def plot_residuals(y_true, y_pred, model_name, logger=None):
    """Residual scatter + error distribution plots."""
    _log(logger, f"Plotting residuals: {model_name}")
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_df = pd.DataFrame({"pred": y_pred, "res": residuals})
    if len(plot_df) > 10000:
        plot_df = plot_df.sample(10000, random_state=42)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="pred", y="res", data=plot_df, alpha=0.3, color="purple")
    plt.axhline(0, color="red", linestyle="--")
    plt.title(f"Residuals vs Predicted – {model_name} (Sampled)")
    plt.xlabel("Predicted Sales"); plt.ylabel("Residuals"); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"residuals_vs_predicted_{model_name.lower()}.png"))
    plt.close()

    lower, upper = np.percentile(residuals, [1, 99])
    res_clipped = np.clip(residuals, lower, upper)
    plt.figure(figsize=(10, 6))
    sns.histplot(res_clipped, bins=50, kde=True, color="teal")
    plt.title(f"Prediction Error Distribution – {model_name} (98% center)")
    plt.xlabel("Error (Actual - Predicted)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"error_distribution_{model_name.lower()}.png"))
    plt.close()


def save_artifacts(models_dict, encoders, best_model_name, metadata,
                   quantile_models=None, path=MODEL_DIR, logger=None):
    """
    Persist every model, the encoders, the quantile models, the explicit best
    model, and a human-readable ``model_metadata.json`` describing the run.
    """
    _log(logger, "Saving models, encoders, and metadata...")
    os.makedirs(path, exist_ok=True)

    joblib.dump(encoders, os.path.join(path, "label_encoders.pkl"))
    for name, model in models_dict.items():
        joblib.dump(model, os.path.join(path, f"model_{name.lower()}.pkl"))

    best_model = models_dict.get(best_model_name)
    if best_model is not None:
        joblib.dump(best_model, os.path.join(path, "best_model.pkl"))
        _log(logger, f"  Saved best_model.pkl (= {best_model_name})")

    if quantile_models:
        joblib.dump(quantile_models, os.path.join(path, "quantile_models.pkl"))
        _log(logger, "  Saved quantile_models.pkl")

    meta_path = os.path.join(path, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    _log(logger, f"  Saved {meta_path}")
