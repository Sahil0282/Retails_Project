"""
SHAP explainability for the best tree model.

Provides both a *global* view (which features drive sales overall) and a
*local* view (why a single store/day/family got the forecast it did) — the
latter powers the "promo drove +40 units" story in the Streamlit app.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.utils import log as _log
from src.config import FIG_DIR, RANDOM_STATE


def _sample(X, n, seed=RANDOM_STATE):
    return X.sample(min(n, len(X)), random_state=seed) if len(X) > n else X


def global_summary(model, X, fig_dir=FIG_DIR, sample_size=2000, logger=None):
    """Save global SHAP bar + beeswarm plots computed on a sample of rows."""
    _log(logger, "Computing global SHAP summary...")
    Xs = _sample(X, sample_size)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xs)

    os.makedirs(fig_dir, exist_ok=True)
    for kind, fname in [("bar", "shap_summary_bar.png"), ("dot", "shap_summary_beeswarm.png")]:
        plt.figure()
        shap.summary_plot(shap_values, Xs, plot_type=kind, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, fname), bbox_inches="tight")
        plt.close()
    _log(logger, f"  Saved SHAP summary plots to {fig_dir}/")
    return shap_values


def explain_row(model, X_row):
    """
    Explain a single prediction. ``X_row`` is a 1-row DataFrame.
    Returns (base_value, contributions_df) where contributions_df has columns
    [feature, value, shap] sorted by absolute SHAP impact.
    """
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_row)
    sv = np.asarray(sv).reshape(-1)
    base = float(np.ravel(explainer.expected_value)[0])
    contrib = (
        pd.DataFrame({
            "feature": list(X_row.columns),
            "value": X_row.iloc[0].to_numpy(),
            "shap": sv,
        })
        .assign(abs_shap=lambda d: d["shap"].abs())
        .sort_values("abs_shap", ascending=False)
        .drop(columns="abs_shap")
        .reset_index(drop=True)
    )
    return base, contrib
