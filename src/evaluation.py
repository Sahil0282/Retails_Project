"""
Model evaluation – metrics computation, comparison table, and feature importance.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

FIGDIR = 'outputs/figures'


def mean_absolute_percentage_error(y_true, y_pred):
    """Compute MAPE, ignoring zero actuals to avoid division by zero."""
    y_true, y_pred = np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(y_true, y_pred, model_name):
    """Compute MAE, RMSE, MAPE, R² and return as a dict."""
    return {
        'Model': model_name,
        'MAE': round(mean_absolute_error(y_true, y_pred), 4),
        'RMSE': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        'MAPE': round(mean_absolute_percentage_error(y_true, y_pred), 4),
        'R2': round(r2_score(y_true, y_pred), 4),
    }


def create_comparison_table(results, path='outputs', logger=None):
    """Create a model comparison table, highlight best, save to CSV."""
    df = pd.DataFrame(results)
    _log(logger, "\n" + "=" * 60)
    _log(logger, "MODEL COMPARISON")
    _log(logger, "=" * 60)
    _log(logger, "\n" + df.to_string(index=False))

    best_idx = df['RMSE'].idxmin()
    best_name = df.loc[best_idx, 'Model']
    _log(logger, f"\n* Best Model: {best_name} (lowest RMSE)")

    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, 'model_comparison.csv'), index=False)
    return df, best_name


def plot_feature_importance(model, feature_names, model_name,
                            path=FIGDIR, logger=None):
    """Plot top-20 feature importances and export CSV."""
    if not hasattr(model, 'feature_importances_'):
        _log(logger, f"  {model_name} has no feature_importances_ – skipping.")
        return None

    _log(logger, f"Plotting feature importance: {model_name}")

    importances = model.feature_importances_
    df_imp = (
        pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        .sort_values('Importance', ascending=False)
    )

    # Save full CSV
    os.makedirs('outputs', exist_ok=True)
    df_imp.to_csv(f'outputs/feature_importance_{model_name.lower()}.csv', index=False)

    # Plot top 20
    top20 = df_imp.head(20)
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=top20, palette='viridis', hue='Feature', legend=False)
    plt.title(f'Top 20 Features – {model_name}')
    os.makedirs(path, exist_ok=True)
    plt.savefig(os.path.join(path, f'feature_importance_{model_name.lower()}.png'),
                bbox_inches='tight')
    plt.close()

    return df_imp


def _log(logger, msg):
    if logger:
        logger.info(msg)
    else:
        print(msg)
