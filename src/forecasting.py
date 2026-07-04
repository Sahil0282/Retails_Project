"""
Forecasting module – visualizes actual vs predicted sales and saves models.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import pandas as pd
import numpy as np

FIGDIR = 'outputs/figures'


def plot_forecast_results(y_true, y_pred, dates, model_name, logger=None):
    """
    Plot Actual vs Predicted sales (daily aggregate).
    Dates must align with y_true and y_pred.
    """
    _log(logger, f"Plotting forecast: {model_name}")

    if len(y_true) != len(dates) or len(y_pred) != len(dates):
        _log(logger, f"  ERROR: Length mismatch! dates:{len(dates)} vs y:{len(y_true)}")
        return

    df = pd.DataFrame({'Date': dates, 'Actual': y_true, 'Predicted': y_pred})
    daily = df.groupby('Date').sum().reset_index()

    plt.figure(figsize=(15, 6))
    plt.plot(daily['Date'], daily['Actual'], label='Actual', alpha=0.8, color='steelblue')
    plt.plot(daily['Date'], daily['Predicted'], label='Predicted', alpha=0.8, color='darkorange')
    plt.title(f'Actual vs Predicted Sales (Daily Aggregate) – {model_name}')
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.legend()
    plt.tight_layout()

    os.makedirs(FIGDIR, exist_ok=True)
    plt.savefig(os.path.join(FIGDIR, f'forecast_actual_vs_predicted_{model_name.lower()}.png'))
    plt.close()


def plot_residuals(y_true, y_pred, model_name, logger=None):
    """Plot residuals (Actual - Predicted)."""
    _log(logger, f"Plotting residuals: {model_name}")
    residuals = y_true - y_pred

    os.makedirs(FIGDIR, exist_ok=True)

    # 1. Residuals vs Predicted Scatter
    plt.figure(figsize=(10, 6))
    # Downsample points for scatter if too large to prevent huge files
    plot_df = pd.DataFrame({'pred': y_pred, 'res': residuals})
    if len(plot_df) > 10000:
        plot_df = plot_df.sample(10000, random_state=42)

    sns.scatterplot(x='pred', y='res', data=plot_df, alpha=0.3, color='purple')
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f'Residuals vs Predicted – {model_name} (Sampled)')
    plt.xlabel('Predicted Sales')
    plt.ylabel('Residuals')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f'residuals_vs_predicted_{model_name.lower()}.png'))
    plt.close()

    # 2. Error Distribution
    plt.figure(figsize=(10, 6))
    # Clip extreme residuals for histogram readability
    lower, upper = np.percentile(residuals, [1, 99])
    res_clipped = np.clip(residuals, lower, upper)
    sns.histplot(res_clipped, bins=50, kde=True, color='teal')
    plt.title(f'Prediction Error Distribution – {model_name} (98% center)')
    plt.xlabel('Error (Actual - Predicted)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f'error_distribution_{model_name.lower()}.png'))
    plt.close()


def save_models(models_dict, encoders, best_model_name, path='models', logger=None):
    """
    Save ALL trained models, the encoders, and explicitly save
    the best model as 'best_model.pkl'.
    """
    _log(logger, "Saving trained models and encoders...")
    os.makedirs(path, exist_ok=True)

    # Save encoders
    enc_path = os.path.join(path, 'label_encoders.pkl')
    joblib.dump(encoders, enc_path)
    _log(logger, f"  Saved {enc_path}")

    # Save each model
    for name, model in models_dict.items():
        m_path = os.path.join(path, f'model_{name.lower()}.pkl')
        joblib.dump(model, m_path)
        _log(logger, f"  Saved {m_path}")

    # Explicitly save best model
    best_model = models_dict.get(best_model_name)
    if best_model:
        best_path = os.path.join(path, 'best_model.pkl')
        joblib.dump(best_model, best_path)
        _log(logger, f"  Saved {best_path} (which is {best_model_name})")


def _log(logger, msg):
    import numpy as np # Used for clipping
    if logger:
        logger.info(msg)
    else:
        print(msg)
