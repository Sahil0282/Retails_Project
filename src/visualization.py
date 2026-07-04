"""
Visualization module – publication-quality EDA plots saved to outputs/figures/.
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

from src.utils import log as _log
from src.config import FIG_DIR

# Global style settings for publication quality
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'font.size': 11,
})
sns.set_theme(style='whitegrid', palette='muted')

FIGDIR = FIG_DIR  # single source of truth in src/config.py


def _ensure_dir():
    os.makedirs(FIGDIR, exist_ok=True)


def _save(name):
    plt.savefig(os.path.join(FIGDIR, name))
    plt.close()


# ──────────────────────────────────────────────────────────────────────
def plot_sales_distribution(df, logger=None):
    _log(logger, "Plotting: Sales Distribution")
    plt.figure(figsize=(10, 6))
    # Clip extreme outliers for better visualization
    data = df['sales'][df['sales'] > 0]
    sns.histplot(data, bins=60, kde=True, color='steelblue')
    plt.title('Sales Distribution (Positive Sales)')
    plt.xlabel('Sales')
    plt.ylabel('Frequency')
    _save('sales_distribution.png')


def plot_daily_sales_trend(df, logger=None):
    _log(logger, "Plotting: Daily Sales Trend")
    daily = df.groupby('date')['sales'].mean()
    plt.figure(figsize=(15, 5))
    plt.plot(daily.index, daily.values, linewidth=0.8, color='teal')
    plt.title('Average Daily Sales Trend')
    plt.xlabel('Date')
    plt.ylabel('Avg Sales')
    _save('daily_sales_trend.png')


def plot_monthly_sales(df, logger=None):
    _log(logger, "Plotting: Monthly Sales")
    monthly = df.groupby('month')['sales'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    sns.barplot(x='month', y='sales', data=monthly, palette='viridis')
    plt.title('Average Sales by Month')
    plt.xlabel('Month')
    plt.ylabel('Avg Sales')
    _save('monthly_sales.png')


def plot_weekly_sales(df, logger=None):
    _log(logger, "Plotting: Weekly Sales (Day of Week)")
    weekly = df.groupby('weekday')['sales'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    sns.barplot(x='weekday', y='sales', data=weekly, palette='magma')
    plt.title('Average Sales by Day of Week (0=Mon, 6=Sun)')
    plt.xlabel('Day of Week')
    plt.ylabel('Avg Sales')
    _save('weekly_sales.png')


def plot_promotion_impact(df, logger=None):
    _log(logger, "Plotting: Promotion Impact")
    promo = df.groupby('promo_flag')['sales'].mean().reset_index()
    promo['promo_flag'] = promo['promo_flag'].map({0: 'No Promotion', 1: 'On Promotion'})
    plt.figure(figsize=(8, 5))
    sns.barplot(x='promo_flag', y='sales', data=promo, palette='Set2')
    plt.title('Average Sales: Promotion vs No Promotion')
    plt.xlabel('')
    plt.ylabel('Avg Sales')
    _save('promotion_impact.png')


def plot_holiday_impact(df, logger=None):
    _log(logger, "Plotting: Holiday Impact")
    hol = df.groupby('is_holiday')['sales'].mean().reset_index()
    hol['is_holiday'] = hol['is_holiday'].map({0: 'Work Day', 1: 'Holiday'})
    plt.figure(figsize=(8, 5))
    sns.barplot(x='is_holiday', y='sales', data=hol, palette='coolwarm')
    plt.title('Average Sales: Holidays vs Work Days')
    plt.xlabel('')
    plt.ylabel('Avg Sales')
    _save('holiday_impact.png')


def plot_store_sales(df, logger=None):
    _log(logger, "Plotting: Store Sales (Top 15)")
    store = df.groupby('store_nbr')['sales'].mean().nlargest(15).reset_index()
    plt.figure(figsize=(12, 5))
    sns.barplot(x='store_nbr', y='sales', data=store, palette='rocket')
    plt.title('Top 15 Stores by Average Sales')
    plt.xlabel('Store Number')
    plt.ylabel('Avg Sales')
    _save('store_sales_top15.png')


def plot_family_sales(df, logger=None):
    _log(logger, "Plotting: Family Sales (Top 15)")
    fam = df.groupby('family')['sales'].mean().nlargest(15).reset_index()
    plt.figure(figsize=(12, 6))
    sns.barplot(x='sales', y='family', data=fam, palette='crest', orient='h')
    plt.title('Top 15 Product Families by Average Sales')
    plt.xlabel('Avg Sales')
    plt.ylabel('Family (Encoded)')
    _save('family_sales_top15.png')


def plot_oil_price_trend(df, logger=None):
    _log(logger, "Plotting: Oil Price Trend")
    oil = df.groupby('date')['dcoilwtico'].mean()
    plt.figure(figsize=(15, 5))
    plt.plot(oil.index, oil.values, color='darkorange', linewidth=1.5)
    plt.title('Daily WTI Oil Price Trend')
    plt.xlabel('Date')
    plt.ylabel('Oil Price ($)')
    _save('oil_price_trend.png')


def plot_transactions_trend(df, logger=None):
    _log(logger, "Plotting: Transactions Trend")
    txn = df.groupby('date')['transactions'].mean()
    plt.figure(figsize=(15, 5))
    plt.plot(txn.index, txn.values, color='purple', linewidth=0.8)
    plt.title('Average Daily Transactions')
    plt.xlabel('Date')
    plt.ylabel('Transactions')
    _save('transactions_trend.png')


def plot_correlation_heatmap(df, logger=None):
    _log(logger, "Plotting: Correlation Heatmap")
    corr_cols = [
        'sales', 'onpromotion', 'transactions', 'dcoilwtico',
        'year', 'month', 'weekday', 'is_holiday', 'is_long_weekend',
        'holiday_strength', 'promo_flag', 'promotion_level',
        'sales_lag_1', 'sales_lag_7', 'sales_rolling_mean_7',
        'sales_rolling_std_7',
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr()

    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f',
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title('Feature Correlation Heatmap')
    _save('correlation_heatmap.png')


def plot_missing_values(df, logger=None):
    _log(logger, "Plotting: Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        _log(logger, "  No missing values to plot.")
        return
    plt.figure(figsize=(10, 6))
    missing.plot(kind='barh', color='salmon')
    plt.title('Missing Values by Column')
    plt.xlabel('Count')
    _save('missing_values.png')


# ──────────────────────────────────────────────────────────────────────
def run_all_eda(df, logger=None):
    """Run all EDA plots."""
    _ensure_dir()
    plot_sales_distribution(df, logger)
    plot_daily_sales_trend(df, logger)
    plot_monthly_sales(df, logger)
    plot_weekly_sales(df, logger)
    plot_promotion_impact(df, logger)
    plot_holiday_impact(df, logger)
    plot_store_sales(df, logger)
    plot_family_sales(df, logger)
    plot_oil_price_trend(df, logger)
    plot_transactions_trend(df, logger)
    plot_correlation_heatmap(df, logger)
    plot_missing_values(df, logger)
    _log(logger, f"All EDA plots saved to {FIGDIR}/")
