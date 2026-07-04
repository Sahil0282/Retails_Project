"""
Streamlit forecasting tool.

Pick a store, product family and date range → see the demand forecast with its
P10–P90 confidence band, the actuals where known, and a SHAP explanation of a
selected day's prediction ("what drove this number?").

Run:
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predict import Forecaster
from src.explain import explain_row

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner="Loading model & history…")
def load_forecaster():
    return Forecaster()


@st.cache_data(show_spinner=False)
def load_actuals():
    """Actual sales from history for overlay (if available)."""
    fc = load_forecaster()
    return fc.history[["store_nbr", "family", "date", "sales"]].copy()


def main():
    st.title("🛒 Retail Demand Forecasting")
    st.caption("Leakage-safe gradient boosting · walk-forward validated · with prediction intervals & SHAP")

    try:
        fc = load_forecaster()
    except FileNotFoundError:
        st.error("No trained model found. Run `python main.py` first to produce models/ and outputs/.")
        st.stop()

    meta = fc.metadata
    with st.sidebar:
        st.header("Forecast settings")
        store = st.selectbox("Store", fc.stores, index=0)
        family = st.selectbox("Product family", fc.families,
                              index=fc.families.index("GROCERY I") if "GROCERY I" in fc.families else 0)
        hist_max = fc.history["date"].max().date()
        default_start = (pd.Timestamp(hist_max) - pd.Timedelta(days=29)).date()
        start = st.date_input("Start date", value=default_start)
        end = st.date_input("End date", value=hist_max)
        promo = st.slider("Items on promotion (onpromotion)", 0, 100, 0)
        st.markdown("---")
        st.metric("Deployed model", meta.get("best_model", "?"))
        st.metric("Test P10–P90 coverage", meta.get("p10_p90_coverage", "?"))

    if start > end:
        st.warning("Start date must be on or before end date.")
        st.stop()

    dates = pd.date_range(start, end, freq="D")
    rows = pd.DataFrame({"store_nbr": store, "family": family,
                         "date": dates, "onpromotion": promo})

    with st.spinner("Forecasting…"):
        meta_df, X = fc.prepare(rows)
        pred = fc.predict(rows)

    actuals = load_actuals()
    a = actuals[(actuals.store_nbr == store) & (actuals.family == family)]
    pred = pred.merge(a[["date", "sales"]], on="date", how="left").rename(columns={"sales": "Actual"})

    # ── Forecast chart ───────────────────────────────────────────────────
    fig = go.Figure()
    if "Pred_P90" in pred:
        fig.add_trace(go.Scatter(x=pred.date, y=pred.Pred_P90, line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=pred.date, y=pred.Pred_P10, fill="tonexty",
                                 fillcolor="rgba(255,140,0,0.15)", line=dict(width=0),
                                 name="P10–P90 band"))
    fig.add_trace(go.Scatter(x=pred.date, y=pred.Predicted_Sales, name="Forecast",
                             line=dict(color="darkorange", width=2)))
    if pred["Actual"].notna().any():
        fig.add_trace(go.Scatter(x=pred.date, y=pred.Actual, name="Actual",
                                 line=dict(color="steelblue", width=2)))
    fig.update_layout(title=f"Store {store} · {family}", xaxis_title="Date",
                      yaxis_title="Unit sales", hovermode="x unified", height=430)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Forecast table")
        show = pred.copy()
        num_cols = show.select_dtypes("number").columns
        show[num_cols] = show[num_cols].round(2)   # round numerics only (dates untouched)
        st.dataframe(show, width="stretch", height=300)

    # ── SHAP explanation of one day ──────────────────────────────────────
    with c2:
        st.subheader("Why this forecast?")
        if hasattr(fc.best_model, "feature_importances_"):
            day = st.selectbox("Explain date", pred.date.dt.date.tolist(),
                               index=len(pred) - 1)
            idx = meta_df.index[meta_df.date.dt.date == day][0]
            try:
                base, contrib = explain_row(fc.best_model, X.iloc[[idx]])
                top = contrib.head(8)
                bar = go.Figure(go.Bar(
                    x=top.shap, y=top.feature, orientation="h",
                    marker_color=["#2E86C1" if v >= 0 else "#C0392B" for v in top.shap]))
                bar.update_layout(height=320, xaxis_title="SHAP impact on predicted units",
                                  yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(bar, width="stretch")
                st.caption(f"Base value: {base:.1f} units. Bars show each feature's push (+/−) on this day.")
            except Exception as e:
                st.info(f"SHAP explanation unavailable: {e}")
        else:
            st.info("SHAP explanation is available when the deployed model is tree-based.")

    # ── Model report ─────────────────────────────────────────────────────
    with st.expander("Model performance (walk-forward backtest)"):
        st.dataframe(pd.DataFrame(meta.get("backtest_summary", [])), width="stretch")


if __name__ == "__main__":
    main()
