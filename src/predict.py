"""
Inference module — turns the trained artefacts into an actual forecaster.

Loads ``models/best_model.pkl`` (+ quantile models + encoders + the pre-feature
``master`` history), reconstructs the SAME leakage-safe feature pipeline for the
requested rows, and returns point forecasts with P10–P90 intervals.

CLI demo (run from the project root):
    python -m src.predict --store 1 --family GROCERY\\ I --start 2017-08-01 --end 2017-08-15
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_DIR, OUTPUT_DIR, QUANTILES
from src.features.feature_engineering import transform_features
from src.modeling.intervals import predict_intervals

KEY = ["store_nbr", "family", "date"]


class Forecaster:
    """Loads artefacts once and serves forecasts for arbitrary (store, family,
    date) rows, rebuilding features from historical data."""

    def __init__(self, model_dir=MODEL_DIR, history_path=None):
        self.best_model = joblib.load(os.path.join(model_dir, "best_model.pkl"))
        self.encoders = joblib.load(os.path.join(model_dir, "label_encoders.pkl"))
        qpath = os.path.join(model_dir, "quantile_models.pkl")
        self.quantile_models = joblib.load(qpath) if os.path.exists(qpath) else None
        with open(os.path.join(model_dir, "model_metadata.json"), encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.feature_cols = self.metadata["feature_columns"]

        history_path = history_path or os.path.join(OUTPUT_DIR, "master_dataset.parquet")
        self.history = pd.read_parquet(history_path)
        self.history["date"] = pd.to_datetime(self.history["date"])
        self.families = sorted(self.history["family"].unique().tolist())
        self.stores = sorted(self.history["store_nbr"].unique().tolist())
        self._store_meta = (
            self.history[["store_nbr", "city", "state", "type", "cluster"]]
            .drop_duplicates("store_nbr")
        )
        date_cols = ["date", "dcoilwtico", "holiday_type", "holiday_locale",
                     "holiday_locale_name", "holiday_description",
                     "transferred", "is_transferred_holiday"]
        self._date_meta = self.history[date_cols].drop_duplicates("date")

    def prepare(self, rows: pd.DataFrame):
        """Reconstruct features for the requested rows.
        Returns (meta_df, X) where X is the model-ready feature matrix aligned
        with meta_df (store_nbr, family[decoded], date, onpromotion)."""
        rows = self._normalise(rows)
        combined = self._assemble(rows)
        feats = transform_features(combined, self.encoders)
        targets = feats[feats["_target"]].sort_values(KEY).reset_index(drop=True)
        X = targets[self.feature_cols]
        meta = targets[["store_nbr", "family", "date", "onpromotion"]].copy()
        meta["family"] = self._decode_family(meta["family"])
        return meta, X

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """rows: DataFrame with store_nbr, family, date (+ optional onpromotion).
        Returns the rows with Predicted_Sales and P10/P50/P90 columns."""
        meta, X = self.prepare(rows)
        out = meta.copy()
        out["Predicted_Sales"] = np.clip(self.best_model.predict(X), 0, None)
        if self.quantile_models is not None:
            q = predict_intervals(self.quantile_models, X, QUANTILES)
            out["Pred_P10"], out["Pred_P50"], out["Pred_P90"] = q[:, 0], q[:, 1], q[:, 2]
        return out.sort_values(["store_nbr", "date"]).reset_index(drop=True)

    def _normalise(self, rows):
        rows = rows.copy()
        required = {"store_nbr", "family", "date"}
        missing = required - set(rows.columns)
        if missing:
            raise ValueError(f"Input rows missing required column(s): {sorted(missing)}")
        if len(rows) == 0:
            raise ValueError("Input rows are empty — nothing to forecast.")
        rows["date"] = pd.to_datetime(rows["date"])

        bad_fam = sorted(set(rows["family"]) - set(self.families))
        if bad_fam:
            raise ValueError(
                f"Unknown product family {bad_fam}. Valid families: {self.families}")
        bad_store = sorted(set(rows["store_nbr"]) - set(self.stores))
        if bad_store:
            raise ValueError(
                f"Unknown store_nbr {bad_store}. Valid stores: {self.stores[0]}–{self.stores[-1]}")

        if "onpromotion" not in rows.columns:
            rows["onpromotion"] = 0
        return rows[["store_nbr", "family", "date", "onpromotion"]]

    def _assemble(self, rows):
        """Combine history with the requested rows and flag the targets.

        Only the requested store×family series are taken from history. Lag and
        rolling features are computed within each store×family group, so other
        series can never affect them — restricting to the requested series gives
        identical features while avoiding a full-history feature rebuild (this is
        the difference between processing ~thousands of rows and ~millions).

        Existing (store, family, date) rows are flagged in-place; genuinely new
        (future) rows are appended with the requested onpromotion and NaN sales
        so their lag/rolling features draw only on prior history."""
        pairs = rows[["store_nbr", "family"]].drop_duplicates()
        hist_pairs = pd.MultiIndex.from_frame(self.history[["store_nbr", "family"]])
        hist = self.history[hist_pairs.isin(pd.MultiIndex.from_frame(pairs))].copy()
        hist["_target"] = False

        key_index = pd.MultiIndex.from_frame(rows[KEY])
        hist_index = pd.MultiIndex.from_frame(hist[KEY])
        exists = hist_index.isin(key_index)
        hist.loc[exists, "_target"] = True

        present = set(map(tuple, hist.loc[exists, KEY].to_numpy()))
        future = rows[~rows[KEY].apply(tuple, axis=1).isin(present)].copy()
        if len(future):
            future = (future
                      .merge(self._store_meta, on="store_nbr", how="left")
                      .merge(self._date_meta, on="date", how="left"))
            future["sales"] = np.nan
            future["transactions"] = np.nan
            if "id" in self.history.columns:
                future["id"] = np.nan
            future["holiday_type"] = future["holiday_type"].fillna("Work Day")
            for c in ["holiday_locale", "holiday_locale_name", "holiday_description"]:
                future[c] = future[c].fillna("None")
            future["dcoilwtico"] = future["dcoilwtico"].fillna(
                self.history["dcoilwtico"].dropna().iloc[-1])
            for c in ["transferred", "is_transferred_holiday"]:
                future[c] = future[c].fillna(0).astype(int)
            future["_target"] = True
            hist = pd.concat([hist, future.reindex(columns=hist.columns)], ignore_index=True)
        return hist

    def _decode_family(self, encoded):
        le = self.encoders["family"]
        return le.inverse_transform(np.asarray(encoded, dtype=int))


def _cli():
    p = argparse.ArgumentParser(description="Forecast sales for a store/family/date range.")
    p.add_argument("--store", type=int, required=True)
    p.add_argument("--family", type=str, required=True)
    p.add_argument("--start", type=str, required=True)
    p.add_argument("--end", type=str, required=True)
    p.add_argument("--onpromotion", type=int, default=0)
    args = p.parse_args()

    fc = Forecaster()
    dates = pd.date_range(args.start, args.end, freq="D")
    if len(dates) == 0:
        raise SystemExit(f"Empty date range: --start {args.start} is after --end {args.end}.")
    rows = pd.DataFrame({
        "store_nbr": args.store, "family": args.family,
        "date": dates, "onpromotion": args.onpromotion,
    })
    try:
        result = fc.predict(rows)
    except ValueError as e:
        raise SystemExit(f"Error: {e}") from None
    pd.set_option("display.width", 120)
    print(result.to_string(index=False))


if __name__ == "__main__":
    _cli()
