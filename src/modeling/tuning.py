"""
Optional Optuna hyper-parameter search for XGBoost / LightGBM.

Runs a small time-aware search (train on history, score the last validation
window) and writes the best params to ``outputs/optuna_best_params.json`` so
they can be pasted into ``src/config.py``. Kept separate from ``main.py`` so the
core pipeline stays fast and deterministic.

Run:
    python -m src.tuning --model lightgbm --trials 30
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import optuna

from src.config import OUTPUT_DIR, TARGET, VAL_DAYS, RANDOM_STATE, EARLY_STOPPING_ROUNDS
from src.modeling.model_training import feature_columns
from src.modeling.evaluation import compute_metrics


def _load_split(parquet_path):
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    max_date = df["date"].max()
    val_start = max_date - pd.Timedelta(days=VAL_DAYS - 1)
    cols = feature_columns(df)
    tr = df[df["date"] < val_start]
    va = df[df["date"] >= val_start]
    return tr[cols], tr[TARGET], va[cols], va[TARGET]


def _objective_factory(model_name, Xtr, ytr, Xva, yva):
    import lightgbm as lgb
    import xgboost as xgb

    def objective(trial):
        if model_name == "lightgbm":
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 300, 900),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 255),
                max_depth=trial.suggest_int("max_depth", 4, 12),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                random_state=RANDOM_STATE, verbosity=-1, force_col_wise=True,
            )
            model = lgb.LGBMRegressor(**params)
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="rmse",
                      callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        else:
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 300, 900),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                max_depth=trial.suggest_int("max_depth", 4, 12),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                tree_method="hist", random_state=RANDOM_STATE,
            )
            model = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

        preds = np.clip(model.predict(Xva), 0, None)
        return compute_metrics(yva, preds)["RMSE"]

    return objective


def run(model_name="lightgbm", trials=30,
        parquet_path=f"{OUTPUT_DIR}/feature_engineered_dataset.parquet"):
    Xtr, ytr, Xva, yva = _load_split(parquet_path)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(_objective_factory(model_name, Xtr, ytr, Xva, yva),
                   n_trials=trials, show_progress_bar=False)

    result = {"model": model_name, "best_rmse": study.best_value,
              "best_params": study.best_params, "n_trials": trials}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = f"{OUTPUT_DIR}/optuna_best_params.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Best {model_name} RMSE={study.best_value:.4f}")
    print(json.dumps(study.best_params, indent=2))
    print(f"Saved → {out_path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lightgbm", "xgboost"], default="lightgbm")
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args()
    run(args.model, args.trials)
