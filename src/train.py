"""Phase 5 (Tier 2 Training): Chronological XGBoost detector + raw PM2.5 ablation.

Trains two XGBoost classifiers on the exact same 80/20 time-based split:
  1. without_raw_pm25: 9 engineered spatial/ratio/temporal/weather features
  2. with_raw_pm25:    above 9 features + raw PM2.5

Compares both on the 20% chronological holdout, selects the final model
(keeping raw PM2.5 only if it clearly improves test metrics), and saves
models/xgb_detector.json + models/model_meta.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src import config


def verify_no_split_straddling(df: pd.DataFrame, split_ts: pd.Timestamp) -> None:
    """Assert that no contiguous injected window crosses the train/test boundary."""
    straddling = 0
    for sid, sdf in df.groupby("station_id", sort=False):
        sdf = sdf.sort_values("timestamp")
        before = sdf[sdf["timestamp"] < split_ts]
        after = sdf[sdf["timestamp"] >= split_ts]
        if before.empty or after.empty:
            continue
        last_b = before.iloc[-1]
        first_a = after.iloc[0]
        gap_hours = (first_a["timestamp"] - last_b["timestamp"]).total_seconds() / 3600.0
        if last_b["is_fake"] == 1 and first_a["is_fake"] == 1 and gap_hours <= 1.5:
            straddling += 1
    if straddling > 0:
        raise AssertionError(f"Detected {straddling} stations with injected windows crossing {split_ts}!")


def fit_and_score_xgb(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    scale_pos_weight: float,
) -> tuple[XGBClassifier, dict[str, float]]:
    """Fit XGBClassifier with imbalance weighting and evaluate on test_df."""
    model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        eval_metric="logloss",
    )
    model.fit(train_df[feature_cols], train_df["is_fake"])

    probs = model.predict_proba(test_df[feature_cols])[:, 1]
    preds = (probs >= 0.5).astype(int)
    y_true = test_df["is_fake"].to_numpy()

    metrics = {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
    }
    return model, metrics


def train_pipeline(
    features_path: Path,
    model_path: Path,
    meta_path: Path,
) -> dict[str, Any]:
    """Run chronological 80/20 split training and raw-PM2.5 ablation."""
    df = pd.read_csv(features_path)
    df["station_id"] = df["station_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)
    df = df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    split_ts = config.get_split_timestamp()

    verify_no_split_straddling(df, split_ts)

    train_df = df[df["timestamp"] < split_ts].reset_index(drop=True)
    test_df = df[df["timestamp"] >= split_ts].reset_index(drop=True)

    n_neg = int((train_df["is_fake"] == 0).sum())
    n_pos = int((train_df["is_fake"] == 1).sum())
    scale_pos_weight = float(n_neg / max(1, n_pos))

    model_no_raw, metrics_no_raw = fit_and_score_xgb(
        train_df, test_df, config.FEATURES_BASE, scale_pos_weight
    )
    model_with_raw, metrics_with_raw = fit_and_score_xgb(
        train_df, test_df, config.FEATURES_WITH_RAW_PM25, scale_pos_weight
    )

    # Keep raw PM2.5 only if it clearly improves both F1 and ROC-AUC (or >= 0.01 gain)
    f1_gain = metrics_with_raw["f1"] - metrics_no_raw["f1"]
    auc_gain = metrics_with_raw["roc_auc"] - metrics_no_raw["roc_auc"]
    keep_raw = (f1_gain >= 0.005 and auc_gain >= 0.005) or (max(f1_gain, auc_gain) >= 0.01 and min(f1_gain, auc_gain) >= 0.0)

    if keep_raw:
        chosen_variant = "with_raw_pm25"
        chosen_model = model_with_raw
        chosen_features = config.FEATURES_WITH_RAW_PM25
    else:
        chosen_variant = "without_raw_pm25"
        chosen_model = model_no_raw
        chosen_features = config.FEATURES_BASE

    model_path.parent.mkdir(parents=True, exist_ok=True)
    chosen_model.save_model(model_path)

    # Also save the alternate model temporarily inside meta or retrain only if needed;
    # evaluate.py can plot ROC comparison using stored comparison or quick check.
    meta = {
        "selected_variant": chosen_variant,
        "feature_names": chosen_features,
        "split_timestamp": split_ts.isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fake_rate": float(train_df["is_fake"].mean()),
        "test_fake_rate": float(test_df["is_fake"].mean()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "ablation": {
            "without_raw_pm25": metrics_no_raw,
            "with_raw_pm25": metrics_with_raw,
            "f1_gain_with_raw": round(f1_gain, 5),
            "auc_gain_with_raw": round(auc_gain, 5),
            "decision_reason": (
                "Kept raw PM2.5 (clear test improvement)"
                if keep_raw
                else "Dropped raw PM2.5 (no clear gain; cleaner generalization)"
            ),
        },
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 68)
    print("PHASE 5: TRAINING & RAW PM2.5 ABLATION SUMMARY")
    print("=" * 68)
    print(f"Split timestamp: {split_ts}")
    print(f"Train rows: {len(train_df):,} (fake={train_df['is_fake'].mean()*100:.2f}%) | "
          f"Test rows: {len(test_df):,} (fake={test_df['is_fake'].mean()*100:.2f}%)")
    print(f"scale_pos_weight: {scale_pos_weight:.3f}")
    print("\nTest Set Comparison (Tier 2 XGBoost alone):")
    print(f"  WITHOUT raw PM2.5 (9 feats):  P={metrics_no_raw['precision']:.4f}  "
          f"R={metrics_no_raw['recall']:.4f}  F1={metrics_no_raw['f1']:.4f}  AUC={metrics_no_raw['roc_auc']:.4f}")
    print(f"  WITH    raw PM2.5 (10 feats): P={metrics_with_raw['precision']:.4f}  "
          f"R={metrics_with_raw['recall']:.4f}  F1={metrics_with_raw['f1']:.4f}  AUC={metrics_with_raw['roc_auc']:.4f}")
    print(f"\nSelected model: {chosen_variant} -> {meta['ablation']['decision_reason']}")
    print(f"Saved model: {model_path}")
    print(f"Saved meta:  {meta_path}")
    print("=" * 68 + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost fake-AQI detector.")
    parser.add_argument("--features", type=Path, default=config.FEATURES_DATA_PATH)
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--meta", type=Path, default=config.MODELS_DIR / "model_meta.json")
    args = parser.parse_args()
    train_pipeline(args.features, args.model, args.meta)


if __name__ == "__main__":
    main()
