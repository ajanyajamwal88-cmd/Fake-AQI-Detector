"""Phase 5 (Evaluation & SHAP): Tier 1 audit, Tier 2 per-attack metrics, combined pipeline, and plots.

Generates:
  - models/model_metrics.json (used by Streamlit Tab 3)
  - models/plots/roc_curve.png
  - models/plots/confusion_matrix.png
  - models/plots/feature_importance.png
  - models/plots/shap_summary.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src import config
from src.rules import RULE_NAMES, apply_physics_rules


def _classification_summary(y_true: np.ndarray, preds: np.ndarray, probs: np.ndarray | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    out: dict[str, Any] = {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    if probs is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, probs))
    return out


def _per_attack_metrics(
    test_df: pd.DataFrame,
    preds: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate detection against clean rows separately for each attack_type.

    Reports both:
      - precision_vs_all_clean: TP_a / (TP_a + FP_all_clean) using ALL clean test rows
        (lower effective prevalence because only 1 of 3 attack types is included).
      - precision_matched_prev: TP_a / (TP_a + FP_all_clean * (n_a / n_all_fake)),
        scaling clean false positives proportionally to attack share so precision is
        directly comparable with overall test precision.
    """
    results: dict[str, dict[str, Any]] = {}
    clean_mask = (test_df["attack_type"] == "none").to_numpy()
    total_fake = int((test_df["is_fake"] == 1).sum())
    fp_all_clean = int(((preds == 1) & clean_mask).sum())

    for atype in config.ATTACK_TYPES:
        atk_mask = (test_df["attack_type"] == atype).to_numpy()
        sub_mask = clean_mask | atk_mask
        y_sub = atk_mask[sub_mask].astype(int)
        p_sub = preds[sub_mask]
        prob_sub = probs[sub_mask] if probs is not None else None

        summary = _classification_summary(y_sub, p_sub, prob_sub)
        n_atk = int(atk_mask.sum())
        tp_atk = int(((preds == 1) & atk_mask).sum())
        scaled_fp = fp_all_clean * (n_atk / max(1, total_fake))

        summary["attack_rows"] = n_atk
        summary["clean_rows"] = int(clean_mask.sum())
        summary["precision_vs_all_clean"] = summary.pop("precision")
        summary["precision_matched_prev"] = float(tp_atk / max(1e-9, tp_atk + scaled_fp))
        summary["attack_recall"] = float(p_sub[y_sub == 1].mean()) if (y_sub == 1).any() else 0.0
        results[atype] = summary

    return results


def _plot_roc_curve(y_true: np.ndarray, probs: np.ndarray, auc_val: float, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.plot(fpr, tpr, lw=2.2, label=f"XGBoost Tier 2 (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Chronological 20% Test Split")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(
    cm_ml: np.ndarray, cm_comb: np.ndarray, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    titles = ["Tier 2: XGBoost Alone", "Combined: Tier 1 Rules + Tier 2 XGBoost"]
    for ax, cm, title in zip(axes, [cm_ml, cm_comb], titles):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Pred Clean (0)", "Pred Fake (1)"])
        ax.set_yticks([0, 1], ["True Clean (0)", "True Fake (1)"])
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(
    feature_names: list[str], mean_abs_shap: np.ndarray, out_path: Path
) -> None:
    order = np.argsort(mean_abs_shap)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh([feature_names[i] for i in order], mean_abs_shap[order], color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP value| (impact on fake-AQI log-odds)")
    ax.set_title("Global Feature Importance (SHAP)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_shap_summary(shap_vals: np.ndarray, X_sample: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.0, 5.2))
    shap.summary_plot(shap_vals, X_sample, show=False)
    plt.title("SHAP Summary (Test Sample)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_pipeline(
    features_path: Path,
    model_path: Path,
    meta_path: Path,
    metrics_out: Path,
    plots_dir: Path,
) -> dict[str, Any]:
    """Run full Tier 1, Tier 2, combined, and SHAP evaluation on the 20% test split."""
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_names: list[str] = meta["feature_names"]
    split_ts = pd.Timestamp(meta["split_timestamp"])

    df = pd.read_csv(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)
    test_df = df[df["timestamp"] >= split_ts].reset_index(drop=True)
    y_true = test_df["is_fake"].to_numpy()

    # 1. Tier 1 Physics Rules Evaluation
    t1_df = apply_physics_rules(test_df)
    t1_preds = t1_df["tier1_flag"].to_numpy(dtype=int)
    t1_overall = _classification_summary(y_true, t1_preds)

    clean_mask = y_true == 0
    fake_mask = y_true == 1
    tier1_rule_breakdown: dict[str, dict[str, Any]] = {}
    for rname in RULE_NAMES:
        col_vals = t1_df[rname].to_numpy(dtype=bool)
        clean_flagged = int((col_vals & clean_mask).sum())
        fake_flagged = int((col_vals & fake_mask).sum())
        tier1_rule_breakdown[rname] = {
            "clean_rows_flagged": clean_flagged,
            "clean_pct_flagged": float(clean_flagged / max(1, int(clean_mask.sum())) * 100.0),
            "fake_rows_flagged": fake_flagged,
            "fake_pct_flagged": float(fake_flagged / max(1, int(fake_mask.sum())) * 100.0),
        }

    # 2. Tier 2 XGBoost Alone
    model = XGBClassifier()
    model.load_model(model_path)
    t2_probs = model.predict_proba(test_df[feature_names])[:, 1]
    t2_preds = (t2_probs >= 0.5).astype(int)
    t2_overall = _classification_summary(y_true, t2_preds, t2_probs)
    t2_per_attack = _per_attack_metrics(test_df, t2_preds, t2_probs)

    # 3. Combined Two-Tier Pipeline (Tier 1 OR Tier 2)
    comb_preds = np.maximum(t1_preds, t2_preds)
    comb_probs = np.where(t1_preds == 1, 1.0, t2_probs)
    comb_overall = _classification_summary(y_true, comb_preds, comb_probs)
    comb_per_attack = _per_attack_metrics(test_df, comb_preds, comb_probs)

    # 4. SHAP TreeExplainer & Plots
    plots_dir.mkdir(parents=True, exist_ok=True)
    sample_n = min(2000, len(test_df))
    X_sample = test_df[feature_names].sample(n=sample_n, random_state=config.RANDOM_SEED)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[-1]
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    _plot_roc_curve(y_true, t2_probs, t2_overall["roc_auc"], plots_dir / "roc_curve.png")
    _plot_confusion_matrices(
        np.array(t2_overall["confusion_matrix"]),
        np.array(comb_overall["confusion_matrix"]),
        plots_dir / "confusion_matrix.png",
    )
    _plot_feature_importance(feature_names, mean_abs_shap, plots_dir / "feature_importance.png")
    _plot_shap_summary(shap_vals, X_sample, plots_dir / "shap_summary.png")

    shap_ranking = sorted(
        [
            {"feature": fname, "mean_abs_shap": round(float(val), 5)}
            for fname, val in zip(feature_names, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    metrics_payload = {
        "model_meta": meta,
        "test_clean_rows": int(clean_mask.sum()),
        "test_fake_rows": int(fake_mask.sum()),
        "tier1_overall": t1_overall,
        "tier1_rule_breakdown": tier1_rule_breakdown,
        "tier2_ml_overall": t2_overall,
        "tier2_ml_per_attack": t2_per_attack,
        "combined_overall": comb_overall,
        "combined_per_attack": comb_per_attack,
        "shap_importance": shap_ranking,
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n" + "=" * 72)
    print("PHASE 5: FULL EVALUATION REPORT (20% CHRONOLOGICAL HOLD-OUT)")
    print("=" * 72)
    print(f"Test rows: {len(test_df):,} | Clean: {int(clean_mask.sum()):,} | Fake: {int(fake_mask.sum()):,}")

    print("\n1. Tier 1 Physics Rules (Clean False Alarms vs Fake Catches):")
    print(f"   Overall Tier 1: P={t1_overall['precision']:.4f}  R={t1_overall['recall']:.4f}  F1={t1_overall['f1']:.4f}")
    for rname, rinfo in tier1_rule_breakdown.items():
        print(
            f"   - {rname:20s}: clean_flagged={rinfo['clean_rows_flagged']:,} "
            f"({rinfo['clean_pct_flagged']:.2f}%) | fake_caught={rinfo['fake_rows_flagged']:,} "
            f"({rinfo['fake_pct_flagged']:.2f}%)"
        )

    print("\n2. Tier 2 XGBoost Alone:")
    print(
        f"   Overall: P={t2_overall['precision']:.4f}  R={t2_overall['recall']:.4f}  "
        f"F1={t2_overall['f1']:.4f}  ROC-AUC={t2_overall['roc_auc']:.4f}"
    )
    print(f"   Confusion Matrix [[TN, FP], [FN, TP]]: {t2_overall['confusion_matrix']}")
    print("   Per-Attack Metrics (Tier 2 ML Alone; matched-prev P scales clean FPs by attack share):")
    for atype, m in t2_per_attack.items():
        print(
            f"   - {atype:18s} (n={m['attack_rows']:,}): P_matched={m['precision_matched_prev']:.4f}  "
            f"P_vs_all_clean={m['precision_vs_all_clean']:.4f}  "
            f"R={m['recall']:.4f}  F1_vs_all={m['f1']:.4f}  AUC={m.get('roc_auc', 0):.4f}"
        )

    print("\n3. Combined Two-Tier Pipeline (Tier 1 OR Tier 2):")
    print(
        f"   Overall: P={comb_overall['precision']:.4f}  R={comb_overall['recall']:.4f}  "
        f"F1={comb_overall['f1']:.4f}  ROC-AUC={comb_overall['roc_auc']:.4f}"
    )
    print(f"   Confusion Matrix [[TN, FP], [FN, TP]]: {comb_overall['confusion_matrix']}")
    print("   Per-Attack Metrics (Combined Pipeline):")
    for atype, m in comb_per_attack.items():
        print(
            f"   - {atype:18s} (n={m['attack_rows']:,}): P_matched={m['precision_matched_prev']:.4f}  "
            f"P_vs_all_clean={m['precision_vs_all_clean']:.4f}  "
            f"R={m['recall']:.4f}  F1_vs_all={m['f1']:.4f}"
        )

    print("\n4. Top SHAP Features:")
    for item in shap_ranking:
        print(f"   - {item['feature']:25s}: mean|SHAP|={item['mean_abs_shap']:.5f}")
    print(f"\nSaved metrics: {metrics_out}")
    print(f"Saved plots:   {plots_dir}")
    print("=" * 72 + "\n")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate two-tier detector and build SHAP plots.")
    parser.add_argument("--features", type=Path, default=config.FEATURES_DATA_PATH)
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--meta", type=Path, default=config.MODELS_DIR / "model_meta.json")
    parser.add_argument("--metrics", type=Path, default=config.METRICS_PATH)
    parser.add_argument("--plots", type=Path, default=config.PLOTS_DIR)
    args = parser.parse_args()
    evaluate_pipeline(args.features, args.model, args.meta, args.metrics, args.plots)


if __name__ == "__main__":
    main()
