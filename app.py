"""Fake AQI Detector — 3-Tab Interactive Streamlit Dashboard.

Tabs:
  1. Delhi-NCR City Audit (cached hourly station data + Folium map, no live API calls)
  2. Tampering Simulator (interactive sliders, presets, Trust Score, SHAP waterfall)
  3. Model Insights (saved ROC, confusion matrix, SHAP importance, per-attack metrics)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from streamlit_folium import st_folium
from xgboost import XGBClassifier

from src import config
from src.rules import apply_physics_rules, check_physics_rules

st.set_page_config(
    page_title="Fake AQI Detector | Delhi-NCR",
    page_icon="🌫️",
    layout="wide",
)


def _resolve_artifacts() -> tuple[Path, Path, Path, Path, Path]:
    """Use final full-Delhi artifacts when present, else partial test artifacts."""
    if config.MODEL_PATH.exists() and (config.MODELS_DIR / "model_meta.json").exists():
        model_path = config.MODEL_PATH
        meta_path = config.MODELS_DIR / "model_meta.json"
        metrics_path = config.METRICS_PATH
        plots_dir = config.PLOTS_DIR
    else:
        model_path = config.MODELS_DIR / "xgb_partial.json"
        meta_path = config.MODELS_DIR / "model_meta_partial.json"
        metrics_path = config.MODELS_DIR / "metrics_partial.json"
        plots_dir = config.MODELS_DIR / "plots_partial"

    if config.FEATURES_DATA_PATH.exists():
        data_path = config.FEATURES_DATA_PATH
    elif (config.FALLBACK_DATA_DIR / "delhi_audit_sample.csv").exists():
        data_path = config.FALLBACK_DATA_DIR / "delhi_audit_sample.csv"
    else:
        data_path = config.PROCESSED_DATA_DIR / "features_partial.csv"

    return model_path, meta_path, metrics_path, plots_dir, data_path


@st.cache_resource
def load_model_and_explainer(model_path_str: str, meta_path_str: str):
    """Load trained XGBClassifier, metadata, and SHAP TreeExplainer once."""
    with Path(meta_path_str).open("r", encoding="utf-8") as f:
        meta = json.load(f)
    model = XGBClassifier()
    model.load_model(model_path_str)
    explainer = shap.TreeExplainer(model)
    return model, meta, explainer


@st.cache_data
def load_metrics(metrics_path_str: str) -> dict[str, Any]:
    with Path(metrics_path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_cached_audit_data(data_path_str: str) -> pd.DataFrame:
    df = pd.read_csv(data_path_str)
    df["station_id"] = df["station_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)
    return df


def _init_sim_state() -> None:
    defaults = {
        "sim_pm25": 165.0,
        "sim_pm10": 290.0,
        "sim_neighbor_pm25": 170.0,
        "sim_no2": 62.0,
        "sim_wind": 5.5,
        "sim_rain": 0.0,
        "sim_rh": 58.0,
        "sim_std6": 18.0,
        "sim_pct1h": 0.04,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset_sprinkler() -> None:
    st.session_state.sim_pm25 = 42.0
    st.session_state.sim_pm10 = 72.0
    st.session_state.sim_neighbor_pm25 = 185.0
    st.session_state.sim_no2 = 78.0
    st.session_state.sim_wind = 4.2
    st.session_state.sim_rain = 0.0
    st.session_state.sim_rh = 55.0
    st.session_state.sim_std6 = 24.0
    st.session_state.sim_pct1h = -0.72


def _apply_preset_flatline() -> None:
    st.session_state.sim_pm25 = 112.0
    st.session_state.sim_pm10 = 240.0
    st.session_state.sim_neighbor_pm25 = 160.0
    st.session_state.sim_no2 = 54.0
    st.session_state.sim_wind = 6.0
    st.session_state.sim_rain = 0.0
    st.session_state.sim_rh = 60.0
    st.session_state.sim_std6 = 0.0
    st.session_state.sim_pct1h = 0.0


def _apply_preset_heavy_rain() -> None:
    st.session_state.sim_pm25 = 45.0
    st.session_state.sim_pm10 = 85.0
    st.session_state.sim_neighbor_pm25 = 52.0
    st.session_state.sim_no2 = 28.0
    st.session_state.sim_wind = 22.0
    st.session_state.sim_rain = 16.0
    st.session_state.sim_rh = 92.0
    st.session_state.sim_std6 = 30.0
    st.session_state.sim_pct1h = -0.65


def _apply_preset_genuine() -> None:
    st.session_state.sim_pm25 = 165.0
    st.session_state.sim_pm10 = 290.0
    st.session_state.sim_neighbor_pm25 = 170.0
    st.session_state.sim_no2 = 62.0
    st.session_state.sim_wind = 5.5
    st.session_state.sim_rain = 0.0
    st.session_state.sim_rh = 58.0
    st.session_state.sim_std6 = 18.0
    st.session_state.sim_pct1h = 0.04


def render_tab1_audit(
    model: XGBClassifier,
    feature_names: list[str],
    split_ts_str: str,
    data_path: Path,
) -> None:
    st.subheader("Delhi-NCR Cached Station Audit")
    st.caption(
        f"Offline audit over cached Delhi-NCR OpenAQ + Open-Meteo features (`{data_path.name}`). "
        "Green markers indicate genuine readings; red markers indicate Tier 1 or Tier 2 flags."
    )

    df = load_cached_audit_data(str(data_path))
    split_ts = pd.Timestamp(split_ts_str)
    test_df = df[df["timestamp"] >= split_ts].copy()
    if test_df.empty:
        test_df = df.copy()

    # Summarize hours with highest flagged activity so user can inspect interesting timestamps easily
    ts_fake_counts = (
        test_df.groupby("timestamp")["is_fake"]
        .sum()
        .sort_index(ascending=False)
    )
    attack_hours = ts_fake_counts[ts_fake_counts > 0].index.tolist()
    all_hours = ts_fake_counts.index.tolist()

    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        only_attack_hours = st.checkbox(
            "Filter to hours containing injected tampering",
            value=bool(attack_hours),
        )
    hour_choices = attack_hours if (only_attack_hours and attack_hours) else all_hours
    with col_f2:
        selected_ts = st.selectbox(
            "Select Audit Timestamp (IST)",
            options=hour_choices[:300],
            format_func=lambda ts: ts.strftime("%Y-%m-%d %H:%M IST"),
        )

    hour_df = test_df[test_df["timestamp"] == selected_ts].copy().reset_index(drop=True)
    t1 = apply_physics_rules(hour_df)
    probs = model.predict_proba(hour_df[feature_names])[:, 1]
    hour_df["fake_prob"] = probs
    hour_df["trust_score_pct"] = (1.0 - probs) * 100.0
    hour_df["tier1_flag"] = t1["tier1_flag"]
    hour_df["tier2_flag"] = probs >= 0.5
    hour_df["suspected_fake"] = hour_df["tier1_flag"] | hour_df["tier2_flag"]

    def _reason_str(idx: int) -> str:
        reasons = []
        if t1.loc[idx, "pm25_gt_pm10"]:
            reasons.append("PM2.5 > PM10")
        if t1.loc[idx, "negative_value"]:
            reasons.append("Negative reading")
        if t1.loc[idx, "zero_rolling_std6h"]:
            reasons.append("6h Flatline (std=0)")
        if hour_df.loc[idx, "tier2_flag"]:
            reasons.append(f"XGBoost P(fake)={hour_df.loc[idx, 'fake_prob']:.2f}")
        return "; ".join(reasons) if reasons else "Passed"

    hour_df["detection_reason"] = [_reason_str(i) for i in range(len(hour_df))]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Stations at Hour", f"{len(hour_df)}")
    k2.metric("Suspected Fake Stations", f"{int(hour_df['suspected_fake'].sum())}")
    k3.metric("Genuine Stations", f"{int((~hour_df['suspected_fake']).sum())}")
    k4.metric("Median City Trust Score", f"{hour_df['trust_score_pct'].median():.1f}%")

    # Render Folium map centered on Delhi-NCR
    delhi_cfg = config.CITIES["Delhi-NCR"]
    fmap = folium.Map(
        location=[delhi_cfg["center_lat"], delhi_cfg["center_lon"]],
        zoom_start=10,
        tiles="CartoDB positron",
    )

    for _, row in hour_df.iterrows():
        flagged = bool(row["suspected_fake"])
        color = "red" if flagged else "green"
        popup_html = (
            f"<b>{row['station_name']}</b><br>"
            f"Status: <b>{'SUSPECTED FAKE' if flagged else 'GENUINE'}</b><br>"
            f"Reported PM2.5: {row['PM2.5']:.1f} µg/m³<br>"
            f"Expected Neighbor PM2.5: {row['neighbor_pm25_expected']:.1f} µg/m³<br>"
            f"Trust Score: {row['trust_score_pct']:.1f}%<br>"
            f"Reason: {row['detection_reason']}<br>"
            f"Ground Truth: {row['attack_type']}"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.82,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{row['station_name']} ({'FAKE' if flagged else 'OK'})",
        ).add_to(fmap)

    st_folium(fmap, width=None, height=470, returned_objects=[])

    st.markdown("#### Flagged Stations Table")
    flagged_df = hour_df[hour_df["suspected_fake"]].sort_values("fake_prob", ascending=False)
    if flagged_df.empty:
        st.success("All stations at this timestamp appear genuine.")
    else:
        display_cols = [
            "station_id",
            "station_name",
            "PM2.5",
            "PM10",
            "NO2",
            "neighbor_pm25_expected",
            "spatial_deviation",
            "trust_score_pct",
            "detection_reason",
            "attack_type",
        ]
        st.dataframe(
            flagged_df[display_cols].round(2),
            use_container_width=True,
            hide_index=True,
        )


def render_tab2_simulator(
    model: XGBClassifier,
    feature_names: list[str],
    explainer: shap.TreeExplainer,
) -> None:
    st.subheader("Interactive Tampering Simulator & SHAP Explanation")
    st.caption(
        "Adjust sensor and environmental inputs—or trigger a preset attack—to inspect "
        "Tier 1 physics rules, the Trust Score, and the per-prediction SHAP waterfall chart."
    )
    _init_sim_state()

    p1, p2, p3, p4 = st.columns(4)
    p1.button("Simulate Water Sprinkler", on_click=_apply_preset_sprinkler, use_container_width=True)
    p2.button("Simulate Flatline", on_click=_apply_preset_flatline, use_container_width=True)
    p3.button("Heavy Rain (genuine)", on_click=_apply_preset_heavy_rain, use_container_width=True)
    p4.button("Reset to Genuine", on_click=_apply_preset_genuine, use_container_width=True)

    c_left, c_right = st.columns([1.05, 1.35])

    with c_left:
        st.markdown("#### Sensor & Neighbor Inputs")
        pm25 = st.slider("Reported PM2.5 (µg/m³)", 0.0, 500.0, key="sim_pm25", step=1.0)
        pm10 = st.slider("Reported PM10 (µg/m³)", 0.0, 700.0, key="sim_pm10", step=1.0)
        nbr_pm25 = st.slider("Neighbor Avg PM2.5 (µg/m³)", 0.0, 500.0, key="sim_neighbor_pm25", step=1.0)
        no2 = st.slider("Reported NO2 (µg/m³)", 0.0, 250.0, key="sim_no2", step=1.0)
        wind = st.slider("Wind Speed 10m (km/h)", 0.0, 40.0, key="sim_wind", step=0.2)
        rain = st.slider("Rainfall / Precipitation (mm)", 0.0, 30.0, key="sim_rain", step=0.1)

        with st.expander("Advanced Temporal & Humidity Controls"):
            rh = st.slider("Relative Humidity 2m (%)", 5.0, 100.0, key="sim_rh", step=1.0)
            std6 = st.slider("6h Rolling Std of PM2.5", 0.0, 100.0, key="sim_std6", step=0.5)
            pct1h = st.slider("1h Fractional Change", -1.0, 3.0, key="sim_pct1h", step=0.02)

    # Assemble single-row feature vector matching training pipeline
    row_all = {
        "PM2.5": pm25,
        "PM10": pm10,
        "NO2": no2,
        "CO": 1.0,
        "neighbor_pm25_expected": nbr_pm25,
        "spatial_deviation": pm25 - nbr_pm25,
        "pm_ratio": pm25 / (pm10 + 1e-5),
        "pm_to_no2": pm25 / (no2 + 1e-5),
        "rolling_std_6h": std6,
        "pct_change_1h": pct1h,
        "wind_speed_10m": wind,
        "precipitation": rain,
        "relative_humidity_2m": rh,
    }
    X_one = pd.DataFrame([{col: row_all[col] for col in feature_names}])

    t1_flagged, t1_reasons = check_physics_rules(row_all)
    fake_prob = float(model.predict_proba(X_one)[0, 1])
    trust_score = (1.0 - fake_prob) * 100.0
    overall_fake = t1_flagged or (fake_prob >= 0.5)

    with c_right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Trust Score", f"{trust_score:.1f}%")
        m2.metric("XGBoost P(Fake)", f"{fake_prob * 100:.1f}%")
        m3.metric("Verdict", "SUSPECTED FAKE" if overall_fake else "GENUINE")

        if t1_flagged:
            st.error(f"Tier 1 Physics Rule Triggered: {', '.join(t1_reasons)}")
        elif fake_prob >= 0.5:
            st.warning("Tier 1 passed, but Tier 2 XGBoost flagged multi-feature anomaly.")
        else:
            st.success("Passed both Tier 1 physics rules and Tier 2 XGBoost detector.")

        st.markdown("#### SHAP Waterfall Explanation")
        exp = explainer(X_one)
        fig = plt.figure(figsize=(7.5, 4.5))
        shap.plots.waterfall(exp[0], show=False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def render_tab3_insights(metrics: dict[str, Any], plots_dir: Path) -> None:
    st.subheader("Model Insights & Chronological Hold-Out Evaluation")
    meta = metrics["model_meta"]
    t2 = metrics["tier2_ml_overall"]
    comb = metrics["combined_overall"]
    ablation = meta["ablation"]

    st.info(
        f"**Selected Feature Set:** `{meta['selected_variant']}` ({len(meta['feature_names'])} features) — "
        f"{ablation['decision_reason']}.  \n"
        f"**Chronological Split:** Train `< {meta['split_timestamp'][:10]}` ({meta['train_rows']:,} rows) | "
        f"Test `>= {meta['split_timestamp'][:10]}` ({meta['test_rows']:,} rows)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tier 2 ROC-AUC", f"{t2['roc_auc']:.4f}")
    k2.metric("Tier 2 F1", f"{t2['f1']:.4f}")
    k3.metric("Combined Pipeline F1", f"{comb['f1']:.4f}")
    k4.metric("Combined Recall", f"{comb['recall']:.4f}")

    st.markdown("#### Raw `PM2.5` Ablation Comparison (Tier 2 XGBoost Alone)")
    ab_df = pd.DataFrame(
        [
            {"Variant": "Without raw PM2.5 (9 features)", **ablation["without_raw_pm25"]},
            {"Variant": "With raw PM2.5 (10 features)", **ablation["with_raw_pm25"]},
        ]
    )
    st.dataframe(ab_df.round(4), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Per-Attack ML Metrics (Tier 2 Alone)")
        ml_rows = [
            {
                "Attack Type": atk,
                "Test Rows": info["attack_rows"],
                "P (Matched Prev)": info.get("precision_matched_prev", info.get("precision", np.nan)),
                "P (vs All Clean)": info.get("precision_vs_all_clean", info.get("precision", np.nan)),
                "Recall": info["recall"],
                "ROC-AUC": info.get("roc_auc", np.nan),
            }
            for atk, info in metrics["tier2_ml_per_attack"].items()
        ]
        st.dataframe(pd.DataFrame(ml_rows).round(4), use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### Per-Attack Metrics (Combined Tier 1 + Tier 2)")
        comb_rows = [
            {
                "Attack Type": atk,
                "Test Rows": info["attack_rows"],
                "P (Matched Prev)": info.get("precision_matched_prev", info.get("precision", np.nan)),
                "P (vs All Clean)": info.get("precision_vs_all_clean", info.get("precision", np.nan)),
                "Recall": info["recall"],
                "F1 (vs All Clean)": info["f1"],
            }
            for atk, info in metrics["combined_per_attack"].items()
        ]
        st.dataframe(pd.DataFrame(comb_rows).round(4), use_container_width=True, hide_index=True)

    st.caption(
        "Note: `P (vs All Clean)` compares one attack subset against all clean test rows "
        "(lower attack prevalence); `P (Matched Prev)` scales clean false positives by each "
        "attack's share of total fake rows so it is directly comparable to overall Precision."
    )

    st.markdown("#### Tier 1 Physics Rules Audit (Clean False Positives vs Fake Catches)")
    t1_rows = [
        {
            "Rule": rname,
            "Clean Rows Flagged": info["clean_rows_flagged"],
            "Clean % Flagged": info["clean_pct_flagged"],
            "Fake Rows Caught": info["fake_rows_flagged"],
            "Fake % Caught": info["fake_pct_flagged"],
        }
        for rname, info in metrics["tier1_rule_breakdown"].items()
    ]
    st.dataframe(pd.DataFrame(t1_rows).round(3), use_container_width=True, hide_index=True)

    st.markdown("#### Diagnostic Plots")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        if (plots_dir / "roc_curve.png").exists():
            st.image(str(plots_dir / "roc_curve.png"), caption="ROC Curve")
        if (plots_dir / "feature_importance.png").exists():
            st.image(str(plots_dir / "feature_importance.png"), caption="Global SHAP Feature Importance")
    with p_col2:
        if (plots_dir / "confusion_matrix.png").exists():
            st.image(str(plots_dir / "confusion_matrix.png"), caption="Confusion Matrices")
        if (plots_dir / "shap_summary.png").exists():
            st.image(str(plots_dir / "shap_summary.png"), caption="SHAP Beeswarm Summary")


def main() -> None:
    st.title("Fake AQI Detector — Sensor Tampering & Fault Detection")
    model_path, meta_path, metrics_path, plots_dir, data_path = _resolve_artifacts()

    if not model_path.exists() or not meta_path.exists() or not metrics_path.exists():
        st.error("Model artifacts not found. Run `src/train.py` and `src/evaluate.py` first.")
        st.stop()

    model, meta, explainer = load_model_and_explainer(str(model_path), str(meta_path))
    metrics = load_metrics(str(metrics_path))

    if model_path.name == "xgb_partial.json":
        st.warning("Displaying partial-station preview artifacts while full Delhi-NCR collection finishes.")

    tab1, tab2, tab3 = st.tabs(
        ["🗺️ Live / Cached Delhi Audit", "🧪 Tampering Simulator", "📊 Model Insights"]
    )

    with tab1:
        if data_path.exists():
            render_tab1_audit(model, meta["feature_names"], meta["split_timestamp"], data_path)
        else:
            st.error("Cached feature dataset not found.")

    with tab2:
        render_tab2_simulator(model, meta["feature_names"], explainer)

    with tab3:
        render_tab3_insights(metrics, plots_dir)


if __name__ == "__main__":
    main()
