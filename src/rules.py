"""Phase 5 (Tier 1): Deterministic physics-based sanity rules.

Rules flag clear physical or sensor-freeze violations before ML runs:
  1. pm25_gt_pm10:       PM2.5 > PM10 (fine particulate cannot exceed total <=10um)
  2. negative_value:     Any pollutant reading < 0
  3. zero_rolling_std6h: rolling_std_6h == 0 (sensor completely frozen for >= 6h)
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd


RULE_NAMES: list[str] = ["pm25_gt_pm10", "negative_value", "zero_rolling_std6h"]


def check_physics_rules(row: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate Tier 1 physics rules on a single observation dict/Series.

    Returns:
        (is_flagged, list_of_triggered_rule_names)
    """
    reasons: list[str] = []

    pm25 = row.get("PM2.5")
    pm10 = row.get("PM10")
    no2 = row.get("NO2")
    co = row.get("CO")
    rstd = row.get("rolling_std_6h")

    if pd.notna(pm25) and pd.notna(pm10) and float(pm25) > float(pm10):
        reasons.append("pm25_gt_pm10")

    neg_hit = False
    for val in (pm25, pm10, no2, co):
        if pd.notna(val) and float(val) < 0.0:
            neg_hit = True
            break
    if neg_hit:
        reasons.append("negative_value")

    if pd.notna(rstd) and abs(float(rstd)) <= 1e-9:
        reasons.append("zero_rolling_std6h")

    return (len(reasons) > 0), reasons


def apply_physics_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized Tier 1 rule evaluation returning boolean columns per rule + tier1_flag."""
    out = pd.DataFrame(index=df.index)
    out["pm25_gt_pm10"] = df["PM2.5"].notna() & df["PM10"].notna() & (df["PM2.5"] > df["PM10"])

    neg = (df["PM2.5"] < 0) | (df["PM10"] < 0) | (df["NO2"] < 0)
    if "CO" in df.columns:
        neg = neg | (df["CO"].fillna(0) < 0)
    out["negative_value"] = neg.fillna(False)

    out["zero_rolling_std6h"] = (
        df["rolling_std_6h"].notna() & (df["rolling_std_6h"].abs() <= 1e-9)
    )
    out["tier1_flag"] = out[RULE_NAMES].any(axis=1)
    return out
