"""Phase 4: Spatial, temporal, ratio, and weather feature engineering.

MUST run AFTER Phase 3 (inject_anomalies.py).
Uses:
- Precomputed pairwise Haversine station distance matrix.
- IDW baseline (k=3 nearest stations within 15 km, weight = 1 / (d^2 + eps))
  computed from neighbors' CLEAN PM2.5 values -> neighbor_pm25_expected & spatial_deviation.
- Observed (corrupted) cross-pollutant ratios & per-station temporal dynamics.
- Weather covariates from Open-Meteo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def haversine_distance_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Compute vectorized NxN pairwise Haversine distances in kilometers."""
    r = 6371.0
    lat_rad = np.radians(lats)[:, None]
    lon_rad = np.radians(lons)[:, None]
    dlat = lat_rad - lat_rad.T
    dlon = lon_rad - lon_rad.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * np.sin(dlon / 2.0) ** 2
    # Clip for floating-point safety near 1.0
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * r * np.arcsin(np.sqrt(a))


def compute_idw_neighbor_baseline(df: pd.DataFrame) -> pd.Series:
    """Compute neighbor_pm25_expected using up to N_NEIGHBORS clean peers within 15 km."""
    stations = (
        df[["station_id", "latitude", "longitude"]]
        .drop_duplicates("station_id")
        .sort_values("station_id")
        .reset_index(drop=True)
    )
    sids = stations["station_id"].tolist()
    dist_mat = haversine_distance_matrix(
        stations["latitude"].to_numpy(dtype=float),
        stations["longitude"].to_numpy(dtype=float),
    )

    # Pivot neighbors' CLEAN PM2.5 to (T_hours x N_stations)
    clean_pivot = df.pivot(index="timestamp", columns="station_id", values="PM2.5_clean")
    clean_pivot = clean_pivot.reindex(columns=sids)
    pm_mat = clean_pivot.to_numpy(dtype=float)

    expected_mat = np.full_like(pm_mat, np.nan, dtype=float)
    eps = 1e-6  # Guard against zero-distance division

    for i in range(len(sids)):
        dists = dist_mat[i].copy()
        dists[i] = np.inf  # Exclude self
        within_radius = np.where(dists <= config.NEIGHBOR_RADIUS_KM)[0]
        if len(within_radius) == 0:
            continue

        # Select up to N_NEIGHBORS nearest stations within 15 km
        nearest_order = within_radius[np.argsort(dists[within_radius])[: config.N_NEIGHBORS]]
        nbr_dists = dists[nearest_order]
        weights = 1.0 / (nbr_dists ** 2 + eps)

        nbr_vals = pm_mat[:, nearest_order]           # (T, k)
        valid_mask = ~np.isnan(nbr_vals)              # (T, k)
        w_active = valid_mask * weights[None, :]      # (T, k)
        w_sum = w_active.sum(axis=1)                  # (T,)
        weighted_num = np.where(valid_mask, nbr_vals, 0.0) @ weights

        has_nbr = w_sum > 0.0
        expected_mat[has_nbr, i] = weighted_num[has_nbr] / w_sum[has_nbr]

    expected_df = pd.DataFrame(
        expected_mat,
        index=clean_pivot.index,
        columns=pd.Index(sids, name="station_id"),
    )
    expected_long = (
        expected_df.stack(future_stack=True)
        .rename("neighbor_pm25_expected")
        .reset_index()
    )
    merged = df[["timestamp", "station_id"]].merge(
        expected_long, on=["timestamp", "station_id"], how="left"
    )
    return merged["neighbor_pm25_expected"]


def build_features(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Compute all spatial, ratio, temporal, and weather features on corrupted data."""
    df = pd.read_csv(input_path)
    df["station_id"] = df["station_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    raw_rows = len(df)

    # 1. Spatial IDW expected PM2.5 (from neighbors' CLEAN readings) & deviation
    df["neighbor_pm25_expected"] = compute_idw_neighbor_baseline(df)
    df["spatial_deviation"] = df["PM2.5"] - df["neighbor_pm25_expected"]

    # 2. Cross-pollutant physics ratios on observed (possibly corrupted) readings
    df["pm_ratio"] = df["PM2.5"] / (df["PM10"] + 1e-5)
    df["pm_to_no2"] = df["PM2.5"] / (df["NO2"] + 1e-5)

    # 3. Per-station temporal dynamics on observed PM2.5 (1-hour grid)
    grp = df.groupby("station_id", sort=False)["PM2.5"]
    df["rolling_std_6h"] = grp.transform(lambda s: s.rolling(window=6, min_periods=6).std())
    prev_pm25 = grp.shift(1)
    df["pct_change_1h"] = (df["PM2.5"] - prev_pm25) / (prev_pm25.abs() + 1e-5)

    # 4. Filter to rows where all required features & Tier 1 rule inputs are finite
    required_cols = (
        config.FEATURES_WITH_RAW_PM25
        + ["PM10", "NO2", "is_fake", "attack_type"]
    )
    complete_mask = df[required_cols].notna().all(axis=1)
    feat_df = df.loc[complete_mask].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(output_path, index=False)

    print("\n" + "=" * 68)
    print("PHASE 4: FEATURE ENGINEERING SUMMARY")
    print("=" * 68)
    print(f"Input rows (corrupted):        {raw_rows:,}")
    print(f"Complete-feature output rows:  {len(feat_df):,} (dropped {raw_rows - len(feat_df):,} rows with missing window/neighbor/pollutant)")
    print(f"Unique stations:               {feat_df['station_id'].nunique()}")
    print(f"Fake rate after completeness:  {feat_df['is_fake'].mean() * 100:.2f}%")
    print("\nMean feature values by class (is_fake=0 vs is_fake=1):")
    summary = feat_df.groupby("is_fake")[config.FEATURES_WITH_RAW_PM25].mean().T.round(3)
    print(summary.to_string())
    print(f"\nSaved to: {output_path}")
    print("=" * 68 + "\n")
    return feat_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features from corrupted AQI data.")
    parser.add_argument("--input", type=Path, default=config.CORRUPTED_DATA_PATH)
    parser.add_argument("--output", type=Path, default=config.FEATURES_DATA_PATH)
    args = parser.parse_args()
    build_features(args.input, args.output)


if __name__ == "__main__":
    main()
