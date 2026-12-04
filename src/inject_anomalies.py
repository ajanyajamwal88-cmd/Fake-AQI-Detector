"""Phase 3: Synthetic anomaly injection (MUST run BEFORE feature engineering).

Reads clean station-level hourly data, preserves the true clean pollutant
values in *_clean columns, and injects non-overlapping 6-12h tampering
windows across ~20% of each station's valid hours:
  1. sprinkler: PM2.5 and PM10 scaled by 0.25 during higher-pollution hours;
                NO2 left untouched.
  2. flatline:  PM2.5 stuck at a random constant per window for 8 hours.
  3. physics_violation: PM2.5 and PM10 swapped (or adjusted so PM2.5 > PM10).

Guarantees that no injected window crosses the 80/20 chronological split
boundary so train and test sets remain leak-free.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def compute_chronological_split_ts(df: pd.DataFrame) -> pd.Timestamp:
    """Return the timestamp separating the first 80% (train) and last 20% (test)."""
    unique_ts = df["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
    split_idx = int(len(unique_ts) * config.TRAIN_FRACTION)
    split_idx = max(1, min(split_idx, len(unique_ts) - 1))
    return pd.Timestamp(unique_ts.iloc[split_idx])


def _window_overlaps(mask: np.ndarray, start: int, length: int) -> bool:
    return bool(mask[start : start + length].any())


def inject_station_anomalies(
    sdf: pd.DataFrame,
    split_ts: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject non-overlapping synthetic attacks into one station's sorted timeline."""
    sdf = sdf.sort_values("timestamp").reset_index(drop=True)
    n = len(sdf)

    # Identify rows where all core pollutants are present so attacks are meaningful
    valid_row = (
        sdf["PM2.5"].notna()
        & sdf["PM10"].notna()
        & sdf["NO2"].notna()
        & (sdf["PM2.5"] >= 0)
        & (sdf["PM10"] >= 0)
    ).to_numpy()

    ts_list = sdf["timestamp"].tolist()
    split_safe_test_ts = split_ts + pd.Timedelta(hours=6)
    valid_count = int(valid_row.sum())
    target_corrupted = int(round(valid_count * config.CORRUPTION_FRACTION))

    occupied = np.zeros(n, dtype=bool)
    is_fake = np.zeros(n, dtype=int)
    attack_type = np.full(n, "none", dtype=object)

    pm25_obs = sdf["PM2.5"].to_numpy(dtype=float, copy=True)
    pm10_obs = sdf["PM10"].to_numpy(dtype=float, copy=True)

    # Compute station median PM2.5 to prefer high-pollution hours for sprinkler attacks
    station_median_pm25 = float(np.nanmedian(pm25_obs[valid_row])) if valid_count > 0 else 0.0

    corrupted_so_far = 0
    attack_cycle = config.ATTACK_TYPES.copy()
    rng.shuffle(attack_cycle)
    attack_idx = 0
    max_attempts = max(500, n * 2)
    attempts = 0

    while corrupted_so_far < target_corrupted and attempts < max_attempts:
        attempts += 1
        atype = attack_cycle[attack_idx % len(attack_cycle)]

        # Flatline uses 8 consecutive hours; sprinkler & physics_violation use 6-12h
        win_len = 8 if atype == "flatline" else int(
            rng.integers(config.WINDOW_MIN_HOURS, config.WINDOW_MAX_HOURS + 1)
        )
        if n <= win_len:
            break

        # Sample candidate start indices that have valid data and do not straddle split_ts
        start = int(rng.integers(0, n - win_len + 1))
        end = start + win_len

        if _window_overlaps(occupied, start, win_len):
            continue
        if not valid_row[start:end].all():
            continue

        # Ensure window lies strictly on one side of the train/test boundary
        # plus a 6h buffer after split_ts so rolling_std_6h never leaks train attacks.
        in_train = ts_list[end - 1] < split_ts
        in_test_safe = ts_list[start] >= split_safe_test_ts
        if not (in_train or in_test_safe):
            continue

        # For sprinkler attacks, prefer elevated pollution windows (relaxed after half attempts)
        if atype == "sprinkler" and attempts < max_attempts // 2:
            if float(np.mean(pm25_obs[start:end])) < station_median_pm25:
                continue

        # Apply the chosen tampering transformation
        if atype == "sprinkler":
            pm25_obs[start:end] = pm25_obs[start:end] * config.SPRINKLER_SCALE_FACTOR
            pm10_obs[start:end] = pm10_obs[start:end] * config.SPRINKLER_SCALE_FACTOR
            # NO2 is intentionally left untouched
        elif atype == "flatline":
            # Random constant per window (not a fixed number across windows)
            const_val = round(float(rng.uniform(30.0, 220.0)), 1)
            pm25_obs[start:end] = const_val
        elif atype == "physics_violation":
            c25 = pm25_obs[start:end].copy()
            c10 = pm10_obs[start:end].copy()
            # Swap PM2.5 and PM10; if clean PM10 <= PM2.5, enforce PM2.5 > PM10
            swap_ok = c10 > c25
            new25 = np.where(swap_ok, c10, np.maximum(c10, c25) * 1.35 + 5.0)
            new10 = np.where(swap_ok, c25, np.minimum(c10, c25) * 0.70)
            pm25_obs[start:end] = new25
            pm10_obs[start:end] = new10

        occupied[start:end] = True
        is_fake[start:end] = 1
        attack_type[start:end] = atype
        corrupted_so_far += win_len
        attack_idx += 1

    sdf["PM2.5"] = pm25_obs
    sdf["PM10"] = pm10_obs
    sdf["is_fake"] = is_fake
    sdf["attack_type"] = attack_type
    return sdf


def run_injection(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Load clean CSV, inject synthetic anomalies per station, and save corrupted CSV."""
    df = pd.read_csv(input_path)
    df["station_id"] = df["station_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)

    # Preserve original clean measurements before any modification
    for col in config.POLLUTANT_COLUMNS:
        df[f"{col}_clean"] = df[col]

    split_ts = config.get_split_timestamp()
    rng = np.random.default_rng(config.RANDOM_SEED)

    out_frames: list[pd.DataFrame] = []
    for _, sdf in df.groupby("station_id", sort=True):
        out_frames.append(inject_station_anomalies(sdf, split_ts, rng))

    corrupted = pd.concat(out_frames, ignore_index=True)
    corrupted = corrupted.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    corrupted.to_csv(output_path, index=False)

    print("\n" + "=" * 68)
    print("PHASE 3: ANOMALY INJECTION SUMMARY")
    print("=" * 68)
    print(f"Input rows:  {len(df):,} | Output rows: {len(corrupted):,}")
    print(f"Chronological 80/20 split boundary: {split_ts}")
    print(f"Overall is_fake=1 rate: {corrupted['is_fake'].mean() * 100:.2f}% ({int(corrupted['is_fake'].sum()):,} rows)")
    print("Counts by attack_type:")
    for atype, cnt in corrupted["attack_type"].value_counts().items():
        print(f"  - {atype:18s}: {cnt:,} ({cnt / len(corrupted) * 100:.2f}%)")
    print(f"Saved to: {output_path}")
    print("=" * 68 + "\n")
    return corrupted


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject synthetic AQI tampering windows.")
    parser.add_argument("--input", type=Path, default=config.CLEAN_DATA_PATH)
    parser.add_argument("--output", type=Path, default=config.CORRUPTED_DATA_PATH)
    args = parser.parse_args()
    run_injection(args.input, args.output)


if __name__ == "__main__":
    main()
