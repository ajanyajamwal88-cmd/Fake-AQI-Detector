"""Central configuration for the Fake AQI Detector pipeline.

All spatial parameters, city definitions, date windows, feature lists,
and secret lookups live here so every module stays consistent and easy
to explain during a project viva.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Project paths (resolved relative to repo root for local & Cloud portability)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
FALLBACK_DATA_DIR: Path = DATA_DIR / "fallback"
MODELS_DIR: Path = PROJECT_ROOT / "models"
PLOTS_DIR: Path = MODELS_DIR / "plots"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

CLEAN_DATA_PATH: Path = PROCESSED_DATA_DIR / "clean.csv"
CORRUPTED_DATA_PATH: Path = PROCESSED_DATA_DIR / "corrupted.csv"
FEATURES_DATA_PATH: Path = PROCESSED_DATA_DIR / "features.csv"
MODEL_PATH: Path = MODELS_DIR / "xgb_detector.json"
METRICS_PATH: Path = MODELS_DIR / "model_metrics.json"

# ---------------------------------------------------------------------------
# Reproducibility & temporal scope (1-2 years of hourly readings)
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
START_DATE: str = "2025-01-01"
END_DATE: str = "2025-12-31"
TIMEZONE: str = "Asia/Kolkata"

# ---------------------------------------------------------------------------
# Spatial & neighbor configuration
# ---------------------------------------------------------------------------
NEIGHBOR_RADIUS_KM: float = 15.0  # Max distance to consider a peer station
N_NEIGHBORS: int = 3              # Number of nearest stations for IDW baseline

# Bounding boxes use (min_lon, min_lat, max_lon, max_lat) for OpenAQ queries.
CITIES: dict[str, dict[str, object]] = {
    "Delhi-NCR": {
        "center_lat": 28.6139,
        "center_lon": 77.2090,
        # Covers Delhi, Gurugram, Manesar, Noida, Greater Noida, Ghaziabad, Faridabad
        "bbox": (76.80, 28.30, 77.58, 28.90),
    },
    "Mumbai": {
        "center_lat": 19.0760,
        "center_lon": 72.8777,
        # Covers Mumbai, Navi Mumbai, Thane, Kalyan-Dombivli, Mira-Bhayandar
        "bbox": (72.75, 18.88, 73.20, 19.35),
    },
    "Bengaluru": {
        "center_lat": 12.9716,
        "center_lon": 77.5946,
        # Covers Bengaluru core, Electronic City, Whitefield, Peenya, Yelahanka
        "bbox": (77.42, 12.80, 77.80, 13.18),
    },
    "Kolkata": {
        "center_lat": 22.5726,
        "center_lon": 88.3639,
        # Covers Kolkata, Howrah, Salt Lake, New Town, Dum Dum, Barrackpore
        "bbox": (88.20, 22.40, 88.55, 22.78),
    },
}

# ---------------------------------------------------------------------------
# Data schema & feature definitions
# ---------------------------------------------------------------------------
POLLUTANT_COLUMNS: list[str] = ["PM2.5", "PM10", "NO2", "CO"]
WEATHER_COLUMNS: list[str] = [
    "precipitation",
    "wind_speed_10m",
    "relative_humidity_2m",
]

# Engineered feature sets (evaluated both with and without raw PM2.5 in Phase 5)
FEATURES_BASE: list[str] = [
    "neighbor_pm25_expected",
    "spatial_deviation",
    "pm_ratio",
    "pm_to_no2",
    "rolling_std_6h",
    "pct_change_1h",
    "wind_speed_10m",
    "precipitation",
    "relative_humidity_2m",
]
FEATURES_WITH_RAW_PM25: list[str] = ["PM2.5"] + FEATURES_BASE

# ---------------------------------------------------------------------------
# Synthetic anomaly injection parameters (Phase 3)
# ---------------------------------------------------------------------------
CORRUPTION_FRACTION: float = 0.20  # ~20% of timeline per station corrupted
WINDOW_MIN_HOURS: int = 6
WINDOW_MAX_HOURS: int = 12
ATTACK_TYPES: list[str] = ["sprinkler", "flatline", "physics_violation"]
SPRINKLER_SCALE_FACTOR: float = 0.25

# ---------------------------------------------------------------------------
# Train / test chronological split (Phase 5)
# ---------------------------------------------------------------------------
TRAIN_FRACTION: float = 0.80
TEST_FRACTION: float = 0.20


def get_split_timestamp():
    """Return the fixed 80/20 chronological split timestamp for START_DATE..END_DATE.

    Using the calendar timeline avoids boundary drift if incomplete rows are
    dropped later during feature engineering, guaranteeing zero window straddling.
    """
    import pandas as pd

    start_ts = pd.Timestamp(f"{START_DATE} 00:00:00", tz=TIMEZONE)
    end_ts = pd.Timestamp(f"{END_DATE} 23:00:00", tz=TIMEZONE)
    total_hours = int((end_ts - start_ts).total_seconds() // 3600) + 1
    return start_ts + pd.Timedelta(hours=int(total_hours * TRAIN_FRACTION))


def get_openaq_api_key(required: bool = False) -> Optional[str]:
    """Read OPENAQ_API_KEY from environment variables or Streamlit secrets.

    Never hardcode credentials in source files. Checks os.environ first so CLI
    scripts and CI work without Streamlit, then falls back to st.secrets when
    running inside Streamlit Community Cloud.
    """
    api_key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if api_key:
        return api_key

    try:
        import streamlit as st  # Local import avoids hard dependency in CLI jobs

        secret_val = st.secrets.get("OPENAQ_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    if required:
        raise EnvironmentError(
            "OPENAQ_API_KEY is not set. Set it as an environment variable or in "
            "Streamlit secrets (.streamlit/secrets.toml) before running data fetch."
        )
    return None
