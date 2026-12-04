"""Resumable station-level AQI (OpenAQ v3) and weather (Open-Meteo) collector.

Features implemented for reproducibility and viva clarity:
- Reference-grade station filtering with step-by-step removal counts.
- 500 m spatial deduplication preferring CPCB stations.
- Multi-sensor selection per parameter based on best 2025 coverage.
- Unit auditing and standardization to ug/m3.
- Asia/Kolkata local-hour alignment for both OpenAQ and Open-Meteo.
- Rate-limit header awareness, 429 retry backoff, and per-sensor caching.
- Bounded gap filling (ffill limit=2 hours; longer gaps kept as NaN).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests

from src import config

OPENAQ_BASE_URL = "https://api.openaq.org/v3"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Map OpenAQ parameter names -> standardized dataframe column names
PARAM_TO_COL: dict[str, str] = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "co": "CO",
}
REQUIRED_PARAMS: set[str] = {"pm25", "pm10", "no2"}
TARGET_PARAMS: list[str] = ["pm25", "pm10", "no2", "co"]


def setup_logger() -> logging.Logger:
    """Configure console + file logging under data/raw/collection.log."""
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.RAW_DATA_DIR / "collection.log"

    logger = logging.getLogger("data_collection")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def slugify_city(city: str) -> str:
    """Convert city display name into a filesystem-safe slug."""
    return city.lower().replace("-", "_").replace(" ", "_")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two lat/lon points in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file so interrupted runs never corrupt cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp_path.replace(path)


class OpenAQClient:
    """Thin OpenAQ v3 HTTP client respecting rate-limit headers and 429 retries."""

    def __init__(self, api_key: str, logger: logging.Logger) -> None:
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": api_key})
        self.logger = logger

    def get_json(self, path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """GET an OpenAQ endpoint with proactive rate-limit sleep and retry on 429/5xx."""
        url = f"{OPENAQ_BASE_URL}{path}"
        max_retries = 6

        for attempt in range(1, max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=45)
            except requests.RequestException as exc:
                wait = min(60, 5 * attempt)
                self.logger.warning(f"Network error on {path}: {exc}. Sleeping {wait}s...")
                time.sleep(wait)
                continue

            if resp.status_code == 429:
                reset_hdr = resp.headers.get("Retry-After") or resp.headers.get("X-Ratelimit-Reset")
                wait = float(reset_hdr) + 1.0 if reset_hdr and str(reset_hdr).isdigit() else min(65, 10 * attempt)
                self.logger.warning(f"429 rate limited on {path}. Sleeping {wait:.1f}s (attempt {attempt}).")
                time.sleep(wait)
                continue

            if resp.status_code == 408 or resp.status_code >= 500:
                wait = min(60, 5 * attempt)
                self.logger.warning(f"Server {resp.status_code} on {path}. Sleeping {wait}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()

            # Proactively pause when remaining quota in the current window is exhausted.
            remaining = resp.headers.get("X-Ratelimit-Remaining")
            reset_sec = resp.headers.get("X-Ratelimit-Reset")
            if remaining is not None and reset_sec is not None:
                try:
                    rem_i = int(remaining)
                    rst_i = int(reset_sec)
                    if rem_i == 0:
                        sleep_for = max(1, rst_i) + 0.5
                        self.logger.info(
                            f"Rate quota exhausted (remaining={rem_i}); sleeping {sleep_for:.1f}s for window reset."
                        )
                        time.sleep(sleep_for)
                except ValueError:
                    pass

            return resp.json()

        raise RuntimeError(f"Failed OpenAQ request after {max_retries} attempts: {url}")


def fetch_city_locations(
    client: OpenAQClient,
    city: str,
    bbox: tuple[float, float, float, float],
    logger: logging.Logger,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch (or load from cache) all OpenAQ locations inside a city's bounding box."""
    cache_path = config.RAW_DATA_DIR / "openaq" / slugify_city(city) / "locations.json"
    if cache_path.exists() and not refresh:
        with cache_path.open("r", encoding="utf-8") as f:
            locs = json.load(f)
        logger.info(f"[{city}] Loaded {len(locs)} cached locations from {cache_path}")
        return locs

    bbox_str = ",".join(map(str, bbox))
    all_locs: list[dict[str, Any]] = []
    page = 1
    while True:
        data = client.get_json("/locations", params={"bbox": bbox_str, "limit": 100, "page": page})
        batch = data.get("results", [])
        all_locs.extend(batch)
        logger.info(f"[{city}] Fetched locations page {page}: {len(batch)} entries")
        if len(batch) < 100:
            break
        page += 1

    atomic_write_json(cache_path, all_locs)
    return all_locs


def _is_cpcb_station(loc: dict[str, Any]) -> bool:
    provider_name = ((loc.get("provider") or {}).get("name") or "").upper()
    station_name = (loc.get("name") or "").upper()
    return "CPCB" in provider_name or "CPCB" in station_name


def filter_and_deduplicate_stations(
    city: str,
    locations: list[dict[str, Any]],
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply reference monitor, required parameter, 2025-activity, and 500 m dedup filters."""
    funnel: dict[str, int] = {"raw_in_bbox": len(locations)}

    # 1. Reference-grade stationary monitors (isMonitor == True and not isMobile)
    monitors: list[dict[str, Any]] = []
    for loc in locations:
        is_mon = loc.get("isMonitor")
        is_mob = loc.get("isMobile")
        if (is_mon is None or is_mon is True) and (is_mob is None or is_mob is False):
            monitors.append(loc)
    funnel["after_monitor_filter"] = len(monitors)

    # 2. Must have PM2.5, PM10, and NO2 sensors (CO optional)
    with_params: list[dict[str, Any]] = []
    for loc in monitors:
        params = {
            (s.get("parameter") or {}).get("name")
            for s in loc.get("sensors", [])
        }
        if REQUIRED_PARAMS.issubset(params):
            with_params.append(loc)
    funnel["after_required_params"] = len(with_params)

    # 3. Active through most of 2025 and updated recently (within last 7 days)
    recent_cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
    start_cutoff = f"{config.START_DATE[:4]}-03-01"  # started by early 2025
    active_locs: list[dict[str, Any]] = []
    for loc in with_params:
        dt_first = ((loc.get("datetimeFirst") or {}).get("utc") or "")[:10]
        dt_last = ((loc.get("datetimeLast") or {}).get("utc") or "")[:10]
        if dt_first and dt_last and dt_first <= start_cutoff and dt_last >= recent_cutoff:
            active_locs.append(loc)
    funnel["after_2025_and_recent_filter"] = len(active_locs)

    # 4. Deduplicate stations within 500 m (0.5 km), preferring CPCB
    # Sort so preferred stations come first and greedily keep stations >= 0.5 km from kept ones.
    def priority_key(loc: dict[str, Any]) -> tuple[int, int, int, int]:
        params = {(s.get("parameter") or {}).get("name") for s in loc.get("sensors", [])}
        return (
            1 if _is_cpcb_station(loc) else 0,
            1 if "co" in params else 0,
            len(loc.get("sensors", [])),
            -int(loc["id"]),
        )

    sorted_locs = sorted(active_locs, key=priority_key, reverse=True)
    kept: list[dict[str, Any]] = []
    dropped_dups: list[str] = []

    for cand in sorted_locs:
        clat = cand["coordinates"]["latitude"]
        clon = cand["coordinates"]["longitude"]
        duplicate_of: Optional[tuple[dict[str, Any], float]] = None
        for existing in kept:
            dist_km = haversine_km(
                clat,
                clon,
                existing["coordinates"]["latitude"],
                existing["coordinates"]["longitude"],
            )
            if dist_km < 0.5:
                duplicate_of = (existing, dist_km)
                break
        if duplicate_of is not None:
            existing, dist_km = duplicate_of
            dropped_dups.append(
                f"Dropped {cand['id']} ({cand['name']}) -> kept {existing['id']} ({existing['name']}) "
                f"[dist={dist_km * 1000:.0f}m]"
            )
        else:
            kept.append(cand)

    funnel["after_500m_dedup"] = len(kept)

    logger.info(f"[{city}] Station filter funnel: {funnel}")
    for msg in dropped_dups:
        logger.info(f"[{city}] 500m dedup: {msg}")

    return kept, funnel


def get_ist_query_bounds_utc() -> tuple[str, str]:
    """Return UTC timestamps covering START_DATE 00:00 IST through END_DATE 23:59 IST."""
    start_ist = pd.Timestamp(f"{config.START_DATE} 00:00:00", tz=config.TIMEZONE)
    end_ist = pd.Timestamp(f"{config.END_DATE} 23:59:59", tz=config.TIMEZONE) + pd.Timedelta(seconds=1)
    return (
        start_ist.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        end_ist.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def select_best_sensor_for_param(
    client: OpenAQClient,
    city_slug: str,
    station_id: int,
    param: str,
    candidates: list[dict[str, Any]],
    dt_from_utc: str,
    dt_to_utc: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    """When a station has multiple sensors for one parameter, pick the best 2025 coverage."""
    if len(candidates) == 1:
        return candidates[0]

    scores: list[tuple[int, float, int, dict[str, Any]]] = []
    target_year = config.START_DATE[:4]

    for sensor in candidates:
        sid = int(sensor["id"])
        days_cache = config.RAW_DATA_DIR / "openaq" / city_slug / f"sensor_days_{sid}.json"
        if days_cache.exists():
            with days_cache.open("r", encoding="utf-8") as f:
                results = json.load(f)
        else:
            data = client.get_json(
                f"/sensors/{sid}/days",
                params={"datetime_from": dt_from_utc, "datetime_to": dt_to_utc, "limit": 1000, "page": 1},
            )
            results = data.get("results", [])
            atomic_write_json(days_cache, results)

        unique_days: set[str] = set()
        cov_sum = 0.0
        for row in results:
            local_dt = ((row.get("period") or {}).get("datetimeFrom") or {}).get("local", "")
            if local_dt.startswith(target_year):
                unique_days.add(local_dt[:10])
                cov = (row.get("coverage") or {}).get("percentCoverage")
                if cov is not None:
                    cov_sum += float(cov)

        scores.append((len(unique_days), cov_sum, sid, sensor))

    scores.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    winner = scores[0][3]
    summary = ", ".join(f"id={s[2]} ({s[0]}d, cov={s[1]:.0f})" for s in scores)
    logger.info(
        f"Multi-sensor choice | station={station_id} param={param}: {summary} -> picked id={winner['id']}"
    )
    return winner


def fetch_sensor_hours(
    client: OpenAQClient,
    city_slug: str,
    sensor: dict[str, Any],
    dt_from_utc: str,
    dt_to_utc: str,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Fetch all hourly records for a sensor in 2025 with page-level resumable caching."""
    sid = int(sensor["id"])
    param_info = sensor.get("parameter") or {}
    units = param_info.get("units")
    param_name = param_info.get("name")

    final_cache = config.RAW_DATA_DIR / "openaq" / city_slug / f"sensor_{sid}.json"
    partial_cache = config.RAW_DATA_DIR / "openaq" / city_slug / f"sensor_{sid}.partial.json"

    if final_cache.exists():
        with final_cache.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("completed"):
            return cached.get("records", [])

    records: list[dict[str, Any]] = []
    start_page = 1
    if partial_cache.exists():
        with partial_cache.open("r", encoding="utf-8") as f:
            partial = json.load(f)
        records = partial.get("records", [])
        start_page = int(partial.get("next_page", 1))
        logger.info(f"Resuming sensor {sid} ({param_name}) from page {start_page} ({len(records)} rows)")

    page = start_page
    while True:
        data = client.get_json(
            f"/sensors/{sid}/hours",
            params={"datetime_from": dt_from_utc, "datetime_to": dt_to_utc, "limit": 1000, "page": page},
        )
        batch = data.get("results", [])
        for row in batch:
            local_ts = ((row.get("period") or {}).get("datetimeFrom") or {}).get("local")
            cov = row.get("coverage") or {}
            row_units = (row.get("parameter") or {}).get("units") or units
            records.append(
                {
                    "timestamp_local": local_ts,
                    "value": row.get("value"),
                    "units": row_units,
                    "coverage_pct": cov.get("percentCoverage"),
                }
            )

        if len(batch) < 1000:
            break

        page += 1
        atomic_write_json(
            partial_cache,
            {"sensor_id": sid, "parameter": param_name, "next_page": page, "records": records},
        )

    atomic_write_json(
        final_cache,
        {
            "sensor_id": sid,
            "parameter": param_name,
            "units": units,
            "completed": True,
            "records": records,
        },
    )
    if partial_cache.exists():
        partial_cache.unlink()

    return records


def fetch_station_weather(
    station_id: int,
    lat: float,
    lon: float,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Fetch (or load from cache) hourly Open-Meteo weather in Asia/Kolkata local time."""
    cache_path = config.RAW_DATA_DIR / "weather" / f"station_{station_id}.json"
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": config.START_DATE,
            "end_date": config.END_DATE,
            "hourly": ",".join(config.WEATHER_COLUMNS),
            "timezone": config.TIMEZONE,
        }
        payload = None
        for attempt in range(1, 11):
            try:
                resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = min(45, 5 * attempt)
                    logger.warning(f"Open-Meteo {resp.status_code} for station {station_id} (attempt {attempt}/10); sleep {wait}s")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                atomic_write_json(cache_path, payload)
                time.sleep(1.0)
                break
            except requests.RequestException as exc:
                wait = min(45, 5 * attempt)
                logger.warning(f"Open-Meteo network error for station {station_id} (attempt {attempt}/10): {exc}; sleep {wait}s")
                time.sleep(wait)

        if payload is None:
            raise RuntimeError(f"Failed Open-Meteo fetch for station {station_id}")

    hourly = payload["hourly"]
    ts_idx = pd.to_datetime(hourly["time"]).tz_localize(config.TIMEZONE).as_unit("ns")
    wdf = pd.DataFrame(
        {
            "timestamp": ts_idx,
            "precipitation": hourly["precipitation"],
            "wind_speed_10m": hourly["wind_speed_10m"],
            "relative_humidity_2m": hourly["relative_humidity_2m"],
        }
    )
    return wdf


def standardize_units(
    records: list[dict[str, Any]],
    param: str,
    station_id: int,
    unit_audit: dict[str, dict[str, set[int]]],
) -> pd.DataFrame:
    """Standardize pollutant values to ug/m3 and record raw units observed per station."""
    if not records:
        return pd.DataFrame(columns=["timestamp", "value", "coverage_pct"])

    df = pd.DataFrame(records)
    df = df.dropna(subset=["timestamp_local"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "value", "coverage_pct"])

    for u in df["units"].dropna().unique():
        unit_audit.setdefault(param, {}).setdefault(str(u), set()).add(station_id)

    # Convert mg/m3 (sometimes seen on CO) to ug/m3; flag any unexpected unit.
    mg_mask = df["units"].astype(str).str.lower().isin(["mg/m³", "mg/m3"])
    if mg_mask.any():
        df.loc[mg_mask, "value"] = pd.to_numeric(df.loc[mg_mask, "value"], errors="coerce") * 1000.0

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["coverage_pct"] = pd.to_numeric(df["coverage_pct"], errors="coerce")
    df["timestamp"] = (
        pd.to_datetime(df["timestamp_local"], utc=True)
        .dt.tz_convert(config.TIMEZONE)
        .dt.floor("h")
        .dt.as_unit("ns")
    )

    # If duplicate local hours appear, average value and take max coverage
    df = (
        df.groupby("timestamp", as_index=False)
        .agg({"value": "mean", "coverage_pct": "max"})
    )
    return df


def collect_city(city: str, client: OpenAQClient, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collect, align, merge, and audit one city's 2025 hourly station dataset."""
    city_cfg = config.CITIES[city]
    city_slug = slugify_city(city)
    bbox = tuple(city_cfg["bbox"])  # type: ignore[arg-type]

    locations = fetch_city_locations(client, city, bbox, logger)
    stations, funnel = filter_and_deduplicate_stations(city, locations, logger)

    dt_from_utc, dt_to_utc = get_ist_query_bounds_utc()
    full_hours = pd.date_range(
        start=pd.Timestamp(f"{config.START_DATE} 00:00:00", tz=config.TIMEZONE),
        end=pd.Timestamp(f"{config.END_DATE} 23:00:00", tz=config.TIMEZONE),
        freq="1h",
        unit="ns",
    )

    unit_audit: dict[str, dict[str, set[int]]] = {}
    station_frames: list[pd.DataFrame] = []
    fill_stats: dict[str, dict[str, int]] = {
        col: {"missing_before": 0, "filled": 0, "missing_after": 0} for col in config.POLLUTANT_COLUMNS
    }
    multi_sensor_count = 0

    for idx, loc in enumerate(stations, start=1):
        sid = int(loc["id"])
        sname = str(loc.get("name") or f"station_{sid}")
        lat = float(loc["coordinates"]["latitude"])
        lon = float(loc["coordinates"]["longitude"])
        logger.info(f"[{city}] ({idx}/{len(stations)}) Processing station {sid}: {sname}")

        base = pd.DataFrame({"timestamp": full_hours})
        base["city"] = city
        base["station_id"] = str(sid)
        base["station_name"] = sname
        base["latitude"] = lat
        base["longitude"] = lon

        # Group sensors by parameter name
        by_param: dict[str, list[dict[str, Any]]] = {}
        for s in loc.get("sensors", []):
            pname = (s.get("parameter") or {}).get("name")
            if pname in TARGET_PARAMS:
                by_param.setdefault(pname, []).append(s)

        for param in TARGET_PARAMS:
            col = PARAM_TO_COL[param]
            cov_col = f"{col}_coverage_pct"
            candidates = by_param.get(param, [])
            if not candidates:
                base[col] = np.nan
                base[cov_col] = np.nan
                continue

            if len(candidates) > 1:
                multi_sensor_count += 1
            chosen = select_best_sensor_for_param(
                client, city_slug, sid, param, candidates, dt_from_utc, dt_to_utc, logger
            )
            raw_recs = fetch_sensor_hours(client, city_slug, chosen, dt_from_utc, dt_to_utc, logger)
            pdf = standardize_units(raw_recs, param, sid, unit_audit)
            if pdf.empty:
                base[col] = np.nan
                base[cov_col] = np.nan
            else:
                pdf = pdf.rename(columns={"value": col, "coverage_pct": cov_col})
                base = base.merge(pdf[["timestamp", col, cov_col]], on="timestamp", how="left")

        # Keep primary coverage_pct (PM2.5 coverage) alongside per-pollutant coverages
        base["coverage_pct"] = base["PM2.5_coverage_pct"]

        # Treat exact 0.0 readings in PM2.5 / PM10 as invalid sensor dropouts before ffill
        for pm_col in ("PM2.5", "PM10"):
            zero_mask = base[pm_col] == 0.0
            if zero_mask.any():
                base.loc[zero_mask, pm_col] = np.nan

        # Track missingness before & after bounded forward-fill (max 2 hours)
        for col in config.POLLUTANT_COLUMNS:
            miss_before = int(base[col].isna().sum())
            base[col] = base[col].ffill(limit=2)
            miss_after = int(base[col].isna().sum())
            fill_stats[col]["missing_before"] += miss_before
            fill_stats[col]["filled"] += miss_before - miss_after
            fill_stats[col]["missing_after"] += miss_after

        # Fetch and merge Open-Meteo weather in Asia/Kolkata time
        wdf = fetch_station_weather(sid, lat, lon, logger)
        base = base.merge(wdf, on="timestamp", how="left")
        station_frames.append(base)

    city_df = pd.concat(station_frames, ignore_index=True) if station_frames else pd.DataFrame()

    # Check stations with non-zero actual 2025 PM2.5 data
    usable_stations = 0
    if not city_df.empty:
        pm_counts = city_df.groupby("station_id")["PM2.5"].apply(lambda s: s.notna().sum())
        usable_stations = int((pm_counts > 0).sum())

    # Spatial pair count within 15 km
    pairs_within_15km = 0
    stations_lt3_neighbors = 0
    for i in range(len(stations)):
        neighbors = 0
        for j in range(len(stations)):
            if i == j:
                continue
            d = haversine_km(
                stations[i]["coordinates"]["latitude"],
                stations[i]["coordinates"]["longitude"],
                stations[j]["coordinates"]["latitude"],
                stations[j]["coordinates"]["longitude"],
            )
            if d <= config.NEIGHBOR_RADIUS_KM:
                neighbors += 1
                if i < j:
                    pairs_within_15km += 1
        if neighbors < config.N_NEIGHBORS:
            stations_lt3_neighbors += 1

    audit = {
        "city": city,
        "funnel": funnel,
        "total_rows": int(len(city_df)),
        "usable_stations": usable_stations,
        "multi_sensor_cases": multi_sensor_count,
        "pairs_within_15km": pairs_within_15km,
        "stations_with_lt3_neighbors": stations_lt3_neighbors,
        "unit_audit": {
            p: {u: len(sids) for u, sids in umap.items()} for p, umap in unit_audit.items()
        },
        "fill_stats": fill_stats,
    }
    return city_df, audit


def print_city_audit(city_df: pd.DataFrame, audit: dict[str, Any]) -> None:
    """Print a detailed audit report for user review."""
    city = audit["city"]
    total = audit["total_rows"]
    print("\n" + "=" * 72)
    print(f"AUDIT REPORT: {city}")
    print("=" * 72)
    print("1. Station Filter Funnel:")
    for step, count in audit["funnel"].items():
        print(f"   - {step}: {count}")
    print(f"   - Multi-sensor parameters resolved by best 2025 coverage: {audit['multi_sensor_cases']}")
    print(f"   - Stations with >=1 valid PM2.5 row in 2025: {audit['usable_stations']}")

    print("\n2. Spatial Density (<= 15 km):")
    print(f"   - Station pairs within 15 km: {audit['pairs_within_15km']}")
    print(f"   - Stations with < {config.N_NEIGHBORS} neighbors within 15 km: {audit['stations_with_lt3_neighbors']}")

    print("\n3. Unit Check (raw units observed across stations -> standardized to ug/m3):")
    for param, umap in audit["unit_audit"].items():
        diff_flag = " [DIFFERS ACROSS STATIONS]" if len(umap) > 1 else ""
        print(f"   - {param}: {umap}{diff_flag}")

    print(f"\n4. Missingness & Forward-Fill (limit=2h) across {total:,} station-hours:")
    for col, st in audit["fill_stats"].items():
        mb_pct = (st["missing_before"] / total * 100) if total else 0.0
        fl_pct = (st["filled"] / total * 100) if total else 0.0
        ma_pct = (st["missing_after"] / total * 100) if total else 0.0
        print(
            f"   - {col:5s}: missing_before={mb_pct:5.2f}% | "
            f"filled_by_ffill(<=2h)={fl_pct:5.2f}% | missing_after={ma_pct:5.2f}%"
        )

    if not city_df.empty:
        print("\n5. PM2.5 Coverage % Distribution (before dropping any low-coverage hours):")
        cov = city_df["coverage_pct"]
        print(f"   - Non-null coverage rows: {int(cov.notna().sum()):,} / {total:,} ({cov.notna().mean()*100:.2f}%)")
        if cov.notna().any():
            qs = cov.dropna().quantile([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]).to_dict()
            print("   - Quantiles:", {f"p{int(k*100)}": round(float(v), 1) for k, v in qs.items()})
            bins = pd.cut(cov.dropna(), bins=[-0.1, 25, 50, 75, 99.99, 1000], labels=["0-25%", "25-50%", "50-75%", "75-99%", "100%+"])
            counts = bins.value_counts().sort_index().to_dict()
            print("   - Buckets:", {str(k): int(v) for k, v in counts.items()})

        print("\n6. Weather & Duplicate Sanity Check:")
        dups = int(city_df.duplicated(subset=["station_id", "timestamp"]).sum())
        w_miss = {c: f"{city_df[c].isna().mean()*100:.2f}%" for c in config.WEATHER_COLUMNS}
        print(f"   - Duplicate (station_id, timestamp) rows: {dups}")
        print(f"   - Weather missingness: {w_miss}")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect OpenAQ v3 + Open-Meteo hourly data.")
    parser.add_argument(
        "--cities",
        nargs="+",
        default=list(config.CITIES.keys()),
        help="City names from config.CITIES (default: all configured cities).",
    )
    parser.add_argument(
        "--save-clean",
        action="store_true",
        help="Combine all collected city CSVs in data/processed/ into clean.csv.",
    )
    args = parser.parse_args()

    logger = setup_logger()
    api_key = config.get_openaq_api_key(required=True)
    client = OpenAQClient(api_key=api_key, logger=logger)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    audits: list[dict[str, Any]] = []

    for city in args.cities:
        if city not in config.CITIES:
            raise ValueError(f"Unknown city '{city}'. Available: {list(config.CITIES.keys())}")
        city_df, audit = collect_city(city, client, logger)
        audits.append(audit)
        city_out = config.PROCESSED_DATA_DIR / f"clean_{slugify_city(city)}.csv"
        city_df.to_csv(city_out, index=False)
        logger.info(f"[{city}] Saved {len(city_df):,} rows to {city_out}")
        print_city_audit(city_df, audit)

    if args.save_clean:
        parts = []
        for city_name in config.CITIES:
            p = config.PROCESSED_DATA_DIR / f"clean_{slugify_city(city_name)}.csv"
            if p.exists():
                parts.append(pd.read_csv(p))
        if parts:
            combined = pd.concat(parts, ignore_index=True)
            combined.to_csv(config.CLEAN_DATA_PATH, index=False)
            logger.info(f"Saved combined clean dataset ({len(combined):,} rows) to {config.CLEAN_DATA_PATH}")


if __name__ == "__main__":
    main()
