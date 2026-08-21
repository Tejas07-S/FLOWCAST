"""Deterministic FlowCast raw-to-processed data pipeline (M1–M3)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

def congestion(volume, capacity):
    ratio = volume / (capacity / 2)
    return pd.cut(ratio, [-np.inf, .5, .8, 1, np.inf], labels=["Free-flow", "Moderate", "Heavy", "Severe"], right=False).astype(str)

def run_pipeline():
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    traffic = pd.read_csv(RAW / "traffic_sensor_log.csv")
    weather = pd.read_csv(RAW / "weather_observations.csv")
    calendar = pd.read_csv(RAW / "calendar_events.csv")
    log.append(f"Loaded {len(traffic):,} sensor, {len(weather):,} weather, and {len(calendar):,} calendar rows.")

    # M1/M2: parse keys, remove duplicate retries, and invalidate impossible sensor values.
    raw_missing = traffic[["traffic_volume", "avg_speed", "occupancy", "congestion_level"]].isna().sum().to_dict()
    traffic["timestamp"] = pd.to_datetime(traffic["date"] + " " + traffic["time"], errors="coerce")
    duplicate_count = traffic.duplicated(["road_id", "timestamp"], keep="first").sum()
    traffic = traffic.drop_duplicates(["road_id", "timestamp"], keep="first").copy()
    log.append(f"Removed {duplicate_count:,} duplicate road-window records.")
    numeric = ["traffic_volume", "avg_speed", "occupancy", "travel_time"]
    traffic[numeric] = traffic[numeric].apply(pd.to_numeric, errors="coerce")
    invalid = ((traffic.traffic_volume < 0) | (traffic.avg_speed <= 0) | (traffic.avg_speed > 200) | (traffic.occupancy < 0) | (traffic.occupancy > 100)).sum()
    traffic.loc[traffic.traffic_volume < 0, "traffic_volume"] = np.nan
    traffic.loc[(traffic.avg_speed <= 0) | (traffic.avg_speed > 200), "avg_speed"] = np.nan
    traffic.loc[(traffic.occupancy < 0) | (traffic.occupancy > 100), "occupancy"] = np.nan
    log.append(f"Flagged {invalid:,} physically impossible sensor values as missing.")
    # Explicitly restore absent detector windows at the required 30-minute grain.
    # This makes a dropout visible and recoverable rather than silently ignoring it.
    traffic = traffic.sort_values(["road_id", "timestamp"])
    full_times = pd.date_range(traffic.timestamp.min(), traffic.timestamp.max(), freq="30min")
    road_ids = sorted(traffic.road_id.dropna().unique())
    missing_windows = len(full_times) * len(road_ids) - len(traffic)
    static_columns = ["road_name", "latitude", "longitude", "weather_station_id", "road_capacity"]
    static = traffic.groupby("road_id")[static_columns].first()
    traffic = (traffic.set_index(["road_id", "timestamp"])
                      .reindex(pd.MultiIndex.from_product([road_ids, full_times], names=["road_id", "timestamp"]))
                      .reset_index())
    for column in static_columns:
        traffic[column] = traffic["road_id"].map(static[column])
    traffic["date"] = traffic.timestamp.dt.strftime("%Y-%m-%d")
    traffic["time"] = traffic.timestamp.dt.strftime("%H:%M")
    log.append(f"Restored {missing_windows:,} absent 30-minute sensor windows to the corridor time grid.")
    for column in ["traffic_volume", "avg_speed", "occupancy"]:
        traffic[column] = traffic.groupby("road_id")[column].transform(lambda x: x.interpolate(limit=4).fillna(x.median()))

    # Parse vehicle JSON safely; missing/malformed values become zeros.
    json_missing = traffic.vehicle_type_dist.isna().sum()
    def dist(value):
        try: return json.loads(value) if isinstance(value, str) else {}
        except json.JSONDecodeError: return {}
    vtypes = pd.json_normalize(traffic.vehicle_type_dist.map(dist)).rename(columns={"2W":"share_2w", "Car":"share_car", "LCV":"share_lcv", "HCV":"share_hcv"})
    traffic = pd.concat([traffic.reset_index(drop=True), vtypes.fillna(0)], axis=1)
    log.append(f"Parsed vehicle_type_dist JSON into vehicle-share features ({json_missing:,} absent values defaulted to zero shares).")

    # Hourly weather broadcasts to both 30-min traffic windows via floor('h').
    weather["timestamp"] = pd.to_datetime(weather["date"] + " " + weather["time"], format="%d/%m/%Y %H:%M", errors="coerce")
    original_weather_labels = weather.weather_condition.astype(str)
    weather["weather_condition"] = original_weather_labels.str.strip().str.lower().replace({"rainy":"rain", "rainfall":"rain"})
    weather["weather_condition"] = weather.weather_condition.replace({"nan":"unknown"})
    harmonised = (original_weather_labels != weather.weather_condition).sum()
    log.append(f"Parsed DD/MM/YYYY weather dates and harmonised {harmonised:,} weather-condition labels to controlled lowercase values.")
    for col in ["temperature", "rainfall", "visibility"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
        weather[col] = weather.groupby("station_id")[col].transform(lambda x: x.interpolate().bfill().ffill())
    traffic["weather_hour"] = traffic.timestamp.dt.floor("h")
    weather = weather.rename(columns={"station_id":"weather_station_id", "timestamp":"weather_hour"})
    merged = traffic.merge(weather[["weather_station_id", "weather_hour", "weather_condition", "temperature", "rainfall", "visibility"]], on=["weather_station_id", "weather_hour"], how="left")
    calendar["date"] = pd.to_datetime(calendar.date, errors="coerce").dt.date
    merged["join_date"] = merged.timestamp.dt.date
    merged = merged.merge(calendar, left_on="join_date", right_on="date", how="left", suffixes=("", "_calendar"))
    # Any unmatched weather rows are filled transparently with station/corridor statistics.
    pre_weather_coverage = merged.weather_condition.notna().mean()
    merged["weather_condition"] = merged.weather_condition.fillna("unknown")
    for column in ["temperature", "rainfall", "visibility"]:
        merged[column] = merged.groupby("weather_station_id")[column].transform(lambda x: x.fillna(x.median()))
        merged[column] = merged[column].fillna(merged[column].median())
    log.append(f"Merged weather and calendar; weather-key coverage before fallback: {pre_weather_coverage:.1%}.")

    # M3: time-safe feature construction. Shift prevents target leakage.
    missing_congestion = merged.congestion_level.isna().sum()
    merged["congestion_level"] = merged.congestion_level.fillna(congestion(merged.traffic_volume, merged.road_capacity))
    log.append(f"Derived congestion level for {missing_congestion:,} blank records from the PRD volume-to-capacity bands.")
    merged["accident_risk"] = (merged.accident_count.fillna(0) > 0).astype(int)
    merged["hour"] = merged.timestamp.dt.hour
    merged["day_of_week"] = merged.timestamp.dt.dayofweek
    merged["weekend"] = (merged.day_of_week >= 5).astype(int)
    merged["peak_period"] = merged.hour.isin([7,8,9,10,17,18,19,20]).astype(int)
    merged["hour_sin"] = np.sin(2*np.pi*merged.hour/24); merged["hour_cos"] = np.cos(2*np.pi*merged.hour/24)
    merged["volume_capacity_ratio"] = merged.traffic_volume / (merged.road_capacity / 2)
    merged["rain_flag"] = (merged.rainfall.fillna(0) > 0).astype(int)
    merged["low_visibility_flag"] = (merged.visibility.fillna(10000) < 3000).astype(int)
    for col in ["traffic_volume", "avg_speed"]:
        group = merged.groupby("road_id")[col]
        merged[f"{col}_lag_1"] = group.shift(1)
        merged[f"{col}_lag_2"] = group.shift(2)
        merged[f"{col}_rolling_4"] = group.transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    merged = merged.dropna(subset=["traffic_volume_lag_1", "avg_speed_lag_1"]).sort_values("timestamp")
    merged.to_csv(OUT / "flowcast_processed.csv", index=False)
    log.append(f"Created {len(merged):,} analysis-ready rows and {len(merged.columns)} columns.")
    report = ["# FlowCast data-quality report", "", "## Audit results", ""]
    report += [f"- Raw missing values — {key}: {value:,}" for key, value in raw_missing.items()]
    report += ["", "## Cleaning actions", ""] + [f"- {x}" for x in log]
    report += ["", "## Reproducibility", "", "Run `python src/pipeline.py` from the project root. The raw CSV files are never modified; the pipeline writes the processed CSV only after validation, repair, merge and feature construction."]
    (ROOT / "reports" / "data_quality.md").write_text("\n".join(report) + "\n")
    print("\n".join(log))
    return merged

if __name__ == "__main__": run_pipeline()
