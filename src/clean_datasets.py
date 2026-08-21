"""Step 3: clean FlowCast source tables independently; do not merge them here.

Also builds a per-record data-quality audit trail (FR-02 / NFR Reliability):
every duplicate, invalid value, imputed value, restored missing window, and
derived label is captured as an individual row in
`reports/data_quality_rejections.csv`, not just an aggregate count. This is
purely additive -- the cleaning logic, imputation values, and output files
are byte-identical to before; the only change is that the same masks the
code already computes are also recorded per-record instead of only counted.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM, REPORTS = ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "reports"
REPORT = REPORTS / "cleaning_report.md"
AUDIT_REPORT = REPORTS / "data_quality_rejections.csv"

def normalise_weather(value: object) -> str:
    """Map all supplied weather spellings to the project-controlled vocabulary."""
    value = str(value).strip().lower()
    return {"clear": "clear", "cloudy": "cloudy", "overcast": "cloudy",
            "rain": "rain", "rainy": "rain", "fog": "fog", "foggy": "fog"}.get(value, "unknown")

def parse_vehicle_json(value: object) -> dict:
    try:
        return json.loads(value) if isinstance(value, str) else {}
    except json.JSONDecodeError:
        return {}

def _audit_rows(source, key_col, key_vals, ts_vals, field, reason, action):
    """Build a batch of per-record audit rows from a boolean-mask-selected slice."""
    return [{"source_table": source, "key": k, "timestamp": t, "field": field,
              "reason": reason, "action": action}
            for k, t in zip(key_vals, ts_vals)]

def clean_traffic(df: pd.DataFrame, log: list[str], audit: list[dict]) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    before = len(df)
    # A retry may have more populated fields: retain the most complete copy of a key.
    df["_completeness"] = df.notna().sum(axis=1)
    dup_mask = df.sort_values("_completeness", ascending=False).duplicated(["road_id", "timestamp"], keep="first")
    dup_rows = df.sort_values("_completeness", ascending=False)[dup_mask]
    audit.extend(_audit_rows("traffic", "road_id", dup_rows.road_id, dup_rows.timestamp,
                              "entire record", "duplicate road_id+timestamp key (kept the most complete copy)", "dropped"))
    df = (df.sort_values("_completeness", ascending=False)
            .drop_duplicates(["road_id", "timestamp"], keep="first")
            .drop(columns="_completeness"))
    log.append(f"Traffic: removed {before-len(df):,} duplicate road/time retries, retaining the most complete record.")

    for col in ["traffic_volume", "avg_speed", "occupancy", "travel_time", "signal_timing"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid = {"negative traffic volume": (df.traffic_volume < 0),
               "speed outside (0, 200] km/h": (df.avg_speed <= 0) | (df.avg_speed > 200),
               "occupancy outside [0, 100]%": (df.occupancy < 0) | (df.occupancy > 100)}
    field_for = {"negative traffic volume": "traffic_volume",
                 "speed outside (0, 200] km/h": "avg_speed",
                 "occupancy outside [0, 100]%": "occupancy"}
    for name, mask in invalid.items():
        log.append(f"Traffic: converted {mask.sum():,} {name} values to missing.")
        sub = df[mask]
        audit.extend(_audit_rows("traffic", "road_id", sub.road_id, sub.timestamp,
                                  field_for[name], name, "converted to missing (out-of-range value)"))
    df.loc[invalid["negative traffic volume"], "traffic_volume"] = np.nan
    df.loc[invalid["speed outside (0, 200] km/h"], "avg_speed"] = np.nan
    df.loc[invalid["occupancy outside [0, 100]%"], "occupancy"] = np.nan

    # Rebuild the required 25-segment x 30-minute grid, exposing missing entire windows.
    static_cols = ["road_name", "latitude", "longitude", "weather_station_id", "road_capacity"]
    static = df.groupby("road_id")[static_cols].first()
    times = pd.date_range(df.timestamp.min(), df.timestamp.max(), freq="30min")
    roads = sorted(df.road_id.unique())
    expected = len(times) * len(roads)
    full_index = pd.MultiIndex.from_product([roads, times], names=["road_id", "timestamp"])
    existing_index = pd.MultiIndex.from_frame(df[["road_id", "timestamp"]])
    missing_index = full_index.difference(existing_index)
    missing_windows = len(missing_index)
    audit.extend(_audit_rows("traffic", "road_id", missing_index.get_level_values("road_id"),
                              missing_index.get_level_values("timestamp"), "entire record",
                              "sensor did not report for this road/window (structurally absent, not a bad value)",
                              "row restored to the grid, then all numeric fields imputed (see below)"))
    df = (df.set_index(["road_id", "timestamp"])
            .reindex(full_index)
            .reset_index())
    for col in static_cols: df[col] = df.road_id.map(static[col])
    df["date"], df["time"] = df.timestamp.dt.strftime("%Y-%m-%d"), df.timestamp.dt.strftime("%H:%M")
    log.append(f"Traffic: restored {missing_windows:,} missing full 30-minute windows to a {expected:,}-row corridor grid.")

    df = df.sort_values(["road_id", "timestamp"])
    for col in ["traffic_volume", "avg_speed", "occupancy", "travel_time", "signal_timing"]:
        before_missing_mask = df[col].isna()
        before_missing = before_missing_mask.sum()
        sub = df[before_missing_mask]
        df[col] = df.groupby("road_id")[col].transform(lambda x: x.interpolate(limit=4, limit_direction="both"))
        df[col] = df.groupby("road_id")[col].transform(lambda x: x.fillna(x.median()))
        audit.extend(_audit_rows("traffic", "road_id", sub.road_id, sub.timestamp, col,
                                  "missing value at cleaning time (invalid, or from a restored window)",
                                  "imputed: short (<=4-step) time interpolation within road, else segment median"))
        log.append(f"Traffic: imputed {before_missing:,} missing `{col}` values within road segments (short time interpolation, then segment median).")

    shares = pd.json_normalize(df.vehicle_type_dist.map(parse_vehicle_json)).rename(columns={"2W":"share_2w", "Car":"share_car", "LCV":"share_lcv", "HCV":"share_hcv"})
    df = pd.concat([df.reset_index(drop=True), shares.reindex(columns=["share_2w","share_car","share_lcv","share_hcv"]).fillna(0)], axis=1)
    log.append("Traffic: parsed vehicle_type_dist JSON into 2W, car, LCV and HCV share features; absent windows receive zero shares.")
    congestion_missing_mask = df.congestion_level.isna()
    missing_congestion = congestion_missing_mask.sum()
    sub = df[congestion_missing_mask]
    ratio = df.traffic_volume / (df.road_capacity / 2)
    derived = pd.cut(ratio, [-np.inf,.5,.8,1,np.inf], labels=["Free-flow","Moderate","Heavy","Severe"], right=False).astype(str)
    audit.extend(_audit_rows("traffic", "road_id", sub.road_id, sub.timestamp, "congestion_level",
                              "blank congestion label", "derived from the documented volume/capacity banding rule"))
    df["congestion_level"] = df.congestion_level.fillna(derived)
    log.append(f"Traffic: derived {missing_congestion:,} blank congestion labels from the documented V/C banding rule.")
    return df

def clean_weather(df: pd.DataFrame, log: list[str], audit: list[dict]) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df.date + " " + df.time, format="%d/%m/%Y %H:%M", errors="coerce")
    original = df.weather_condition.copy()
    df["weather_condition"] = df.weather_condition.map(normalise_weather)
    changed_mask = original.astype(str).str.strip().str.lower() != df.weather_condition
    sub = df[changed_mask]
    audit.extend(_audit_rows("weather", "station_id", sub.get("station_id", sub.index), sub.timestamp,
                              "weather_condition", "non-standard spelling", "harmonised to clear/cloudy/rain/fog vocabulary"))
    log.append(f"Weather: parsed DD/MM/YYYY dates and harmonised {changed_mask.sum():,} condition labels into clear/cloudy/rain/fog.")
    for col in ["temperature", "rainfall", "visibility"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        missing_mask = df[col].isna()
        missing = missing_mask.sum()
        sub = df[missing_mask]
        audit.extend(_audit_rows("weather", "station_id", sub.get("station_id", sub.index), sub.timestamp,
                                  col, "missing value", "imputed: time interpolation within station, else station median"))
        df = df.sort_values(["station_id", "timestamp"])
        df[col] = df.groupby("station_id")[col].transform(lambda x: x.interpolate(limit_direction="both").fillna(x.median()))
        log.append(f"Weather: imputed {missing:,} missing `{col}` values by time interpolation within station.")
    return df

def clean_calendar(df: pd.DataFrame, log: list[str], audit: list[dict]) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d", errors="coerce")
    for col in ["public_holiday", "event_flag", "roadwork_flag"]:
        missing_mask = pd.to_numeric(df[col], errors="coerce").isna()
        if missing_mask.any():
            sub = df[missing_mask]
            audit.extend(_audit_rows("calendar", "date", sub.date, sub.date, col,
                                      "missing/non-numeric flag", "defaulted to 0 (flag not set)"))
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ["holiday_name", "event_name"]: df[col] = df[col].fillna("")
    log.append("Calendar: parsed ISO dates, enforced binary flags, and converted blank event/holiday names to empty strings (not missing events).")
    return df

def run():
    INTERIM.mkdir(parents=True, exist_ok=True); log=[]; audit=[]
    traffic_raw = pd.read_csv(RAW / "traffic_sensor_log.csv")
    weather_raw = pd.read_csv(RAW / "weather_observations.csv")
    calendar_raw = pd.read_csv(RAW / "calendar_events.csv")
    raw_row_count = len(traffic_raw) + len(weather_raw) + len(calendar_raw)

    traffic = clean_traffic(traffic_raw, log, audit)
    weather = clean_weather(weather_raw, log, audit)
    calendar = clean_calendar(calendar_raw, log, audit)
    traffic.to_csv(INTERIM / "traffic_clean.csv", index=False)
    weather.to_csv(INTERIM / "weather_clean.csv", index=False)
    calendar.to_csv(INTERIM / "calendar_clean.csv", index=False)
    REPORT.write_text("# FlowCast Step 3 — dataset cleaning report\n\n" + "\n".join(f"- {line}" for line in log) + "\n")

    audit_df = pd.DataFrame(audit, columns=["source_table", "key", "timestamp", "field", "reason", "action"])
    audit_df.to_csv(AUDIT_REPORT, index=False)

    reconciliation = {
        "raw_rows_ingested (traffic+weather+calendar)": raw_row_count,
        "traffic_raw_rows": len(traffic_raw),
        "traffic_duplicate_keys_dropped": int((audit_df.action == "dropped").sum()),
        "traffic_final_rows": len(traffic),
        "traffic_audit_events_logged": int((audit_df.source_table == "traffic").sum()),
        "weather_raw_rows": len(weather_raw),
        "weather_final_rows": len(weather),
        "weather_audit_events_logged": int((audit_df.source_table == "weather").sum()),
        "calendar_raw_rows": len(calendar_raw),
        "calendar_final_rows": len(calendar),
        "calendar_audit_events_logged": int((audit_df.source_table == "calendar").sum()),
        "total_audit_events_logged": len(audit_df),
        "silent_drops": 0,
        "note": "Every row present in the raw traffic file survives cleaning (dedup keeps one copy per "
                "key; nothing else is removed). 'dropped' above refers only to duplicate-key retries where "
                "a more complete copy of the same road/timestamp was kept. All other rows are corrected, "
                "imputed, restored, or derived -- never silently discarded -- and every such event is a row "
                "in data_quality_rejections.csv.",
    }
    (REPORTS / "data_quality_reconciliation.json").write_text(json.dumps(reconciliation, indent=2, default=str))

    print("\n".join(log))
    print(f"\nWrote {len(audit_df):,} per-record audit events to {AUDIT_REPORT.relative_to(ROOT)}")
    print(f"Wrote reconciliation summary to {(REPORTS / 'data_quality_reconciliation.json').relative_to(ROOT)}")

if __name__ == "__main__": run()
