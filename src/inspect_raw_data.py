"""Step 2: read-only quality inspection of the three supplied FlowCast CSV files."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "raw_data_inspection.md"

def section(title):
    return [f"## {title}", ""]

def inspect():
    traffic = pd.read_csv(RAW / "traffic_sensor_log.csv")
    weather = pd.read_csv(RAW / "weather_observations.csv")
    calendar = pd.read_csv(RAW / "calendar_events.csv")
    lines = ["# FlowCast raw-data inspection", "", "**Purpose:** Step 2 is read-only. This report identifies defects before any cleaning is performed.", ""]

    for name, df in [("traffic_sensor_log", traffic), ("weather_observations", weather), ("calendar_events", calendar)]:
        lines += section(name)
        lines += [f"- Shape: **{df.shape[0]:,} rows × {df.shape[1]} columns**.", f"- Exact duplicate rows: **{df.duplicated().sum():,}**.", "- Missing values:"]
        lines += [f"  - `{col}`: {count:,}" for col, count in df.isna().sum().items() if count] or ["  - None"]
        lines.append("")

    lines += section("Traffic-specific defects")
    key_dupes = traffic.duplicated(["road_id", "date", "time"]).sum()
    lines += [
        f"- Duplicate road/time keys: **{key_dupes:,}**.",
        f"- Negative traffic volumes: **{(pd.to_numeric(traffic.traffic_volume, errors='coerce') < 0).sum():,}**.",
        f"- Speeds over 200 km/h: **{(pd.to_numeric(traffic.avg_speed, errors='coerce') > 200).sum():,}**.",
        f"- Occupancy over 100%: **{(pd.to_numeric(traffic.occupancy, errors='coerce') > 100).sum():,}**.",
        f"- Blank congestion labels: **{traffic.congestion_level.isna().sum():,}**.",
        f"- Time range: **{traffic.date.min()}** to **{traffic.date.max()}**.", ""
    ]
    lines += section("Weather-specific defects")
    raw_labels = sorted(weather.weather_condition.dropna().astype(str).unique())
    lines += [f"- Raw weather labels ({len(raw_labels)}): {', '.join('`'+x+'`' for x in raw_labels)}.",
              "- Weather dates use DD/MM/YYYY, whereas traffic dates use YYYY-MM-DD.",
              "- Weather is hourly, whereas traffic is at 30-minute intervals; merge requires temporal alignment.", ""]
    lines += section("Planned Step 3 cleaning decisions")
    lines += [
        "- Deduplicate traffic by `road_id + date + time`, retaining the most complete row.",
        "- Convert impossible values to missing, then impute only within each road segment and time order.",
        "- Reconstruct missing 30-minute windows before interpolation so sensor dropout is measurable.",
        "- Standardise weather labels and parse each source date format explicitly.",
        "- Derive blank congestion labels using the documented volume-to-capacity bands.",
        "- Parse `vehicle_type_dist` JSON into separate vehicle-share columns.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")

if __name__ == "__main__":
    inspect()
