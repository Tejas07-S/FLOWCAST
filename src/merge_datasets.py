"""Step 4: merge independently cleaned FlowCast tables with validated join keys."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM, PROCESSED = ROOT / "data" / "interim", ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "merge_report.md"

def run():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    traffic = pd.read_csv(INTERIM / "traffic_clean.csv", parse_dates=["timestamp"])
    weather = pd.read_csv(INTERIM / "weather_clean.csv", parse_dates=["timestamp"])
    calendar = pd.read_csv(INTERIM / "calendar_clean.csv", parse_dates=["date"])

    # Weather is one record per station/hour; each hourly reading serves two traffic windows.
    traffic["weather_hour"] = traffic.timestamp.dt.floor("h")
    weather = weather.rename(columns={"station_id": "weather_station_id", "timestamp": "weather_hour"})
    weather_columns = ["weather_station_id", "weather_hour", "weather_condition", "temperature", "rainfall", "visibility"]
    merged = traffic.merge(weather[weather_columns], on=["weather_station_id", "weather_hour"], how="left", validate="many_to_one")
    weather_coverage = merged.weather_condition.notna().mean()

    # Calendar is one record per day and applies corridor-wide.
    merged["calendar_date"] = merged.timestamp.dt.normalize()
    merged = merged.merge(calendar, left_on="calendar_date", right_on="date", how="left", validate="many_to_one", suffixes=("", "_calendar"))
    calendar_coverage = merged.public_holiday.notna().mean()

    if len(merged) != len(traffic):
        raise ValueError("Merge changed traffic-row count; stop and investigate key uniqueness.")
    if weather_coverage < 1 or calendar_coverage < 1:
        raise ValueError("Incomplete join coverage; do not proceed until missing keys are understood.")
    if merged.duplicated(["road_id", "timestamp"]).any():
        raise ValueError("Merged data contains duplicate road/time keys.")

    merged.to_csv(PROCESSED / "flowcast_merged.csv", index=False)
    report = f"""# FlowCast Step 4 — merge report

- Input cleaned traffic rows: **{len(traffic):,}**
- Weather join: `weather_station_id + timestamp floored to hour` (many traffic windows to one weather observation).
- Weather join coverage: **{weather_coverage:.1%}**
- Calendar join: `traffic timestamp date → calendar date` (many traffic windows to one calendar record).
- Calendar join coverage: **{calendar_coverage:.1%}**
- Output merged rows: **{len(merged):,}**
- Output columns: **{len(merged.columns)}**
- Duplicate `road_id + timestamp` keys after merge: **0**

The row count is unchanged from cleaned traffic, confirming that the joins enriched each traffic window without multiplying or discarding records. This is the Step 4 output; no modelling features have been created here.
"""
    REPORT.write_text(report)
    print(report)

if __name__ == "__main__":
    run()
