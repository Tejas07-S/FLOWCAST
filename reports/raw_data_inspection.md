# FlowCast raw-data inspection

**Purpose:** Step 2 is read-only. This report identifies defects before any cleaning is performed.

## traffic_sensor_log

- Shape: **178,468 rows × 17 columns**.
- Exact duplicate rows: **1,767**.
- Missing values:
  - `traffic_volume`: 4,387
  - `avg_speed`: 4,382
  - `occupancy`: 4,383
  - `congestion_level`: 26,883

## weather_observations

- Shape: **10,872 rows × 7 columns**.
- Exact duplicate rows: **0**.
- Missing values:
  - `temperature`: 167
  - `visibility`: 111

## calendar_events

- Shape: **151 rows × 6 columns**.
- Exact duplicate rows: **0**.
- Missing values:
  - `holiday_name`: 145
  - `event_name`: 145

## Traffic-specific defects

- Duplicate road/time keys: **1,767**.
- Negative traffic volumes: **241**.
- Speeds over 200 km/h: **237**.
- Occupancy over 100%: **234**.
- Blank congestion labels: **26,883**.
- Time range: **2025-01-01** to **2025-05-31**.

## Weather-specific defects

- Raw weather labels (13): `CLEAR`, `Clear`, `Cloudy`, `FOG`, `Fog`, `Overcast`, `RAIN`, `Rain`, `clear`, `cloudy`, `foggy`, `rain `, `rainy`.
- Weather dates use DD/MM/YYYY, whereas traffic dates use YYYY-MM-DD.
- Weather is hourly, whereas traffic is at 30-minute intervals; merge requires temporal alignment.

## Planned Step 3 cleaning decisions

- Deduplicate traffic by `road_id + date + time`, retaining the most complete row.
- Convert impossible values to missing, then impute only within each road segment and time order.
- Reconstruct missing 30-minute windows before interpolation so sensor dropout is measurable.
- Standardise weather labels and parse each source date format explicitly.
- Derive blank congestion labels using the documented volume-to-capacity bands.
- Parse `vehicle_type_dist` JSON into separate vehicle-share columns.
