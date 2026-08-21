# FlowCast data-quality report

## Audit results

- Raw missing values — traffic_volume: 4,387
- Raw missing values — avg_speed: 4,382
- Raw missing values — occupancy: 4,383
- Raw missing values — congestion_level: 26,883

## Cleaning actions

- Loaded 178,468 sensor, 10,872 weather, and 151 calendar rows.
- Removed 1,767 duplicate road-window records.
- Flagged 704 physically impossible sensor values as missing.
- Restored 4,499 absent 30-minute sensor windows to the corridor time grid.
- Parsed vehicle_type_dist JSON into vehicle-share features (4,499 absent values defaulted to zero shares).
- Parsed DD/MM/YYYY weather dates and harmonised 9,238 weather-condition labels to controlled lowercase values.
- Merged weather and calendar; weather-key coverage before fallback: 100.0%.
- Derived congestion level for 31,123 blank records from the PRD volume-to-capacity bands.
- Created 181,175 analysis-ready rows and 50 columns.

## Reproducibility

Run `python src/pipeline.py` from the project root. The raw CSV files are never modified; the pipeline writes the processed CSV only after validation, repair, merge and feature construction.
