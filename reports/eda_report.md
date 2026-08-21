# FlowCast Step 5 — exploratory data analysis

## Scope

EDA uses the validated Step 4 merged dataset (**181,200 road/time windows**) and describes observed patterns only. It does not create modelling features or train models.

## Key findings

- The highest mean traffic volume occurs at **08:00**: **883.3 vehicles per 30-minute window**; the lowest hourly mean speed is **22.1 km/h**.
- The busiest average segment is **NL-006 — Central Flyover E**, at **565.0 vehicles per 30-minute window**.
- **5.5%** of windows are labelled Severe congestion. This class balance must be inspected again before classification modelling; macro-F1 is appropriate because class frequency may differ.
- Mean speed is **42.2 km/h** when rainfall is zero and **39.9 km/h** in the highest rainfall band. Weather should therefore be retained as a predictive input.
- Volume, speed, occupancy and travel time show structured relationships in the correlation matrix. Later models should use time-safe lagged versions—not the current-window target—to prevent leakage.

## Figures

1. `01_hourly_pattern.png` — peak-hour pattern of observed volume and speed.
2. `02_day_of_week.png` — weekday demand pattern.
3. `03_congestion_distribution.png` — class balance for the congestion target.
4. `04_rainfall_traffic.png` — weather relationship with volume and speed.
5. `05_busiest_segments.png` — corridor hot spots by average volume.
6. `06_correlation_matrix.png` — relationships among observed numeric variables.

## Implications for Step 6

Create calendar and cyclical time features, weather flags, capacity ratios, and strictly historical per-segment lags/rolling statistics. Do not use current traffic volume or current congestion as a feature for a future forecast.
