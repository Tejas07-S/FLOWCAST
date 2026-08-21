# FlowCast Step 6 — feature engineering report

## Forecast framing

Every record is a forecast **made at timestamp t for timestamp t+1 (30 minutes ahead)**, within the same road segment. The data set contains **180,000** valid forecast records after removing the early records that have insufficient history and final records without a future target.

## Future targets

- `target_volume_next` — traffic volume at t+1 (regression).
- `target_travel_time_next` — travel time at t+1 (regression).
- `target_congestion_next` — congestion class at t+1 (four-class classification).
- `target_accident_risk_next` — whether `accident_count > 0` at t+1 (binary classification).

## Feature groups

- **Time:** cyclic hour/day encoding, weekend and peak-period indicators.
- **Calendar:** public-holiday, event, roadwork and peak interactions.
- **Weather:** temperature, rainfall, visibility, rain/low-visibility flags and one-hot weather conditions.
- **Road/capacity:** capacity, signal timing, vehicle mix, capacity ratio and headroom.
- **History:** per-road volume/speed/occupancy lags at 1, 2 and 48 windows plus 4/8-window rolling mean and 4-window standard deviation.

## Leakage safeguards

- Rows are sorted by `road_id, timestamp` before all shifts and rolling windows.
- Lag features use only the current or earlier observation; no `shift(-n)` is used for a feature.
- `target_*` columns are created only with `shift(-1)` and will be excluded from training features.
- Current congestion, current accident count, future weather, raw timestamps and all targets are excluded from the saved feature list.
- Time-based train/validation/test splitting will occur in Step 7, and scalers will be fit to training data only.

## Output

- Feature columns saved: **46**
- Input rows: **181,200**
- Modelling rows after required-history/target filtering: **180,000**
- Rows excluded (structurally unavailable, not bad data): **1,200** — see `reports/feature_engineering_exclusions.csv` for the per-record list (road, timestamp, reason).
- Pre-filter missing values by affected column: **{'traffic_volume_lag_2': 25, 'traffic_volume_lag_48': 1175, 'traffic_volume_rolling_mean_4': 75, 'traffic_volume_rolling_std_4': 75, 'traffic_volume_rolling_mean_8': 175, 'avg_speed_lag_2': 25, 'avg_speed_lag_48': 1175, 'avg_speed_rolling_mean_4': 75, 'avg_speed_rolling_std_4': 75, 'avg_speed_rolling_mean_8': 175, 'occupancy_lag_2': 25, 'occupancy_lag_48': 1175, 'occupancy_rolling_mean_4': 75, 'occupancy_rolling_std_4': 75, 'occupancy_rolling_mean_8': 175, 'target_timestamp': 25, 'target_volume_next': 25, 'target_travel_time_next': 25, 'target_congestion_next': 25}**

## Row-count reconciliation

181,200 input rows − 1,200 structurally-excluded rows = 180,000 modelling rows.
This accounts for every input row: none are silently dropped for any other reason.
