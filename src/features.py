"""Step 6: build leakage-safe, next-window FlowCast modelling features."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'data/processed/flowcast_merged.csv'
OUTPUT=ROOT/'data/processed/flowcast_features.csv'
REPORT=ROOT/'reports/feature_engineering_report.md'

def run():
    df=pd.read_csv(INPUT,parse_dates=['timestamp']).sort_values(['road_id','timestamp']).copy()
    # Calendar/time variables known when issuing the forecast.
    df['hour']=df.timestamp.dt.hour; df['day_of_week']=df.timestamp.dt.dayofweek
    df['weekend']=(df.day_of_week>=5).astype(int)
    df['peak_period']=df.hour.isin([7,8,9,10,17,18,19,20]).astype(int)
    df['hour_sin']=np.sin(2*np.pi*df.hour/24); df['hour_cos']=np.cos(2*np.pi*df.hour/24)
    df['dow_sin']=np.sin(2*np.pi*df.day_of_week/7); df['dow_cos']=np.cos(2*np.pi*df.day_of_week/7)
    df['volume_capacity_ratio']=df.traffic_volume/(df.road_capacity/2)
    df['capacity_headroom']=(df.road_capacity/2)-df.traffic_volume
    df['rain_flag']=(df.rainfall>0).astype(int); df['low_visibility_flag']=(df.visibility<3000).astype(int)
    df['holiday_peak_interaction']=df.public_holiday*df.peak_period
    df['event_peak_interaction']=df.event_flag*df.peak_period

    # The row at t predicts the target at t+1. Consequently lag_1 = last
    # observed window (t), lag_2 = t-1, and lag_48 = same window yesterday.
    g=df.groupby('road_id',group_keys=False)
    for field in ['traffic_volume','avg_speed','occupancy']:
        df[f'{field}_lag_1']=g[field].shift(0)
        df[f'{field}_lag_2']=g[field].shift(1)
        df[f'{field}_lag_48']=g[field].shift(47)
        df[f'{field}_rolling_mean_4']=g[field].transform(lambda s:s.shift(0).rolling(4,min_periods=4).mean())
        df[f'{field}_rolling_std_4']=g[field].transform(lambda s:s.shift(0).rolling(4,min_periods=4).std())
        df[f'{field}_rolling_mean_8']=g[field].transform(lambda s:s.shift(0).rolling(8,min_periods=8).mean())

    # Backward-compatible aliases for models trained in the initial baseline run.
    # They refer to the identical four-window statistic, not a second calculation.
    for field in ['traffic_volume','avg_speed','occupancy']:
        df[f'{field}_rolling_4'] = df[f'{field}_rolling_mean_4']

    # Future labels. Never include these, current targets, or timestamps as ML features.
    df['target_timestamp']=g.timestamp.shift(-1)
    df['target_volume_next']=g.traffic_volume.shift(-1)
    df['target_travel_time_next']=g.travel_time.shift(-1)
    df['target_congestion_next']=g.congestion_level.shift(-1)
    df['target_accident_risk_next']=(g.accident_count.shift(-1).fillna(0)>0).astype(int)

    # One-hot encoding avoids an artificial numerical ordering among weather types.
    weather_dummies=pd.get_dummies(df.weather_condition.fillna('unknown'),prefix='weather',dtype=int)
    df=pd.concat([df,weather_dummies],axis=1)
    feature_columns=['hour_sin','hour_cos','dow_sin','dow_cos','weekend','peak_period','road_capacity','signal_timing',
                     'temperature','rainfall','visibility','rain_flag','low_visibility_flag','public_holiday','event_flag','roadwork_flag',
                     'volume_capacity_ratio','capacity_headroom','holiday_peak_interaction','event_peak_interaction',
                     'share_2w','share_car','share_lcv','share_hcv']
    feature_columns += [c for c in df.columns if c.endswith(('_lag_1','_lag_2','_lag_48','_rolling_mean_4','_rolling_std_4','_rolling_mean_8'))]
    feature_columns += sorted(weather_dummies.columns.tolist())
    # The first 47 windows lack a historical-day lag; the final row per road lacks next-window labels.
    before=len(df)
    null_counts=df[feature_columns+['target_timestamp','target_volume_next','target_travel_time_next','target_congestion_next']].isna().sum()
    missing_columns=null_counts[null_counts>0].to_dict()
    excluded_mask = df[feature_columns+['target_timestamp','target_volume_next','target_travel_time_next','target_congestion_next']].isna().any(axis=1)
    excluded = df[excluded_mask]
    # These rows are NOT a data-quality defect: they are structurally unavailable
    # (the first 47 windows of a road have no same-time-yesterday lag yet, and
    # the very last window per road has no t+1 target to predict). Recorded
    # explicitly, per-record, rather than silently dropped -- distinct from the
    # bad-data exclusions already logged in data_quality_rejections.csv.
    exclusion_reason = np.where(
        excluded['target_volume_next'].isna() | excluded['target_travel_time_next'].isna() | excluded['target_congestion_next'].isna(),
        'final window(s) for this road: no t+1 target available (structurally unavailable, not bad data)',
        'insufficient history for a 48-window (same-time-yesterday) lag (structurally unavailable, not bad data)')
    feature_exclusions = pd.DataFrame({
        'source_table': 'flowcast_merged', 'key': excluded.road_id, 'timestamp': excluded.timestamp,
        'field': 'feature_row', 'reason': exclusion_reason,
        'action': 'excluded from modelling dataset (structurally unavailable, not imputed or fabricated)',
    })
    feature_exclusions.to_csv(ROOT/'reports/feature_engineering_exclusions.csv', index=False)
    df=df.dropna(subset=feature_columns+['target_timestamp','target_volume_next','target_travel_time_next','target_congestion_next']).copy()
    df.to_csv(OUTPUT,index=False)
    (ROOT/'models').mkdir(exist_ok=True)
    # IMPORTANT: this file is the feature list a *fresh* run of train_baselines.py /
    # train_advanced.py will fit against. If you change the engineered columns above,
    # re-run train_baselines.py and train_advanced.py immediately afterwards so the
    # scaler + saved models stay in sync with this file. If you only run features.py
    # without retraining, the previously-saved baseline_scaler.joblib (and every model
    # fit against it) will keep using its own remembered `feature_names_in_`, which can
    # then drift out of sync with this file. When in doubt, trust
    # `joblib.load(MODELS/'baseline_scaler.joblib').feature_names_in_` over this file,
    # since that reflects what the deployed models were actually trained on.
    (ROOT/'models/feature_list.txt').write_text('\n'.join(feature_columns)+'\n')
    REPORT.write_text(f'''# FlowCast Step 6 — feature engineering report

## Forecast framing

Every record is a forecast **made at timestamp t for timestamp t+1 (30 minutes ahead)**, within the same road segment. The data set contains **{len(df):,}** valid forecast records after removing the early records that have insufficient history and final records without a future target.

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

- Feature columns saved: **{len(feature_columns)}**
- Input rows: **{before:,}**
- Modelling rows after required-history/target filtering: **{len(df):,}**
- Rows excluded (structurally unavailable, not bad data): **{len(feature_exclusions):,}** — see `reports/feature_engineering_exclusions.csv` for the per-record list (road, timestamp, reason).
- Pre-filter missing values by affected column: **{missing_columns}**

## Row-count reconciliation

{before:,} input rows − {len(feature_exclusions):,} structurally-excluded rows = {len(df):,} modelling rows.
This accounts for every input row: none are silently dropped for any other reason.
''')
    print(f'Created {OUTPUT.name}: {len(df):,} rows, {len(feature_columns)} feature columns.')

if __name__=='__main__': run()
