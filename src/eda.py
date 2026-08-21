"""Step 5: reproducible exploratory data analysis on the merged dataset only."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/processed/flowcast_merged.csv'; FIG=ROOT/'reports/figures'; REPORT=ROOT/'reports/eda_report.md'
COLORS={'Free-flow':'#2a9d8f','Moderate':'#e9c46a','Heavy':'#f4a261','Severe':'#e63946'}

def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG/name,dpi=160,bbox_inches='tight'); plt.close(fig)

def run():
    FIG.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DATA,parse_dates=['timestamp']); df['hour']=df.timestamp.dt.hour; df['weekday']=df.timestamp.dt.day_name()
    ordered_days=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    # 1 volume / speed hourly pattern
    hourly=df.groupby('hour',as_index=False).agg(traffic_volume=('traffic_volume','mean'),avg_speed=('avg_speed','mean'))
    fig,ax1=plt.subplots(figsize=(9,4)); ax2=ax1.twinx(); ax1.plot(hourly.hour,hourly.traffic_volume,color='#0b3d91',marker='o',label='Traffic volume'); ax2.plot(hourly.hour,hourly.avg_speed,color='#e76f51',marker='s',label='Average speed'); ax1.set(xlabel='Hour of day',ylabel='Mean vehicles / 30 min',xticks=range(0,24,2),title='Average traffic pattern by hour'); ax2.set_ylabel('Mean speed (km/h)'); save(fig,'01_hourly_pattern.png')
    # 2 day of week
    daily=df.groupby('weekday',as_index=False).traffic_volume.mean(); daily['weekday']=pd.Categorical(daily.weekday,ordered_days,ordered=True); daily=daily.sort_values('weekday')
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(daily.weekday,daily.traffic_volume,color='#457b9d'); ax.tick_params(axis='x',rotation=30); ax.set(title='Average volume by day of week',xlabel='',ylabel='Mean vehicles / 30 min'); save(fig,'02_day_of_week.png')
    # 3 congestion profile
    levels=['Free-flow','Moderate','Heavy','Severe']; counts=df.congestion_level.value_counts().reindex(levels,fill_value=0)
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(counts.index,counts.values,color=[COLORS[x] for x in counts.index]); ax.set(title='Congestion-level distribution',xlabel='',ylabel='Windows'); save(fig,'03_congestion_distribution.png')
    # 4 rainfall relation (binned to reduce noisy plot)
    rain=df.assign(rain_band=pd.cut(df.rainfall,[-.01,0,.5,2,5,100],labels=['0','0–0.5','0.5–2','2–5','5+'])).groupby('rain_band',observed=False).agg(volume=('traffic_volume','mean'),speed=('avg_speed','mean')).reset_index()
    fig,ax1=plt.subplots(figsize=(7,4)); ax2=ax1.twinx(); ax1.bar(rain.rain_band.astype(str),rain.volume,color='#264653'); ax2.plot(rain.rain_band.astype(str),rain.speed,color='#e76f51',marker='o'); ax1.set(title='Traffic conditions by rainfall band',xlabel='Hourly rainfall (mm)',ylabel='Mean vehicles / 30 min'); ax2.set_ylabel('Mean speed (km/h)'); save(fig,'04_rainfall_traffic.png')
    # 5 segment variation
    segment=df.groupby(['road_id','road_name'],as_index=False).agg(volume=('traffic_volume','mean'),speed=('avg_speed','mean')).sort_values('volume',ascending=False).head(10)
    fig,ax=plt.subplots(figsize=(10,5)); ax.barh(segment.road_name,segment.volume,color='#1d3557'); ax.invert_yaxis(); ax.set(title='Top 10 segments by average traffic volume',xlabel='Mean vehicles / 30 min',ylabel=''); save(fig,'05_busiest_segments.png')
    # 6 correlation matrix of observed numeric fields
    cols=['traffic_volume','avg_speed','occupancy','travel_time','road_capacity','signal_timing','temperature','rainfall','visibility']
    corr=df[cols].corr(); fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1); ax.set_xticks(range(len(cols)),cols,rotation=45,ha='right'); ax.set_yticks(range(len(cols)),cols); fig.colorbar(im,ax=ax,label='Correlation'); ax.set_title('Correlation of observed numeric variables'); save(fig,'06_correlation_matrix.png')

    peak_hour=int(hourly.loc[hourly.traffic_volume.idxmax(),'hour']); peak_volume=float(hourly.traffic_volume.max()); low_speed=float(hourly.avg_speed.min()); busiest=segment.iloc[0]; severe=float((df.congestion_level=='Severe').mean()); rain_speed=float(rain.speed.iloc[-1]); dry_speed=float(rain.speed.iloc[0])
    REPORT.write_text(f'''# FlowCast Step 5 — exploratory data analysis

## Scope

EDA uses the validated Step 4 merged dataset (**{len(df):,} road/time windows**) and describes observed patterns only. It does not create modelling features or train models.

## Key findings

- The highest mean traffic volume occurs at **{peak_hour:02d}:00**: **{peak_volume:.1f} vehicles per 30-minute window**; the lowest hourly mean speed is **{low_speed:.1f} km/h**.
- The busiest average segment is **{busiest.road_id} — {busiest.road_name}**, at **{busiest.volume:.1f} vehicles per 30-minute window**.
- **{severe:.1%}** of windows are labelled Severe congestion. This class balance must be inspected again before classification modelling; macro-F1 is appropriate because class frequency may differ.
- Mean speed is **{dry_speed:.1f} km/h** when rainfall is zero and **{rain_speed:.1f} km/h** in the highest rainfall band. Weather should therefore be retained as a predictive input.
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
''')
    print('Created 6 EDA figures and reports/eda_report.md')

if __name__=='__main__': run()
