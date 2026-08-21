# FlowCast Step 4 — merge report

- Input cleaned traffic rows: **181,200**
- Weather join: `weather_station_id + timestamp floored to hour` (many traffic windows to one weather observation).
- Weather join coverage: **100.0%**
- Calendar join: `traffic timestamp date → calendar date` (many traffic windows to one calendar record).
- Calendar join coverage: **100.0%**
- Output merged rows: **181,200**
- Output columns: **34**
- Duplicate `road_id + timestamp` keys after merge: **0**

The row count is unchanged from cleaned traffic, confirming that the joins enriched each traffic window without multiplying or discarding records. This is the Step 4 output; no modelling features have been created here.
