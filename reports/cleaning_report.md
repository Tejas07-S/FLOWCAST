# FlowCast Step 3 — dataset cleaning report

- Traffic: removed 1,767 duplicate road/time retries, retaining the most complete record.
- Traffic: converted 239 negative traffic volume values to missing.
- Traffic: converted 236 speed outside (0, 200] km/h values to missing.
- Traffic: converted 229 occupancy outside [0, 100]% values to missing.
- Traffic: restored 4,499 missing full 30-minute windows to a 181,200-row corridor grid.
- Traffic: imputed 9,086 missing `traffic_volume` values within road segments (short time interpolation, then segment median).
- Traffic: imputed 9,078 missing `avg_speed` values within road segments (short time interpolation, then segment median).
- Traffic: imputed 9,072 missing `occupancy` values within road segments (short time interpolation, then segment median).
- Traffic: imputed 4,499 missing `travel_time` values within road segments (short time interpolation, then segment median).
- Traffic: imputed 4,499 missing `signal_timing` values within road segments (short time interpolation, then segment median).
- Traffic: parsed vehicle_type_dist JSON into 2W, car, LCV and HCV share features; absent windows receive zero shares.
- Traffic: derived 31,123 blank congestion labels from the documented V/C banding rule.
- Weather: parsed DD/MM/YYYY dates and harmonised 405 condition labels into clear/cloudy/rain/fog.
- Weather: imputed 167 missing `temperature` values by time interpolation within station.
- Weather: imputed 0 missing `rainfall` values by time interpolation within station.
- Weather: imputed 111 missing `visibility` values by time interpolation within station.
- Calendar: parsed ISO dates, enforced binary flags, and converted blank event/holiday names to empty strings (not missing events).
