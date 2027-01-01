# 02 - Data Science (Cleaning, EDA & Feature Engineering)

This stage ingests raw telemetry from `01_sensor_layer/data/datacenter_diagnostic_and_rul_dataset.csv` and enforces ISO 8000 data quality and ISO 13374 state detection:

## Scripts
- `scripts/data_cleaning_and_feature_engineering.m`:
  - Filters startup transients (`Time_s >= 60`) and enforces physical bounds (`T > 273.15 K`, `Power >= 0`).
  - Computes thermodynamic & fluidic condition indicators (`PUE`, `DeltaT_CDU_K`, `DeltaT_CoolingTower_K`, `CoolingTower_Approach_K`, `Thermal_Resistance_K_per_W`, `HX_Effectiveness`, and load-normalized `Specific_*_Ratio` channels).
  - Computes 30-second rolling sensor variance (`*_RollStd_*`) and rate-of-change (`T_Chip_RoC_K_per_s`) to isolate sensor faults from hardware wear.
  - Performs a strict run-level (`Run_ID`) 80/20 Train/Test split before fitting Health Index (`HI`) quantile bounds (zero data leakage).
- `scripts/eda_and_feature_validation.m`:
  - Computes train-only feature statistics and generates the EDA & separability dashboard.
- `scripts/validate_realtime_sensor_packet.m`:
  - Production real-time sensor validation gate (ISO 8000 / IEEE 1588 / ASHRAE TC 9.9): checks schema completeness, NaN/Inf values, timestamp monotonicity & staleness, physical temperature/power/humidity bounds, stuck/frozen sensor flatlines (`std < 1e-6`), unphysical rate-of-change spikes (`> 2.0 K/s`), and cross-sensor thermodynamic consistency (`GOOD`, `UNCERTAIN`, `BAD_SENSOR_FAULT`).

## Outputs
- `data/datacenter_engineered_features.csv` & `.mat` (44,559 clean rows x 41 columns across 134 runs)
- `data/data_quality_report.csv`
- `data/feature_statistics_summary.csv`
- `charts/eda_feature_validation_dashboard.png`
