# 04 - Deployment (Real-Time Inference & ISA-18.2 Alerting)

Adheres to MLOps (ISO/IEC 23053) and ISA-18.2 alarm management standards.

## Scripts
- `scripts/predict_telemetry_endpoint.m`:
  - Stateless production inference endpoint combining `02_data_science/scripts/validate_realtime_sensor_packet.m` (ISO 8000 / ASHRAE TC 9.9 quality gate) with `03_machine_learning/models/production_pdm_models.mat`.
  - Computes on-the-fly engineered features, monitors feature drift (`Drift_ZScore_Max`), blocks RUL inference on `BAD_SENSOR_FAULT`, and applies **ISA-18.2 debouncing** (`N = 3` consecutive windows).
- `scripts/run_production_monitoring.m`:
  - Streams unseen Test runs (`Healthy`, `Hardware_Degradation`, `Sensor_Failure`) through `predict_telemetry_endpoint.m` and logs inference latency (`~75–98 ms`) and alert states.

## Outputs
- `logs/production_alert_log.csv` (1,032 streaming inference calls)
