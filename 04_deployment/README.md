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

## Cloud Hosting (Railway) & Alert Automation (n8n)
- **Railway FastAPI Service (`api/`)**:
  - `api/main.py`, `api/requirements.txt`, `api/Procfile`: Exposes `/health` and `/predict` REST endpoints implementing ISO 8000 quality gates, ISO 13374 thermodynamic feature extraction, and ISA-18.2 debouncing (`N = 3` consecutive windows).
  - Deploy on Railway by setting the service root directory to `04_deployment/api` and optionally setting `N8N_WEBHOOK_URL` to your n8n webhook URL.
  - **Model Serving Note**: `03_machine_learning/models/production_pdm_models.mat` is a MATLAB ensemble artifact, which cannot run inside a standard Python container without MATLAB Runtime or MATLAB Production Server. The Railway FastAPI service uses a deterministic thermodynamic/ASHRAE proxy (`model_mode: "thermodynamic_rule_proxy"`) until MATLAB weights are exported to ONNX/pickle or bridged to MATLAB Production Server.
- **n8n Workflow Template (`n8n/`)**:
  - `n8n/datacenter_pdm_alert_workflow.json`: Importable n8n workflow with a `POST /webhook/datacenter-pdm-alert` trigger and a `Switch` node routing `URGENT_DISPATCH`, `ADVISORY`, and `SENSOR_FAULT` payloads to notification formatters (ready to connect to Slack, Email, or PagerDuty).
