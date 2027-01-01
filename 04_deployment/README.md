# 04 - Deployment (Model API & Alert Layer)

This stage serves the trained diagnostic and RUL models from `03_machine_learning` for real-time monitoring:
- Streaming telemetry ingestion (from live equipment or Simscape digital twin logs)
- REST / Model API inference endpoints (`Diagnostic_Category`, `Fault_Type`, `RUL_Hours`, `RUL_Category`)
- Alerting thresholds (`Normal > 300h`, `Advisory 100-300h`, `Urgent <= 100h`, `Sensor_Failure`)
