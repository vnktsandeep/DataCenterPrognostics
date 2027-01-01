# 02 - Data Science (Cleaning & Feature Engineering)

This stage ingests raw telemetry from `01_sensor_layer/data/datacenter_diagnostic_and_rul_dataset.csv` and performs:
- Startup transient filtering (`Time_s >= 60`)
- Data quality & sensor anomaly checks
- Thermodynamic feature engineering (`PUE`, `DeltaT_CDU`, `DeltaT_CoolingTower`, `Thermal_Resistance_K_per_W`, `HX_Effectiveness`, `Specific_Chiller_Power_Ratio`, `Specific_CDU_Pumping_Ratio`)
- Load- and weather-compensated Health Index (`HI`) synthesis
