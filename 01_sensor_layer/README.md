# 01 - Sensor Layer (Simscape Thermal Digital Twin)

This stage represents the physical data center thermal digital twin and raw telemetry emitter.

## Contents
- `scripts/`
  - `build_comprehensive_fault_twin.m`: Builds `DesignTemperatureControlForDataCenter_TimeVariant.slx` with time-variant fault injection (`ColdPlate_Variable_R`, `ChilledWater_Filter_Restriction`, `Condenser_Filter_Restriction`, `Coolant_Leakage_Valve`, `Sum_SetpointDrift`, `WetBulb_Controlled_Temp`).
  - `run_comprehensive_batch.m` & `merge_comprehensive_dataset.m`: Executes multi-season, dynamic-workload gradual degradation runs.
  - `build_diagnostic_and_rul_dataset.m`: Generates per-sensor failure runs and appends `Diagnostic_Category` and `RUL_Category`.
- `data/`
  - `datacenter_diagnostic_and_rul_dataset.csv` (24,909 rows x 21 columns, 69 runs)
  - `datacenter_comprehensive_rul_dataset.csv` (20,577 rows x 19 columns, 57 physical runs)

## Opening the Digital Twin in MATLAB
1. Open `01_sensor_layer/digital_twin/DataCenterDesignSimscape.prj`.
2. Open `01_sensor_layer/digital_twin/Workflow/Thermal/DesignTemperatureControlDataCenter/DesignTemperatureControlForDataCenter_TimeVariant.slx`.
