# Data Center Prognostics: Thermal Digital Twin & Predictive Maintenance Pipeline

A physics-based **Simscape Thermal Digital Twin** and end-to-end **Predictive Maintenance (PdM)** pipeline for liquid-cooled data centers, organized into a strict 4-stage industrial architecture (`01_sensor_layer` → `02_data_science` → `03_machine_learning` → `04_deployment`).

All simulation, data science, and machine learning scripts are implemented in native **MATLAB (`.m`)** and **Simulink/Simscape (`.slx`, `.ssc`)**.

---

## Architecture Overview

```mermaid
flowchart LR
    S1["01_sensor_layer<br/>Simscape Digital Twin<br/>& Raw Telemetry"] --> S2["02_data_science<br/>ISO 8000 Cleaning<br/>& Feature Engineering"]
    S2 --> S3["03_machine_learning<br/>Fault Diagnostics<br/>& RUL Prognostics"]
    S3 --> S4["04_deployment<br/>Model API &<br/>ISA-18.2 Alerting"]
```

### Repository Structure

```text
DataCenterPrognostics/
├── 01_sensor_layer/        # Simscape digital twin, fault injection scripts, & raw telemetry
│   ├── digital_twin/       # DataCenterDesignSimscape.prj, Components/, Workflow/Thermal/
│   ├── scripts/            # build_comprehensive_fault_twin.m, run_comprehensive_batch.m, ...
│   └── data/               # Raw telemetry CSV & MAT datasets (134 runs / 48,374 rows)
├── 02_data_science/        # ISO 8000 data cleaning, EDA, & 20 engineered features
│   ├── scripts/            # data_cleaning_and_feature_engineering.m, eda_and_feature_validation.m
│   ├── data/               # datacenter_engineered_features.csv (44,559 clean rows x 41 cols)
│   └── charts/             # eda_feature_validation_dashboard.png
├── 03_machine_learning/    # Fault classification & Remaining Useful Life (RUL) models
│   ├── scripts/            # train_production_pdm_models.m, train_rul_prognostic_system.m
│   ├── models/             # Saved .mat diagnostic & RUL models
│   └── charts/             # datacenter_thermal_rul_prognostics_chart.png
└── 04_deployment/          # Inference API & maintenance alert layer specification
```

---

## Stage 1: `01_sensor_layer` (Digital Twin & Raw Telemetry)

Built on MathWorks' `Data-Center-Simscape` 6 MW liquid-cooled thermal model ([DesignTemperatureControlForDataCenter_TimeVariant.slx](01_sensor_layer/digital_twin/Workflow/Thermal/DesignTemperatureControlDataCenter/DesignTemperatureControlForDataCenter_TimeVariant.slx)), extended with a **Time-Variant Fault Layer** that injects progressive physical degradation *mid-simulation*:

| Component | Failure Mode | Simscape Implementation |
| :--- | :--- | :--- |
| **Server Cold Plates / TIM** | `ColdPlate_TIM_Degradation` | Custom [variableThermalResistance.ssc](01_sensor_layer/digital_twin/Components/Datacenter/source/+datacenter/variableThermalResistance.ssc) |
| **CDU Pump & Chilled Piping** | `ChilledWater_Pump_Clogging` | `ChilledWater_Filter_Restriction` (`Local Restriction (TL)`) |
| **Condenser Pump & Piping** | `Condenser_Pump_Clogging` | `Condenser_Filter_Restriction` (`Local Restriction (TL)`) |
| **Industrial Chiller** | `Chiller_Degradation` | `Sum_SetpointDrift` in `Control/Chiller and Pump Control` |
| **Chilled-Water Loop** | `Coolant_Leakage` | `Coolant_Leakage_Valve` → `Reservoir (TL)` |
| **Cooling Tower & Fan** | `CoolingTower_Fouling`, `Fan_Power_Spike`, `Power_Rejection_Drop` | `WetBulb_Controlled_Temp` (`Controlled Temperature Source`) & fan drag |
| **Heat Exchanger** | `Low_HX_Efficiency` | Coupled liquid resistance & approach degradation |
| **System-Wide** | `Multi_Fault_Cascading` | Simultaneous multi-component wear |
| **Instrumentation (12 channels)** | `Sensor_*_Fault` | Per-channel bias drift, stuck-at/frozen, and noise/spikes |

### Raw Telemetry Schema (21 Columns)
- **Identifiers & Ambient**: `Run_ID`, `Time_s` (5 s grid), `Ambient_WetBulb_K`, `Ambient_Humidity_Frac`
- **Temperatures (K)**: `T_Chip_K`, `T_CoolingTower_Inlet_K`, `T_CoolingTower_Outlet_K`, `T_CDU_Supply_K`, `T_CDU_Return_K`
- **Power Meters (W)**: `Power_Chiller_W`, `Power_CDU_W`, `Power_CDU_External_Pump_W`, `Power_CoolingTower_Pump_W`, `Power_CoolingTower_Fan_W`, `Power_PDU_Servers_W`
- **Controls**: `CDU_Pump_Speed_Ratio`, `CDU_Active_Pumps`
- **Target Labels**: `Fault_Type`, `RUL_Hours`, `Diagnostic_Category` (`Healthy`, `Hardware_Degradation`, `Sensor_Failure`), `RUL_Category` (`Healthy`, `Normal (>300h)`, `Advisory (100-300h)`, `Urgent (<=100h)`, `N/A_Sensor_Fault`)

---

## Stage 2: `02_data_science` (Cleaning, EDA & Feature Engineering)

- **ISO 8000 Cleaning** ([data_cleaning_and_feature_engineering.m](02_data_science/scripts/data_cleaning_and_feature_engineering.m)):
  - Removes startup transients (`Time_s < 60`) and out-of-bounds records (`48,374` raw rows → `44,559` clean rows across `134` runs).
  - Performs a strict run-level (`Run_ID`) 80/20 split (`108` Train / `26` Test runs) **before** fitting normalization bounds (zero data leakage).
- **20 Engineered Features**:
  - **Thermodynamic**: `Total_Cooling_Power_W`, `PUE`, `DeltaT_CDU_K`, `DeltaT_CoolingTower_K`, `CoolingTower_Approach_K`, `Thermal_Resistance_K_per_W`, `HX_Effectiveness`, and 5 `Specific_*_Ratio` channels.
  - **Sensor Diagnostics (30 s rolling window)**: `*_RollStd_*` and `T_Chip_RoC_K_per_s`.
  - **Health Indicator**: Load- and weather-compensated `Health_Index_Estimated`.
- **EDA Dashboard** ([eda_and_feature_validation.m](02_data_science/scripts/eda_and_feature_validation.m)): Generates [eda_feature_validation_dashboard.png](02_data_science/charts/eda_feature_validation_dashboard.png) and [feature_statistics_summary.csv](02_data_science/data/feature_statistics_summary.csv).

---

## Stage 3: `03_machine_learning` (Diagnostics & RUL Prognostics)

- **Two-Stage Fault Isolation**:
  1. **Diagnostic Classifier**: Separates `Healthy`, `Sensor_Failure`, and specific `Hardware_Degradation` modes.
  2. **Prognostic RUL Models**: Benchmarks **Gradient Boosted Trees (`LSBoost`)**, **Deep BiLSTM**, and **Bayesian Exponential Degradation (`exponentialDegradationModel`)** with 90% confidence intervals.

---

## Stage 4: `04_deployment` (API & Maintenance Alerting)

- **ISA-18.2 Maintenance Tiers**:
  - `Normal (>300h)`: Nominal logging
  - `Advisory (100-300h)`: Schedule preventive inspection
  - `Urgent (<=100h)`: Immediate maintenance dispatch / load throttling
  - `N/A_Sensor_Fault`: Instrumentation calibration/replacement alert

---

## Industrial Standards Followed
- **ISO 13374 / ISO 17359**: Condition monitoring & diagnostics architecture (DA → DM → SD → HA → PA → AG).
- **ISO 8000**: Data quality validation, transient filtering, and physical bounds enforcement.
- **ASHRAE TC 9.9 / 90.4**: Data center liquid-cooling thermal envelopes and PUE accounting.
- **ISO/IEC 5338 & CRISP-DM**: Reproducible ML lifecycle and strict run-level validation.
- **ISA-18.2**: Tiered alarm management and debouncing.

---

## Quickstart (MATLAB R2026b)

1. Open the MATLAB project:
   ```matlab
   openProject('01_sensor_layer/digital_twin/DataCenterDesignSimscape.prj');
   ```
2. Run Data Science cleaning & EDA:
   ```matlab
   run('02_data_science/scripts/data_cleaning_and_feature_engineering.m');
   run('02_data_science/scripts/eda_and_feature_validation.m');
   ```
