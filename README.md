# Data Center Prognostics: Thermal Digital Twin & Predictive Maintenance

> **New here?** This repository is a complete, end-to-end **Predictive Maintenance (PdM)** system for a liquid-cooled data center. It starts with a physics-based **Simscape Digital Twin** that simulates real component failures over time, cleans and engineers thermodynamic features, trains fault diagnostic and **Remaining Useful Life (RUL)** models, and ends with an **ISA-18.2 maintenance alerting** demo.

---

## How the 4-Stage Pipeline Works

```mermaid
flowchart LR
    S1["01_sensor_layer<br/>Simscape Digital Twin<br/>& Raw Telemetry"] --> S2["02_data_science<br/>ISO 8000 Cleaning<br/>& Feature Engineering"]
    S2 --> S3["03_machine_learning<br/>Fault Diagnostics<br/>& RUL Prognostics"]
    S3 --> S4["04_deployment<br/>Live Inference &<br/>ISA-18.2 Alerting"]
```

| Stage | Folder | Role in the Pipeline | Industrial Standard |
| :---: | :--- | :--- | :--- |
| **1** | [`01_sensor_layer/`](01_sensor_layer/) | Simulates the 6 MW liquid-cooled data center & emits raw telemetry | ISO 13374 (DA/DM), ASHRAE TC 9.9 |
| **2** | [`02_data_science/`](02_data_science/) | Removes startup transients, checks bounds, & engineers 20 physical features | ISO 8000, ISO 13374 (SD) |
| **3** | [`03_machine_learning/`](03_machine_learning/) | Classifies hardware vs. sensor faults & predicts Remaining Useful Life (RUL) | ISO/IEC 5338, PHM Metrics |
| **4** | [`04_deployment/`](04_deployment/) | Streams unseen telemetry & triggers debounced maintenance alerts | ISA-18.2, MLOps |

---

## Step-by-Step Walkthrough (Every Script Explained)

### Stage 1: `01_sensor_layer` — Digital Twin & Raw Data Generation
This layer represents the physical equipment and sensors. Every fault run starts **Healthy** and degrades **gradually** over 1,800 seconds across 4 seasons and dynamic IT workloads.

1. **[`variableThermalResistance.ssc`](01_sensor_layer/digital_twin/Components/Datacenter/source/+datacenter/variableThermalResistance.ssc)**
   - Custom Simscape component that turns cold-plate thermal resistance into a time-varying input signal (instead of a static compile-time constant).
2. **[`build_comprehensive_fault_twin.m`](01_sensor_layer/scripts/build_comprehensive_fault_twin.m)**
   - Takes the base MathWorks model and wires a top-level **`Time-Variant Fault Layer`** into [`DesignTemperatureControlForDataCenter_TimeVariant.slx`](01_sensor_layer/digital_twin/Workflow/Thermal/DesignTemperatureControlDataCenter/DesignTemperatureControlForDataCenter_TimeVariant.slx).
   - Injects mid-simulation faults: cold-plate TIM wear, chilled-water & condenser pump clogging (`Local Restriction (TL)`), coolant leakage (`Reservoir (TL)`), chiller setpoint drift, and cooling tower fouling.
3. **[`run_comprehensive_batch.m`](01_sensor_layer/scripts/run_comprehensive_batch.m)** & **[`merge_comprehensive_dataset.m`](01_sensor_layer/scripts/merge_comprehensive_dataset.m)**
   - Runs multi-season, dynamic-workload simulations at 5-second sampling and merges them into [`datacenter_comprehensive_rul_dataset.csv`](01_sensor_layer/data/datacenter_comprehensive_rul_dataset.csv).
4. **[`build_diagnostic_and_rul_dataset.m`](01_sensor_layer/scripts/build_diagnostic_and_rul_dataset.m)**
   - Adds **12 individual sensor failure runs** (bias drift, frozen/stuck-at, noise/spikes) and appends `Diagnostic_Category` (`Healthy`, `Hardware_Degradation`, `Sensor_Failure`) and `RUL_Category` (`Normal >300h`, `Advisory 100-300h`, `Urgent <=100h`, `N/A_Sensor_Fault`).
   - **Output**: [`datacenter_diagnostic_and_rul_dataset.csv`](01_sensor_layer/data/datacenter_diagnostic_and_rul_dataset.csv) (**21 raw columns**).

---

### Stage 2: `02_data_science` — Cleaning, Feature Engineering & EDA
This layer turns raw equipment logs into clean, leakage-free machine learning features.

1. **[`data_cleaning_and_feature_engineering.m`](02_data_science/scripts/data_cleaning_and_feature_engineering.m)**
   - **ISO 8000 Cleaning**: Drops startup solver transients (`Time_s < 60`) and out-of-bounds records (`48,374` raw rows → **`44,559` clean rows** across **`134` runs**).
   - **Zero-Leakage Split**: Splits strictly by `Run_ID` (`108` Train / `26` Test runs) **before** fitting normalization quantiles.
   - **20 Engineered Features**: Computes `PUE`, `Total_Cooling_Power_W`, `DeltaT_CDU_K`, `DeltaT_CoolingTower_K`, `CoolingTower_Approach_K`, `Thermal_Resistance_K_per_W`, `HX_Effectiveness`, 5 load-normalized `Specific_*_Ratio` channels, 30-second rolling sensor variance (`*_RollStd_*`), rate-of-change (`T_Chip_RoC_K_per_s`), and `Health_Index_Estimated`.
   - **Outputs**: [`datacenter_engineered_features.csv`](02_data_science/data/datacenter_engineered_features.csv) (`44,559 × 41`) & [`data_quality_report.csv`](02_data_science/data/data_quality_report.csv).
2. **[`eda_and_feature_validation.m`](02_data_science/scripts/eda_and_feature_validation.m)**
   - Computes train-only feature statistics ([`feature_statistics_summary.csv`](02_data_science/data/feature_statistics_summary.csv)) and generates the EDA dashboard:

![EDA and Feature Validation Dashboard](02_data_science/charts/eda_feature_validation_dashboard.png)

---

### Stage 3: `03_machine_learning` — Two-Stage Diagnostics & RUL Prognostics
This layer separates instrumentation faults from real hardware wear so RUL predictions stay accurate.

1. **[`run_ml_pipeline_demo.m`](03_machine_learning/scripts/run_ml_pipeline_demo.m)** *(Primary 4-Stage Demo Script)*
   - **Stage A (Diagnostic Classifier)**: Random Forest ensemble (`80` trees) trained on the `108` Train runs and evaluated on the `26` completely unseen Test runs:
     - **3-Class Triage** (`Healthy` vs `Hardware_Degradation` vs `Sensor_Failure`): **`76.73%`** accuracy.
     - **23-Class Fine-Grained Faults**: **`50.81%`** accuracy.
   - **Stage B (RUL Regressor)**: Gradient Boosted Trees (`LSBoost`, `150` cycles) trained strictly on `Hardware_Degradation` runs:
     - **Test MAE**: **`99.20 hours`** | **Test RMSE**: **`129.21 hours`** | **Test $R^2$**: **`0.6141`** | **$\alpha-\lambda$ ($\pm 25\%$ bound)**: **`51.77%`**.
   - **Output**: [`pdm_4stage_demo_models.mat`](03_machine_learning/models/pdm_4stage_demo_models.mat).
2. Additional reference scripts: [`train_production_pdm_models.m`](03_machine_learning/scripts/train_production_pdm_models.m) and [`train_rul_prognostic_system.m`](03_machine_learning/scripts/train_rul_prognostic_system.m) (includes Deep BiLSTM & Bayesian `exponentialDegradationModel` benchmarks).

---

### Stage 4: `04_deployment` — Live Inference & ISA-18.2 Alerting
This layer simulates streaming live equipment telemetry and dispatches debounced maintenance alerts.

1. **[`run_deployment_alert_demo.m`](04_deployment/scripts/run_deployment_alert_demo.m)**
   - Streams an unseen test run (`Run #11`, `ColdPlate_TIM_Degradation`) sample-by-sample through the saved `03_machine_learning` models.
   - Applies **ISA-18.2 debouncing** (requires 3 consecutive anomalous samples before triggering an alarm):
     ```text
     t=  60s | T_Chip=287.6K | Diag=Hardware_Degradation | PredRUL=753.5h | Alert=NORMAL (>300h)
     t=1260s | T_Chip=325.2K | Diag=Hardware_Degradation | PredRUL=294.5h | Alert=DEBOUNCING_ADVISORY
     t=1460s | T_Chip=331.5K | Diag=Hardware_Degradation | PredRUL=253.4h | Alert=ADVISORY (100-300h)
     t=1800s | T_Chip=344.4K | Diag=Hardware_Degradation | PredRUL= 92.7h | Alert=URGENT (<=100h)
     -> ISA-18.2 Advisory Triggered at t = 1235 s
     -> ISA-18.2 Urgent Dispatch Triggered at t = 1790 s
     ```

---

## Live Demo Runbook (MATLAB R2026b)

Run these commands in order during your walkthrough:

```matlab
% 1. Open the Digital Twin Project (Stage 1)
openProject('01_sensor_layer/digital_twin/DataCenterDesignSimscape.prj');
open_system('DesignTemperatureControlForDataCenter_TimeVariant');

% 2. Clean Data & Engineer Features (Stage 2)
run('02_data_science/scripts/data_cleaning_and_feature_engineering.m');
run('02_data_science/scripts/eda_and_feature_validation.m');

% 3. Train Diagnostic & RUL Models (Stage 3)
run('03_machine_learning/scripts/run_ml_pipeline_demo.m');

% 4. Run Live Streaming Inference & Alerting Demo (Stage 4)
run('04_deployment/scripts/run_deployment_alert_demo.m');
```
