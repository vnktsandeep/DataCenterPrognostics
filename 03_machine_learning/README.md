# 03 - Machine Learning (Diagnostics & RUL Prognostics)

Adheres to ISO/IEC 5338, ISO 13374 (HA/PA), and PHM evaluation standards.

## Scripts
- `scripts/train_and_evaluate_pdm_models.m`:
  - **Stage A1**: 3-Class Diagnostic Triage (`Healthy` vs `Hardware_Degradation` vs `Sensor_Failure`) — **76.83%** test accuracy on unseen runs.
  - **Stage A2**: 23-Class Fine-Grained Fault Classifier — **50.21%** test accuracy.
  - **Stage B**: Gradient Boosted (`LSBoost`) RUL Regressor trained strictly on `Hardware_Degradation` runs — **MAE = 99.20 hrs**, **RMSE = 129.21 hrs**, **R² = 0.6141**, **Alpha-Lambda (+/-25%) = 51.77%**, **PHM Score = 6.0169**.

## Outputs
- `models/production_pdm_models.mat` (`v1.0.0` with baseline drift statistics & `qBounds`)
- `charts/ml_diagnostics_and_rul_evaluation.png`
