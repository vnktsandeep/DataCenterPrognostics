# 03 - Machine Learning (Diagnostics & RUL Prognostics)

This stage trains and evaluates predictive maintenance models on engineered features from `02_data_science`:
- `scripts/train_production_pdm_models.m`: Random Forest fault classifier & Gradient Boosted RUL regressor.
- `scripts/train_rul_prognostic_system.m`: Benchmarks Gradient Boosted Trees, Deep BiLSTM, and Bayesian Exponential Degradation (Kalman filter) with 90% confidence intervals.
- `models/`: Saved `.mat` model artifacts.
- `charts/`: Validation plots (`datacenter_thermal_rul_prognostics_chart.png`).
