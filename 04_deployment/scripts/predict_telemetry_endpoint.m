function response = predict_telemetry_endpoint(windowTbl, modelBundle, prevAlertState)
% PREDICT_TELEMETRY_ENDPOINT Production inference & ISA-18.2 alerting endpoint.
% Combines 02_data_science real-time sensor validation with 03_machine_learning models.
%
% Inputs:
%   windowTbl      : Table of recent raw sensor samples (>= 6 rows, 5s cadence)
%   modelBundle    : Loaded struct from production_pdm_models.mat
%   prevAlertState : Struct tracking consecutive alert counts (.ConsecWarn, .ConsecCrit)
%
% Output:
%   response       : Structured inference & alert payload (with updated .AlertState)

    tStart = tic;
    if nargin < 3 || isempty(prevAlertState)
        prevAlertState = struct('ConsecWarn', 0, 'ConsecCrit', 0);
    end

    % 1. Stage 2 Real-Time Sensor Quality Gate (ISO 8000 / ASHRAE TC 9.9)
    [qReport, ~] = validate_realtime_sensor_packet(windowTbl, 15);

    if qReport.QualityCode == 2
        response = struct( ...
            'Timestamp_s', windowTbl.Time_s(end), ...
            'ModelVersion', modelBundle.modelVersion, ...
            'QualityStatus', qReport.QualityStatus, ...
            'Diagnostic_Category', "Sensor_Failure", ...
            'Fault_Type', "Sensor_Gate_Blocked", ...
            'Predicted_RUL_Hours', NaN, ...
            'RUL_Category', "N/A_Sensor_Fault", ...
            'Alert_Level', "SENSOR_FAULT", ...
            'Recommended_Action', "Inspect instrumentation: " + strjoin(qReport.FailedChecks, "; "), ...
            'Drift_ZScore_Max', NaN, ...
            'Inference_Latency_ms', toc(tStart) * 1000, ...
            'AlertState', prevAlertState ...
        );
        return;
    end

    % 2. Compute On-The-Fly Engineered Features (identical to 02_data_science)
    latest = windowTbl(end, :);
    P_IT   = max(latest.Power_PDU_Servers_W, 1e5);

    Total_Cooling_Power_W = latest.Power_Chiller_W + latest.Power_CDU_W + ...
        latest.Power_CDU_External_Pump_W + latest.Power_CoolingTower_Pump_W + latest.Power_CoolingTower_Fan_W;
    PUE = (latest.Power_PDU_Servers_W + Total_Cooling_Power_W) / P_IT;
    DeltaT_CDU_K = latest.T_CDU_Return_K - latest.T_CDU_Supply_K;
    DeltaT_CoolingTower_K = latest.T_CoolingTower_Inlet_K - latest.T_CoolingTower_Outlet_K;
    CoolingTower_Approach_K = latest.T_CoolingTower_Outlet_K - latest.Ambient_WetBulb_K;
    Thermal_Resistance_K_per_W = (latest.T_Chip_K - latest.T_CDU_Supply_K) / P_IT;
    HX_Effectiveness = DeltaT_CDU_K / max(latest.T_Chip_K - latest.T_CDU_Supply_K, 0.1);

    Specific_Chiller_Power_Ratio   = latest.Power_Chiller_W / P_IT;
    Specific_CDU_Pumping_Ratio     = latest.Power_CDU_W / P_IT;
    Specific_ExtPump_Power_Ratio   = latest.Power_CDU_External_Pump_W / P_IT;
    Specific_TowerPump_Power_Ratio = latest.Power_CoolingTower_Pump_W / P_IT;
    Specific_TowerFan_Power_Ratio  = latest.Power_CoolingTower_Fan_W / P_IT;

    nWin = min(6, height(windowTbl));
    T_Chip_RollStd_K       = std(windowTbl.T_Chip_K(end-nWin+1:end));
    T_CDU_Supply_RollStd_K = std(windowTbl.T_CDU_Supply_K(end-nWin+1:end));
    T_CT_Outlet_RollStd_K  = std(windowTbl.T_CoolingTower_Outlet_K(end-nWin+1:end));
    Pump_Speed_RollStd     = std(windowTbl.CDU_Pump_Speed_Ratio(end-nWin+1:end));
    P_CDU_RollStd_W        = std(windowTbl.Power_CDU_W(end-nWin+1:end));
    if height(windowTbl) >= 2
        dt = max(windowTbl.Time_s(end) - windowTbl.Time_s(end-1), 1e-3);
        T_Chip_RoC_K_per_s = (windowTbl.T_Chip_K(end) - windowTbl.T_Chip_K(end-1)) / dt;
    else
        T_Chip_RoC_K_per_s = 0;
    end

    qb = modelBundle.qBounds;
    degRth  = min(1, max(0, (Thermal_Resistance_K_per_W - qb.Rth(1)) / max(qb.Rth(2) - qb.Rth(1), 1e-8)));
    degExtP = min(1, max(0, (Specific_ExtPump_Power_Ratio - qb.ExtP(1)) / max(qb.ExtP(2) - qb.ExtP(1), 1e-8)));
    degTwrP = min(1, max(0, (Specific_TowerPump_Power_Ratio - qb.TwrP(1)) / max(qb.TwrP(2) - qb.TwrP(1), 1e-8)));
    degSup  = min(1, max(0, (latest.T_CDU_Supply_K - qb.Sup(1)) / max(qb.Sup(2) - qb.Sup(1), 1e-8)));
    Health_Index_Estimated = max(0, min(1, 1.0 - (0.35*degRth + 0.25*degExtP + 0.20*degTwrP + 0.20*degSup)));

    featVec = table( ...
        latest.Ambient_WetBulb_K, latest.Ambient_Humidity_Frac, latest.T_Chip_K, ...
        latest.T_CoolingTower_Inlet_K, latest.T_CoolingTower_Outlet_K, ...
        latest.T_CDU_Supply_K, latest.T_CDU_Return_K, ...
        latest.Power_Chiller_W, latest.Power_CDU_W, latest.Power_CDU_External_Pump_W, ...
        latest.Power_CoolingTower_Pump_W, latest.Power_CoolingTower_Fan_W, latest.Power_PDU_Servers_W, ...
        latest.CDU_Pump_Speed_Ratio, Total_Cooling_Power_W, PUE, ...
        DeltaT_CDU_K, DeltaT_CoolingTower_K, CoolingTower_Approach_K, ...
        Thermal_Resistance_K_per_W, HX_Effectiveness, ...
        Specific_Chiller_Power_Ratio, Specific_CDU_Pumping_Ratio, ...
        Specific_ExtPump_Power_Ratio, Specific_TowerPump_Power_Ratio, ...
        Specific_TowerFan_Power_Ratio, T_Chip_RollStd_K, ...
        T_CDU_Supply_RollStd_K, T_CT_Outlet_RollStd_K, ...
        Pump_Speed_RollStd, P_CDU_RollStd_W, T_Chip_RoC_K_per_s, ...
        Health_Index_Estimated, ...
        'VariableNames', modelBundle.featureCols);

    % 3. Drift Check (Max Z-score vs Training Baseline)
    zMax = max(abs((table2array(featVec) - modelBundle.trainBaselineMean) ./ max(modelBundle.trainBaselineStd, 1e-6)));

    % 4. Two-Stage ML Inference
    predDiag  = string(predict(modelBundle.diagTriageModel, featVec));
    predFault = string(predict(modelBundle.faultClfModel, featVec));

    if predDiag == "Sensor_Failure"
        predRUL = NaN;
        rulCat  = "N/A_Sensor_Fault";
        alertLvl = "SENSOR_FAULT";
        action   = "Inspect instrumentation for " + predFault;
    else
        predRUL = max(0, predict(modelBundle.rulModel, featVec));
        if predDiag == "Healthy" && predRUL > 300
            rulCat = "Healthy";
            prevAlertState.ConsecWarn = 0;
            prevAlertState.ConsecCrit = 0;
            alertLvl = "NORMAL";
            action   = "Nominal operation";
        elseif predRUL <= 100
            rulCat = "Urgent (<=100h)";
            prevAlertState.ConsecCrit = prevAlertState.ConsecCrit + 1;
            if prevAlertState.ConsecCrit >= 3
                alertLvl = "URGENT_DISPATCH";
                action   = "Immediate maintenance dispatch & workload throttling (" + predFault + ")";
            else
                alertLvl = "DEBOUNCING_URGENT";
                action   = "Monitoring consecutive urgent samples";
            end
        elseif predRUL <= 300
            rulCat = "Advisory (100-300h)";
            prevAlertState.ConsecWarn = prevAlertState.ConsecWarn + 1;
            prevAlertState.ConsecCrit = 0;
            if prevAlertState.ConsecWarn >= 3
                alertLvl = "ADVISORY";
                action   = "Schedule preventive inspection for " + predFault;
            else
                alertLvl = "DEBOUNCING_ADVISORY";
                action   = "Monitoring consecutive advisory samples";
            end
        else
            rulCat = "Normal (>300h)";
            prevAlertState.ConsecWarn = 0;
            prevAlertState.ConsecCrit = 0;
            alertLvl = "NORMAL";
            action   = "Nominal operation";
        end
    end

    response = struct( ...
        'Timestamp_s', latest.Time_s, ...
        'ModelVersion', modelBundle.modelVersion, ...
        'QualityStatus', qReport.QualityStatus, ...
        'Diagnostic_Category', predDiag, ...
        'Fault_Type', predFault, ...
        'Predicted_RUL_Hours', predRUL, ...
        'RUL_Category', rulCat, ...
        'Alert_Level', alertLvl, ...
        'Recommended_Action', action, ...
        'Drift_ZScore_Max', zMax, ...
        'Inference_Latency_ms', toc(tStart) * 1000, ...
        'AlertState', prevAlertState ...
    );
end
