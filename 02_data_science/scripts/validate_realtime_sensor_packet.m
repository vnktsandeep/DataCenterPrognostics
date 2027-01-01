function [qualityReport, cleanWindowTbl] = validate_realtime_sensor_packet(windowTbl, maxGapSec)
% VALIDATE_REALTIME_SENSOR_PACKET Production real-time sensor checks (ISO 8000 / ASHRAE TC 9.9).
%
% Inputs:
%   windowTbl : Table of recent sensor samples (at least 1 row; >= 6 rows for stuck/RoC checks)
%   maxGapSec : Maximum allowed timestamp gap in seconds (default: 15 s)
%
% Outputs:
%   qualityReport : Struct with fields:
%       .QualityCode   (0 = GOOD, 1 = UNCERTAIN, 2 = BAD_SENSOR_FAULT)
%       .QualityStatus ("GOOD", "UNCERTAIN", "BAD_SENSOR_FAULT")
%       .FailedChecks  (string array of triggered check names)
%       .StuckSensors  (string array of frozen channels)
%       .SpikeSensors  (string array of channels with unphysical rate-of-change)
%   cleanWindowTbl : Input table with QualityCode column appended

    if nargin < 2 || isempty(maxGapSec)
        maxGapSec = 15;
    end

    requiredCols = {
        'Time_s', 'Ambient_WetBulb_K', 'Ambient_Humidity_Frac', ...
        'T_Chip_K', 'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
        'T_CDU_Supply_K', 'T_CDU_Return_K', ...
        'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
        'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W', ...
        'CDU_Pump_Speed_Ratio', 'CDU_Active_Pumps'
    };

    failedChecks = string.empty(0, 1);
    stuckSensors = string.empty(0, 1);
    spikeSensors = string.empty(0, 1);
    qualityCode  = 0; % 0 = GOOD

    % 1. Schema Completeness Check
    missingCols = setdiff(requiredCols, windowTbl.Properties.VariableNames);
    if ~isempty(missingCols)
        failedChecks(end+1) = "SCHEMA_MISSING_COLUMNS: " + strjoin(string(missingCols), ", ");
        qualityCode = 2;
    end

    % 2. Missing / Non-Finite Values Check (ISO 8000 Completeness)
    if isempty(missingCols)
        numMat = table2array(windowTbl(:, requiredCols));
        if any(isnan(numMat(:)) | isinf(numMat(:)))
            failedChecks(end+1) = "NON_FINITE_OR_NAN_VALUES";
            qualityCode = 2;
        end
    end

    % 3. Timestamp Monotonicity & Staleness Check (IEEE 1588 / Heartbeat)
    if ismember('Time_s', windowTbl.Properties.VariableNames) && height(windowTbl) > 1
        dt = diff(windowTbl.Time_s);
        if any(dt <= 0)
            failedChecks(end+1) = "TIMESTAMP_NON_MONOTONIC";
            qualityCode = max(qualityCode, 2);
        end
        if any(dt > maxGapSec)
            failedChecks(end+1) = "TIMESTAMP_STALE_GAP_EXCEEDED";
            qualityCode = max(qualityCode, 1);
        end
    end

    % 4. Physical Bounds Check (ASHRAE TC 9.9 & Equipment Limits)
    if isempty(missingCols)
        latest = windowTbl(end, :);
        tempCols = {'Ambient_WetBulb_K', 'T_Chip_K', 'T_CoolingTower_Inlet_K', ...
                    'T_CoolingTower_Outlet_K', 'T_CDU_Supply_K', 'T_CDU_Return_K'};
        for c = 1:length(tempCols)
            v = latest.(tempCols{c});
            if v <= 273.15 || v > 380.0
                failedChecks(end+1) = "TEMP_OUT_OF_BOUNDS_" + string(tempCols{c});
                qualityCode = 2;
            end
        end

        pwrCols = {'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
                   'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W'};
        for c = 1:length(pwrCols)
            v = latest.(pwrCols{c});
            if v < 0 || v > 1.0e7
                failedChecks(end+1) = "POWER_OUT_OF_BOUNDS_" + string(pwrCols{c});
                qualityCode = 2;
            end
        end

        if latest.Ambient_Humidity_Frac < 0 || latest.Ambient_Humidity_Frac > 1
            failedChecks(end+1) = "HUMIDITY_OUT_OF_BOUNDS";
            qualityCode = 2;
        end
        if latest.CDU_Pump_Speed_Ratio < 0 || latest.CDU_Pump_Speed_Ratio > 1.05
            failedChecks(end+1) = "PUMP_SPEED_OUT_OF_BOUNDS";
            qualityCode = 2;
        end
    end

    % 5. Frozen / Stuck Sensor & Rate-of-Change Checks (requires >= 6 samples)
    if isempty(missingCols) && height(windowTbl) >= 6
        monitoredTemp = {'T_Chip_K', 'T_CDU_Supply_K', 'T_CDU_Return_K', ...
                         'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K'};
        dtWin = max(diff(windowTbl.Time_s(end-5:end)), 1e-3);

        for c = 1:length(monitoredTemp)
            vals = windowTbl.(monitoredTemp{c})(end-5:end);
            if std(vals) < 1e-6
                stuckSensors(end+1) = string(monitoredTemp{c});
                qualityCode = 2;
            end
            roc = abs(diff(vals)) ./ dtWin;
            if any(roc > 2.0) % > 2 K/s is unphysical for bulk thermal loops
                spikeSensors(end+1) = string(monitoredTemp{c});
                qualityCode = max(qualityCode, 1);
            end
        end

        if ~isempty(stuckSensors)
            failedChecks(end+1) = "STUCK_SENSOR_FLATLINE";
        end
        if ~isempty(spikeSensors)
            failedChecks(end+1) = "UNPHYSICAL_RATE_OF_CHANGE";
        end
    end

    % 6. Cross-Sensor Thermodynamic Consistency Check
    if isempty(missingCols)
        latest = windowTbl(end, :);
        if latest.Power_PDU_Servers_W > 5e5 && (latest.T_CDU_Return_K < latest.T_CDU_Supply_K - 0.5)
            failedChecks(end+1) = "THERMO_INCONSISTENCY_CDU_RETURN_BELOW_SUPPLY";
            qualityCode = 2;
        end
        if latest.Power_PDU_Servers_W > 5e5 && (latest.T_Chip_K < latest.T_CDU_Supply_K - 0.5)
            failedChecks(end+1) = "THERMO_INCONSISTENCY_CHIP_BELOW_COOLANT";
            qualityCode = 2;
        end
    end

    % Map status label
    switch qualityCode
        case 0, statusStr = "GOOD";
        case 1, statusStr = "UNCERTAIN";
        otherwise, statusStr = "BAD_SENSOR_FAULT";
    end

    qualityReport = struct( ...
        'QualityCode', qualityCode, ...
        'QualityStatus', statusStr, ...
        'FailedChecks', failedChecks, ...
        'StuckSensors', stuckSensors, ...
        'SpikeSensors', spikeSensors ...
    );

    cleanWindowTbl = windowTbl;
    cleanWindowTbl.QualityCode = repmat(qualityCode, height(windowTbl), 1);
end
