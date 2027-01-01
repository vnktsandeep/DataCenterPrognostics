%% Build Unified Diagnostic + RUL Dataset with Per-Sensor Failures & RUL Categories
clear; clc;
outputDir = 'D:\Machine learning\DataCenter\01_sensor_layer\data';
matFile = fullfile(outputDir, 'datacenter_comprehensive_rul_dataset.mat');
load(matFile, 'comprehensiveDataset', 'comprehensiveSummary');

% 1. Add Diagnostic_Category and RUL_Category to physical runs
nPhys = height(comprehensiveDataset);
diagCat = repmat("Hardware_Degradation", nPhys, 1);
diagCat(comprehensiveDataset.Fault_Type == "Healthy") = "Healthy";

rulCat = repmat("Normal (>300h)", nPhys, 1);
rulCat(comprehensiveDataset.Fault_Type == "Healthy") = "Healthy";
rulCat(comprehensiveDataset.Fault_Type ~= "Healthy" & comprehensiveDataset.RUL_Hours <= 300 & comprehensiveDataset.RUL_Hours > 100) = "Advisory (100-300h)";
rulCat(comprehensiveDataset.Fault_Type ~= "Healthy" & comprehensiveDataset.RUL_Hours <= 100) = "Urgent (<=100h)";

physTbl = comprehensiveDataset;
physTbl.Diagnostic_Category = diagCat;
physTbl.RUL_Category = rulCat;

% 2. Generate Individual Sensor Failure Runs from Healthy Baseline Runs
healthyRuns = unique(comprehensiveDataset.Run_ID(comprehensiveDataset.Fault_Type == "Healthy"));

sensorDefs = {
    'T_Chip_K',                  'Sensor_T_Chip_Fault',          'Temp_Bias_Noise';
    'T_CDU_Supply_K',            'Sensor_T_CDU_Supply_Fault',    'Temp_Bias_Stuck';
    'T_CDU_Return_K',            'Sensor_T_CDU_Return_Fault',    'Temp_Bias_Noise';
    'T_CoolingTower_Inlet_K',    'Sensor_T_CT_Inlet_Fault',      'Temp_Bias_Stuck';
    'T_CoolingTower_Outlet_K',   'Sensor_T_CT_Outlet_Fault',     'Temp_Bias_Noise';
    'Power_Chiller_W',           'Sensor_P_Chiller_Fault',       'Power_Spike_Drop';
    'Power_CDU_W',               'Sensor_P_CDU_Fault',           'Power_Drift_Noise';
    'Power_CDU_External_Pump_W', 'Sensor_P_CDU_ExtPump_Fault',   'Power_Stuck_Spike';
    'Power_CoolingTower_Pump_W', 'Sensor_P_TowerPump_Fault',     'Power_Drift_Noise';
    'Power_CoolingTower_Fan_W',  'Sensor_P_TowerFan_Fault',      'Power_Spike_Drop';
    'Power_PDU_Servers_W',       'Sensor_P_PDU_Fault',           'Power_Bias_Noise';
    'CDU_Pump_Speed_Ratio',      'Sensor_PumpSpeed_Fault',       'RPM_Stuck_Zero'
};

rng(777);
nextRunID = max(physTbl.Run_ID) + 1;
sensorTables = cell(size(sensorDefs, 1), 1);
sensorSummaries = cell(size(sensorDefs, 1), 1);

for i = 1:size(sensorDefs, 1)
    colName = sensorDefs{i, 1};
    faultLabel = string(sensorDefs{i, 2});
    modeType = sensorDefs{i, 3};

    % Pick a healthy baseline run cyclically
    baseRunID = healthyRuns(mod(i-1, length(healthyRuns)) + 1);
    subTbl = comprehensiveDataset(comprehensiveDataset.Run_ID == baseRunID, :);
    nS = height(subTbl);

    % Onset between 300s and 700s
    onset_s = 300 + round(rand * 400);
    idxS = subTbl.Time_s > onset_s;
    frac = max(0, (subTbl.Time_s - onset_s) / (1800 - onset_s));

    vals = subTbl.(colName);
    switch modeType
        case 'Temp_Bias_Noise'
            vals(idxS) = vals(idxS) + 7.5 * frac(idxS) + 2.5 * frac(idxS) .* randn(sum(idxS), 1);
        case 'Temp_Bias_Stuck'
            firstIdx = find(idxS, 1, 'first');
            vals(idxS) = vals(firstIdx); % Stuck / frozen sensor
        case 'Power_Spike_Drop'
            vals(idxS) = max(0, vals(idxS) .* (1 + 0.45 * frac(idxS) .* randn(sum(idxS), 1)));
        case 'Power_Drift_Noise'
            vals(idxS) = max(0, vals(idxS) .* (1 + 0.35 * frac(idxS)) + 5000 * frac(idxS) .* randn(sum(idxS), 1));
        case 'Power_Stuck_Spike'
            firstIdx = find(idxS, 1, 'first');
            vals(idxS) = vals(firstIdx);
        case 'Power_Bias_Noise'
            vals(idxS) = max(0, vals(idxS) + 250000 * frac(idxS) .* randn(sum(idxS), 1));
        case 'RPM_Stuck_Zero'
            firstIdx = find(idxS, 1, 'first');
            vals(idxS) = vals(firstIdx); % Frozen tachometer reading
    end

    subTbl.(colName) = vals;
    subTbl.Run_ID = repmat(nextRunID, nS, 1);
    subTbl.Fault_Type = repmat("Healthy", nS, 1);
    subTbl.Fault_Type(idxS) = faultLabel;
    subTbl.RUL_Hours = nan(nS, 1); % Sensor fault does not represent hardware wear RUL
    subTbl.Diagnostic_Category = repmat("Healthy", nS, 1);
    subTbl.Diagnostic_Category(idxS) = "Sensor_Failure";
    subTbl.RUL_Category = repmat("Healthy", nS, 1);
    subTbl.RUL_Category(idxS) = "N/A_Sensor_Fault";

    sensorTables{i} = subTbl;
    sensorSummaries{i} = struct(...
        'Run_ID', nextRunID, ...
        'Fault_Type', faultLabel, ...
        'Diagnostic_Category', "Sensor_Failure", ...
        'Season', comprehensiveSummary.Season(comprehensiveSummary.Run_ID == baseRunID), ...
        'Onset_s', onset_s, ...
        'T_Chip_Start_K', mean(subTbl.T_Chip_K(1:10)), ...
        'T_Chip_End_K', mean(subTbl.T_Chip_K(end-10:end)), ...
        'Sim_Time_s', 0);

    nextRunID = nextRunID + 1;
end

% Add Diagnostic_Category to physical summary
physSummary = comprehensiveSummary;
physSummary.Diagnostic_Category = repmat("Hardware_Degradation", height(physSummary), 1);
physSummary.Diagnostic_Category(physSummary.Fault_Type == "Healthy") = "Healthy";
physSummary = movevars(physSummary, 'Diagnostic_Category', 'After', 'Fault_Type');

sensorSummaryTbl = struct2table([sensorSummaries{:}]);

% Merge all
diagnosticAndRULDataset = [physTbl; vertcat(sensorTables{:})];
diagnosticAndRULSummary = [physSummary; sensorSummaryTbl];

diagCsv = fullfile(outputDir, 'datacenter_diagnostic_and_rul_dataset.csv');
diagSumCsv = fullfile(outputDir, 'datacenter_diagnostic_and_rul_summary.csv');
diagMat = fullfile(outputDir, 'datacenter_diagnostic_and_rul_dataset.mat');

writetable(diagnosticAndRULDataset, diagCsv);
writetable(diagnosticAndRULSummary, diagSumCsv);
save(diagMat, 'diagnosticAndRULDataset', 'diagnosticAndRULSummary', '-v7.3');

disp('================================================================');
disp('   UNIFIED DIAGNOSTIC & RUL DATASET READY                       ');
disp(['   Total Rows : ', num2str(height(diagnosticAndRULDataset))]);
disp(['   Total Runs : ', num2str(height(diagnosticAndRULSummary))]);
disp('   Diagnostic Categories:');
disp(groupcounts(diagnosticAndRULDataset, 'Diagnostic_Category'));
disp('   RUL Categories:');
disp(groupcounts(diagnosticAndRULDataset, 'RUL_Category'));
disp('================================================================');
