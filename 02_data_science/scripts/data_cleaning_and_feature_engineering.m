%% 02_data_science: ISO 8000 Data Cleaning & ISO 13374 Feature Engineering
% Reads raw telemetry from 01_sensor_layer/data/datacenter_diagnostic_and_rul_dataset.csv
% Outputs cleaned, feature-engineered dataset with strict run-level train/test split
% (zero data leakage) to 02_data_science/data/.

clear; clc;
disp('================================================================');
disp('   02_DATA_SCIENCE: CLEANING & FEATURE ENGINEERING              ');
disp('================================================================');

repoRoot = 'D:\Machine learning\DataCenter';
rawCsv = fullfile(repoRoot, '01_sensor_layer', 'data', 'datacenter_diagnostic_and_rul_dataset.csv');
outDir = fullfile(repoRoot, '02_data_science', 'data');
if ~exist(outDir, 'dir'), mkdir(outDir); end

rawTbl = readtable(rawCsv);
rawRows = height(rawTbl);
disp(['Loaded raw telemetry: ', num2str(rawRows), ' rows x ', num2str(width(rawTbl)), ' columns.']);

% -------------------------------------------------------------------------
% 1. ISO 8000 Data Quality Checks & Startup Transient Filtering
% -------------------------------------------------------------------------
% Discard solver initialization transients (Time_s < 60)
cleanTbl = rawTbl(rawTbl.Time_s >= 60, :);
transientDropped = rawRows - height(cleanTbl);

% Physical validity checks
validTemp = cleanTbl.T_Chip_K > 273.15 & cleanTbl.T_CDU_Supply_K > 273.15 & ...
            cleanTbl.T_CDU_Return_K > 273.15 & cleanTbl.T_CoolingTower_Inlet_K > 273.15 & ...
            cleanTbl.T_CoolingTower_Outlet_K > 273.15;
validPower = cleanTbl.Power_Chiller_W >= 0 & cleanTbl.Power_CDU_W >= 0 & ...
             cleanTbl.Power_PDU_Servers_W >= 0 & cleanTbl.Power_CoolingTower_Fan_W >= 0;

invalidCount = sum(~(validTemp & validPower));
cleanTbl = cleanTbl(validTemp & validPower, :);

% Sort strictly by Run_ID and Time_s
cleanTbl = sortrows(cleanTbl, {'Run_ID', 'Time_s'});

disp(['Filtered startup transients (Time_s < 60): ', num2str(transientDropped), ' rows removed.']);
disp(['Physical bounds check (ISO 8000): ', num2str(invalidCount), ' invalid rows removed.']);
disp(['Clean steady-state telemetry: ', num2str(height(cleanTbl)), ' rows across ', ...
    num2str(length(unique(cleanTbl.Run_ID))), ' runs.']);

% -------------------------------------------------------------------------
% 2. Thermodynamic & Fluidic Condition Indicators (ASHRAE TC 9.9 / ISO 13374)
% -------------------------------------------------------------------------
P_IT = max(cleanTbl.Power_PDU_Servers_W, 1e5);

cleanTbl.Total_Cooling_Power_W = cleanTbl.Power_Chiller_W + cleanTbl.Power_CDU_W + ...
    cleanTbl.Power_CDU_External_Pump_W + cleanTbl.Power_CoolingTower_Pump_W + ...
    cleanTbl.Power_CoolingTower_Fan_W;

cleanTbl.PUE = (cleanTbl.Power_PDU_Servers_W + cleanTbl.Total_Cooling_Power_W) ./ P_IT;
cleanTbl.DeltaT_CDU_K = cleanTbl.T_CDU_Return_K - cleanTbl.T_CDU_Supply_K;
cleanTbl.DeltaT_CoolingTower_K = cleanTbl.T_CoolingTower_Inlet_K - cleanTbl.T_CoolingTower_Outlet_K;
cleanTbl.CoolingTower_Approach_K = cleanTbl.T_CoolingTower_Outlet_K - cleanTbl.Ambient_WetBulb_K;
cleanTbl.Thermal_Resistance_K_per_W = (cleanTbl.T_Chip_K - cleanTbl.T_CDU_Supply_K) ./ P_IT;
cleanTbl.HX_Effectiveness = cleanTbl.DeltaT_CDU_K ./ max(cleanTbl.T_Chip_K - cleanTbl.T_CDU_Supply_K, 0.1);

% Specific power ratios (load-normalized)
cleanTbl.Specific_Chiller_Power_Ratio   = cleanTbl.Power_Chiller_W ./ P_IT;
cleanTbl.Specific_CDU_Pumping_Ratio     = cleanTbl.Power_CDU_W ./ P_IT;
cleanTbl.Specific_ExtPump_Power_Ratio   = cleanTbl.Power_CDU_External_Pump_W ./ P_IT;
cleanTbl.Specific_TowerPump_Power_Ratio = cleanTbl.Power_CoolingTower_Pump_W ./ P_IT;
cleanTbl.Specific_TowerFan_Power_Ratio  = cleanTbl.Power_CoolingTower_Fan_W ./ P_IT;

% -------------------------------------------------------------------------
% 3. Temporal & Instrumentation Features (Per-Run Rolling Window = 6 samples / 30s)
% -------------------------------------------------------------------------
nRows = height(cleanTbl);
T_Chip_RollStd_K        = zeros(nRows, 1);
T_CDU_Supply_RollStd_K  = zeros(nRows, 1);
T_CT_Outlet_RollStd_K   = zeros(nRows, 1);
Pump_Speed_RollStd      = zeros(nRows, 1);
P_CDU_RollStd_W         = zeros(nRows, 1);
T_Chip_RoC_K_per_s      = zeros(nRows, 1);

runIDs = unique(cleanTbl.Run_ID);
win = 6; % 30-second sliding window

for i = 1:length(runIDs)
    idx = (cleanTbl.Run_ID == runIDs(i));
    tChip = cleanTbl.T_Chip_K(idx);
    tDCa  = cleanTbl.T_CDU_Supply_K(idx);
    tCTb  = cleanTbl.T_CoolingTower_Outlet_K(idx);
    rpm   = cleanTbl.CDU_Pump_Speed_Ratio(idx);
    pCDU  = cleanTbl.Power_CDU_W(idx);
    dt    = max(diff(cleanTbl.Time_s(idx)), 1e-3);

    T_Chip_RollStd_K(idx)       = movstd(tChip, [win-1, 0]);
    T_CDU_Supply_RollStd_K(idx) = movstd(tDCa,  [win-1, 0]);
    T_CT_Outlet_RollStd_K(idx)  = movstd(tCTb,  [win-1, 0]);
    Pump_Speed_RollStd(idx)     = movstd(rpm,   [win-1, 0]);
    P_CDU_RollStd_W(idx)        = movstd(pCDU,  [win-1, 0]);

    roc = [0; diff(tChip) ./ dt];
    T_Chip_RoC_K_per_s(idx) = roc;
end

cleanTbl.T_Chip_RollStd_K       = T_Chip_RollStd_K;
cleanTbl.T_CDU_Supply_RollStd_K = T_CDU_Supply_RollStd_K;
cleanTbl.T_CT_Outlet_RollStd_K  = T_CT_Outlet_RollStd_K;
cleanTbl.Pump_Speed_RollStd     = Pump_Speed_RollStd;
cleanTbl.P_CDU_RollStd_W        = P_CDU_RollStd_W;
cleanTbl.T_Chip_RoC_K_per_s     = T_Chip_RoC_K_per_s;

% -------------------------------------------------------------------------
% 4. Zero-Leakage Run-Level Split & Load-Compensated Health Index (HI)
% -------------------------------------------------------------------------
runMeta = unique(cleanTbl(:, {'Run_ID', 'Fault_Type', 'Diagnostic_Category'}), 'rows');
rng(42);
cv = cvpartition(categorical(runMeta.Fault_Type), 'HoldOut', 0.20);
trainRuns = runMeta.Run_ID(training(cv));
testRuns  = runMeta.Run_ID(test(cv));

Split = repmat("Train", nRows, 1);
Split(ismember(cleanTbl.Run_ID, testRuns)) = "Test";
cleanTbl.Dataset_Split = Split;

% Fit HI quantile bounds strictly on Train runs (no data leakage)
trainMask = (cleanTbl.Dataset_Split == "Train");
qLow_Rth  = prctile(cleanTbl.Thermal_Resistance_K_per_W(trainMask), 2);
qHigh_Rth = prctile(cleanTbl.Thermal_Resistance_K_per_W(trainMask), 98);

qLow_ExtP  = prctile(cleanTbl.Specific_ExtPump_Power_Ratio(trainMask), 2);
qHigh_ExtP = prctile(cleanTbl.Specific_ExtPump_Power_Ratio(trainMask), 98);

qLow_TwrP  = prctile(cleanTbl.Specific_TowerPump_Power_Ratio(trainMask), 2);
qHigh_TwrP = prctile(cleanTbl.Specific_TowerPump_Power_Ratio(trainMask), 98);

qLow_Sup   = prctile(cleanTbl.T_CDU_Supply_K(trainMask), 2);
qHigh_Sup  = prctile(cleanTbl.T_CDU_Supply_K(trainMask), 98);

degRth  = min(1, max(0, (cleanTbl.Thermal_Resistance_K_per_W - qLow_Rth) ./ max(qHigh_Rth - qLow_Rth, 1e-8)));
degExtP = min(1, max(0, (cleanTbl.Specific_ExtPump_Power_Ratio - qLow_ExtP) ./ max(qHigh_ExtP - qLow_ExtP, 1e-8)));
degTwrP = min(1, max(0, (cleanTbl.Specific_TowerPump_Power_Ratio - qLow_TwrP) ./ max(qHigh_TwrP - qLow_TwrP, 1e-8)));
degSup  = min(1, max(0, (cleanTbl.T_CDU_Supply_K - qLow_Sup) ./ max(qHigh_Sup - qLow_Sup, 1e-8)));

cleanTbl.Health_Index_Estimated = max(0, min(1, 1.0 - (0.35*degRth + 0.25*degExtP + 0.20*degTwrP + 0.20*degSup)));

% -------------------------------------------------------------------------
% 5. Export Engineered Dataset & Data Quality Report
% -------------------------------------------------------------------------
outCsv = fullfile(outDir, 'datacenter_engineered_features.csv');
outMat = fullfile(outDir, 'datacenter_engineered_features.mat');
qcCsv  = fullfile(outDir, 'data_quality_report.csv');

writetable(cleanTbl, outCsv);
save(outMat, 'cleanTbl', 'trainRuns', 'testRuns', '-v7.3');

qcReport = table(...
    rawRows, transientDropped, invalidCount, height(cleanTbl), ...
    length(trainRuns), length(testRuns), width(cleanTbl), ...
    'VariableNames', {'Raw_Rows', 'Transient_Rows_Dropped', 'Invalid_Rows_Dropped', ...
    'Clean_Rows', 'Train_Runs', 'Test_Runs', 'Total_Features_And_Targets'});
writetable(qcReport, qcCsv);

disp('================================================================');
disp('   DATA SCIENCE PIPELINE COMPLETED                              ');
disp(['   Engineered Dataset : ', outCsv]);
disp(['   Clean Rows         : ', num2str(height(cleanTbl)), ' x ', num2str(width(cleanTbl)), ' cols']);
disp(['   Train / Test Runs  : ', num2str(length(trainRuns)), ' / ', num2str(length(testRuns))]);
disp(['   Quality Report     : ', qcCsv]);
disp('================================================================');
