%% 03_machine_learning: Two-Stage Diagnostic & RUL Prognostic Pipeline (ISO/IEC 5338 & PHM)
% Reads clean engineered features from 02_data_science/data/datacenter_engineered_features.mat
% Stage A: Multi-Class Diagnostic Classifier (Healthy vs Sensor_Failure vs 10 Hardware Faults)
% Stage B: RUL Prognostic Regressor (Hardware_Degradation runs only, zero test leakage)

clear; clc;
disp('================================================================');
disp('   03_MACHINE_LEARNING: DIAGNOSTIC & RUL PROGNOSTIC PIPELINE    ');
disp('================================================================');

repoRoot = 'D:\Machine learning\DataCenter';
dataMat  = fullfile(repoRoot, '02_data_science', 'data', 'datacenter_engineered_features.mat');
modelDir = fullfile(repoRoot, '03_machine_learning', 'models');
chartDir = fullfile(repoRoot, '03_machine_learning', 'charts');
if ~exist(modelDir, 'dir'), mkdir(modelDir); end
if ~exist(chartDir, 'dir'), mkdir(chartDir); end

load(dataMat, 'cleanTbl', 'trainRuns', 'testRuns');

featureCols = {
    'Ambient_WetBulb_K', 'Ambient_Humidity_Frac', 'T_Chip_K', ...
    'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
    'T_CDU_Supply_K', 'T_CDU_Return_K', ...
    'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
    'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W', ...
    'CDU_Pump_Speed_Ratio', 'Total_Cooling_Power_W', 'PUE', ...
    'DeltaT_CDU_K', 'DeltaT_CoolingTower_K', 'CoolingTower_Approach_K', ...
    'Thermal_Resistance_K_per_W', 'HX_Effectiveness', ...
    'Specific_Chiller_Power_Ratio', 'Specific_CDU_Pumping_Ratio', ...
    'Specific_ExtPump_Power_Ratio', 'Specific_TowerPump_Power_Ratio', ...
    'Specific_TowerFan_Power_Ratio', 'T_Chip_RollStd_K', ...
    'T_CDU_Supply_RollStd_K', 'T_CT_Outlet_RollStd_K', ...
    'Pump_Speed_RollStd', 'P_CDU_RollStd_W', 'T_Chip_RoC_K_per_s', ...
    'Health_Index_Estimated'
};

trainMask = (cleanTbl.Dataset_Split == "Train");
testMask  = (cleanTbl.Dataset_Split == "Test");

% -------------------------------------------------------------------------
% Stage A: Two-Tier Diagnostic Classification
% -------------------------------------------------------------------------
X_train = cleanTbl(trainMask, featureCols);
X_test  = cleanTbl(testMask, featureCols);

y_diag_train = categorical(cleanTbl.Diagnostic_Category(trainMask));
y_diag_test  = categorical(cleanTbl.Diagnostic_Category(testMask));

rng(42);
tTree = templateTree('Reproducible', true, 'MinLeafSize', 5);
diagTriageModel = fitcensemble(X_train, y_diag_train, 'Method', 'Bag', ...
    'NumLearningCycles', 80, 'Learners', tTree);

y_diag_pred = predict(diagTriageModel, X_test);
triageAcc = mean(y_diag_pred == y_diag_test) * 100;
disp(['Stage A1 (Healthy vs Hardware vs Sensor) Test Accuracy : ', num2str(triageAcc, '%.2f'), '%']);

% Fine-grained fault classifier across all 23 Fault_Type classes
y_fault_train = categorical(cleanTbl.Fault_Type(trainMask));
y_fault_test  = categorical(cleanTbl.Fault_Type(testMask));
faultClfModel = fitcensemble(X_train, y_fault_train, 'Method', 'Bag', ...
    'NumLearningCycles', 80, 'Learners', tTree);
y_fault_pred = predict(faultClfModel, X_test);
faultAcc = mean(y_fault_pred == y_fault_test) * 100;
disp(['Stage A2 (23-Class Fine-Grained Faults) Test Accuracy  : ', num2str(faultAcc, '%.2f'), '%']);

% -------------------------------------------------------------------------
% Stage B: RUL Prognostic Regression (Hardware_Degradation Runs Only)
% -------------------------------------------------------------------------
hwTrainMask = trainMask & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);
hwTestMask  = testMask  & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);

X_rul_train = cleanTbl(hwTrainMask, featureCols);
y_rul_train = cleanTbl.RUL_Hours(hwTrainMask);

X_rul_test  = cleanTbl(hwTestMask, featureCols);
y_rul_test  = cleanTbl.RUL_Hours(hwTestMask);

tReg = templateTree('Reproducible', true, 'MaxNumSplits', 60, 'MinLeafSize', 8);
rulModel = fitrensemble(X_rul_train, y_rul_train, 'Method', 'LSBoost', ...
    'NumLearningCycles', 150, 'Learners', tReg, 'LearnRate', 0.08);

y_rul_pred = max(0, predict(rulModel, X_rul_test));
maeRUL  = mean(abs(y_rul_pred - y_rul_test));
rmseRUL = sqrt(mean((y_rul_pred - y_rul_test).^2));
r2RUL   = 1 - sum((y_rul_test - y_rul_pred).^2) / sum((y_rul_test - mean(y_rul_test)).^2);

% Alpha-Lambda (+/-25% bound)
alphaLambda25 = mean(abs(y_rul_pred - y_rul_test) ./ max(y_rul_test, 50) <= 0.25) * 100;

disp(['Stage B (Hardware RUL Regressor) Test MAE              : ', num2str(maeRUL, '%.2f'), ' hours']);
disp(['Stage B (Hardware RUL Regressor) Test RMSE             : ', num2str(rmseRUL, '%.2f'), ' hours']);
disp(['Stage B (Hardware RUL Regressor) Test R^2              : ', num2str(r2RUL, '%.4f')]);
disp(['Stage B Alpha-Lambda (+/-25% accuracy)                 : ', num2str(alphaLambda25, '%.2f'), '%']);

% Save production demo models
demoModelPath = fullfile(modelDir, 'pdm_4stage_demo_models.mat');
save(demoModelPath, 'diagTriageModel', 'faultClfModel', 'rulModel', 'featureCols', ...
    'triageAcc', 'faultAcc', 'maeRUL', 'rmseRUL', 'r2RUL', 'alphaLambda25');
disp(['Saved 4-stage demo models to: ', demoModelPath]);
