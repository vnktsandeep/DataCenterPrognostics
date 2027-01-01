%% Production Predictive Maintenance Training & Validation Workflow
% Performs:
%   1. Strict Run-Level Split (24 completely unseen physical runs for testing)
%   2. Multi-Class Fault Diagnostics (Random Forest Ensemble)
%   3. Remaining Useful Life (RUL) Prognostics (Gradient Boosted Trees)
%   4. Feature Importance & Confusion Matrix Evaluation

clear; clc;
disp('================================================================');
disp('   PRODUCTION PREDICTIVE MAINTENANCE MODEL TRAINING             ');
disp('================================================================');

datasetFile = 'D:\Machine learning\DataCenter\Dataset\datacenter_thermal_production_dataset.csv';
data = readtable(datasetFile);
disp(['Loaded Master Dataset: ', num2str(height(data)), ' rows, ', num2str(width(data)), ' columns.']);

% Discard initial 60 seconds of startup transients
dataClean = data(data.Time_s >= 60, :);
disp(['Steady-state dataset (Time >= 60s): ', num2str(height(dataClean)), ' samples across ', ...
    num2str(length(unique(dataClean.Run_ID))), ' physical runs.']);

% -------------------------------------------------------------------------
% 1. Telemetry & Condition Indicator Features
% -------------------------------------------------------------------------
featureNames = {
    'Ambient_WetBulb_K', ...
    'Ambient_Humidity_Frac', ...
    'Room_Temperature_K', ...
    'CDU_WaterSupply_Setpoint_C', ...
    'Workload_Mean_Bias', ...
    'T_Chip_K', ...
    'T_CoolingTower_Inlet_K', ...
    'T_CoolingTower_Outlet_K', ...
    'T_CDU_Supply_K', ...
    'T_CDU_Return_K', ...
    'DeltaT_CoolingTower_K', ...
    'DeltaT_CDU_K', ...
    'Thermal_Resistance_K_per_W', ...
    'CDU_Heat_Transfer_Effectiveness', ...
    'Power_Chiller_W', ...
    'Power_CDU_W', ...
    'Power_CDU_External_Pump_W', ...
    'Power_CoolingTower_Pump_W', ...
    'Power_CoolingTower_Fan_W', ...
    'Power_PDU_Servers_W', ...
    'Total_Cooling_Power_W', ...
    'PUE', ...
    'CDU_Pump_Speed_Ratio', ...
    'CDU_Active_Pumps', ...
    'Specific_Chiller_Power_Ratio', ...
    'Specific_CDU_Pumping_Ratio'
};

% -------------------------------------------------------------------------
% 2. Strict Run-Level Stratified Train/Test Split (Zero Data Leakage)
% -------------------------------------------------------------------------
% Get dominant fault type for each run
summaryData = unique(dataClean(:, {'Run_ID', 'Fault_Type', 'Season'}), 'rows');
uniqueRuns = summaryData.Run_ID;
runClasses = categorical(summaryData.Fault_Type);

rng(42);
% Stratify by fault class so test set gets representative unseen runs of every fault
cvPart = cvpartition(runClasses, 'HoldOut', 0.20);
trainRuns = uniqueRuns(training(cvPart));
testRuns = uniqueRuns(test(cvPart));

trainIdx = ismember(dataClean.Run_ID, trainRuns);
testIdx = ismember(dataClean.Run_ID, testRuns);

X_train = dataClean(trainIdx, featureNames);
y_class_train = categorical(dataClean.Fault_Type(trainIdx));
y_rul_train = dataClean.RUL_Hours(trainIdx);

X_test = dataClean(testIdx, featureNames);
y_class_test = categorical(dataClean.Fault_Type(testIdx));
y_rul_test = dataClean.RUL_Hours(testIdx);

disp(['Training Set: ', num2str(height(X_train)), ' samples from ', num2str(length(trainRuns)), ' independent runs.']);
disp(['Testing Set:  ', num2str(height(X_test)), ' samples from ', num2str(length(testRuns)), ' completely unseen runs.']);

% -------------------------------------------------------------------------
% 3. Train Multi-Class Fault Diagnostics Classifier (Random Forest)
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Multi-Class Fault Classifier (Random Forest, 120 trees)...');
ticClf = tic;
tClf = templateTree('Reproducible', true, 'MinLeafSize', 5);
clfModel = fitcensemble(X_train, y_class_train, 'Method', 'Bag', ...
    'NumLearningCycles', 120, 'Learners', tClf);
clfTrainTime = toc(ticClf);

y_pred_class = predict(clfModel, X_test);
testAccuracy = mean(y_pred_class == y_class_test) * 100;

disp(['Classifier Training Completed in ', num2str(clfTrainTime, '%.2f'), ' s']);
disp(['*** UNSEEN PHYSICAL RUN TEST ACCURACY: ', num2str(testAccuracy, '%.2f'), '% ***']);

% Confusion Matrix Table
classes = categories(y_class_train);
confMat = confusionmat(y_class_test, y_pred_class);
confTbl = array2table(confMat, 'RowNames', cellstr(classes), 'VariableNames', cellstr(classes));
disp('Confusion Matrix on Unseen Physical Runs:');
disp(confTbl);

% Feature Importance
featImp = oobPermutedPredictorImportance(clfModel);
[sortedImp, impIdx] = sort(featImp, 'descend');
disp('Top 10 Diagnostic Condition Indicators:');
for i = 1:10
    fprintf('   %2d. %-32s : %.4f\n', i, featureNames{impIdx(i)}, sortedImp(i));
end

% -------------------------------------------------------------------------
% 4. Train Remaining Useful Life (RUL) Prognostics (Gradient Boosted Trees)
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Remaining Useful Life (RUL) Regressor (Gradient Boosting)...');
ticReg = tic;
tReg = templateTree('Reproducible', true, 'MaxNumSplits', 60, 'MinLeafSize', 8);
regModel = fitrensemble(X_train, y_rul_train, 'Method', 'LSBoost', ...
    'NumLearningCycles', 150, 'Learners', tReg, 'LearnRate', 0.1);
regTrainTime = toc(ticReg);

y_pred_rul = predict(regModel, X_test);
rmseRUL = sqrt(mean((y_pred_rul - y_rul_test).^2));
maeRUL = mean(abs(y_pred_rul - y_rul_test));
ssTot = sum((y_rul_test - mean(y_rul_test)).^2);
ssRes = sum((y_rul_test - y_pred_rul).^2);
r2RUL = 1 - (ssRes / ssTot);

disp(['Regressor Training Completed in ', num2str(regTrainTime, '%.2f'), ' s']);
disp(['*** UNSEEN PHYSICAL RUN RUL R^2 SCORE : ', num2str(r2RUL, '%.4f'), ' ***']);
disp(['*** UNSEEN PHYSICAL RUN RUL MAE       : ', num2str(maeRUL, '%.2f'), ' hours ***']);
disp(['*** UNSEEN PHYSICAL RUN RUL RMSE      : ', num2str(rmseRUL, '%.2f'), ' hours ***']);

% -------------------------------------------------------------------------
% 5. Save Production Models & Metrics
% -------------------------------------------------------------------------
modelDir = 'D:\Machine learning\DataCenter\Models';
if ~exist(modelDir, 'dir')
    mkdir(modelDir);
end

prodModelFile = fullfile(modelDir, 'datacenter_thermal_production_pdm_models.mat');
save(prodModelFile, 'clfModel', 'regModel', 'featureNames', 'testAccuracy', ...
    'rmseRUL', 'maeRUL', 'r2RUL', 'confTbl', 'sortedImp', 'impIdx');

disp('================================================================');
disp('   PRODUCTION WORKFLOW COMPLETED & SAVED                       ');
disp(['   Diagnostic Model Saved : ', prodModelFile]);
disp('================================================================');
