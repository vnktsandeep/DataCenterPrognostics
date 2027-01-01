%% Predictive Maintenance Workflow for Data Center Thermal Management
% Trains:
%   1. Multi-Class Fault Diagnostic Classifier (Random Forest Ensemble)
%   2. Binary Anomaly / Health Detector
%   3. Remaining Useful Life (RUL) Prognostic Regressor (Ensemble Trees)

clear; clc;
disp('================================================================');
disp('   DATA CENTER THERMAL PREDICTIVE MAINTENANCE WORKFLOW          ');
disp('================================================================');

datasetFile = 'D:\Machine learning\DataCenter\Dataset\datacenter_thermal_pdm_dataset.csv';
data = readtable(datasetFile);

% Filter initial transient settling time (Time >= 60s)
dataClean = data(data.Time_s >= 60, :);

featureNames = {
    'Ambient_WetBulb_K', ...
    'CDU_WaterSupply_Setpoint_C', ...
    'T_Chip_K', ...
    'T_CoolingTower_Inlet_K', ...
    'T_CoolingTower_Outlet_K', ...
    'T_CDU_Supply_K', ...
    'T_CDU_Return_K', ...
    'DeltaT_CoolingTower_K', ...
    'DeltaT_CDU_K', ...
    'Thermal_Resistance_K_per_W', ...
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

X = dataClean(:, featureNames);
y_class = categorical(dataClean.Fault_Type);
y_rul = dataClean.RUL_Hours;

% Stratified 80/20 Train-Test split
rng(42);
cvPart = cvpartition(y_class, 'HoldOut', 0.20);
trainIdx = training(cvPart);
testIdx = test(cvPart);

X_train = X(trainIdx, :);
y_class_train = y_class(trainIdx);
y_rul_train = y_rul(trainIdx);

X_test = X(testIdx, :);
y_class_test = y_class(testIdx);
y_rul_test = y_rul(testIdx);

disp(['Training set size: ', num2str(height(X_train)), ' samples']);
disp(['Testing set size:  ', num2str(height(X_test)), ' samples']);

% -------------------------------------------------------------------------
% 1. Train Multi-Class Fault Diagnostic Classifier (Random Forest)
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Multi-Class Fault Classifier (Random Forest Ensemble)...');
ticClf = tic;
t = templateTree('Reproducible', true);
clfModel = fitcensemble(X_train, y_class_train, 'Method', 'Bag', ...
    'NumLearningCycles', 100, 'Learners', t);
clfTime = toc(ticClf);

y_pred_class = predict(clfModel, X_test);
classAccuracy = mean(y_pred_class == y_class_test) * 100;

disp(['Classifier Training Time: ', num2str(clfTime, '%.2f'), ' s']);
disp(['Fault Classification Test Accuracy: ', num2str(classAccuracy, '%.2f'), '%']);

confMat = confusionmat(y_class_test, y_pred_class);
classes = categories(y_class);
confTbl = array2table(confMat, 'RowNames', cellstr(classes), 'VariableNames', cellstr(classes));
disp('Confusion Matrix:');
disp(confTbl);

% Feature Importance
featImp = oobPermutedPredictorImportance(clfModel);
[sortedImp, impIdx] = sort(featImp, 'descend');
disp('Top 8 Diagnostic Condition Indicators:');
for i = 1:8
    fprintf('   %2d. %-32s : %.4f\n', i, featureNames{impIdx(i)}, sortedImp(i));
end

% -------------------------------------------------------------------------
% 2. Train Remaining Useful Life (RUL) Prognostic Regressor
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Remaining Useful Life (RUL) Regressor (Gradient Boosted Trees)...');
ticReg = tic;
tReg = templateTree('Reproducible', true, 'MaxNumSplits', 50);
regModel = fitrensemble(X_train, y_rul_train, 'Method', 'LSBoost', ...
    'NumLearningCycles', 150, 'Learners', tReg, 'LearnRate', 0.1);
regTime = toc(ticReg);

y_pred_rul = predict(regModel, X_test);
rmseRUL = sqrt(mean((y_pred_rul - y_rul_test).^2));
maeRUL = mean(abs(y_pred_rul - y_rul_test));
ssTot = sum((y_rul_test - mean(y_rul_test)).^2);
ssRes = sum((y_rul_test - y_pred_rul).^2);
r2RUL = 1 - (ssRes / ssTot);

disp(['Regressor Training Time: ', num2str(regTime, '%.2f'), ' s']);
disp(['RUL Test RMSE: ', num2str(rmseRUL, '%.2f'), ' hours']);
disp(['RUL Test MAE:  ', num2str(maeRUL, '%.2f'), ' hours']);
disp(['RUL Test R^2:  ', num2str(r2RUL, '%.4f')]);

% -------------------------------------------------------------------------
% 3. Save Models
% -------------------------------------------------------------------------
modelSaveDir = 'D:\Machine learning\DataCenter\Models';
if ~exist(modelSaveDir, 'dir')
    mkdir(modelSaveDir);
end

save(fullfile(modelSaveDir, 'datacenter_thermal_pdm_models.mat'), ...
    'clfModel', 'regModel', 'featureNames', 'classAccuracy', 'rmseRUL', 'maeRUL', 'r2RUL', 'confTbl');

disp('================================================================');
disp('   PREDICTIVE MAINTENANCE WORKFLOW COMPLETED SUCCESSFULLY       ');
disp(['   Classification Accuracy : ', num2str(classAccuracy, '%.2f'), '%']);
disp(['   RUL Prognostic R^2      : ', num2str(r2RUL, '%.4f')]);
disp(['   RUL Prognostic MAE      : ', num2str(maeRUL, '%.2f'), ' hours']);
disp(['   Model File              : ', fullfile(modelSaveDir, 'datacenter_thermal_pdm_models.mat')]);
disp('================================================================');
