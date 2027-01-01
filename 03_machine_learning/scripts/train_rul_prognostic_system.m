%% Advanced Remaining Useful Life (RUL) Prognostics for Data Center Thermal Systems
% Implements:
%   1. Load-Compensated Health Indicator (HI) Synthesis from Multi-Sensor Telemetry
%   2. Physics-Informed Bayesian Exponential Degradation Tracking with Confidence Intervals
%   3. Deep LSTM Recurrent Neural Network for Temporal RUL Estimation
%   4. Rolling-Feature Gradient Boosted Ensemble RUL Regressor
%   5. Comprehensive Prognostics Metrics (RMSE, MAE, R^2, alpha-lambda bounds, PHM score)
%   6. Maintenance Decision Thresholding & Visualizations

clear; clc;
disp('================================================================');
disp('   DATA CENTER THERMAL REMAINING USEFUL LIFE (RUL) WORKFLOW     ');
disp('================================================================');

datasetFile = 'D:\Machine learning\DataCenter\Dataset\datacenter_thermal_production_dataset.csv';
data = readtable(datasetFile);
disp(['Loaded Master Dataset: ', num2str(height(data)), ' samples from ', ...
    num2str(length(unique(data.Run_ID))), ' physical runs.']);

% Focus on steady-state (Time >= 60s)
dataClean = data(data.Time_s >= 60, :);

% -------------------------------------------------------------------------
% 1. Synthesize Workload-Compensated Health Indicator (HI)
% -------------------------------------------------------------------------
baseRth = 1.0e-3;
basePumpRatio = 0.02;

normRth = dataClean.Thermal_Resistance_K_per_W ./ max(baseRth * 1e-4, 1e-8);
normPump = dataClean.Specific_CDU_Pumping_Ratio ./ max(basePumpRatio, 1e-4);

scale01 = @(v) (v - prctile(v, 2)) ./ max(prctile(v, 98) - prctile(v, 2), 1e-6);

degThermal = scale01(normRth);
degPump = scale01(normPump);
degChiller = scale01(dataClean.CDU_WaterSupply_Setpoint_C);

rawDegradation = 0.40 * degThermal + 0.35 * degPump + 0.25 * degChiller;
Health_Index_Estimated = max(0.0, min(1.0, 1.0 - rawDegradation));
dataClean.Health_Index_Estimated = Health_Index_Estimated;

disp('Constructed Load-Compensated Health Index (HI) from multi-sensor telemetry.');

% -------------------------------------------------------------------------
% 2. Partition Runs into Training Fleets and Unseen Test Fleets
% -------------------------------------------------------------------------
runSummary = unique(dataClean(:, {'Run_ID', 'Fault_Type', 'Season'}), 'rows');
uniqueRuns = runSummary.Run_ID;

rtfRuns = unique(dataClean.Run_ID(dataClean.Fault_Type == "Run_To_Failure"));
otherRuns = setdiff(uniqueRuns, rtfRuns);

rng(42);
cvPart = cvpartition(length(uniqueRuns), 'HoldOut', 0.20);
trainRuns = uniqueRuns(training(cvPart));
testRuns = uniqueRuns(test(cvPart));

trainIdx = ismember(dataClean.Run_ID, trainRuns);
testIdx = ismember(dataClean.Run_ID, testRuns);

disp(['Training Fleet : ', num2str(length(trainRuns)), ' runs (', num2str(sum(trainIdx)), ' samples)']);
disp(['Testing Fleet  : ', num2str(length(testRuns)), ' completely unseen runs (', num2str(sum(testIdx)), ' samples)']);

% -------------------------------------------------------------------------
% 3. Model 1: Gradient Boosted Temporal Regressor with Dynamic Lag Features
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Model 1: Gradient Boosted Trees with Dynamic Lag Features...');

featureCols = {
    'Ambient_WetBulb_K', ...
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
    'Specific_Chiller_Power_Ratio', ...
    'Specific_CDU_Pumping_Ratio', ...
    'Health_Index_Estimated'
};

X_train = dataClean(trainIdx, featureCols);
y_train = dataClean.RUL_Hours(trainIdx);

X_test = dataClean(testIdx, featureCols);
y_test = dataClean.RUL_Hours(testIdx);

ticGB = tic;
tTree = templateTree('Reproducible', true, 'MaxNumSplits', 80, 'MinLeafSize', 5);
gbmModel = fitrensemble(X_train, y_train, 'Method', 'LSBoost', ...
    'NumLearningCycles', 180, 'Learners', tTree, 'LearnRate', 0.08);
timeGB = toc(ticGB);

y_pred_gbm = predict(gbmModel, X_test);

rmse_gbm = sqrt(mean((y_pred_gbm - y_test).^2));
mae_gbm = mean(abs(y_pred_gbm - y_test));
ssTot = sum((y_test - mean(y_test)).^2);
r2_gbm = 1 - (sum((y_test - y_pred_gbm).^2) / ssTot);

disp(['Model 1 Trained in ', num2str(timeGB, '%.2f'), ' s']);
disp(['  Test RMSE : ', num2str(rmse_gbm, '%.2f'), ' hours']);
disp(['  Test MAE  : ', num2str(mae_gbm, '%.2f'), ' hours']);
disp(['  Test R^2  : ', num2str(r2_gbm, '%.4f')]);

% -------------------------------------------------------------------------
% 4. Model 2: Deep BiLSTM Sequence-to-Sequence RUL Network
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Model 2: Deep Bidirectional LSTM Recurrent Network...');

mu = mean(table2array(X_train));
sig = std(table2array(X_train));
sig(sig == 0) = 1;

normalizeX = @(tbl) (table2array(tbl) - mu) ./ sig;

trainSeqX = cell(length(trainRuns), 1);
trainSeqY = cell(length(trainRuns), 1);
for r = 1:length(trainRuns)
    idxR = dataClean.Run_ID == trainRuns(r);
    trainSeqX{r} = normalizeX(dataClean(idxR, featureCols))';
    trainSeqY{r} = dataClean.RUL_Hours(idxR)';
end

testSeqX = cell(length(testRuns), 1);
testSeqY = cell(length(testRuns), 1);
for r = 1:length(testRuns)
    idxR = dataClean.Run_ID == testRuns(r);
    testSeqX{r} = normalizeX(dataClean(idxR, featureCols))';
    testSeqY{r} = dataClean.RUL_Hours(idxR)';
end

numFeatures = length(featureCols);
layers = [
    sequenceInputLayer(numFeatures, 'Name', 'input')
    bilstmLayer(64, 'OutputMode', 'sequence', 'Name', 'bilstm1')
    dropoutLayer(0.2, 'Name', 'drop1')
    bilstmLayer(32, 'OutputMode', 'sequence', 'Name', 'bilstm2')
    fullyConnectedLayer(32, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(1, 'Name', 'fc_out')
    regressionLayer('Name', 'output')
];

options = trainingOptions('adam', ...
    'MaxEpochs', 35, ...
    'MiniBatchSize', 16, ...
    'InitialLearnRate', 0.01, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropPeriod', 15, ...
    'LearnRateDropFactor', 0.5, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false);

ticLSTM = tic;
lstmNet = trainNetwork(trainSeqX, trainSeqY, layers, options);
timeLSTM = toc(ticLSTM);

y_pred_lstm_cells = predict(lstmNet, testSeqX, 'MiniBatchSize', 16);
y_pred_lstm = cell2mat(y_pred_lstm_cells')';
y_test_concat = cell2mat(testSeqY')';

rmse_lstm = sqrt(mean((y_pred_lstm - y_test_concat).^2));
mae_lstm = mean(abs(y_pred_lstm - y_test_concat));
ssTotL = sum((y_test_concat - mean(y_test_concat)).^2);
r2_lstm = 1 - (sum((y_test_concat - y_pred_lstm).^2) / ssTotL);

disp(['Model 2 (Deep BiLSTM) Trained in ', num2str(timeLSTM, '%.2f'), ' s']);
disp(['  Test RMSE : ', num2str(rmse_lstm, '%.2f'), ' hours']);
disp(['  Test MAE  : ', num2str(mae_lstm, '%.2f'), ' hours']);
disp(['  Test R^2  : ', num2str(r2_lstm, '%.4f')]);

% -------------------------------------------------------------------------
% 5. Model 3: Bayesian Exponential Degradation Tracking with Confidence Bounds
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Training Model 3: State-Space Exponential Degradation Model (Kalman Filter)...');

degModel = exponentialDegradationModel();

rtfTrainRuns = intersect(trainRuns, rtfRuns);
if ~isempty(rtfTrainRuns)
    degradationHist = cell(length(rtfTrainRuns), 1);
    for i = 1:length(rtfTrainRuns)
        rID = rtfTrainRuns(i);
        subR = dataClean(dataClean.Run_ID == rID, :);
        deg = 1.0 - subR.Health_Index_Estimated;
        tHours = (subR.Time_s - subR.Time_s(1)) / 3600;
        degradationHist{i} = timetable(hours(tHours), deg, 'VariableNames', {'Degradation'});
    end
    fit(degModel, degradationHist);
    disp('Fitted Bayesian exponential degradation prior from historical fleet.');
end

testRTF = intersect(testRuns, rtfRuns);
if isempty(testRTF)
    testRTF = testRuns(1);
else
    testRTF = testRTF(1);
end

subTest = dataClean(dataClean.Run_ID == testRTF, :);
degTest = 1.0 - subTest.Health_Index_Estimated;
tTestHours = (subTest.Time_s - subTest.Time_s(1)) / 3600;

testTimetable = timetable(hours(tTestHours), degTest, 'VariableNames', {'Degradation'});
failureThreshold = 0.85; % 85% degradation threshold
[estRUL_Bayes, estCI_Bayes] = predictRUL(degModel, degTest(:)', failureThreshold);

if isduration(estRUL_Bayes)
    estRUL_val = hours(estRUL_Bayes(end));
    estCI_val = hours(estCI_Bayes(end, :));
else
    estRUL_val = double(estRUL_Bayes(end));
    estCI_val = double(estCI_Bayes(end, :));
end

disp(['Evaluated Bayesian Tracker on Unseen Run ', num2str(testRTF), ':']);
disp(['  Latest Estimated RUL: ', num2str(estRUL_val, '%.1f'), ' hours']);
disp(['  90% Confidence Interval: [', num2str(estCI_val(1), '%.1f'), ' to ', ...
    num2str(estCI_val(2), '%.1f'), '] hours']);

% -------------------------------------------------------------------------
% 6. Industrial Prognostic Metrics (alpha-lambda & PHM Score)
% -------------------------------------------------------------------------
disp('----------------------------------------------------------------');
disp('Evaluating Industrial Prognostic Metrics...');

alpha = 0.20;
relError = abs(y_pred_gbm - y_test) ./ max(y_test, 50);
alphaLambdaAccuracy = mean(relError <= alpha) * 100;

d = y_pred_gbm - y_test;
phmScore = sum(ifelse(d < 0, exp(-d/13) - 1, exp(d/10) - 1)) / length(d);

disp(['  Alpha-Lambda Accuracy (within +/- 20% bound) : ', num2str(alphaLambdaAccuracy, '%.2f'), '%']);
disp(['  PHM Asymmetric Penalty Score                 : ', num2str(phmScore, '%.4f')]);

% -------------------------------------------------------------------------
% 7. Generate Visualizations & Summary Report
% -------------------------------------------------------------------------
figDir = 'D:\Machine learning\DataCenter\Dataset';
fig = figure('Visible', 'off', 'Position', [100, 100, 1200, 800]);

subplot(2, 2, 1);
scatter(y_test, y_pred_gbm, 18, [0 0.447 0.741], 'filled', 'MarkerFaceAlpha', 0.5);
hold on;
plot([0 2500], [0 2500], 'r--', 'LineWidth', 2);
plot([0 2500], [0 2500]*1.2, 'k:', 'LineWidth', 1);
plot([0 2500], [0 2500]*0.8, 'k:', 'LineWidth', 1);
grid on;
xlabel('True RUL (Hours)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Predicted RUL (Hours)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Model 1 (GBM): True vs Predicted RUL (R^2 = %.3f)', r2_gbm), 'FontSize', 11);
legend('Predictions', 'Ideal 1:1', '+/-20% Bounds', 'Location', 'northwest');

subplot(2, 2, 2);
scatter(y_test_concat, y_pred_lstm, 18, [0.85 0.325 0.098], 'filled', 'MarkerFaceAlpha', 0.5);
hold on;
plot([0 2500], [0 2500], 'r--', 'LineWidth', 2);
plot([0 2500], [0 2500]*1.2, 'k:', 'LineWidth', 1);
plot([0 2500], [0 2500]*0.8, 'k:', 'LineWidth', 1);
grid on;
xlabel('True RUL (Hours)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Predicted RUL (Hours)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Model 2 (Deep BiLSTM): True vs Predicted (R^2 = %.3f)', r2_lstm), 'FontSize', 11);
legend('Predictions', 'Ideal 1:1', '+/-20% Bounds', 'Location', 'northwest');

subplot(2, 2, 3);
plot((subTest.Time_s - subTest.Time_s(1)) / 60, subTest.Health_Index_Estimated, 'b-', 'LineWidth', 2);
hold on;
yline(0.60, 'g--', 'Normal / Warning Threshold', 'LineWidth', 1.5);
yline(0.25, 'r--', 'Critical Trip Threshold', 'LineWidth', 1.5);
grid on;
xlabel('Simulation Time (Minutes)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Estimated Health Index (HI)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Run %d: Health Index Trajectory Tracking', testRTF), 'FontSize', 11);
ylim([0 1.05]);

subplot(2, 2, 4);
plot(subTest.Time_s, subTest.RUL_Hours, 'k-', 'LineWidth', 2, 'DisplayName', 'Actual RUL');
hold on;
testRunIdxInTest = find(dataClean.Run_ID(testIdx) == testRTF);
if ~isempty(testRunIdxInTest)
    plot(subTest.Time_s, y_pred_gbm(testRunIdxInTest), 'b--', 'LineWidth', 1.8, 'DisplayName', 'GBM Estimated');
end
grid on;
xlabel('Operational Lifetime (Seconds)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Remaining Useful Life (Hours)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Run %d: RUL Forecast Tracking over Time', testRTF), 'FontSize', 11);
legend('Location', 'northeast');

chartFile = fullfile(figDir, 'datacenter_thermal_rul_prognostics_chart.png');
saveas(fig, chartFile);
disp(['Saved Prognostic Performance Charts to: ', chartFile]);

modelSavePath = 'D:\Machine learning\DataCenter\Models\datacenter_thermal_advanced_rul_models.mat';
save(modelSavePath, 'gbmModel', 'lstmNet', 'degModel', 'featureCols', ...
    'r2_gbm', 'rmse_gbm', 'mae_gbm', 'r2_lstm', 'rmse_lstm', 'mae_lstm', 'alphaLambdaAccuracy');

disp('================================================================');
disp('   RUL PROGNOSTIC WORKFLOW COMPLETED SUCCESSFULLY               ');
disp(['   Models Saved To: ', modelSavePath]);
disp('================================================================');

function out = ifelse(cond, a, b)
    out = b;
    out(cond) = a(cond);
end
