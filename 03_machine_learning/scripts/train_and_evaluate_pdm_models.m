%% 03_machine_learning: Two-Stage Diagnostic & RUL Prognostic Training Pipeline
% Adheres to ISO/IEC 5338, ISO 13374 (HA/PA), and PHM evaluation standards.
% Inputs : 02_data_science/data/datacenter_engineered_features.mat
% Outputs: 03_machine_learning/models/production_pdm_models.mat
%          03_machine_learning/charts/ml_diagnostics_and_rul_evaluation.png

clear; clc;
disp('================================================================');
disp('   03_MACHINE_LEARNING: DIAGNOSTICS & RUL TRAINING PIPELINE     ');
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

X_train = cleanTbl(trainMask, featureCols);
X_test  = cleanTbl(testMask, featureCols);

% -------------------------------------------------------------------------
% 1. Stage A1: 3-Class Diagnostic Triage (Healthy vs Hardware vs Sensor)
% -------------------------------------------------------------------------
y_diag_train = categorical(cleanTbl.Diagnostic_Category(trainMask));
y_diag_test  = categorical(cleanTbl.Diagnostic_Category(testMask));

rng(42);
tTree = templateTree('Reproducible', true, 'MinLeafSize', 5);
diagTriageModel = fitcensemble(X_train, y_diag_train, 'Method', 'Bag', ...
    'NumLearningCycles', 100, 'Learners', tTree);

y_diag_pred = predict(diagTriageModel, X_test);
triageAcc   = mean(y_diag_pred == y_diag_test) * 100;
classNames  = categories(y_diag_test);
triageConf  = confusionmat(y_diag_test, y_diag_pred, 'Order', classNames);

triagePrec = zeros(numel(classNames), 1);
triageRec  = zeros(numel(classNames), 1);
triageF1   = zeros(numel(classNames), 1);
for c = 1:numel(classNames)
    tp = triageConf(c, c);
    fp = sum(triageConf(:, c)) - tp;
    fn = sum(triageConf(c, :)) - tp;
    triagePrec(c) = tp / max(tp + fp, 1);
    triageRec(c)  = tp / max(tp + fn, 1);
    triageF1(c)   = (2 * triagePrec(c) * triageRec(c)) / max(triagePrec(c) + triageRec(c), eps);
end
macroF1 = mean(triageF1);

disp(['Stage A1 (3-Class Triage) Test Accuracy       : ', num2str(triageAcc, '%.2f'), '% | Macro-F1: ', num2str(macroF1, '%.4f')]);
for c = 1:numel(classNames)
    fprintf('   %-22s -> Precision: %.4f | Recall: %.4f | F1: %.4f\n', classNames{c}, triagePrec(c), triageRec(c), triageF1(c));
end

% -------------------------------------------------------------------------
% 2. Stage A2: Fine-Grained Fault Classifier (23 Classes)
% -------------------------------------------------------------------------
y_fault_train = categorical(cleanTbl.Fault_Type(trainMask));
y_fault_test  = categorical(cleanTbl.Fault_Type(testMask));

faultClfModel = fitcensemble(X_train, y_fault_train, 'Method', 'Bag', ...
    'NumLearningCycles', 100, 'Learners', tTree);

y_fault_pred = predict(faultClfModel, X_test);
faultAcc     = mean(y_fault_pred == y_fault_test) * 100;

disp(['Stage A2 (23-Class Faults) Test Accuracy      : ', num2str(faultAcc, '%.2f'), '%']);

featImp = oobPermutedPredictorImportance(diagTriageModel);
[sortedImp, impIdx] = sort(featImp, 'descend');

% -------------------------------------------------------------------------
% 3. Stage B: RUL Prognostic Regressor (Hardware_Degradation Runs Only)
% -------------------------------------------------------------------------
hwTrainMask = trainMask & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);
hwTestMask  = testMask  & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);

X_rul_train = cleanTbl(hwTrainMask, featureCols);
y_rul_train = cleanTbl.RUL_Hours(hwTrainMask);

X_rul_test  = cleanTbl(hwTestMask, featureCols);
y_rul_test  = cleanTbl.RUL_Hours(hwTestMask);

tReg = templateTree('Reproducible', true, 'MaxNumSplits', 60, 'MinLeafSize', 8);
rulModel = fitrensemble(X_rul_train, y_rul_train, 'Method', 'Bag', ...
    'NumLearningCycles', 100, 'Learners', tReg);

y_rul_pred = max(0, predict(rulModel, X_rul_test));
maeRUL     = mean(abs(y_rul_pred - y_rul_test));
rmseRUL    = sqrt(mean((y_rul_pred - y_rul_test).^2));
r2RUL      = 1 - sum((y_rul_test - y_rul_pred).^2) / sum((y_rul_test - mean(y_rul_test)).^2);

% PHM Metrics: Alpha-Lambda (+/-20% and +/-25%) & Asymmetric PHM Score
relErr = abs(y_rul_pred - y_rul_test) ./ max(y_rul_test, 50);
alphaLambda20 = mean(relErr <= 0.20) * 100;
alphaLambda25 = mean(relErr <= 0.25) * 100;

d = y_rul_pred - y_rul_test;
phmMeanScore = mean(ifelse(d < 0, exp(-d/100) - 1, exp(d/75) - 1));

disp(['Stage B (Hardware RUL) Test MAE               : ', num2str(maeRUL, '%.2f'), ' hours']);
disp(['Stage B (Hardware RUL) Test RMSE              : ', num2str(rmseRUL, '%.2f'), ' hours']);
disp(['Stage B (Hardware RUL) Test R^2               : ', num2str(r2RUL, '%.4f')]);
disp(['Stage B Alpha-Lambda (+/-20% / +/-25%)        : ', num2str(alphaLambda20, '%.2f'), '% / ', num2str(alphaLambda25, '%.2f'), '%']);
disp(['Stage B Asymmetric PHM Score (scaled 100h/75h): ', num2str(phmMeanScore, '%.4f')]);

% -------------------------------------------------------------------------
% 4. Save Baseline Train Feature Distribution (for Production Drift Monitoring)
% -------------------------------------------------------------------------
trainBaselineMean = mean(table2array(X_train), 1);
trainBaselineStd  = std(table2array(X_train), 0, 1);

% Quantile bounds for Health Index inference in 04_deployment
qBounds.Rth  = [prctile(cleanTbl.Thermal_Resistance_K_per_W(trainMask), 2), prctile(cleanTbl.Thermal_Resistance_K_per_W(trainMask), 98)];
qBounds.ExtP = [prctile(cleanTbl.Specific_ExtPump_Power_Ratio(trainMask), 2), prctile(cleanTbl.Specific_ExtPump_Power_Ratio(trainMask), 98)];
qBounds.TwrP = [prctile(cleanTbl.Specific_TowerPump_Power_Ratio(trainMask), 2), prctile(cleanTbl.Specific_TowerPump_Power_Ratio(trainMask), 98)];
qBounds.Sup  = [prctile(cleanTbl.T_CDU_Supply_K(trainMask), 2), prctile(cleanTbl.T_CDU_Supply_K(trainMask), 98)];

modelVersion = "v1.0.0";
trainedAtUTC = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));

modelPath = fullfile(modelDir, 'production_pdm_models.mat');
save(modelPath, 'diagTriageModel', 'faultClfModel', 'rulModel', 'featureCols', ...
    'trainBaselineMean', 'trainBaselineStd', 'qBounds', 'modelVersion', 'trainedAtUTC', ...
    'triageAcc', 'macroF1', 'triagePrec', 'triageRec', 'triageF1', 'classNames', ...
    'faultAcc', 'maeRUL', 'rmseRUL', 'r2RUL', 'alphaLambda20', 'alphaLambda25', 'phmMeanScore');

% Export portable JSON baselines for Railway FastAPI deployment
apiDir = fullfile(repoRoot, '04_deployment', 'api');
if ~exist(apiDir, 'dir'), mkdir(apiDir); end
apiArtifacts = struct( ...
    'model_version', modelVersion, ...
    'trained_at_utc', trainedAtUTC, ...
    'feature_cols', {featureCols}, ...
    'train_baseline_mean', trainBaselineMean, ...
    'train_baseline_std', trainBaselineStd, ...
    'q_bounds', qBounds, ...
    'metrics', struct('triage_acc_pct', triageAcc, 'macro_f1', macroF1, 'rul_mae_hours', maeRUL, 'rul_rmse_hours', rmseRUL, 'rul_r2', r2RUL) ...
);
fidJson = fopen(fullfile(apiDir, 'model_artifacts.json'), 'w');
fprintf(fidJson, '%s', jsonencode(apiArtifacts));
fclose(fidJson);

% -------------------------------------------------------------------------
% 5. Generate Evaluation Dashboard Chart
% -------------------------------------------------------------------------
fig = figure('Visible', 'off', 'Position', [100, 100, 1400, 500]);

subplot(1, 3, 1);
cats = cellstr(categories(y_diag_test));
imagesc(triageConf); colormap('parula'); colorbar;
set(gca, 'XTick', 1:3, 'XTickLabel', cats, 'YTick', 1:3, 'YTickLabel', cats, 'XTickLabelRotation', 20);
xlabel('Predicted'); ylabel('Actual');
title(sprintf('Stage A1 Triage (Acc = %.1f%%)', triageAcc), 'FontWeight', 'bold');
for r = 1:size(triageConf, 1)
    for c = 1:size(triageConf, 2)
        text(c, r, num2str(triageConf(r, c)), 'HorizontalAlignment', 'center', 'Color', 'w', 'FontWeight', 'bold');
    end
end

subplot(1, 3, 2);
top10Idx = impIdx(1:10);
barh(flipud(sortedImp(1:10)'), 'FaceColor', [0.18 0.45 0.70]);
set(gca, 'YTick', 1:10, 'YTickLabel', strrep(flipud(featureCols(top10Idx)'), '_', '\_'), 'FontSize', 8.5);
xlabel('OOB Permuted Importance');
title('Top 10 Diagnostic Features', 'FontWeight', 'bold');
grid on;

subplot(1, 3, 3);
scatter(y_rul_test, y_rul_pred, 14, [0.18 0.62 0.45], 'filled', 'MarkerFaceAlpha', 0.35);
hold on;
plot([0 850], [0 850], 'r--', 'LineWidth', 1.8);
plot([0 850], [0 850]*1.25, 'k:', 'LineWidth', 1);
plot([0 850], [0 850]*0.75, 'k:', 'LineWidth', 1);
grid on; xlim([0 850]); ylim([0 850]);
xlabel('Actual RUL (Hours)'); ylabel('Predicted RUL (Hours)');
title(sprintf('Stage B RUL (MAE = %.1fh, R^2 = %.3f)', maeRUL, r2RUL), 'FontWeight', 'bold');
legend('Predictions', 'Ideal 1:1', '+/-25% Bounds', 'Location', 'northwest');

chartPath = fullfile(chartDir, 'ml_diagnostics_and_rul_evaluation.png');
saveas(fig, chartPath);

disp(['Saved Production Models : ', modelPath]);
disp(['Saved Evaluation Chart  : ', chartPath]);
disp('================================================================');

function out = ifelse(cond, a, b)
    out = b;
    out(cond) = a(cond);
end
