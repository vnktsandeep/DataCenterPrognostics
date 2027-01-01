%% 03_machine_learning: Multi-Algorithm Benchmark & Precision/Recall/Macro-F1 Audit
% Adheres to ISO/IEC 5338, ISO 17359, and PHM evaluation standards.
% Inputs : 02_data_science/data/datacenter_engineered_features.mat
% Outputs: 03_machine_learning/models/algorithm_benchmark_summary.csv

clear; clc;
disp('================================================================');
disp('   03_MACHINE_LEARNING: MULTI-ALGORITHM BENCHMARK & METRICS     ');
disp('================================================================');

repoRoot = 'D:\Machine learning\DataCenter';
dataMat  = fullfile(repoRoot, '02_data_science', 'data', 'datacenter_engineered_features.mat');
outDir   = fullfile(repoRoot, '03_machine_learning', 'models');
if ~exist(outDir, 'dir'), mkdir(outDir); end

load(dataMat, 'cleanTbl');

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
y_diag_train = categorical(cleanTbl.Diagnostic_Category(trainMask));
y_diag_test  = categorical(cleanTbl.Diagnostic_Category(testMask));
classNames = categories(y_diag_test);

rng(42);

%% 1. Stage A1 (3-Class Triage) Benchmark
clfNames = {'DecisionTree', 'BaggedTrees_100', 'RUSBoost_100', 'KNN_Std_7'};
clfModels = cell(numel(clfNames), 1);

tTree = templateTree('Reproducible', true, 'MinLeafSize', 5);
clfModels{1} = fitctree(X_train, y_diag_train, 'MinLeafSize', 5);
clfModels{2} = fitcensemble(X_train, y_diag_train, 'Method', 'Bag', 'NumLearningCycles', 100, 'Learners', tTree);
clfModels{3} = fitcensemble(X_train, y_diag_train, 'Method', 'RUSBoost', 'NumLearningCycles', 100, 'Learners', tTree, 'LearnRate', 0.1);
clfModels{4} = fitcknn(X_train, y_diag_train, 'NumNeighbors', 7, 'Standardize', true);

disp('--- Stage A1: 3-Class Diagnostic Triage Benchmark ---');
clfRows = {};
for i = 1:numel(clfNames)
    y_pred = predict(clfModels{i}, X_test);
    acc = mean(y_pred == y_diag_test) * 100;
    cm  = confusionmat(y_diag_test, y_pred, 'Order', classNames);
    [prec, rec, f1, macroF1] = computeClassMetrics(cm);
    fprintf('%-16s | Acc: %6.2f%% | Macro-F1: %.4f\n', clfNames{i}, acc, macroF1);
    for c = 1:numel(classNames)
        fprintf('   Class %-22s -> Precision: %.4f | Recall: %.4f | F1: %.4f\n', ...
            classNames{c}, prec(c), rec(c), f1(c));
    end
    clfRows(end+1, :) = {'Stage_A1_Triage', clfNames{i}, acc, macroF1, NaN, NaN, NaN}; %#ok<AGROW>
end

%% 2. Stage B (Hardware RUL Regression) Benchmark
hwTrainMask = trainMask & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);
hwTestMask  = testMask  & (cleanTbl.Diagnostic_Category == "Hardware_Degradation") & ~isnan(cleanTbl.RUL_Hours);

X_rul_train = cleanTbl(hwTrainMask, featureCols);
y_rul_train = cleanTbl.RUL_Hours(hwTrainMask);
X_rul_test  = cleanTbl(hwTestMask, featureCols);
y_rul_test  = cleanTbl.RUL_Hours(hwTestMask);

regNames = {'RegressionTree', 'BaggedTrees_100', 'LSBoost_150', 'RidgeLinear'};
regModels = cell(numel(regNames), 1);

tReg = templateTree('Reproducible', true, 'MaxNumSplits', 60, 'MinLeafSize', 8);
regModels{1} = fitrtree(X_rul_train, y_rul_train, 'MinLeafSize', 8);
regModels{2} = fitrensemble(X_rul_train, y_rul_train, 'Method', 'Bag', 'NumLearningCycles', 100, 'Learners', tReg);
regModels{3} = fitrensemble(X_rul_train, y_rul_train, 'Method', 'LSBoost', 'NumLearningCycles', 150, 'Learners', tReg, 'LearnRate', 0.08);
regModels{4} = fitrlinear(table2array(X_rul_train), y_rul_train, 'Regularization', 'ridge');

disp('--- Stage B: Continuous RUL Regression Benchmark ---');
regRows = {};
for i = 1:numel(regNames)
    if i == 4
        y_pred = max(0, predict(regModels{i}, table2array(X_rul_test)));
    else
        y_pred = max(0, predict(regModels{i}, X_rul_test));
    end
    mae  = mean(abs(y_pred - y_rul_test));
    rmse = sqrt(mean((y_pred - y_rul_test).^2));
    r2   = 1 - sum((y_rul_test - y_pred).^2) / sum((y_rul_test - mean(y_rul_test)).^2);
    fprintf('%-16s | MAE: %6.2f h | RMSE: %6.2f h | R^2: %.4f\n', regNames{i}, mae, rmse, r2);
    regRows(end+1, :) = {'Stage_B_RUL', regNames{i}, NaN, NaN, mae, rmse, r2}; %#ok<AGROW>
end

summaryTbl = cell2table([clfRows; regRows], ...
    'VariableNames', {'Stage', 'Algorithm', 'Accuracy_Pct', 'Macro_F1', 'MAE_Hours', 'RMSE_Hours', 'R2'});
summaryPath = fullfile(outDir, 'algorithm_benchmark_summary.csv');
writetable(summaryTbl, summaryPath);
disp(['Saved Benchmark Summary: ', summaryPath]);

function [prec, rec, f1, macroF1] = computeClassMetrics(cm)
    n = size(cm, 1);
    prec = zeros(n, 1);
    rec  = zeros(n, 1);
    f1   = zeros(n, 1);
    for k = 1:n
        tp = cm(k, k);
        fp = sum(cm(:, k)) - tp;
        fn = sum(cm(k, :)) - tp;
        prec(k) = tp / max(tp + fp, 1);
        rec(k)  = tp / max(tp + fn, 1);
        f1(k)   = (2 * prec(k) * rec(k)) / max(prec(k) + rec(k), eps);
    end
    macroF1 = mean(f1);
end
