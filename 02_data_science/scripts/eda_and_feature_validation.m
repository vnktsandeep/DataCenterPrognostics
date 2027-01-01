%% 02_data_science: Exploratory Data Analysis (EDA) & Feature Validation
% Computes train-only feature statistics & ANOVA F-scores (zero test leakage)
% and generates diagnostic EDA visualizations in 02_data_science/charts/.

clear; clc;
disp('================================================================');
disp('   02_DATA_SCIENCE: EDA & FEATURE DISCRIMINATIVE VALIDATION     ');
disp('================================================================');

repoRoot = 'D:\Machine learning\DataCenter';
dataMat  = fullfile(repoRoot, '02_data_science', 'data', 'datacenter_engineered_features.mat');
chartDir = fullfile(repoRoot, '02_data_science', 'charts');
outDir   = fullfile(repoRoot, '02_data_science', 'data');
if ~exist(chartDir, 'dir'), mkdir(chartDir); end

load(dataMat, 'cleanTbl', 'trainRuns', 'testRuns');
trainTbl = cleanTbl(cleanTbl.Dataset_Split == "Train", :);

% -------------------------------------------------------------------------
% 1. Train-Only Feature Statistics & ANOVA F-Score Ranking
% -------------------------------------------------------------------------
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

X_train = table2array(trainTbl(:, featureCols));
y_train = categorical(trainTbl.Fault_Type);

% Compute univariate ANOVA F-score per feature for fault separability
[idxSorted, scores] = fscchi2(X_train, y_train);
fMean = mean(X_train, 1)';
fStd  = std(X_train, 0, 1)';
fMin  = min(X_train, [], 1)';
fMax  = max(X_train, [], 1)';

statTbl = table(string(featureCols(:)), fMean, fStd, fMin, fMax, scores(:), ...
    'VariableNames', {'Feature', 'Train_Mean', 'Train_Std', 'Train_Min', 'Train_Max', 'Chi2_Importance_Score'});
statTbl = sortrows(statTbl, 'Chi2_Importance_Score', 'descend');

statCsv = fullfile(outDir, 'feature_statistics_summary.csv');
writetable(statTbl, statCsv);
disp('Top 10 Most Discriminative Features (Train Set):');
disp(statTbl(1:10, {'Feature', 'Train_Mean', 'Train_Std', 'Chi2_Importance_Score'}));

% -------------------------------------------------------------------------
% 2. Generate EDA & Feature Validation Dashboard
% -------------------------------------------------------------------------
fig = figure('Visible', 'off', 'Position', [100, 100, 1400, 850]);

% Subplot 1: Diagnostic Category & RUL Category Distribution
subplot(2, 2, 1);
cats = categorical(cleanTbl.RUL_Category);
[counts, names] = histcounts(cats);
bar(counts, 'FaceColor', [0.18 0.45 0.70]);
set(gca, 'XTickLabel', names, 'XTickLabelRotation', 20, 'FontSize', 9);
ylabel('Sample Count', 'FontWeight', 'bold');
title('Dataset Balance by RUL Category (44,559 Clean Rows)', 'FontSize', 11);
grid on;

% Subplot 2: Top 10 Feature Importance (Train-Only Chi2)
subplot(2, 2, 2);
top10 = statTbl(1:10, :);
barh(flipud(top10.Chi2_Importance_Score), 'FaceColor', [0.20 0.65 0.45]);
set(gca, 'YTick', 1:10, 'YTickLabel', strrep(flipud(top10.Feature), '_', '\_'), 'FontSize', 8.5);
xlabel('Chi-Square Importance Score', 'FontWeight', 'bold');
title('Top 10 Features for Fault Discrimination (Train Split)', 'FontSize', 11);
grid on;

% Subplot 3: Health Index Trajectory Comparison (Healthy vs Cold Plate vs Chilled Pump)
subplot(2, 2, 3);
runH = find(cleanTbl.Fault_Type == "Healthy", 1, 'first');
runCP = cleanTbl.Run_ID(find(cleanTbl.Fault_Type == "ColdPlate_TIM_Degradation", 1, 'first'));
runPump = cleanTbl.Run_ID(find(cleanTbl.Fault_Type == "ChilledWater_Pump_Clogging", 1, 'first'));

subH = cleanTbl(cleanTbl.Run_ID == runH, :);
subCP = cleanTbl(cleanTbl.Run_ID == runCP, :);
subP = cleanTbl(cleanTbl.Run_ID == runPump, :);

plot(subH.Time_s/60, subH.Health_Index_Estimated, 'g-', 'LineWidth', 1.8, 'DisplayName', 'Healthy');
hold on;
plot(subCP.Time_s/60, subCP.Health_Index_Estimated, 'r-', 'LineWidth', 1.8, 'DisplayName', 'Cold Plate TIM Wear');
plot(subP.Time_s/60, subP.Health_Index_Estimated, 'b--', 'LineWidth', 1.8, 'DisplayName', 'Chilled Pump Clogging');
grid on;
xlabel('Time (Minutes)', 'FontWeight', 'bold');
ylabel('Estimated Health Index (HI)', 'FontWeight', 'bold');
title('Health Index Trajectory: Healthy vs Hardware Faults', 'FontSize', 11);
legend('Location', 'southwest');
ylim([0 1.05]);

% Subplot 4: Sensor Fault vs Hardware Wear Separation (Rolling Std)
subplot(2, 2, 4);
runSens = cleanTbl.Run_ID(find(cleanTbl.Fault_Type == "Sensor_T_Chip_Fault", 1, 'first'));
subS = cleanTbl(cleanTbl.Run_ID == runSens, :);

plot(subH.Time_s/60, subH.T_Chip_RollStd_K, 'g-', 'LineWidth', 1.6, 'DisplayName', 'Healthy');
hold on;
plot(subCP.Time_s/60, subCP.T_Chip_RollStd_K, 'b-', 'LineWidth', 1.6, 'DisplayName', 'Hardware Wear (Cold Plate)');
plot(subS.Time_s/60, subS.T_Chip_RollStd_K, 'm-', 'LineWidth', 1.8, 'DisplayName', 'Sensor Fault (T\_Chip)');
grid on;
xlabel('Time (Minutes)', 'FontWeight', 'bold');
ylabel('30s Rolling Std of T\_Chip (K)', 'FontWeight', 'bold');
title('Instrumentation Separation: Sensor Noise vs Real Wear', 'FontSize', 11);
legend('Location', 'northwest');

edaChart = fullfile(chartDir, 'eda_feature_validation_dashboard.png');
saveas(fig, edaChart);
disp(['Saved EDA Dashboard Chart: ', edaChart]);
disp(['Saved Feature Statistics : ', statCsv]);
