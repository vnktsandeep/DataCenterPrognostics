%% Merge batches into final production dataset
clear; clc;
disp('Merging all production dataset batches...');

outputDir = 'D:\Machine learning\DataCenter\Dataset';
matFiles = dir(fullfile(outputDir, 'batch_*.mat'));
disp(['Found ', num2str(length(matFiles)), ' batch files.']);

allTables = {};
allSummaries = {};

for i = 1:length(matFiles)
    f = fullfile(outputDir, matFiles(i).name);
    b = load(f);
    allTables{end+1} = b.batchDataset;
    allSummaries{end+1} = b.batchSummary;
    disp(['  Loaded ', matFiles(i).name, ' (', num2str(height(b.batchDataset)), ' samples, ', num2str(height(b.batchSummary)), ' runs)']);
end

masterProductionDataset = vertcat(allTables{:});
productionSummaryTable = vertcat(allSummaries{:});

% Sort by Run_ID and Time_s
masterProductionDataset = sortrows(masterProductionDataset, {'Run_ID', 'Time_s'});
productionSummaryTable = sortrows(productionSummaryTable, 'Run_ID');

csvFile = fullfile(outputDir, 'datacenter_thermal_production_dataset.csv');
summaryCsv = fullfile(outputDir, 'datacenter_production_summary.csv');
matFile = fullfile(outputDir, 'datacenter_thermal_production_dataset.mat');

disp('Writing merged production dataset to disk...');
writetable(masterProductionDataset, csvFile);
writetable(productionSummaryTable, summaryCsv);
save(matFile, 'masterProductionDataset', 'productionSummaryTable', '-v7.3');

disp('================================================================');
disp('   FINAL PRODUCTION DATASET READY                              ');
disp(['   Total samples : ', num2str(height(masterProductionDataset))]);
disp(['   Total runs    : ', num2str(height(productionSummaryTable))]);
disp(['   CSV path      : ', csvFile]);
disp(['   Summary path  : ', summaryCsv]);
disp(['   MAT path      : ', matFile]);
disp('================================================================');
