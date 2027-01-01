%% Merge comprehensive gradual-degradation batches into final dataset
clear; clc;
outputDir = 'D:\Machine learning\DataCenter\Dataset';
matFiles = dir(fullfile(outputDir, 'comp_batch_*.mat'));
disp(['Found ', num2str(length(matFiles)), ' comprehensive batch files.']);

allTables = {};
allSummaries = {};
for i = 1:length(matFiles)
    b = load(fullfile(outputDir, matFiles(i).name));
    allTables{end+1} = b.batchDataset;
    allSummaries{end+1} = b.batchSummary;
end

comprehensiveDataset = sortrows(vertcat(allTables{:}), {'Run_ID', 'Time_s'});
comprehensiveSummary = sortrows(vertcat(allSummaries{:}), 'Run_ID');

csvFile = fullfile(outputDir, 'datacenter_comprehensive_rul_dataset.csv');
sumFile = fullfile(outputDir, 'datacenter_comprehensive_summary.csv');
matFile = fullfile(outputDir, 'datacenter_comprehensive_rul_dataset.mat');

writetable(comprehensiveDataset, csvFile);
writetable(comprehensiveSummary, sumFile);
save(matFile, 'comprehensiveDataset', 'comprehensiveSummary', '-v7.3');

disp('================================================================');
disp('   COMPREHENSIVE GRADUAL-DEGRADATION DATASET COMPLETE           ');
disp(['   Total Samples : ', num2str(height(comprehensiveDataset))]);
disp(['   Total Runs    : ', num2str(height(comprehensiveSummary))]);
disp(['   CSV File      : ', csvFile]);
disp(['   Summary File  : ', sumFile]);
disp('================================================================');
