%% 04_deployment: Production Streaming & ISA-18.2 Alerting Pipeline
% Exercises predict_telemetry_endpoint.m across unseen Test runs (Healthy,
% Hardware_Degradation, and Sensor_Failure) and writes production_alert_log.csv.

clear; clc;
disp('================================================================');
disp('   04_DEPLOYMENT: PRODUCTION MONITORING & ALERTING PIPELINE     ');
disp('================================================================');

repoRoot = 'D:\Machine learning\DataCenter';
addpath(fullfile(repoRoot, '02_data_science', 'scripts'));
addpath(fullfile(repoRoot, '04_deployment', 'scripts'));

rawCsv    = fullfile(repoRoot, '01_sensor_layer', 'data', 'datacenter_diagnostic_and_rul_dataset.csv');
featMat   = fullfile(repoRoot, '02_data_science', 'data', 'datacenter_engineered_features.mat');
modelFile = fullfile(repoRoot, '03_machine_learning', 'models', 'production_pdm_models.mat');
logDir    = fullfile(repoRoot, '04_deployment', 'logs');
if ~exist(logDir, 'dir'), mkdir(logDir); end

rawTbl = readtable(rawCsv);
load(featMat, 'testRuns');
modelBundle = load(modelFile);

% Select 3 representative unseen Test runs: Healthy, Hardware_Degradation, Sensor_Failure
testMeta = unique(rawTbl(ismember(rawTbl.Run_ID, testRuns), {'Run_ID', 'Diagnostic_Category', 'Fault_Type'}), 'rows');
runHealthy = testMeta.Run_ID(find(testMeta.Diagnostic_Category == "Healthy", 1, 'first'));
runHW      = testMeta.Run_ID(find(testMeta.Diagnostic_Category == "Hardware_Degradation", 1, 'first'));
runSensor  = testMeta.Run_ID(find(testMeta.Diagnostic_Category == "Sensor_Failure", 1, 'first'));

targetRuns = [runHealthy, runHW, runSensor];
logRecords = {};

for r = 1:length(targetRuns)
    rID = targetRuns(r);
    streamTbl = rawTbl(rawTbl.Run_ID == rID & rawTbl.Time_s >= 60, :);
    trueCat   = string(streamTbl.Diagnostic_Category(1));
    trueFault = string(streamTbl.Fault_Type(1));
    alertState = struct('ConsecWarn', 0, 'ConsecCrit', 0);

    fprintf('\n--- Streaming Unseen Test Run #%d (True: %s / %s) ---\n', rID, trueCat, trueFault);
    for k = 6:height(streamTbl)
        winTbl = streamTbl(k-5:k, :);
        res = predict_telemetry_endpoint(winTbl, modelBundle, alertState);
        alertState = res.AlertState;

        logRecords{end+1} = struct( ...
            'Run_ID', rID, 'Time_s', res.Timestamp_s, 'True_Category', trueCat, ...
            'QualityStatus', res.QualityStatus, 'Pred_Category', res.Diagnostic_Category, ...
            'Pred_Fault', res.Fault_Type, 'Pred_RUL_Hours', res.Predicted_RUL_Hours, ...
            'Alert_Level', res.Alert_Level, 'Drift_ZMax', res.Drift_ZScore_Max, ...
            'Latency_ms', res.Inference_Latency_ms);

        if mod(k, 80) == 0 || k == height(streamTbl)
            fprintf('  t=%4.0fs | Gate=%-16s | Diag=%-20s | RUL=%6.1fh | Alert=%s (%.1f ms)\n', ...
                res.Timestamp_s, res.QualityStatus, res.Diagnostic_Category, ...
                res.Predicted_RUL_Hours, res.Alert_Level, res.Inference_Latency_ms);
        end
    end
end

logTbl = struct2table([logRecords{:}]);
logCsv = fullfile(logDir, 'production_alert_log.csv');
writetable(logTbl, logCsv);
disp('================================================================');
disp(['Saved Production Alert Log (', num2str(height(logTbl)), ' inference calls): ', logCsv]);
disp('================================================================');
