%% 04_deployment: Real-Time Inference & ISA-18.2 Alerting Demo
% Simulates streaming telemetry from an unseen Test run through the trained
% 03_machine_learning models and applies ISA-18.2 debounced alerting (N=3).

clear; clc;
disp('================================================================');
disp('   04_DEPLOYMENT: LIVE INFERENCE & ISA-18.2 ALERTING DEMO       ');
disp('================================================================');

repoRoot  = 'D:\Machine learning\DataCenter';
dataMat   = fullfile(repoRoot, '02_data_science', 'data', 'datacenter_engineered_features.mat');
modelFile = fullfile(repoRoot, '03_machine_learning', 'models', 'pdm_4stage_demo_models.mat');

load(dataMat, 'cleanTbl', 'testRuns');
load(modelFile, 'diagTriageModel', 'faultClfModel', 'rulModel', 'featureCols');

% Pick an unseen Hardware_Degradation run from Test set
testHW = cleanTbl(cleanTbl.Dataset_Split == "Test" & cleanTbl.Diagnostic_Category == "Hardware_Degradation", :);
demoRunID = testHW.Run_ID(1);
streamTbl = testHW(testHW.Run_ID == demoRunID, :);

disp(['Streaming Unseen Test Run #', num2str(demoRunID), ' (True Fault: ', char(streamTbl.Fault_Type(1)), ')...']);

X_stream = streamTbl(:, featureCols);
predDiag  = predict(diagTriageModel, X_stream);
predFault = predict(faultClfModel, X_stream);
predRUL   = max(0, predict(rulModel, X_stream));

% ISA-18.2 Debouncing: require 3 consecutive samples in Advisory/Urgent before alerting
consecWarn = 0;
consecCrit = 0;
firstWarnTime = NaN;
firstCritTime = NaN;

for k = 1:height(streamTbl)
    t = streamTbl.Time_s(k);
    r = predRUL(k);
    d = predDiag(k);

    if d == "Sensor_Failure"
        alertState = "SENSOR_FAULT";
    elseif r <= 100
        consecCrit = consecCrit + 1;
        if consecCrit >= 3
            alertState = "URGENT (<=100h)";
            if isnan(firstCritTime), firstCritTime = t; end
        else
            alertState = "DEBOUNCING_URGENT";
        end
    elseif r <= 300
        consecWarn = consecWarn + 1;
        consecCrit = 0;
        if consecWarn >= 3
            alertState = "ADVISORY (100-300h)";
            if isnan(firstWarnTime), firstWarnTime = t; end
        else
            alertState = "DEBOUNCING_ADVISORY";
        end
    else
        consecWarn = 0;
        consecCrit = 0;
        alertState = "NORMAL (>300h)";
    end

    if mod(k, 40) == 1 || k == height(streamTbl)
        fprintf('  t=%4.0fs | T_Chip=%.1fK | Diag=%-20s | PredRUL=%5.1fh | Alert=%s\n', ...
            t, streamTbl.T_Chip_K(k), char(d), r, alertState);
    end
end

disp('----------------------------------------------------------------');
if ~isnan(firstWarnTime)
    disp(['ISA-18.2 Advisory Triggered at t = ', num2str(firstWarnTime), ' s']);
end
if ~isnan(firstCritTime)
    disp(['ISA-18.2 Urgent Dispatch Triggered at t = ', num2str(firstCritTime), ' s']);
end
disp('================================================================');
