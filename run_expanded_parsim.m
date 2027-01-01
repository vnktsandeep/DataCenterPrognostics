%% Expanded Parallel Dataset Generation (110 Physical Runs via parsim + 24 Sensor Fault Runs = 134 Total Runs)
% Uses Parallel Computing Toolbox (parsim) across 8 CPU cores for fast execution.

clear; clc;
outputDir = 'D:\Machine learning\DataCenter\Dataset';
if ~exist(outputDir, 'dir'), mkdir(outputDir); end

openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
modelName = "DesignTemperatureControlForDataCenter_TimeVariant";
load_system(modelName);

simDuration = 1800; % 30 minutes per run
set_param(modelName, 'StopTime', num2str(simDuration));
save_system(modelName);

% 110 Physical Runs (10 per class across all 11 classes)
rng(2027);
faultClasses = [
    repmat({"Healthy"}, 10, 1);
    repmat({"ColdPlate_TIM_Degradation"}, 10, 1);
    repmat({"ChilledWater_Pump_Clogging"}, 10, 1);
    repmat({"Condenser_Pump_Clogging"}, 10, 1);
    repmat({"Chiller_Degradation"}, 10, 1);
    repmat({"Coolant_Leakage"}, 10, 1);
    repmat({"CoolingTower_Fouling"}, 10, 1);
    repmat({"Multi_Fault_Cascading"}, 10, 1);
    repmat({"Power_Rejection_Drop"}, 10, 1);
    repmat({"Low_HX_Efficiency"}, 10, 1);
    repmat({"Fan_Power_Spike"}, 10, 1)
];

numRuns = length(faultClasses);
scenarios = repmat(struct(), numRuns, 1);
simIn(numRuns) = Simulink.SimulationInput(char(modelName));

% Pre-read pump baseline values from model for parsim-safe setup
cduCapNom = str2double(get_param(modelName + "/PDU + CDU Assembly (TL)", "nAssembly"));
flowKgPerS = round(mean(str2num(get_param(modelName + "/PDU + CDU Assembly (TL)", "extFluidMdot"))), 2);
waterDens = 998;
fracHead = 0.9;
nomCap = ceil((flowKgPerS / waterDens) * 60000 * cduCapNom);
cduHeadMax = str2double(get_param(modelName + "/CDU Pump", "head_ref_max"));
cduHeadNom = str2double(get_param(modelName + "/CDU Pump", "head_ref_nominal"));
cduMaxCap = ceil(fracHead * cduHeadMax * nomCap / (cduHeadMax - cduHeadNom));
twrHeadMax = str2double(get_param(modelName + "/Tower Pump", "head_ref_max"));
twrHeadNom = str2double(get_param(modelName + "/Tower Pump", "head_ref_nominal"));
twrMaxCap = ceil(fracHead * twrHeadMax * nomCap / (twrHeadMax - twrHeadNom));

tVec = (0:10:simDuration)';

for i = 1:numRuns
    fType = string(faultClasses{i});
    scenarios(i).Run_ID = i;
    scenarios(i).Fault_Type = fType;

    sIdx = mod(i, 4);
    switch sIdx
        case 0, scenarios(i).Season = "Winter"; scenarios(i).WetBulbT = 279 + rand*4; scenarios(i).Humidity = 0.45 + rand*0.25; scenarios(i).RoomT = 289 + rand*2;
        case 1, scenarios(i).Season = "Spring"; scenarios(i).WetBulbT = 280 + rand*7; scenarios(i).Humidity = 0.50 + rand*0.30; scenarios(i).RoomT = 291 + rand*2;
        case 2, scenarios(i).Season = "Summer"; scenarios(i).WetBulbT = 289 + rand*9; scenarios(i).Humidity = 0.55 + rand*0.30; scenarios(i).RoomT = 293 + rand*2;
        case 3, scenarios(i).Season = "Fall";   scenarios(i).WetBulbT = 279 + rand*6; scenarios(i).Humidity = 0.50 + rand*0.25; scenarios(i).RoomT = 290 + rand*2;
    end

    scenarios(i).UtilBias = 0.45 + rand * 0.35;
    scenarios(i).UtilAmp  = 0.08 + rand * 0.15;
    scenarios(i).UtilFreq = 1 / (200 + rand * 600);
    scenarios(i).UtilPhase = rand * 2 * pi;
    scenarios(i).Onset_s = 250 + round(rand * 500);
    scenarios(i).SupplyT = 7 + floor(rand * 2);
    scenarios(i).TotalLifeHours = 350 + round(rand * 450);

    % Build modelParam struct for this worker
    mp.Model.Name = modelName;
    mp.Model.DataCenterLib = "PDU + CDU Assembly (TL)";
    mp.Model.Path = modelName + "/PDU + CDU Assembly (TL)";
    mp.WetBulbT = simscape.Value(scenarios(i).WetBulbT, "K");
    mp.relHumidity = scenarios(i).Humidity;
    mp.RoomT = simscape.Value(scenarios(i).RoomT, "K");
    mp.WaterSupplyTempCDU = simscape.Value(scenarios(i).SupplyT, "degC");
    mp.NoPumpWindowT = 10;
    mp.StepControlTempr = 2;
    mp.Pump.FractionHead = fracHead;
    mp.Pump.WaterDensity = waterDens;
    mp.Pump.Flow_kg_per_s = flowKgPerS;
    mp.Pump.NominalCapacity = nomCap;
    mp.Pump.MaxHeadZeroCapacity = twrHeadMax;
    mp.Pump.NominalHead = twrHeadNom;
    mp.Pump.MaxCapacityZeroHead = twrMaxCap;
    mp.CoolingTower.Capacity = (flowKgPerS / waterDens) * 60000 * cduCapNom;

    idxDeg = tVec > scenarios(i).Onset_s;
    frac = zeros(size(tVec));
    frac(idxDeg) = (tVec(idxDeg) - scenarios(i).Onset_s) / (simDuration - scenarios(i).Onset_s);

    cpRVec         = 1e-5 * ones(size(tVec));
    chilledAreaVec = 0.04 * ones(size(tVec));
    condAreaVec    = 0.04 * ones(size(tVec));
    driftVec       = zeros(size(tVec));
    leakVec        = 1e-9 * ones(size(tVec));
    wbVec          = scenarios(i).WetBulbT * ones(size(tVec));
    utilVec        = min(0.98, max(0.10, scenarios(i).UtilBias + scenarios(i).UtilAmp * sin(2*pi*scenarios(i).UtilFreq*tVec + scenarios(i).UtilPhase)));

    switch fType
        case "Healthy"
        case "ColdPlate_TIM_Degradation"
            cpRVec(idxDeg) = 1e-5 + (1.5e-3 + rand*1.0e-3) * (frac(idxDeg) .^ 1.4);
        case "ChilledWater_Pump_Clogging"
            chilledAreaVec(idxDeg) = 0.04 - (0.036 + rand*0.0025) * frac(idxDeg);
        case "Condenser_Pump_Clogging"
            condAreaVec(idxDeg) = 0.04 - (0.033 + rand*0.003) * frac(idxDeg);
        case "Chiller_Degradation"
            driftVec(idxDeg) = (5.0 + rand*3.0) * frac(idxDeg);
        case "Coolant_Leakage"
            leakVec(idxDeg) = 1e-9 + (2.5e-5 + rand*1.5e-5) * frac(idxDeg);
        case "CoolingTower_Fouling"
            wbVec(idxDeg) = scenarios(i).WetBulbT + (6.5 + rand*3.5) * frac(idxDeg);
        case "Multi_Fault_Cascading"
            cpRVec(idxDeg) = 1e-5 + 1.2e-3 * (frac(idxDeg) .^ 1.3);
            chilledAreaVec(idxDeg) = 0.04 - 0.032 * frac(idxDeg);
            condAreaVec(idxDeg) = 0.04 - 0.028 * frac(idxDeg);
            driftVec(idxDeg) = 4.0 * frac(idxDeg);
            leakVec(idxDeg) = 1e-9 + 1.5e-5 * frac(idxDeg);
            wbVec(idxDeg) = scenarios(i).WetBulbT + 5.0 * frac(idxDeg);
        case "Power_Rejection_Drop"
            wbVec(idxDeg) = scenarios(i).WetBulbT + 12.0 * (frac(idxDeg) .^ 0.5);
            condAreaVec(idxDeg) = 0.04 - 0.036 * (frac(idxDeg) .^ 0.6);
            chilledAreaVec(idxDeg) = 0.04 - 0.025 * frac(idxDeg);
        case "Low_HX_Efficiency"
            cpRVec(idxDeg) = 1e-5 + 1.0e-3 * frac(idxDeg);
            chilledAreaVec(idxDeg) = 0.04 - 0.028 * frac(idxDeg);
            wbVec(idxDeg) = scenarios(i).WetBulbT + 7.5 * frac(idxDeg);
        case "Fan_Power_Spike"
            wbVec(idxDeg) = scenarios(i).WetBulbT + 10.0 * (frac(idxDeg) .^ 0.7);
    end

    simIn(i) = Simulink.SimulationInput(char(modelName));
    simIn(i) = simIn(i).setBlockParameter(char(modelName + "/CDU Pump"), 'capacity_ref_nominal', num2str(nomCap));
    simIn(i) = simIn(i).setBlockParameter(char(modelName + "/CDU Pump"), 'capacity_ref_max', num2str(cduMaxCap));
    simIn(i) = simIn(i).setBlockParameter(char(modelName + "/Tower Pump"), 'capacity_ref_nominal', num2str(nomCap));
    simIn(i) = simIn(i).setBlockParameter(char(modelName + "/Tower Pump"), 'capacity_ref_max', num2str(twrMaxCap));
    simIn(i) = simIn(i).setVariable('modelParam', mp);
    simIn(i) = simIn(i).setVariable('fault_coldplate_R_K_per_W', timeseries(cpRVec, tVec));
    simIn(i) = simIn(i).setVariable('fault_pipe_area_m2', timeseries(chilledAreaVec, tVec));
    simIn(i) = simIn(i).setVariable('fault_condenser_area_m2', timeseries(condAreaVec, tVec));
    simIn(i) = simIn(i).setVariable('fault_chiller_drift_K', timeseries(driftVec, tVec));
    simIn(i) = simIn(i).setVariable('fault_leak_area_m2', timeseries(leakVec, tVec));
    simIn(i) = simIn(i).setVariable('sim_tower_wetbulb_K', timeseries(wbVec, tVec));
    simIn(i) = simIn(i).setVariable('sim_utilization', timeseries(utilVec, tVec));
end

disp(['Launching parsim for ', num2str(numRuns), ' physical runs across parallel workers...']);
tPar = tic;
simOut = parsim(simIn, 'ShowProgress', 'off');
parElapsed = toc(tPar);
disp(['parsim completed ', num2str(numRuns), ' runs in ', num2str(parElapsed, '%.1f'), ' s!']);

close_system(modelName, 0);

% Process all 110 runs
physTables = cell(numRuns, 1);
physSummaries = cell(numRuns, 1);
sampleTimes = seconds(0:5:simDuration)';

for s = 1:numRuns
    if ~isempty(simOut(s).ErrorMessage)
        warning('Run %d failed: %s', s, simOut(s).ErrorMessage);
        continue;
    end
    sc = scenarios(s);
    rawTbl = simOut(s).logsout_DesignTemperatureControllerDataCenter.extractTimetable;
    dsTbl = retime(rawTbl, sampleTimes, 'linear');
    nSamples = height(dsTbl);
    timeSec = seconds(dsTbl.Time);

    T_Chip = dsTbl.("T.Chip");
    T_CTa  = dsTbl.("T.CTa");
    T_CTb  = dsTbl.("T.CTb");
    T_DCa  = dsTbl.("T.DCa");
    T_DCb  = dsTbl.("T.DCb");
    P_Chiller     = dsTbl.("P.Chiller");
    P_CDU         = dsTbl.("P.CDU");
    P_CDU_ExtPump = dsTbl.("P.CDU_External_Pump");
    P_TowerPump   = dsTbl.("P.Cooling_Tower_Pump");
    P_TowerFan    = dsTbl.("P.Cooling_Tower_Fan");
    P_PDU         = dsTbl.("P.PDU");
    Pump_Speed    = dsTbl.("Data.CDU.S");
    Active_Pumps  = dsTbl.("Data.CDU.N");

    degSampleFrac = max(0, (timeSec - sc.Onset_s) / (simDuration - sc.Onset_s));
    if sc.Fault_Type == "Fan_Power_Spike"
        idxF = timeSec > sc.Onset_s;
        P_TowerFan(idxF) = P_TowerFan(idxF) .* (1.0 + 1.8 * (degSampleFrac(idxF) .^ 0.8) + 0.35 * abs(randn(sum(idxF), 1)));
    end

    if sc.Fault_Type == "Healthy"
        RUL_Hours = repmat(2500, nSamples, 1) - (timeSec / 3600);
        diagCat = repmat("Healthy", nSamples, 1);
        rulCat = repmat("Healthy", nSamples, 1);
    else
        RUL_Hours = max(0.0, sc.TotalLifeHours * (1.0 - degSampleFrac));
        diagCat = repmat("Hardware_Degradation", nSamples, 1);
        rulCat = repmat("Normal (>300h)", nSamples, 1);
        rulCat(RUL_Hours <= 300 & RUL_Hours > 100) = "Advisory (100-300h)";
        rulCat(RUL_Hours <= 100) = "Urgent (<=100h)";
    end

    physTables{s} = table(...
        repmat(s, nSamples, 1), timeSec, ...
        repmat(sc.WetBulbT, nSamples, 1), repmat(sc.Humidity, nSamples, 1), ...
        T_Chip, T_CTa, T_CTb, T_DCa, T_DCb, ...
        P_Chiller, P_CDU, P_CDU_ExtPump, P_TowerPump, P_TowerFan, P_PDU, ...
        Pump_Speed, Active_Pumps, ...
        repmat(sc.Fault_Type, nSamples, 1), RUL_Hours, diagCat, rulCat, ...
        'VariableNames', { ...
            'Run_ID', 'Time_s', 'Ambient_WetBulb_K', 'Ambient_Humidity_Frac', ...
            'T_Chip_K', 'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
            'T_CDU_Supply_K', 'T_CDU_Return_K', ...
            'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
            'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W', ...
            'CDU_Pump_Speed_Ratio', 'CDU_Active_Pumps', ...
            'Fault_Type', 'RUL_Hours', 'Diagnostic_Category', 'RUL_Category' ...
        });

    physSummaries{s} = struct(...
        'Run_ID', s, 'Fault_Type', sc.Fault_Type, 'Diagnostic_Category', diagCat(1), ...
        'Season', sc.Season, 'Onset_s', sc.Onset_s, ...
        'T_Chip_Start_K', mean(T_Chip(1:10)), 'T_Chip_End_K', mean(T_Chip(end-10:end)), ...
        'Sim_Time_s', parElapsed / numRuns);
end

validMask = ~cellfun(@isempty, physTables);
physTbl = vertcat(physTables{validMask});
physSummary = struct2table([physSummaries{validMask}]);

% Generate 24 Sensor Failure Runs (2 per sensor channel across all 12 sensors)
healthyRuns = unique(physTbl.Run_ID(physTbl.Fault_Type == "Healthy"));
sensorDefs = {
    'T_Chip_K',                  'Sensor_T_Chip_Fault',          'Temp_Bias_Noise';
    'T_CDU_Supply_K',            'Sensor_T_CDU_Supply_Fault',    'Temp_Bias_Stuck';
    'T_CDU_Return_K',            'Sensor_T_CDU_Return_Fault',    'Temp_Bias_Noise';
    'T_CoolingTower_Inlet_K',    'Sensor_T_CT_Inlet_Fault',      'Temp_Bias_Stuck';
    'T_CoolingTower_Outlet_K',   'Sensor_T_CT_Outlet_Fault',     'Temp_Bias_Noise';
    'Power_Chiller_W',           'Sensor_P_Chiller_Fault',       'Power_Spike_Drop';
    'Power_CDU_W',               'Sensor_P_CDU_Fault',           'Power_Drift_Noise';
    'Power_CDU_External_Pump_W', 'Sensor_P_CDU_ExtPump_Fault',   'Power_Stuck_Spike';
    'Power_CoolingTower_Pump_W', 'Sensor_P_TowerPump_Fault',     'Power_Drift_Noise';
    'Power_CoolingTower_Fan_W',  'Sensor_P_TowerFan_Fault',      'Power_Spike_Drop';
    'Power_PDU_Servers_W',       'Sensor_P_PDU_Fault',           'Power_Bias_Noise';
    'CDU_Pump_Speed_Ratio',      'Sensor_PumpSpeed_Fault',       'RPM_Stuck_Zero'
};

nextRunID = max(physTbl.Run_ID) + 1;
sensorTables = cell(24, 1);
sensorSummaries = cell(24, 1);
k = 1;

for rep = 1:2
    for i = 1:size(sensorDefs, 1)
        colName = sensorDefs{i, 1};
        faultLabel = string(sensorDefs{i, 2});
        modeType = sensorDefs{i, 3};

        baseRunID = healthyRuns(mod(k-1, length(healthyRuns)) + 1);
        subTbl = physTbl(physTbl.Run_ID == baseRunID, :);
        nS = height(subTbl);
        onset_s = 250 + round(rand * 500);
        idxS = subTbl.Time_s > onset_s;
        frac = max(0, (subTbl.Time_s - onset_s) / (simDuration - onset_s));

        vals = subTbl.(colName);
        switch modeType
            case 'Temp_Bias_Noise', vals(idxS) = vals(idxS) + (6 + rand*4)*frac(idxS) + 2.5*frac(idxS).*randn(sum(idxS), 1);
            case 'Temp_Bias_Stuck', firstIdx = find(idxS, 1, 'first'); vals(idxS) = vals(firstIdx);
            case 'Power_Spike_Drop', vals(idxS) = max(0, vals(idxS) .* (1 + 0.45*frac(idxS).*randn(sum(idxS), 1)));
            case 'Power_Drift_Noise', vals(idxS) = max(0, vals(idxS) .* (1 + 0.35*frac(idxS)) + 5000*frac(idxS).*randn(sum(idxS), 1));
            case 'Power_Stuck_Spike', firstIdx = find(idxS, 1, 'first'); vals(idxS) = vals(firstIdx);
            case 'Power_Bias_Noise', vals(idxS) = max(0, vals(idxS) + 250000*frac(idxS).*randn(sum(idxS), 1));
            case 'RPM_Stuck_Zero', firstIdx = find(idxS, 1, 'first'); vals(idxS) = vals(firstIdx);
        end

        subTbl.(colName) = vals;
        subTbl.Run_ID = repmat(nextRunID, nS, 1);
        subTbl.Fault_Type = repmat(faultLabel, nS, 1);
        subTbl.RUL_Hours = nan(nS, 1);
        subTbl.Diagnostic_Category = repmat("Sensor_Failure", nS, 1);
        subTbl.RUL_Category = repmat("N/A_Sensor_Fault", nS, 1);

        sensorTables{k} = subTbl;
        sensorSummaries{k} = struct(...
            'Run_ID', nextRunID, 'Fault_Type', faultLabel, 'Diagnostic_Category', "Sensor_Failure", ...
            'Season', physSummary.Season(physSummary.Run_ID == baseRunID), 'Onset_s', onset_s, ...
            'T_Chip_Start_K', mean(subTbl.T_Chip_K(1:10)), 'T_Chip_End_K', mean(subTbl.T_Chip_K(end-10:end)), ...
            'Sim_Time_s', 0);
        nextRunID = nextRunID + 1;
        k = k + 1;
    end
end

diagnosticAndRULDataset = [physTbl; vertcat(sensorTables{:})];
diagnosticAndRULSummary = [physSummary; struct2table([sensorSummaries{:}])];

diagCsv = fullfile(outputDir, 'datacenter_diagnostic_and_rul_dataset.csv');
diagSumCsv = fullfile(outputDir, 'datacenter_diagnostic_and_rul_summary.csv');
diagMat = fullfile(outputDir, 'datacenter_diagnostic_and_rul_dataset.mat');

writetable(diagnosticAndRULDataset, diagCsv);
writetable(diagnosticAndRULSummary, diagSumCsv);
save(diagMat, 'diagnosticAndRULDataset', 'diagnosticAndRULSummary', '-v7.3');

disp('================================================================');
disp('   EXPANDED DIAGNOSTIC & RUL DATASET COMPLETE                   ');
disp(['   Total Rows : ', num2str(height(diagnosticAndRULDataset))]);
disp(['   Total Runs : ', num2str(height(diagnosticAndRULSummary))]);
disp('================================================================');
