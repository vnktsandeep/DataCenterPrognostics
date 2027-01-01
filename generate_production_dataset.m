%% Production-Ready Data Center Thermal PdM Dataset Generator
% Avoids all previous limitations:
%   1. Dynamic IT workloads (variable bias, amplitude, frequency, and phase)
%   2. 4-season ambient weather conditions (Winter, Spring, Summer Heatwave, Fall)
%   3. Expanded fault taxonomy (Healthy, Pump Wear, TIM Degradation, Chilled Water Drift, Multi-Fault Coupled, Run-to-Failure)
%   4. High sample count (~28,000+ samples across 120 unique physical runs)
%   5. 5-second time resolution with rich engineered condition indicators

clear; clc;
disp('================================================================');
disp('   PRODUCTION DATASET GENERATION - DATA CENTER DIGITAL TWIN    ');
disp('================================================================');

outputDir = 'D:\Machine learning\DataCenter\Dataset';
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
modelName = "DesignTemperatureControlForDataCenter";
open_system(modelName);

cduBlk = modelName + "/PDU + CDU Assembly (TL)";
utilBlk = modelName + "/Utilization";

orig_pumpEff = get_param(cduBlk, 'pumpEff');
orig_gpuR = get_param(cduBlk, 'gpuHeatSinkR');
orig_cpuR = get_param(cduBlk, 'cpuHeatSinkR');
orig_util_amp = get_param(utilBlk, 'amplitude');
orig_util_bias = get_param(utilBlk, 'bias');
orig_util_freq = get_param(utilBlk, 'frequency_SI');
orig_util_phase = get_param(utilBlk, 'phase');

simDuration = 1200; % 20 minutes per scenario
set_param(modelName, 'StopTime', num2str(simDuration));

% -------------------------------------------------------------------------
% Build 120 Diverse Scenarios
% -------------------------------------------------------------------------
rng(101); % Deterministic reproducibility

numRuns = 120;
scenarios = repmat(struct(), numRuns, 1);

% Fault type distribution:
% 0: Healthy (25 runs)
% 1: Pump_Wear (20 runs)
% 2: TIM_Degradation (20 runs)
% 3: ChilledWater_Drift (20 runs)
% 4: Multi_Fault_Coupled (20 runs)
% 5: Run_To_Failure (15 runs)

typeList = [ ...
    repmat({"Healthy"}, 25, 1); ...
    repmat({"Pump_Wear"}, 20, 1); ...
    repmat({"TIM_Degradation"}, 20, 1); ...
    repmat({"ChilledWater_Drift"}, 20, 1); ...
    repmat({"Multi_Fault_Coupled"}, 20, 1); ...
    repmat({"Run_To_Failure"}, 15, 1) ...
];

for i = 1:numRuns
    fType = typeList{i};
    scenarios(i).Run_ID = i;
    scenarios(i).Type = string(fType);
    
    % Seasonal weather assignment
    seasonIdx = mod(i, 4);
    switch seasonIdx
        case 0 % Winter
            scenarios(i).Season = "Winter";
            scenarios(i).WetBulbT = 270 + rand * 8; % -3C to 5C
            scenarios(i).Humidity = 0.40 + rand * 0.30;
            scenarios(i).RoomT = 289 + rand * 2;
        case 1 % Spring
            scenarios(i).Season = "Spring";
            scenarios(i).WetBulbT = 279 + rand * 8; % 6C to 14C
            scenarios(i).Humidity = 0.45 + rand * 0.35;
            scenarios(i).RoomT = 291 + rand * 2;
        case 2 % Summer / Heatwave
            scenarios(i).Season = "Summer";
            scenarios(i).WetBulbT = 289 + rand * 11; % 16C to 27C
            scenarios(i).Humidity = 0.50 + rand * 0.35;
            scenarios(i).RoomT = 293 + rand * 3;
        case 3 % Fall
            scenarios(i).Season = "Fall";
            scenarios(i).WetBulbT = 278 + rand * 7; % 5C to 12C
            scenarios(i).Humidity = 0.50 + rand * 0.30;
            scenarios(i).RoomT = 290 + rand * 2;
    end
    
    % Dynamic IT Workload parameters
    % Varying between light batch workloads and heavy compute clusters
    workloadRegime = rand;
    if workloadRegime < 0.33
        % Light/bursty workload
        scenarios(i).WorkloadBias = 0.40 + rand * 0.10;
        scenarios(i).WorkloadAmp = 0.15 + rand * 0.15;
    elseif workloadRegime < 0.66
        % Medium / steady enterprise workload
        scenarios(i).WorkloadBias = 0.60 + rand * 0.10;
        scenarios(i).WorkloadAmp = 0.15 + rand * 0.10;
    else
        % Heavy AI / deep learning training cluster
        scenarios(i).WorkloadBias = 0.78 + rand * 0.08;
        scenarios(i).WorkloadAmp = 0.10 + rand * 0.08;
    end
    
    % Workload frequency: rapid bursts vs longer job cycles
    period = 200 + rand * 600; % 200s to 800s period
    scenarios(i).WorkloadFreq = 1 / period;
    scenarios(i).WorkloadPhase = rand * 2 * pi;
    
    % Base Chilled water setpoint (nominal 7C - 9C)
    scenarios(i).SupplyT = 7 + floor(rand * 3);
    
    % Fault Severity and Parameters
    switch fType
        case "Healthy"
            scenarios(i).Severity = 0.0;
            scenarios(i).FaultCode = 0;
            scenarios(i).HealthIndex = 1.0;
            scenarios(i).RUL_Hours = 2500 + round(rand * 500);
            
        case "Pump_Wear"
            sev = 0.10 + rand * 0.42; % 10% to 52% wear
            scenarios(i).Severity = round(sev, 3);
            scenarios(i).FaultCode = 1;
            scenarios(i).HealthIndex = round(1.0 - sev, 3);
            scenarios(i).RUL_Hours = round((1.0 - sev) * 900);
            
        case "TIM_Degradation"
            sev = 0.15 + rand * 0.65; % 15% to 80% degradation
            scenarios(i).Severity = round(sev, 3);
            scenarios(i).FaultCode = 2;
            scenarios(i).HealthIndex = round(1.0 - sev, 3);
            scenarios(i).RUL_Hours = round((1.0 - sev) * 750);
            
        case "ChilledWater_Drift"
            sev = 0.20 + rand * 0.70; % Drift supply temp up to +7 degC higher
            scenarios(i).Severity = round(sev, 3);
            scenarios(i).SupplyT = scenarios(i).SupplyT + round(sev * 8);
            scenarios(i).FaultCode = 3;
            scenarios(i).HealthIndex = round(1.0 - sev, 3);
            scenarios(i).RUL_Hours = round((1.0 - sev) * 500);
            
        case "Multi_Fault_Coupled"
            % Simultaneous pump wear AND TIM degradation
            sev = 0.20 + rand * 0.50;
            scenarios(i).Severity = round(sev, 3);
            scenarios(i).FaultCode = 4;
            scenarios(i).HealthIndex = round(1.0 - sev, 3);
            scenarios(i).RUL_Hours = round((1.0 - sev) * 400);
            
        case "Run_To_Failure"
            % Progressive run-to-failure tracking
            rStep = mod(i, 15) / 14; % 0.0 to 1.0 progression
            scenarios(i).Severity = round(rStep, 3);
            scenarios(i).FaultCode = 5;
            scenarios(i).HealthIndex = round(1.0 - rStep, 3);
            scenarios(i).RUL_Hours = round((1.0 - rStep) * 450);
    end
end

disp(['Generated ', num2str(numRuns), ' multi-season, dynamic-workload scenarios.']);

% -------------------------------------------------------------------------
% Execute Simulations & Harvest Telemetry
% -------------------------------------------------------------------------
allRunTables = cell(numRuns, 1);
summaryRecords = cell(numRuns, 1);

totalStartTime = tic;

for s = 1:numRuns
    sc = scenarios(s);
    tRunStart = tic;
    
    % 1. Set ambient weather & control parameters
    modelParam.Model.Name = modelName;
    modelParam.WetBulbT = simscape.Value(sc.WetBulbT, "K");
    modelParam.relHumidity = sc.Humidity;
    modelParam.RoomT = simscape.Value(sc.RoomT, "K");
    modelParam.WaterSupplyTempCDU = simscape.Value(sc.SupplyT, "degC");
    setPumpParameters;
    modelParam.NoPumpWindowT = 10;
    modelParam.StepControlTempr = 2;
    
    % 2. Set dynamic workload signal
    set_param(utilBlk, 'bias', num2str(sc.WorkloadBias));
    set_param(utilBlk, 'amplitude', num2str(sc.WorkloadAmp));
    set_param(utilBlk, 'frequency_SI', num2str(sc.WorkloadFreq));
    set_param(utilBlk, 'phase', num2str(sc.WorkloadPhase));
    
    % 3. Inject fault physics
    switch sc.Type
        case "Healthy"
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            
        case "Pump_Wear"
            scaleFactor = max(0.2, 1.0 - sc.Severity);
            set_param(cduBlk, 'pumpEff', [num2str(scaleFactor), ' * (', orig_pumpEff, ')']);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            
        case "TIM_Degradation"
            rScale = 1.0 + 5.0 * sc.Severity;
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', num2str(1e-3 * rScale));
            set_param(cduBlk, 'cpuHeatSinkR', num2str(1e-3 * rScale));
            
        case "ChilledWater_Drift"
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            
        case "Multi_Fault_Coupled"
            scaleFactor = max(0.3, 1.0 - 0.7 * sc.Severity);
            rScale = 1.0 + 4.0 * sc.Severity;
            set_param(cduBlk, 'pumpEff', [num2str(scaleFactor), ' * (', orig_pumpEff, ')']);
            set_param(cduBlk, 'gpuHeatSinkR', num2str(1e-3 * rScale));
            set_param(cduBlk, 'cpuHeatSinkR', num2str(1e-3 * rScale));
            
        case "Run_To_Failure"
            scaleFactor = max(0.2, 1.0 - 0.6 * sc.Severity);
            rScale = 1.0 + 4.5 * sc.Severity;
            set_param(cduBlk, 'pumpEff', [num2str(scaleFactor), ' * (', orig_pumpEff, ')']);
            set_param(cduBlk, 'gpuHeatSinkR', num2str(1e-3 * rScale));
            set_param(cduBlk, 'cpuHeatSinkR', num2str(1e-3 * rScale));
    end
    
    % 4. Simulate
    sim(modelName);
    tRunElapsed = toc(tRunStart);
    
    % 5. Harvest & Retime signals at 5-second sampling
    rawTbl = logsout_DesignTemperatureControllerDataCenter.extractTimetable;
    sampleTimes = seconds(0:5:simDuration)';
    dsTbl = retime(rawTbl, sampleTimes, 'linear');
    
    nSamples = height(dsTbl);
    timeSec = seconds(dsTbl.Time);
    
    T_Chip = dsTbl.("T.Chip");
    T_CTa = dsTbl.("T.CTa");
    T_CTb = dsTbl.("T.CTb");
    T_DCa = dsTbl.("T.DCa");
    T_DCb = dsTbl.("T.DCb");
    
    P_Chiller = dsTbl.("P.Chiller");
    P_CDU = dsTbl.("P.CDU");
    P_CDU_ExtPump = dsTbl.("P.CDU_External_Pump");
    P_TowerPump = dsTbl.("P.Cooling_Tower_Pump");
    P_TowerFan = dsTbl.("P.Cooling_Tower_Fan");
    P_PDU = dsTbl.("P.PDU");
    PUE = dsTbl.PUE;
    
    Pump_Speed = dsTbl.("Data.CDU.S");
    Active_Pumps = dsTbl.("Data.CDU.N");
    
    % Condition indicators
    DeltaT_CoolingTower = T_CTa - T_CTb;
    DeltaT_CDU = T_DCb - T_DCa;
    Thermal_Resistance_Chip_CDU = (T_Chip - T_DCa) ./ max(P_PDU, 1e5);
    Specific_Chiller_Ratio = P_Chiller ./ max(P_PDU, 1e5);
    Specific_CDU_Pumping_Ratio = P_CDU ./ max(P_PDU, 1e5);
    Total_Cooling_Power = P_Chiller + P_CDU + P_CDU_ExtPump + P_TowerPump + P_TowerFan;
    CDU_Heat_Transfer_Effectiveness = DeltaT_CDU ./ max((T_Chip - T_DCa), 0.1);
    
    % Construct run table
    runTbl = table(...
        repmat(s, nSamples, 1), ...
        timeSec, ...
        repmat(sc.Type, nSamples, 1), ...
        repmat(sc.FaultCode, nSamples, 1), ...
        repmat(sc.Severity, nSamples, 1), ...
        repmat(sc.HealthIndex, nSamples, 1), ...
        repmat(sc.RUL_Hours, nSamples, 1), ...
        repmat(sc.Season, nSamples, 1), ...
        repmat(sc.WetBulbT, nSamples, 1), ...
        repmat(sc.Humidity, nSamples, 1), ...
        repmat(sc.RoomT, nSamples, 1), ...
        repmat(sc.SupplyT, nSamples, 1), ...
        repmat(sc.WorkloadBias, nSamples, 1), ...
        repmat(sc.WorkloadAmp, nSamples, 1), ...
        repmat(sc.WorkloadFreq, nSamples, 1), ...
        T_Chip, ...
        T_CTa, ...
        T_CTb, ...
        T_DCa, ...
        T_DCb, ...
        DeltaT_CoolingTower, ...
        DeltaT_CDU, ...
        Thermal_Resistance_Chip_CDU, ...
        CDU_Heat_Transfer_Effectiveness, ...
        P_Chiller, ...
        P_CDU, ...
        P_CDU_ExtPump, ...
        P_TowerPump, ...
        P_TowerFan, ...
        P_PDU, ...
        Total_Cooling_Power, ...
        PUE, ...
        Pump_Speed, ...
        Active_Pumps, ...
        Specific_Chiller_Ratio, ...
        Specific_CDU_Pumping_Ratio, ...
        'VariableNames', { ...
            'Run_ID', 'Time_s', 'Fault_Type', 'Fault_Code', 'Severity', ...
            'Health_Index', 'RUL_Hours', 'Season', 'Ambient_WetBulb_K', ...
            'Ambient_Humidity_Frac', 'Room_Temperature_K', 'CDU_WaterSupply_Setpoint_C', ...
            'Workload_Mean_Bias', 'Workload_Amplitude', 'Workload_Frequency_Hz', ...
            'T_Chip_K', 'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
            'T_CDU_Supply_K', 'T_CDU_Return_K', 'DeltaT_CoolingTower_K', 'DeltaT_CDU_K', ...
            'Thermal_Resistance_K_per_W', 'CDU_Heat_Transfer_Effectiveness', ...
            'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
            'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W', ...
            'Total_Cooling_Power_W', 'PUE', 'CDU_Pump_Speed_Ratio', 'CDU_Active_Pumps', ...
            'Specific_Chiller_Power_Ratio', 'Specific_CDU_Pumping_Ratio' ...
        });
        
    allRunTables{s} = runTbl;
    
    summaryRecords{s} = struct(...
        'Run_ID', s, ...
        'Fault_Type', string(sc.Type), ...
        'Fault_Code', sc.FaultCode, ...
        'Severity', sc.Severity, ...
        'Health_Index', sc.HealthIndex, ...
        'RUL_Hours', sc.RUL_Hours, ...
        'Season', string(sc.Season), ...
        'Ambient_WetBulb_K', sc.WetBulbT, ...
        'Workload_Mean_Bias', sc.WorkloadBias, ...
        'T_Chip_Mean_K', mean(T_Chip), ...
        'T_Chip_Max_K', max(T_Chip), ...
        'Power_CDU_Mean_W', mean(P_CDU), ...
        'Power_Chiller_Mean_W', mean(P_Chiller), ...
        'PUE_Mean', mean(PUE), ...
        'Sim_Time_s', tRunElapsed ...
    );
    
    if mod(s, 10) == 0 || s == numRuns
        avgRunTime = toc(totalStartTime) / s;
        remainingMin = (avgRunTime * (numRuns - s)) / 60;
        fprintf('Completed %3d/%3d runs (%5.1f%%) | Est. remaining: %4.1f min | Last run: %4.2f s\n', ...
            s, numRuns, (s/numRuns)*100, remainingMin, tRunElapsed);
    end
end

% Restore clean baseline parameters
set_param(cduBlk, 'pumpEff', orig_pumpEff);
set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
set_param(utilBlk, 'amplitude', orig_util_amp);
set_param(utilBlk, 'bias', orig_util_bias);
set_param(utilBlk, 'frequency_SI', orig_util_freq);
set_param(utilBlk, 'phase', orig_util_phase);
close_system(modelName, 0);

% Merge and export
masterProductionDataset = vertcat(allRunTables{:});
productionSummaryTable = struct2table([summaryRecords{:}]);

csvFile = fullfile(outputDir, 'datacenter_thermal_production_dataset.csv');
summaryCsv = fullfile(outputDir, 'datacenter_production_summary.csv');
matFile = fullfile(outputDir, 'datacenter_thermal_production_dataset.mat');

disp('Writing production dataset files to disk...');
writetable(masterProductionDataset, csvFile);
writetable(productionSummaryTable, summaryCsv);
save(matFile, 'masterProductionDataset', 'productionSummaryTable', 'scenarios', '-v7.3');

totalTimeMin = toc(totalStartTime) / 60;
disp('================================================================');
disp('   PRODUCTION DATASET GENERATION COMPLETE                       ');
disp(['   Total execution time : ', num2str(totalTimeMin, '%.2f'), ' minutes']);
disp(['   Total samples        : ', num2str(height(masterProductionDataset))]);
disp(['   Total physical runs  : ', num2str(numRuns)]);
disp(['   Features per sample  : ', num2str(width(masterProductionDataset))]);
disp(['   Master CSV File      : ', csvFile]);
disp(['   Summary CSV File     : ', summaryCsv]);
disp(['   MAT File (-v7.3)     : ', matFile]);
disp('================================================================');
