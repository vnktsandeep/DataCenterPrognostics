%% Script to generate Data Center Thermal Predictive Maintenance Dataset
% Uses Simscape Digital Twin: DesignTemperatureControlForDataCenter
clear; clc;
disp('================================================================');
disp('   DATA CENTER THERMAL DIGITAL TWIN - DATASET GENERATION        ');
disp('================================================================');

outputDir = 'D:\Machine learning\DataCenter\Dataset';
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

% Open project and load model
openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
modelName = "DesignTemperatureControlForDataCenter";
open_system(modelName);

% Ensure clean state
cduBlk = modelName + "/PDU + CDU Assembly (TL)";
orig_pumpEff = get_param(cduBlk, 'pumpEff');
orig_gpuR = get_param(cduBlk, 'gpuHeatSinkR');
orig_cpuR = get_param(cduBlk, 'cpuHeatSinkR');

% Define Simulation scenarios
% Each scenario represents an operating condition (ambient weather, server load, fault state)
simDuration = 1200; % 1200 seconds (20 minutes) per run
set_param(modelName, 'StopTime', num2str(simDuration));

scenarios = [
    % Healthy baseline scenarios under varying weather & setpoints
    struct('Type', "Healthy", 'Severity', 0.0, 'WetBulbT', 280, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Healthy", 'Severity', 0.0, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Healthy", 'Severity', 0.0, 'WetBulbT', 290, 'SupplyT', 7, 'RoomT', 293);
    struct('Type', "Healthy", 'Severity', 0.0, 'WetBulbT', 293, 'SupplyT', 8, 'RoomT', 295);
    struct('Type', "Healthy", 'Severity', 0.0, 'WetBulbT', 282, 'SupplyT', 9, 'RoomT', 291);

    % CDU Pump Hydraulic Degradation (Impeller wear / internal leakage)
    struct('Type', "Pump_Wear", 'Severity', 0.15, 'WetBulbT', 282, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Pump_Wear", 'Severity', 0.25, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Pump_Wear", 'Severity', 0.35, 'WetBulbT', 288, 'SupplyT', 7, 'RoomT', 292);
    struct('Type', "Pump_Wear", 'Severity', 0.45, 'WetBulbT', 292, 'SupplyT', 7, 'RoomT', 294);

    % Thermal Interface Material (TIM) / Cold Plate Microchannel Degradation
    struct('Type', "TIM_Degradation", 'Severity', 0.20, 'WetBulbT', 282, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "TIM_Degradation", 'Severity', 0.35, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "TIM_Degradation", 'Severity', 0.50, 'WetBulbT', 288, 'SupplyT', 7, 'RoomT', 292);
    struct('Type', "TIM_Degradation", 'Severity', 0.70, 'WetBulbT', 292, 'SupplyT', 8, 'RoomT', 294);

    % Chilled Water Supply Temperature Drift (Sensor drift / Chiller subcooling issue)
    struct('Type', "ChilledWater_Drift", 'Severity', 0.25, 'WetBulbT', 283, 'SupplyT', 10, 'RoomT', 291);
    struct('Type', "ChilledWater_Drift", 'Severity', 0.45, 'WetBulbT', 286, 'SupplyT', 12, 'RoomT', 292);
    struct('Type', "ChilledWater_Drift", 'Severity', 0.65, 'WetBulbT', 290, 'SupplyT', 14, 'RoomT', 293);
    struct('Type', "ChilledWater_Drift", 'Severity', 0.85, 'WetBulbT', 293, 'SupplyT', 16, 'RoomT', 295);

    % Run-to-Failure Progressive Degradation Profile
    struct('Type', "Run_To_Failure", 'Severity', 0.10, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Run_To_Failure", 'Severity', 0.30, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Run_To_Failure", 'Severity', 0.55, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Run_To_Failure", 'Severity', 0.80, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
    struct('Type', "Run_To_Failure", 'Severity', 1.00, 'WetBulbT', 285, 'SupplyT', 7, 'RoomT', 291);
];

numScenarios = length(scenarios);
disp(['Total planned simulation runs: ', num2str(numScenarios)]);

allRunTables = cell(numScenarios, 1);
summaryRecords = [];

ticTotal = tic;

for s = 1:numScenarios
    sc = scenarios(s);
    fprintf('Run %2d/%2d: Type = %-18s | Severity = %.2f | WetBulb = %3d K | SupplyT = %2d C ... ', ...
        s, numScenarios, sc.Type, sc.Severity, sc.WetBulbT, sc.SupplyT);
    
    % 1. Set ambient & operating parameters
    modelParam.Model.Name = modelName;
    modelParam.WetBulbT = simscape.Value(sc.WetBulbT, "K");
    modelParam.relHumidity = 0.6;
    modelParam.RoomT = simscape.Value(sc.RoomT, "K");
    modelParam.WaterSupplyTempCDU = simscape.Value(sc.SupplyT, "degC");
    setPumpParameters;
    modelParam.NoPumpWindowT = 10;
    modelParam.StepControlTempr = 2;
    
    % 2. Inject fault degradation
    switch sc.Type
        case "Healthy"
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            faultCode = 0;
            healthIndex = 1.0;
            rulHours = 2000; % nominal long life
            
        case "Pump_Wear"
            % Scale down internal pump efficiency
            scaleFactor = max(0.2, 1.0 - sc.Severity);
            set_param(cduBlk, 'pumpEff', [num2str(scaleFactor), ' * (', orig_pumpEff, ')']);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            faultCode = 1;
            healthIndex = max(0.0, 1.0 - sc.Severity);
            rulHours = max(0, round((1.0 - sc.Severity) * 800));
            
        case "TIM_Degradation"
            % Increase thermal resistance between die and cold plate
            rScale = 1.0 + 5.0 * sc.Severity;
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', num2str(1e-3 * rScale));
            set_param(cduBlk, 'cpuHeatSinkR', num2str(1e-3 * rScale));
            faultCode = 2;
            healthIndex = max(0.0, 1.0 - sc.Severity);
            rulHours = max(0, round((1.0 - sc.Severity) * 600));
            
        case "ChilledWater_Drift"
            % Supply temperature has drifted due to sensor/chiller issue
            set_param(cduBlk, 'pumpEff', orig_pumpEff);
            set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
            set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
            faultCode = 3;
            healthIndex = max(0.0, 1.0 - sc.Severity);
            rulHours = max(0, round((1.0 - sc.Severity) * 400));
            
        case "Run_To_Failure"
            % Combined wear: pump efficiency degradation + TIM resistance
            scaleFactor = max(0.2, 1.0 - 0.5 * sc.Severity);
            rScale = 1.0 + 4.0 * sc.Severity;
            set_param(cduBlk, 'pumpEff', [num2str(scaleFactor), ' * (', orig_pumpEff, ')']);
            set_param(cduBlk, 'gpuHeatSinkR', num2str(1e-3 * rScale));
            set_param(cduBlk, 'cpuHeatSinkR', num2str(1e-3 * rScale));
            faultCode = 4;
            healthIndex = max(0.0, 1.0 - sc.Severity);
            rulHours = max(0, round((1.0 - sc.Severity) * 350));
    end
    
    % 3. Run simulation
    tSimStart = tic;
    sim(modelName);
    tSimRun = toc(tSimStart);
    
    % 4. Extract time series
    rawTbl = logsout_DesignTemperatureControllerDataCenter.extractTimetable;
    
    % Downsample to 10-second intervals for clean ML tabular storage
    sampleTimes = seconds(0:10:simDuration)';
    dsTbl = retime(rawTbl, sampleTimes, 'linear');
    
    % 5. Engineer PdM Condition Indicators & Features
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
    
    % Engineered health indicators:
    DeltaT_CoolingTower = T_CTa - T_CTb;
    DeltaT_CDU = T_DCb - T_DCa;
    Thermal_Resistance_Chip_CDU = (T_Chip - T_DCa) ./ max(P_PDU, 1e5);
    Specific_Chiller_Ratio = P_Chiller ./ max(P_PDU, 1e5);
    Specific_CDU_Pumping_Ratio = P_CDU ./ max(P_PDU, 1e5);
    Total_Cooling_Power = P_Chiller + P_CDU + P_CDU_ExtPump + P_TowerPump + P_TowerFan;
    
    % Construct run table
    runTbl = table(...
        repmat(s, nSamples, 1), ...
        timeSec, ...
        repmat(sc.Type, nSamples, 1), ...
        repmat(faultCode, nSamples, 1), ...
        repmat(sc.Severity, nSamples, 1), ...
        repmat(healthIndex, nSamples, 1), ...
        repmat(rulHours, nSamples, 1), ...
        repmat(sc.WetBulbT, nSamples, 1), ...
        repmat(sc.SupplyT, nSamples, 1), ...
        T_Chip, ...
        T_CTa, ...
        T_CTb, ...
        T_DCa, ...
        T_DCb, ...
        DeltaT_CoolingTower, ...
        DeltaT_CDU, ...
        Thermal_Resistance_Chip_CDU, ...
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
            'Health_Index', 'RUL_Hours', 'Ambient_WetBulb_K', 'CDU_WaterSupply_Setpoint_C', ...
            'T_Chip_K', 'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
            'T_CDU_Supply_K', 'T_CDU_Return_K', 'DeltaT_CoolingTower_K', 'DeltaT_CDU_K', ...
            'Thermal_Resistance_K_per_W', 'Power_Chiller_W', 'Power_CDU_W', ...
            'Power_CDU_External_Pump_W', 'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', ...
            'Power_PDU_Servers_W', 'Total_Cooling_Power_W', 'PUE', ...
            'CDU_Pump_Speed_Ratio', 'CDU_Active_Pumps', 'Specific_Chiller_Power_Ratio', ...
            'Specific_CDU_Pumping_Ratio' ...
        });
        
    allRunTables{s} = runTbl;
    
    % Save summary record
    summaryRecords = [summaryRecords; struct(...
        'Run_ID', s, ...
        'Fault_Type', string(sc.Type), ...
        'Fault_Code', faultCode, ...
        'Severity', sc.Severity, ...
        'Health_Index', healthIndex, ...
        'RUL_Hours', rulHours, ...
        'T_Chip_Mean_K', mean(T_Chip), ...
        'T_Chip_Max_K', max(T_Chip), ...
        'Power_CDU_Mean_W', mean(P_CDU), ...
        'Power_Chiller_Mean_W', mean(P_Chiller), ...
        'PUE_Mean', mean(PUE), ...
        'Simulation_Time_s', tSimRun ...
    )];

    fprintf('Done in %4.2f s | T_Chip = %5.1f K | PUE = %5.3f\n', ...
        tSimRun, mean(T_Chip), mean(PUE));
end

% Restore clean baseline parameters in model
set_param(cduBlk, 'pumpEff', orig_pumpEff);
set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
close_system(modelName, 0);

% Combine all runs into single master dataset
masterDataset = vertcat(allRunTables{:});
summaryTable = struct2table(summaryRecords);

% Save to MAT and CSV
csvFilePath = fullfile(outputDir, 'datacenter_thermal_pdm_dataset.csv');
summaryCsvPath = fullfile(outputDir, 'datacenter_pdm_summary.csv');
matFilePath = fullfile(outputDir, 'datacenter_thermal_pdm_dataset.mat');

disp('Saving datasets...');
writetable(masterDataset, csvFilePath);
writetable(summaryTable, summaryCsvPath);
save(matFilePath, 'masterDataset', 'summaryTable', 'scenarios');

totalElapsed = toc(ticTotal);
disp('================================================================');
disp('   DATASET GENERATION COMPLETED SUCCESSFULLY                    ');
disp(['   Total execution time: ', num2str(totalElapsed, '%.1f'), ' s']);
disp(['   Total time-series samples: ', num2str(height(masterDataset))]);
disp(['   Number of simulated runs: ', num2str(numScenarios)]);
disp(['   Master CSV: ', csvFilePath]);
disp(['   Summary CSV: ', summaryCsvPath]);
disp(['   MAT file: ', matFilePath]);
disp('================================================================');

% Display summary table preview
disp('Summary Table Preview:');
disp(summaryTable(:, {'Run_ID', 'Fault_Type', 'Severity', 'T_Chip_Mean_K', 'Power_CDU_Mean_W', 'PUE_Mean'}));
