function run_production_batch(batchNum)
    % Runs 30 scenarios per batch to guarantee execution well within 3 minutes
    if nargin < 1
        batchNum = 1;
    end
    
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
    
    simDuration = 1200;
    set_param(modelName, 'StopTime', num2str(simDuration));
    
    % Total 120 scenarios definition
    rng(101);
    numRuns = 120;
    typeList = [ ...
        repmat({"Healthy"}, 25, 1); ...
        repmat({"Pump_Wear"}, 20, 1); ...
        repmat({"TIM_Degradation"}, 20, 1); ...
        repmat({"ChilledWater_Drift"}, 20, 1); ...
        repmat({"Multi_Fault_Coupled"}, 20, 1); ...
        repmat({"Run_To_Failure"}, 15, 1) ...
    ];
    
    scenarios = repmat(struct(), numRuns, 1);
    for i = 1:numRuns
        fType = typeList{i};
        scenarios(i).Run_ID = i;
        scenarios(i).Type = string(fType);
        
        seasonIdx = mod(i, 4);
        switch seasonIdx
            case 0
                scenarios(i).Season = "Winter";
                scenarios(i).WetBulbT = 270 + rand * 8;
                scenarios(i).Humidity = 0.40 + rand * 0.30;
                scenarios(i).RoomT = 289 + rand * 2;
            case 1
                scenarios(i).Season = "Spring";
                scenarios(i).WetBulbT = 279 + rand * 8;
                scenarios(i).Humidity = 0.45 + rand * 0.35;
                scenarios(i).RoomT = 291 + rand * 2;
            case 2
                scenarios(i).Season = "Summer";
                scenarios(i).WetBulbT = 289 + rand * 11;
                scenarios(i).Humidity = 0.50 + rand * 0.35;
                scenarios(i).RoomT = 293 + rand * 3;
            case 3
                scenarios(i).Season = "Fall";
                scenarios(i).WetBulbT = 278 + rand * 7;
                scenarios(i).Humidity = 0.50 + rand * 0.30;
                scenarios(i).RoomT = 290 + rand * 2;
        end
        
        workloadRegime = rand;
        if workloadRegime < 0.33
            scenarios(i).WorkloadBias = 0.40 + rand * 0.10;
            scenarios(i).WorkloadAmp = 0.15 + rand * 0.15;
        elseif workloadRegime < 0.66
            scenarios(i).WorkloadBias = 0.60 + rand * 0.10;
            scenarios(i).WorkloadAmp = 0.15 + rand * 0.10;
        else
            scenarios(i).WorkloadBias = 0.78 + rand * 0.08;
            scenarios(i).WorkloadAmp = 0.10 + rand * 0.08;
        end
        
        period = 200 + rand * 600;
        scenarios(i).WorkloadFreq = 1 / period;
        scenarios(i).WorkloadPhase = rand * 2 * pi;
        scenarios(i).SupplyT = 7 + floor(rand * 3);
        
        switch fType
            case "Healthy"
                scenarios(i).Severity = 0.0;
                scenarios(i).FaultCode = 0;
                scenarios(i).HealthIndex = 1.0;
                scenarios(i).RUL_Hours = 2500 + round(rand * 500);
            case "Pump_Wear"
                sev = 0.10 + rand * 0.42;
                scenarios(i).Severity = round(sev, 3);
                scenarios(i).FaultCode = 1;
                scenarios(i).HealthIndex = round(1.0 - sev, 3);
                scenarios(i).RUL_Hours = round((1.0 - sev) * 900);
            case "TIM_Degradation"
                sev = 0.15 + rand * 0.65;
                scenarios(i).Severity = round(sev, 3);
                scenarios(i).FaultCode = 2;
                scenarios(i).HealthIndex = round(1.0 - sev, 3);
                scenarios(i).RUL_Hours = round((1.0 - sev) * 750);
            case "ChilledWater_Drift"
                sev = 0.20 + rand * 0.70;
                scenarios(i).Severity = round(sev, 3);
                scenarios(i).SupplyT = scenarios(i).SupplyT + round(sev * 8);
                scenarios(i).FaultCode = 3;
                scenarios(i).HealthIndex = round(1.0 - sev, 3);
                scenarios(i).RUL_Hours = round((1.0 - sev) * 500);
            case "Multi_Fault_Coupled"
                sev = 0.20 + rand * 0.50;
                scenarios(i).Severity = round(sev, 3);
                scenarios(i).FaultCode = 4;
                scenarios(i).HealthIndex = round(1.0 - sev, 3);
                scenarios(i).RUL_Hours = round((1.0 - sev) * 400);
            case "Run_To_Failure"
                rStep = mod(i, 15) / 14;
                scenarios(i).Severity = round(rStep, 3);
                scenarios(i).FaultCode = 5;
                scenarios(i).HealthIndex = round(1.0 - rStep, 3);
                scenarios(i).RUL_Hours = round((1.0 - rStep) * 450);
        end
    end
    
    % Determine range for this batch (30 runs each)
    batchSize = 30;
    startIdx = (batchNum - 1) * batchSize + 1;
    endIdx = min(batchNum * batchSize, numRuns);
    
    disp(['=== Running Batch ', num2str(batchNum), ': Runs ', num2str(startIdx), ' to ', num2str(endIdx), ' ===']);
    
    batchTables = cell(endIdx - startIdx + 1, 1);
    batchSummaries = cell(endIdx - startIdx + 1, 1);
    
    k = 1;
    ticBatch = tic;
    for s = startIdx:endIdx
        sc = scenarios(s);
        tRun = tic;
        
        modelParam.Model.Name = modelName;
        modelParam.WetBulbT = simscape.Value(sc.WetBulbT, "K");
        modelParam.relHumidity = sc.Humidity;
        modelParam.RoomT = simscape.Value(sc.RoomT, "K");
        modelParam.WaterSupplyTempCDU = simscape.Value(sc.SupplyT, "degC");
        setPumpParameters;
        modelParam.NoPumpWindowT = 10;
        modelParam.StepControlTempr = 2;
        
        set_param(utilBlk, 'bias', num2str(sc.WorkloadBias));
        set_param(utilBlk, 'amplitude', num2str(sc.WorkloadAmp));
        set_param(utilBlk, 'frequency_SI', num2str(sc.WorkloadFreq));
        set_param(utilBlk, 'phase', num2str(sc.WorkloadPhase));
        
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
        
        sim(modelName);
        tElapsed = toc(tRun);
        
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
        
        DeltaT_CoolingTower = T_CTa - T_CTb;
        DeltaT_CDU = T_DCb - T_DCa;
        Thermal_Resistance_Chip_CDU = (T_Chip - T_DCa) ./ max(P_PDU, 1e5);
        Specific_Chiller_Ratio = P_Chiller ./ max(P_PDU, 1e5);
        Specific_CDU_Pumping_Ratio = P_CDU ./ max(P_PDU, 1e5);
        Total_Cooling_Power = P_Chiller + P_CDU + P_CDU_ExtPump + P_TowerPump + P_TowerFan;
        CDU_Heat_Transfer_Effectiveness = DeltaT_CDU ./ max((T_Chip - T_DCa), 0.1);
        
        batchTables{k} = table(...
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
            
        batchSummaries{k} = struct(...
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
            'Sim_Time_s', tElapsed ...
        );
        k = k + 1;
    end
    
    % Restore baseline
    set_param(cduBlk, 'pumpEff', orig_pumpEff);
    set_param(cduBlk, 'gpuHeatSinkR', orig_gpuR);
    set_param(cduBlk, 'cpuHeatSinkR', orig_cpuR);
    set_param(utilBlk, 'amplitude', orig_util_amp);
    set_param(utilBlk, 'bias', orig_util_bias);
    set_param(utilBlk, 'frequency_SI', orig_util_freq);
    set_param(utilBlk, 'phase', orig_util_phase);
    close_system(modelName, 0);
    
    batchDataset = vertcat(batchTables{:});
    batchSummary = struct2table([batchSummaries{:}]);
    batchFile = fullfile(outputDir, ['batch_', num2str(batchNum), '.mat']);
    save(batchFile, 'batchDataset', 'batchSummary', '-v7.3');
    
    disp(['Batch ', num2str(batchNum), ' completed in ', num2str(toc(ticBatch), '%.1f'), ' s. Saved to ', batchFile]);
end
