function run_comprehensive_batch(startIdx, endIdx)
% Runs a batch of comprehensive gradual-degradation runs on DesignTemperatureControlForDataCenter_TimeVariant
% Each run starts Healthy (0 - T_onset) and gradually degrades to Failure (T_onset - 1800s).

    outputDir = 'D:\Machine learning\DataCenter\Dataset';
    if ~exist(outputDir, 'dir'), mkdir(outputDir); end

    openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
    modelName = "DesignTemperatureControlForDataCenter_TimeVariant";
    load_system(modelName);

    simDuration = 1800; % 30 minutes per run
    set_param(modelName, 'StopTime', num2str(simDuration));

    % Define 57 comprehensive scenarios across 11 classes (10 physical faults + Healthy) & 4 seasons
    rng(2026);
    numRuns = 57;
    faultClasses = [
        repmat({"Healthy"}, 6, 1);
        repmat({"ColdPlate_TIM_Degradation"}, 6, 1);
        repmat({"ChilledWater_Pump_Clogging"}, 6, 1);
        repmat({"Condenser_Pump_Clogging"}, 5, 1);
        repmat({"Chiller_Degradation"}, 5, 1);
        repmat({"Coolant_Leakage"}, 5, 1);
        repmat({"CoolingTower_Fouling"}, 5, 1);
        repmat({"Multi_Fault_Cascading"}, 5, 1);
        repmat({"Power_Rejection_Drop"}, 5, 1);
        repmat({"Low_HX_Efficiency"}, 5, 1);
        repmat({"Fan_Power_Spike"}, 4, 1)
    ];

    scenarios = repmat(struct(), numRuns, 1);
    for i = 1:numRuns
        fType = faultClasses{i};
        scenarios(i).Run_ID = i;
        scenarios(i).Fault_Type = string(fType);

        % 4 Seasons
        sIdx = mod(i, 4);
        switch sIdx
            case 0, scenarios(i).Season = "Winter"; scenarios(i).WetBulbT = 279 + rand*4; scenarios(i).Humidity = 0.45 + rand*0.25; scenarios(i).RoomT = 289 + rand*2;
            case 1, scenarios(i).Season = "Spring"; scenarios(i).WetBulbT = 280 + rand*7; scenarios(i).Humidity = 0.50 + rand*0.30; scenarios(i).RoomT = 291 + rand*2;
            case 2, scenarios(i).Season = "Summer"; scenarios(i).WetBulbT = 289 + rand*9; scenarios(i).Humidity = 0.55 + rand*0.30; scenarios(i).RoomT = 293 + rand*2;
            case 3, scenarios(i).Season = "Fall";   scenarios(i).WetBulbT = 279 + rand*6; scenarios(i).Humidity = 0.50 + rand*0.25; scenarios(i).RoomT = 290 + rand*2;
        end

        % Dynamic IT Workload
        scenarios(i).UtilBias = 0.50 + rand * 0.28;
        scenarios(i).UtilAmp  = 0.08 + rand * 0.14;
        scenarios(i).UtilFreq = 1 / (250 + rand * 550);
        scenarios(i).UtilPhase = rand * 2 * pi;

        % Gradual fault onset between 300s and 700s
        scenarios(i).Onset_s = 300 + round(rand * 400);
        scenarios(i).SupplyT = 7 + floor(rand * 2);
        scenarios(i).SensorSubType = mod(i, 3); % 0: Bias Drift, 1: Stuck/Frozen, 2: Noise/Spikes
        scenarios(i).TotalLifeHours = 400 + round(rand * 400); % Total run-to-failure horizon
    end

    disp(['=== Running Comprehensive Batch: Runs ', num2str(startIdx), ' to ', num2str(endIdx), ' ===']);
    batchTables = cell(endIdx - startIdx + 1, 1);
    batchSummaries = cell(endIdx - startIdx + 1, 1);
    k = 1;
    tBatch = tic;

    for s = startIdx:endIdx
        sc = scenarios(s);
        tRun = tic;

        % Configure modelParam
        modelParam.Model.Name = modelName;
        modelParam.WetBulbT = simscape.Value(sc.WetBulbT, "K");
        modelParam.relHumidity = sc.Humidity;
        modelParam.RoomT = simscape.Value(sc.RoomT, "K");
        modelParam.WaterSupplyTempCDU = simscape.Value(sc.SupplyT, "degC");
        setPumpParameters;
        modelParam.NoPumpWindowT = 10;
        modelParam.StepControlTempr = 2;

        tVec = (0:10:simDuration)';
        idxDeg = tVec > sc.Onset_s;
        frac = zeros(size(tVec));
        frac(idxDeg) = (tVec(idxDeg) - sc.Onset_s) / (simDuration - sc.Onset_s);

        % Nominal healthy profiles
        cpRVec         = 1e-5 * ones(size(tVec));
        chilledAreaVec = 0.04 * ones(size(tVec));
        condAreaVec    = 0.04 * ones(size(tVec));
        driftVec       = zeros(size(tVec));
        leakVec        = 1e-9 * ones(size(tVec));
        wbVec          = sc.WetBulbT * ones(size(tVec));
        utilVec        = min(0.98, max(0.10, sc.UtilBias + sc.UtilAmp * sin(2*pi*sc.UtilFreq*tVec + sc.UtilPhase)));

        % Inject gradual physical degradation by fault class
        switch sc.Fault_Type
            case "Healthy"
                % No degradation
            case "ColdPlate_TIM_Degradation"
                cpRVec(idxDeg) = 1e-5 + 2.0e-3 * (frac(idxDeg) .^ 1.4);
            case "ChilledWater_Pump_Clogging"
                chilledAreaVec(idxDeg) = 0.04 - 0.038 * frac(idxDeg);
            case "Condenser_Pump_Clogging"
                condAreaVec(idxDeg) = 0.04 - 0.035 * frac(idxDeg);
            case "Chiller_Degradation"
                driftVec(idxDeg) = 6.5 * frac(idxDeg);
            case "Coolant_Leakage"
                leakVec(idxDeg) = 1e-9 + 3.5e-5 * frac(idxDeg);
            case "CoolingTower_Fouling"
                wbVec(idxDeg) = sc.WetBulbT + 8.5 * frac(idxDeg);
            case "Multi_Fault_Cascading"
                cpRVec(idxDeg) = 1e-5 + 1.2e-3 * (frac(idxDeg) .^ 1.3);
                chilledAreaVec(idxDeg) = 0.04 - 0.032 * frac(idxDeg);
                condAreaVec(idxDeg) = 0.04 - 0.028 * frac(idxDeg);
                driftVec(idxDeg) = 4.0 * frac(idxDeg);
                leakVec(idxDeg) = 1e-9 + 1.5e-5 * frac(idxDeg);
                wbVec(idxDeg) = sc.WetBulbT + 5.0 * frac(idxDeg);
            case "Power_Rejection_Drop"
                % Transient + progressive heat rejection drop:
                % HX/Tower air-side approach jumps (+12 K) & condenser/chilled flow drops
                wbVec(idxDeg) = sc.WetBulbT + 12.0 * (frac(idxDeg) .^ 0.5);
                condAreaVec(idxDeg) = 0.04 - 0.036 * (frac(idxDeg) .^ 0.6);
                chilledAreaVec(idxDeg) = 0.04 - 0.025 * frac(idxDeg);
            case "Low_HX_Efficiency"
                % Heat exchanger fouling across liquid-to-liquid / liquid-to-air interface:
                % Reduced heat transfer + elevated coolant side resistance & approach temp
                cpRVec(idxDeg) = 1e-5 + 1.0e-3 * frac(idxDeg);
                chilledAreaVec(idxDeg) = 0.04 - 0.028 * frac(idxDeg);
                wbVec(idxDeg) = sc.WetBulbT + 7.5 * frac(idxDeg);
            case "Fan_Power_Spike"
                % Fan motor / bearing drag & blade stall:
                % Tower approach rises (+10 K) while fan power spikes post-sim
                wbVec(idxDeg) = sc.WetBulbT + 10.0 * (frac(idxDeg) .^ 0.7);
        end

        % Push timeseries to base workspace for From Workspace blocks
        assignin('base', 'modelParam', modelParam);
        assignin('base', 'fault_coldplate_R_K_per_W', timeseries(cpRVec, tVec));
        assignin('base', 'fault_pipe_area_m2', timeseries(chilledAreaVec, tVec));
        assignin('base', 'fault_condenser_area_m2', timeseries(condAreaVec, tVec));
        assignin('base', 'fault_chiller_drift_K', timeseries(driftVec, tVec));
        assignin('base', 'fault_leak_area_m2', timeseries(leakVec, tVec));
        assignin('base', 'sim_tower_wetbulb_K', timeseries(wbVec, tVec));
        assignin('base', 'sim_utilization', timeseries(utilVec, tVec));

        % Run Simscape digital twin and capture output directly from simOut
        simOut = sim(modelName, 'ReturnWorkspaceOutputs', 'on');
        tElapsed = toc(tRun);

        % Extract & resample onto 5-second grid
        logsout = simOut.logsout_DesignTemperatureControllerDataCenter;
        rawTbl = logsout.extractTimetable;
        sampleTimes = seconds(0:5:simDuration)';
        dsTbl = retime(rawTbl, sampleTimes, 'linear');

        nSamples = height(dsTbl);
        timeSec = seconds(dsTbl.Time);

        T_Chip = dsTbl.("T.Chip");
        T_CTa  = dsTbl.("T.CTa");
        T_CTb  = dsTbl.("T.CTb");
        T_DCa  = dsTbl.("T.DCa");
        T_DCb  = dsTbl.("T.DCb");

        % Raw equipment telemetry only (no engineered features like PUE or thermal resistance)
        P_Chiller     = dsTbl.("P.Chiller");
        P_CDU         = dsTbl.("P.CDU");
        P_CDU_ExtPump = dsTbl.("P.CDU_External_Pump");
        P_TowerPump   = dsTbl.("P.Cooling_Tower_Pump");
        P_TowerFan    = dsTbl.("P.Cooling_Tower_Fan");
        P_PDU         = dsTbl.("P.PDU");
        Pump_Speed    = dsTbl.("Data.CDU.S");
        Active_Pumps  = dsTbl.("Data.CDU.N");

        % Inject Broader Multi-Sensor Faults across ALL system sensors if Fault_Type == "Sensor_Fault"
        degSampleFrac = max(0, (timeSec - sc.Onset_s) / (simDuration - sc.Onset_s));
        if sc.Fault_Type == "Sensor_Fault"
            idxS = timeSec > sc.Onset_s;
            if sc.SensorSubType == 0 % Multi-Sensor Bias Drift (Temp, Power, RPM)
                T_Chip(idxS)     = T_Chip(idxS) + 8.0 * degSampleFrac(idxS);
                T_CDU_Return_K_drift = 4.5 * degSampleFrac(idxS);
                T_DCb(idxS)      = T_DCb(idxS) + T_CDU_Return_K_drift;
                T_CTb(idxS)      = T_CTb(idxS) + 3.5 * degSampleFrac(idxS);
                P_CDU(idxS)      = P_CDU(idxS) .* (1.0 + 0.25 * degSampleFrac(idxS));
            elseif sc.SensorSubType == 1 % Multi-Sensor Frozen / Stuck-At Fault
                firstIdx = find(idxS, 1, 'first');
                if ~isempty(firstIdx)
                    T_Chip(idxS)     = T_Chip(firstIdx);
                    T_DCa(idxS)      = T_DCa(firstIdx);
                    T_DCb(idxS)      = T_DCb(firstIdx);
                    T_CTa(idxS)      = T_CTa(firstIdx);
                    T_CTb(idxS)      = T_CTb(firstIdx);
                    Pump_Speed(idxS) = Pump_Speed(firstIdx);
                    P_TowerFan(idxS) = P_TowerFan(firstIdx);
                end
            else % Multi-Sensor Intermittent Noise & Spikes
                T_Chip(idxS)     = T_Chip(idxS) + 4.0 * degSampleFrac(idxS) .* randn(sum(idxS), 1);
                T_DCa(idxS)      = T_DCa(idxS) + 2.5 * degSampleFrac(idxS) .* randn(sum(idxS), 1);
                T_CTb(idxS)      = T_CTb(idxS) + 3.0 * degSampleFrac(idxS) .* randn(sum(idxS), 1);
                P_CDU(idxS)      = max(0, P_CDU(idxS) + 15000 * degSampleFrac(idxS) .* randn(sum(idxS), 1));
                P_TowerFan(idxS) = max(0, P_TowerFan(idxS) + 8000 * degSampleFrac(idxS) .* randn(sum(idxS), 1));
            end
        end

        % Inject Fan Power Spike on Fan telemetry if Fault_Type == "Fan_Power_Spike"
        if sc.Fault_Type == "Fan_Power_Spike"
            idxF = timeSec > sc.Onset_s;
            P_TowerFan(idxF) = P_TowerFan(idxF) .* (1.0 + 1.8 * (degSampleFrac(idxF) .^ 0.8) + 0.35 * abs(randn(sum(idxF), 1)));
        end

        % Target output: RUL (Hours)
        if sc.Fault_Type == "Healthy"
            RUL_Hours = repmat(2500, nSamples, 1) - (timeSec / 3600);
        else
            RUL_Hours = max(0.0, sc.TotalLifeHours * (1.0 - degSampleFrac));
        end

        batchTables{k} = table(...
            repmat(s, nSamples, 1), timeSec, ...
            repmat(sc.WetBulbT, nSamples, 1), repmat(sc.Humidity, nSamples, 1), ...
            T_Chip, T_CTa, T_CTb, T_DCa, T_DCb, ...
            P_Chiller, P_CDU, P_CDU_ExtPump, P_TowerPump, P_TowerFan, P_PDU, ...
            Pump_Speed, Active_Pumps, ...
            repmat(sc.Fault_Type, nSamples, 1), RUL_Hours, ...
            'VariableNames', { ...
                'Run_ID', 'Time_s', ...
                'Ambient_WetBulb_K', 'Ambient_Humidity_Frac', ...
                'T_Chip_K', 'T_CoolingTower_Inlet_K', 'T_CoolingTower_Outlet_K', ...
                'T_CDU_Supply_K', 'T_CDU_Return_K', ...
                'Power_Chiller_W', 'Power_CDU_W', 'Power_CDU_External_Pump_W', ...
                'Power_CoolingTower_Pump_W', 'Power_CoolingTower_Fan_W', 'Power_PDU_Servers_W', ...
                'CDU_Pump_Speed_Ratio', 'CDU_Active_Pumps', ...
                'Fault_Type', 'RUL_Hours' ...
            });

        batchSummaries{k} = struct(...
            'Run_ID', s, 'Fault_Type', sc.Fault_Type, 'Season', sc.Season, ...
            'Onset_s', sc.Onset_s, 'T_Chip_Start_K', mean(T_Chip(1:10)), ...
            'T_Chip_End_K', mean(T_Chip(end-10:end)), ...
            'Sim_Time_s', tElapsed);

        fprintf('  Run %2d/%2d [%-26s | %s] -> T_Chip: %.1f -> %.1f K (%.1f s)\n', ...
            s, numRuns, sc.Fault_Type, sc.Season, mean(T_Chip(1:10)), mean(T_Chip(end-10:end)), tElapsed);
        k = k + 1;
    end

    close_system(modelName, 0);
    batchDataset = vertcat(batchTables{:});
    batchSummary = struct2table([batchSummaries{:}]);
    batchFile = fullfile(outputDir, sprintf('comp_batch_%d_%d.mat', startIdx, endIdx));
    save(batchFile, 'batchDataset', 'batchSummary', '-v7.3');
    disp(['Saved ', batchFile, ' in ', num2str(toc(tBatch), '%.1f'), ' s.']);
end
