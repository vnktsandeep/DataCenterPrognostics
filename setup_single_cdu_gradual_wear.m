%% Configure Single-CDU (nAssembly = 1) Time-Variant Digital Twin with Gradual Cold-Plate Degradation
openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
newModel = "DesignTemperatureControlForDataCenter_TimeVariant";
load_system(newModel);

pduBlk = newModel + "/PDU + CDU Assembly (TL)";

% 1. Target only ONE CDU (nAssembly = 1)
set_param(pduBlk, 'nAssembly', '1');

% 2. Break link ONLY in _TimeVariant model to splice Variable Thermal Resistance
set_param(pduBlk, 'LinkStatus', 'none');

% 3. Add Cold Plate R input to Top-Level "Time-Variant Fault Layer"
faultSub = newModel + "/Time-Variant Fault Layer";
add_block('simulink/Sources/From Workspace', faultSub + "/ColdPlate_R_Profile", ...
    'VariableName', 'fault_coldplate_R_K_per_W', 'Position', [40, 250, 160, 280]);
add_block('simulink/Signal Routing/Goto', faultSub + "/Goto_ColdPlateR", ...
    'GotoTag', 'fault_coldplate_R', 'TagVisibility', 'global', 'Position', [240, 255, 340, 275]);
add_line(faultSub, 'ColdPlate_R_Profile/1', 'Goto_ColdPlateR/1');

% 4. Inside PDU + CDU Assembly (TL), splice Variable Thermal Resistance between PDU Racks (RConn4) and CDU (TL)
load_system('datacenter_lib');
load_system('nesl_utility');

vtrBlk = pduBlk + "/ColdPlate_Variable_R";
add_block('datacenter_lib/Variable Thermal Resistance', vtrBlk, 'Position', [350, 260, 410, 310]);

fromCP = pduBlk + "/From_ColdPlateR";
add_block('simulink/Signal Routing/From', fromCP, 'GotoTag', 'fault_coldplate_R', 'Position', [180, 310, 260, 330]);

spsCP = pduBlk + "/SPS_ColdPlateR";
add_block('nesl_utility/Simulink-PS Converter', spsCP, 'Position', [290, 305, 320, 335], 'Unit', 'K/W');
add_line(pduBlk, 'From_ColdPlateR/1', 'SPS_ColdPlateR/1');

phVTR = get_param(vtrBlk, 'PortHandles');
phSPS_CP = get_param(spsCP, 'PortHandles');
add_line(pduBlk, phSPS_CP.RConn(1), phVTR.LConn(2));

% Rewire PDU Racks RConn4 <-> ColdPlate_Variable_R <-> CDU (TL)
racksBlk = pduBlk + "/PDU Racks";
phRacks = get_param(racksBlk, 'PortHandles');
lineCP = get_param(phRacks.RConn(4), 'Line');
dstCP = get_param(lineCP, 'DstPortHandle');
% Find the port on CDU (TL)
delete_line(lineCP);

add_line(pduBlk, phRacks.RConn(4), phVTR.LConn(1));
for k = 1:length(dstCP)
    try
        add_line(pduBlk, phVTR.RConn(1), dstCP(k));
    catch
    end
end

close_system('datacenter_lib', 0);
close_system('nesl_utility', 0);
save_system(newModel);
disp('Successfully configured Single-CDU (nAssembly=1) with Time-Variant Cold Plate Degradation!');

% 5. Verify Single-CDU Continuous Gradual Cold-Plate Degradation
modelParam.Model.Name = newModel;
modelParam.WetBulbT = simscape.Value(285, "K");
modelParam.relHumidity = 0.6;
modelParam.RoomT = simscape.Value(291, "K");
modelParam.WaterSupplyTempCDU = simscape.Value(7, "degC");
setPumpParameters;
modelParam.NoPumpWindowT = 10;
modelParam.StepControlTempr = 2;

tVec = (0:10:1800)';
areaVec = 0.04 * ones(size(tVec)); % Healthy pipe
driftVec = zeros(size(tVec));      % Healthy chiller setpoint
utilVec = 0.65 + 0.15 * sin(2*pi*tVec/600); % Dynamic workload

% Gradual cold-plate / TIM degradation starting at t = 600s (0.0001 -> 0.003 K/W)
cpRVec = 1e-4 * ones(size(tVec));
idxDeg = tVec > 600;
frac = (tVec(idxDeg) - 600) / 1200;
cpRVec(idxDeg) = 1e-4 + 2.9e-3 * (frac .^ 1.5); % Nonlinear gradual wear

fault_pipe_area_m2 = timeseries(areaVec, tVec);
fault_chiller_drift_K = timeseries(driftVec, tVec);
fault_coldplate_R_K_per_W = timeseries(cpRVec, tVec);
sim_utilization = timeseries(utilVec, tVec);

set_param(newModel, 'StopTime', '1800');
disp('Running Single-CDU Gradual Cold-Plate Degradation Verification (1800 s)...');
tic;
sim(newModel);
elapsed = toc;
disp(['Single-CDU Simulation completed in ', num2str(elapsed, '%.2f'), ' s!']);

resTbl = logsout_DesignTemperatureControllerDataCenter.extractTimetable;
tSec = seconds(resTbl.Time);
idxHealthy = tSec >= 300 & tSec <= 600;
idxMidDeg  = tSec >= 1000 & tSec <= 1200;
idxLateDeg = tSec >= 1500 & tSec <= 1800;

fprintf('Single-CDU Healthy (300-600s)    : T.Chip = %.2f K | P.PDU = %.0f W | P.CDU = %.0f W\n', ...
    mean(resTbl.("T.Chip")(idxHealthy)), mean(resTbl.("P.PDU")(idxHealthy)), mean(resTbl.("P.CDU")(idxHealthy)));
fprintf('Single-CDU Mid Wear (1000-1200s) : T.Chip = %.2f K | P.PDU = %.0f W | P.CDU = %.0f W\n', ...
    mean(resTbl.("T.Chip")(idxMidDeg)), mean(resTbl.("P.PDU")(idxMidDeg)), mean(resTbl.("P.CDU")(idxMidDeg)));
fprintf('Single-CDU Severe (1500-1800s)   : T.Chip = %.2f K | P.PDU = %.0f W | P.CDU = %.0f W\n', ...
    mean(resTbl.("T.Chip")(idxLateDeg)), mean(resTbl.("P.PDU")(idxLateDeg)), mean(resTbl.("P.CDU")(idxLateDeg)));

close_system(newModel, 0);
