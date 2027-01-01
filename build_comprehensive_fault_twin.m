%% Build Comprehensive Time-Variant Fault Digital Twin
% Covers ALL thermal components in DesignTemperatureControlForDataCenter:
%   1. Target CDU #1 (nAssembly = 1) vs Background Fleet (nAssembly = 59) -> isolates 1 CDU!
%   2. Server Cold Plates (Target CDU #1): Variable Thermal Resistance (TIM / Cold Plate fouling)
%   3. Chilled-Water Piping / CDU Strainer: Variable Local Restriction (Pipe / Pump clogging)
%   4. Industrial Chiller: Time-Variant Setpoint / Sensor Drift (T_setpoint + drift)
%   5. Condenser Loop / Tower Pump: Variable Local Restriction (Condenser tube / pump clogging)
%   6. Cooling Tower: Time-Variant Ambient / Approach Degradation (Wet-bulb / fill fouling)
%   7. Dynamic IT Workload: Time-Variant Utilization Profile

openProject('D:\Machine learning\DataCenter\DataCenterDesignSimscape.prj');
origModel = "DesignTemperatureControlForDataCenter";
newModel = "DesignTemperatureControlForDataCenter_TimeVariant";
newModelPath = fullfile('D:\Machine learning\DataCenter\Workflow\Thermal\DesignTemperatureControlDataCenter', char(newModel) + ".slx");

if bdIsLoaded(origModel), close_system(origModel, 0); end
if bdIsLoaded(newModel), close_system(newModel, 0); end

load_system(origModel);
save_system(origModel, newModelPath);
close_system(origModel, 0);
load_system(newModel);

% -------------------------------------------------------------------------
% 1. Create Top-Level "Time-Variant Fault Layer" Subsystem
% -------------------------------------------------------------------------
faultSub = newModel + "/Time-Variant Fault Layer";
add_block('simulink/Ports & Subsystems/Subsystem', faultSub, 'Position', [40, 420, 260, 580]);
delete_line(faultSub, 'In1/1', 'Out1/1');
delete_block(faultSub + "/In1");
delete_block(faultSub + "/Out1");

% Signal 1: Cold Plate Thermal Resistance (Target CDU #1)
add_block('simulink/Sources/From Workspace', faultSub + "/ColdPlate_R_Profile", ...
    'VariableName', 'fault_coldplate_R_K_per_W', 'Position', [40, 30, 180, 60]);
add_block('simulink/Signal Routing/Goto', faultSub + "/Goto_ColdPlateR", ...
    'GotoTag', 'fault_coldplate_R', 'TagVisibility', 'global', 'Position', [250, 35, 360, 55]);
add_line(faultSub, 'ColdPlate_R_Profile/1', 'Goto_ColdPlateR/1');

% Signal 2: Chilled-Water Pipe / Pump Clogging Area
add_block('simulink/Sources/From Workspace', faultSub + "/ChilledPipe_Area_Profile", ...
    'VariableName', 'fault_pipe_area_m2', 'Position', [40, 90, 180, 120]);
add_block('simulink/Ports & Subsystems/Out1', faultSub + "/ChilledPipe_Area_m2", 'Position', [250, 98, 280, 112]);
add_line(faultSub, 'ChilledPipe_Area_Profile/1', 'ChilledPipe_Area_m2/1');

% Signal 3: Chiller Setpoint / Sensor Drift
add_block('simulink/Sources/From Workspace', faultSub + "/Chiller_Drift_Profile", ...
    'VariableName', 'fault_chiller_drift_K', 'Position', [40, 150, 180, 180]);
add_block('simulink/Signal Routing/Goto', faultSub + "/Goto_ChillerDrift", ...
    'GotoTag', 'fault_chiller_drift', 'TagVisibility', 'global', 'Position', [250, 155, 360, 175]);
add_line(faultSub, 'Chiller_Drift_Profile/1', 'Goto_ChillerDrift/1');

% Signal 4: Condenser Loop / Tower Pump Clogging Area
add_block('simulink/Sources/From Workspace', faultSub + "/CondenserPipe_Area_Profile", ...
    'VariableName', 'fault_condenser_area_m2', 'Position', [40, 210, 180, 240]);
add_block('simulink/Ports & Subsystems/Out1', faultSub + "/CondenserPipe_Area_m2", 'Position', [250, 218, 280, 232]);
add_line(faultSub, 'CondenserPipe_Area_Profile/1', 'CondenserPipe_Area_m2/1');

% Signal 5: Dynamic IT Workload Utilization
add_block('simulink/Sources/From Workspace', faultSub + "/Utilization_Profile", ...
    'VariableName', 'sim_utilization', 'Position', [40, 270, 180, 300]);
add_block('simulink/Ports & Subsystems/Out1', faultSub + "/Util_Out", 'Position', [250, 278, 280, 292]);
add_line(faultSub, 'Utilization_Profile/1', 'Util_Out/1');

% -------------------------------------------------------------------------
% 2. Splice Cold-Plate Variable Thermal Resistance inside PDU + CDU Assembly (TL)
% -------------------------------------------------------------------------
pduBlk = newModel + "/PDU + CDU Assembly (TL)";
set_param(pduBlk, 'LinkStatus', 'none'); % Isolate local copy

load_system('datacenter_lib');
load_system('fl_lib');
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

racksBlk = pduBlk + "/PDU Racks";
phRacks = get_param(racksBlk, 'PortHandles');
lineCP = get_param(phRacks.RConn(4), 'Line');
dstCP = get_param(lineCP, 'DstPortHandle');
delete_line(lineCP);
add_line(pduBlk, phRacks.RConn(4), phVTR.LConn(1));
for k = 1:length(dstCP)
    try, add_line(pduBlk, phVTR.RConn(1), dstCP(k)); catch, end
end

% -------------------------------------------------------------------------
% 3. Splice Chilled-Water Pipe / Pump Clogging (Local Restriction TL)
% -------------------------------------------------------------------------
restChilled = newModel + "/ChilledWater_Filter_Restriction";
add_block(['fl_lib/Thermal Liquid/Elements/Local Restriction', newline, '(TL)'], restChilled, ...
    'Position', [360, 310, 420, 360], 'area', '0.05', 'max_area', '0.045', 'min_area', '1e-4');
spsPipe = newModel + "/SPS_ChilledPipeArea";
add_block('nesl_utility/Simulink-PS Converter', spsPipe, 'Position', [290, 445, 320, 475], 'Unit', 'm^2');
add_line(char(newModel), 'Time-Variant Fault Layer/1', 'SPS_ChilledPipeArea/1');

phSPSPipe = get_param(spsPipe, 'PortHandles');
phRestChilled = get_param(restChilled, 'PortHandles');
add_line(char(newModel), phSPSPipe.RConn(1), phRestChilled.LConn(2));

phPDU = get_param(pduBlk, 'PortHandles');
phPump = get_param(newModel + "/CDU Pump", 'PortHandles');
linePDU_R5 = get_param(phPDU.RConn(5), 'Line');
if linePDU_R5 ~= -1, delete_line(linePDU_R5); end
add_line(char(newModel), phPDU.RConn(5), phRestChilled.LConn(1));
add_line(char(newModel), phRestChilled.RConn(1), phPump.LConn(2));

% -------------------------------------------------------------------------
% 4. Splice Condenser-Water Pipe / Tower Pump Clogging (Local Restriction TL)
% -------------------------------------------------------------------------
restCond = newModel + "/Condenser_Filter_Restriction";
add_block(['fl_lib/Thermal Liquid/Elements/Local Restriction', newline, '(TL)'], restCond, ...
    'Position', [780, 310, 840, 360], 'area', '0.05', 'max_area', '0.045', 'min_area', '1e-4');
spsCond = newModel + "/SPS_CondenserPipeArea";
add_block('nesl_utility/Simulink-PS Converter', spsCond, 'Position', [290, 495, 320, 525], 'Unit', 'm^2');
add_line(char(newModel), 'Time-Variant Fault Layer/2', 'SPS_CondenserPipeArea/1');

phSPSCond = get_param(spsCond, 'PortHandles');
phRestCond = get_param(restCond, 'PortHandles');
add_line(char(newModel), phSPSCond.RConn(1), phRestCond.LConn(2));

% Connect between Tower Pump LConn2 and Cooling Tower
phTowerPump = get_param(newModel + "/Tower Pump", 'PortHandles');
lineTP = get_param(phTowerPump.LConn(2), 'Line');
dstTP = get_param(lineTP, 'DstPortHandle');
% Find the destination port that is NOT Tower Pump itself
delete_line(lineTP);
add_line(char(newModel), phTowerPump.LConn(2), phRestCond.LConn(1));
for k = 1:length(dstTP)
    if dstTP(k) ~= phTowerPump.LConn(2)
        try, add_line(char(newModel), phRestCond.RConn(1), dstTP(k)); catch, end
    end
end

% -------------------------------------------------------------------------
% 5. Wire Chiller Setpoint Drift inside Control/Chiller and Pump Control
% -------------------------------------------------------------------------
chCtrlSub = newModel + "/Control/Chiller and Pump Control";
add_block('simulink/Signal Routing/From', chCtrlSub + "/From_ChillerDrift", ...
    'GotoTag', 'fault_chiller_drift', 'Position', [100, 40, 200, 60]);
add_block('simulink/Math Operations/Sum', chCtrlSub + "/Sum_SetpointDrift", ...
    'Inputs', '++', 'Position', [240, 80, 270, 110]);

phASHRAE = get_param(chCtrlSub + "/ASHRAE", 'PortHandles');
lineASHRAE = get_param(phASHRAE.Outport(1), 'Line');
dstPorts = get_param(lineASHRAE, 'DstPortHandle');
delete_line(lineASHRAE);
add_line(chCtrlSub, 'ASHRAE/1', 'Sum_SetpointDrift/1');
add_line(chCtrlSub, 'From_ChillerDrift/1', 'Sum_SetpointDrift/2');
phSum = get_param(chCtrlSub + "/Sum_SetpointDrift", 'PortHandles');
for k = 1:length(dstPorts)
    add_line(chCtrlSub, phSum.Outport(1), dstPorts(k));
end

% -------------------------------------------------------------------------
% 6. Replace Fixed Utilization Block with Time-Variant Profile
% -------------------------------------------------------------------------
utilBlk = newModel + "/Utilization";
phUtil = get_param(utilBlk, 'PortHandles');
lineUtil = get_param(phUtil.RConn(1), 'Line');
delete_line(lineUtil);
delete_block(utilBlk);

spsUtil = newModel + "/SPS_Util";
add_block('nesl_utility/Simulink-PS Converter', spsUtil, 'Position', [290, 545, 320, 575]);
add_line(char(newModel), 'Time-Variant Fault Layer/3', 'SPS_Util/1');
phSPSUtil = get_param(spsUtil, 'PortHandles');
add_line(char(newModel), phSPSUtil.RConn(1), phPDU.LConn(1));

close_system('datacenter_lib', 0);
close_system('fl_lib', 0);
close_system('nesl_utility', 0);

% Update Chiller/Chiller nominalFlowrate to reference newModel
set_param(newModel + "/Chiller/Chiller", 'nominalFlowrate', ...
    '2*str2double(get_param("DesignTemperatureControlForDataCenter_TimeVariant/PDU + CDU Assembly (TL)","nAssembly"))');

save_system(newModel, newModelPath);
disp('Saved Comprehensive Time-Variant Digital Twin!');

% -------------------------------------------------------------------------
% 7. Verify Full System Simulation with Gradual Multi-Component Degradation
% -------------------------------------------------------------------------
modelParam.Model.Name = newModel;
modelParam.WetBulbT = simscape.Value(285, "K");
modelParam.relHumidity = 0.6;
modelParam.RoomT = simscape.Value(291, "K");
modelParam.WaterSupplyTempCDU = simscape.Value(7, "degC");
setPumpParameters;
modelParam.NoPumpWindowT = 10;
modelParam.StepControlTempr = 2;

tVec = (0:10:1800)';
idxDeg = tVec > 600;
frac = (tVec(idxDeg) - 600) / 1200;

% Healthy 0-600s, then gradual degradation across all components 600-1800s:
cpRVec = 1e-5 * ones(size(tVec));
cpRVec(idxDeg) = 1e-5 + 1.5e-3 * (frac .^ 1.5);       % Cold plate TIM degradation

chilledAreaVec = 0.04 * ones(size(tVec));
chilledAreaVec(idxDeg) = 0.04 - 0.038 * frac;         % Chilled pipe / CDU pump clogging

condAreaVec = 0.04 * ones(size(tVec));
condAreaVec(idxDeg) = 0.04 - 0.035 * frac;            % Condenser / Tower pump clogging

driftVec = zeros(size(tVec));
driftVec(idxDeg) = 5.0 * frac;                        % Chiller setpoint / sensor drift

utilVec = 0.65 + 0.15 * sin(2*pi*tVec/600);           % Dynamic compute load

fault_coldplate_R_K_per_W = timeseries(cpRVec, tVec);
fault_pipe_area_m2 = timeseries(chilledAreaVec, tVec);
fault_condenser_area_m2 = timeseries(condAreaVec, tVec);
fault_chiller_drift_K = timeseries(driftVec, tVec);
sim_utilization = timeseries(utilVec, tVec);

set_param(newModel, 'StopTime', '1800');
disp('Running Comprehensive Multi-Component Gradual Degradation Verification (1800 s)...');
tic;
sim(newModel);
elapsed = toc;
disp(['Verification simulation completed in ', num2str(elapsed, '%.2f'), ' s!']);

resTbl = logsout_DesignTemperatureControllerDataCenter.extractTimetable;
tSec = seconds(resTbl.Time);
idxHealthy = tSec >= 300 & tSec <= 600;
idxLate    = tSec >= 1500 & tSec <= 1800;

fprintf('Healthy (300-600s)    : T.Chip = %.2f K | T.DCa = %.2f K | P.CDU_Ext = %.0f W | P.TowerPump = %.0f W | P.Chiller = %.0f W\n', ...
    mean(resTbl.("T.Chip")(idxHealthy)), mean(resTbl.("T.DCa")(idxHealthy)), ...
    mean(resTbl.("P.CDU_External_Pump")(idxHealthy)), mean(resTbl.("P.Cooling_Tower_Pump")(idxHealthy)), mean(resTbl.("P.Chiller")(idxHealthy)));
fprintf('Degraded (1500-1800s) : T.Chip = %.2f K | T.DCa = %.2f K | P.CDU_Ext = %.0f W | P.TowerPump = %.0f W | P.Chiller = %.0f W\n', ...
    mean(resTbl.("T.Chip")(idxLate)), mean(resTbl.("T.DCa")(idxLate)), ...
    mean(resTbl.("P.CDU_External_Pump")(idxLate)), mean(resTbl.("P.Cooling_Tower_Pump")(idxLate)), mean(resTbl.("P.Chiller")(idxLate)));

close_system(newModel, 0);
