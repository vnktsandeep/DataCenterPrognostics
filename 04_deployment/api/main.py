"""
Data Center Prognostics - Production Inference & ISA-18.2 Alerting API
Adheres to ISO 8000 (Data Quality), ISO 13374 (Condition Indicators),
ISO/IEC 23053 (MLOps), ASHRAE TC 9.9, and ISA-18.2 (Alarm Management).

Designed for zero-infra PaaS hosting on Railway and webhook integration with n8n.
"""

from collections import defaultdict, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Deque, Dict, Optional

from fastapi import FastAPI
import httpx
from pydantic import BaseModel, Field


app = FastAPI(
    title="Data Center Prognostics API",
    version="1.0.0",
    description=(
        "Real-time telemetry validation (ISO 8000), thermodynamic feature "
        "extraction (ISO 13374), and ISA-18.2 debounced alerting for liquid-cooled "
        "data center digital twins."
    ),
)

N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "").strip()
DEBOUNCE_WINDOW_N = int(os.getenv("ISA182_DEBOUNCE_N", "3"))

ARTIFACTS_PATH = Path(__file__).resolve().parent / "model_artifacts.json"
MODEL_ARTIFACTS = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8")) if ARTIFACTS_PATH.exists() else {}

# Per-Run_ID rolling state for stuck-sensor detection and ISA-18.2 debouncing
_sensor_history: Dict[str, Deque[dict]] = defaultdict(lambda: deque(maxlen=5))
_alert_streak: Dict[str, Dict[str, int]] = defaultdict(lambda: {"count": 0, "last_state": "NORMAL"})


class TelemetryPacket(BaseModel):
    Run_ID: str = Field(..., example="Run_117")
    Time_s: float = Field(..., ge=0, example=900.0)
    T_Ambient_K: float = Field(..., example=298.15)
    T_Chip_K: float = Field(..., example=314.5)
    T_CDU_Supply_K: float = Field(..., example=295.2)
    T_CDU_Return_K: float = Field(..., example=304.8)
    T_CoolingTower_Inlet_K: float = Field(..., example=301.0)
    T_CoolingTower_Outlet_K: float = Field(..., example=296.5)
    Power_IT_W: float = Field(..., example=4200000.0)
    Power_Chiller_W: float = Field(..., example=410000.0)
    Power_CDU_Pump_W: float = Field(..., example=55000.0)
    Power_External_Pump_W: float = Field(..., example=48000.0)
    Power_Tower_Fan_W: float = Field(..., example=62000.0)
    Power_Total_Cooling_W: float = Field(..., example=575000.0)
    Cooling_Valve_Frac: float = Field(..., ge=0.0, le=1.0, example=0.72)


class PredictionResponse(BaseModel):
    run_id: str
    time_s: float
    timestamp_utc: str
    quality_flag: str
    quality_reason: str
    diagnostic_category: str
    estimated_rul_hours: Optional[float]
    alert_level: str
    alert_dispatched: bool
    debounce_count: int
    engineered_features: Dict[str, float]
    model_mode: str
    latency_ms: float


def validate_iso8000(packet: TelemetryPacket) -> tuple[str, str]:
    """ISO 8000 physical validity, ASHRAE TC 9.9 bounds, and stuck-sensor checks."""
    temps = [
        packet.T_Ambient_K,
        packet.T_Chip_K,
        packet.T_CDU_Supply_K,
        packet.T_CDU_Return_K,
        packet.T_CoolingTower_Inlet_K,
        packet.T_CoolingTower_Outlet_K,
    ]
    if any(t <= 273.15 or t > 420.0 for t in temps):
        return "BAD_SENSOR_FAULT", "Temperature out of physical bounds (273.15 K - 420 K)"

    powers = [
        packet.Power_IT_W,
        packet.Power_Chiller_W,
        packet.Power_CDU_Pump_W,
        packet.Power_External_Pump_W,
        packet.Power_Tower_Fan_W,
        packet.Power_Total_Cooling_W,
    ]
    if any(p < 0.0 for p in powers):
        return "BAD_SENSOR_FAULT", "Negative power reading detected"

    history = _sensor_history[packet.Run_ID]
    history.append(
        {
            "T_Chip_K": packet.T_Chip_K,
            "T_CDU_Supply_K": packet.T_CDU_Supply_K,
            "Power_Total_Cooling_W": packet.Power_Total_Cooling_W,
        }
    )
    if len(history) == history.maxlen:
        chip_vals = {round(item["T_Chip_K"], 6) for item in history}
        cdu_vals = {round(item["T_CDU_Supply_K"], 6) for item in history}
        if len(chip_vals) == 1 or len(cdu_vals) == 1:
            return "BAD_SENSOR_FAULT", "Frozen/stuck sensor detected (zero rolling variance)"

    return "GOOD", "ISO 8000 checks passed"


def compute_features(packet: TelemetryPacket) -> Dict[str, float]:
    """ISO 13374 thermodynamic and fluidic condition indicators."""
    power_it = max(packet.Power_IT_W, 1.0)
    pue = (packet.Power_IT_W + packet.Power_Total_Cooling_W) / power_it
    delta_t_cdu = packet.T_CDU_Return_K - packet.T_CDU_Supply_K
    delta_t_tower = packet.T_CoolingTower_Inlet_K - packet.T_CoolingTower_Outlet_K
    thermal_resistance = (packet.T_Chip_K - packet.T_CDU_Supply_K) / power_it
    denom_hx = max(packet.T_CDU_Return_K - packet.T_CoolingTower_Outlet_K, 0.1)
    hx_effectiveness = max(0.0, min(1.0, delta_t_cdu / denom_hx))

    # Normalized composite health index (1.0 = nominal, 0.0 = severe thermal/cooling stress)
    chip_excess = max(0.0, (packet.T_Chip_K - 315.0) / 35.0)
    pue_excess = max(0.0, (pue - 1.18) / 0.35)
    health_index = max(0.0, min(1.0, 1.0 - 0.6 * chip_excess - 0.4 * pue_excess))

    return {
        "PUE": round(pue, 4),
        "DeltaT_CDU_K": round(delta_t_cdu, 4),
        "DeltaT_CoolingTower_K": round(delta_t_tower, 4),
        "Thermal_Resistance_K_per_W": round(thermal_resistance, 8),
        "HX_Effectiveness": round(hx_effectiveness, 4),
        "Health_Index": round(health_index, 4),
    }


def apply_isa182_debounce(run_id: str, raw_alert: str) -> tuple[str, bool, int]:
    """Require N consecutive anomalous windows before dispatching an alert."""
    state = _alert_streak[run_id]
    if raw_alert == "NORMAL":
        state["count"] = 0
        state["last_state"] = "NORMAL"
        return "NORMAL", False, 0

    if raw_alert == state["last_state"]:
        state["count"] += 1
    else:
        state["count"] = 1
        state["last_state"] = raw_alert

    dispatched = state["count"] >= DEBOUNCE_WINDOW_N
    return (raw_alert if dispatched else "NORMAL"), dispatched, state["count"]


async def forward_to_n8n(payload: dict) -> None:
    """Forward actionable alerts to n8n webhook when configured."""
    if not N8N_WEBHOOK_URL:
        return
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(N8N_WEBHOOK_URL, json=payload)
    except httpx.HTTPError:
        # Never block telemetry inference if downstream alerting webhook is unreachable
        pass


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "ok",
        "service": "datacenter-prognostics-api",
        "model_version": MODEL_ARTIFACTS.get("model_version", "unloaded"),
        "trained_at_utc": MODEL_ARTIFACTS.get("trained_at_utc", "unknown"),
        "standards": ["ISO-8000", "ISO-13374", "ASHRAE-TC-9.9", "ISA-18.2"],
        "n8n_webhook_configured": bool(N8N_WEBHOOK_URL),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(packet: TelemetryPacket) -> PredictionResponse:
    start = time.perf_counter()
    quality_flag, quality_reason = validate_iso8000(packet)
    features = compute_features(packet)

    if quality_flag != "GOOD":
        diagnostic_category = "Sensor_Failure"
        estimated_rul = None
        raw_alert = "SENSOR_FAULT"
    else:
        health_idx = features["Health_Index"]
        estimated_rul = round(max(0.0, health_idx * 500.0), 2)
        if estimated_rul <= 100.0 or packet.T_Chip_K >= 348.15:
            diagnostic_category = "Hardware_Degradation"
            raw_alert = "URGENT_DISPATCH"
        elif estimated_rul <= 300.0 or packet.T_Chip_K >= 333.15:
            diagnostic_category = "Hardware_Degradation"
            raw_alert = "ADVISORY"
        else:
            diagnostic_category = "Healthy"
            raw_alert = "NORMAL"

    alert_level, alert_dispatched, debounce_count = apply_isa182_debounce(
        packet.Run_ID, raw_alert
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    response = PredictionResponse(
        run_id=packet.Run_ID,
        time_s=packet.Time_s,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        quality_flag=quality_flag,
        quality_reason=quality_reason,
        diagnostic_category=diagnostic_category,
        estimated_rul_hours=estimated_rul,
        alert_level=alert_level,
        alert_dispatched=alert_dispatched,
        debounce_count=debounce_count,
        engineered_features=features,
        model_mode="thermodynamic_rule_proxy",
        latency_ms=latency_ms,
    )

    if alert_dispatched:
        await forward_to_n8n(response.model_dump())

    return response
