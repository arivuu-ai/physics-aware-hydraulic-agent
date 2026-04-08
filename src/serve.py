"""
serve.py — Component D: Inference Interface (JSONL-aligned version)
"""

import bisect
from collections import deque
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple
import threading

import json
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request

from protocol_manager import AgentProtocolManager, SeverityLevel
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_dir: str = os.getenv("WATEROPS_MODEL_DIR", "./artifacts")
    log_level: str = os.getenv("WATEROPS_LOG_LEVEL", "INFO")
    enable_shap: bool = os.getenv("WATEROPS_ENABLE_SHAP", "true").lower() == "true"
    # Number of consecutive CRITICAL prediction cycles required before
    # EMERGENCY_RESPONSE is emitted.  Override via WATEROPS_CONFIRMATION_WINDOW.
    emergency_confirmation_window: int = int(
        os.getenv(
            "WATEROPS_CONFIRMATION_WINDOW",
            str(AgentProtocolManager.DEFAULT_CONFIRMATION_WINDOW),
        )
    )
    # Seconds after an EMERGENCY_RESPONSE during which subsequent CRITICAL
    # readings return EMERGENCY_RESPONSE_ACTIVE (rate-limiting / cooldown).
    # Override via WATEROPS_COOLDOWN_SECONDS.
    emergency_cooldown_seconds: int = int(
        os.getenv(
            "WATEROPS_COOLDOWN_SECONDS",
            str(AgentProtocolManager.DEFAULT_COOLDOWN_MS // 1000),
        )
    )

    class Config:
        env_prefix = "WATEROPS_"


settings = Settings()


def _setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
            )
        )
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


logger = _setup_logger("waterops.serve", settings.log_level)


class ModelState:
    def __init__(self):
        self.pipeline = None
        self.metadata: Dict[str, Any] = {}
        self.feature_columns: List[str] = []
        self.threshold: float = 0.5
        self.explainer = None
        self.ready: bool = False

    def load(self, model_dir: str):
        model_path = Path(model_dir)
        model_file = model_path / "model_latest.pkl"
        meta_file = model_path / "metadata_latest.json"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_file}")

        self.pipeline = joblib.load(model_file)
        logger.info(f"Model loaded from {model_file}")

        self.metadata = json.loads(meta_file.read_text())
        self.feature_columns = self.metadata.get("feature_columns", [])
        self.threshold = self.metadata.get("threshold", 0.5)

        logger.info(
            "Metadata loaded: version=%s, threshold=%s, n_features=%d",
            self.metadata.get("version"),
            self.threshold,
            len(self.feature_columns),
        )

        if settings.enable_shap:
            try:
                model_step = self.pipeline.named_steps.get("model")
                if model_step is not None:
                    self.explainer = shap.TreeExplainer(model_step)
                    logger.info("SHAP TreeExplainer initialized")
                else:
                    logger.warning(
                        "Could not find 'model' step in pipeline — SHAP disabled"
                    )
            except Exception as e:
                logger.warning(f"SHAP init failed (non-fatal): {e}")

        self.ready = True


model_state = ModelState()

FEATURE_INSIGHT_MAP = {
    "tank_level": (
        "Urgent: Tank level dropping rapidly. "
        "Verify supply line or reduce flow demand."
    ),
    "intake_pressure": (
        "Warning: Intake pressure collapse detected. Possible cavitation — "
        "consider throttling down pump RPM."
    ),
    "pressure_differential": (
        "Warning: Intake-discharge pressure differential is abnormal. "
        "Check for supply obstruction or air in the line."
    ),
    "nozzle_pump": (
        "Anomaly: Nozzle pressure dropping while pump discharge is steady. "
        "Check for hose kink, burst line, or nozzle blockage."
    ),
    "supply_residual": (
        "Alert: Hydrant/supply residual pressure is critically low. "
        "Prepare to switch to tank supply or request additional hydrant."
    ),
    "tank_time_to_empty": (
        "Urgent: Tank projected to empty soon at current flow rate. "
        "Reduce flow or establish additional water supply immediately."
    ),
    "discharge_pressure": (
        "Warning: Discharge pressure trending abnormally. "
        "Verify pump throttle setting and relief valve."
    ),
}

DEFAULT_INSIGHT = (
    "Alert: Elevated risk detected. Monitor all pressure gauges and flow rates closely."
)

STABLE_INSIGHT = (
    "System operating within normal parameters. Continue current operations."
)


def _match_insight(feature_name: str) -> str:
    feature_lower = feature_name.lower()
    for key, recommendation in FEATURE_INSIGHT_MAP.items():
        if key in feature_lower:
            return recommendation
    return DEFAULT_INSIGHT


def build_reasoning(
    risk_score: float, threshold: float, top_features: List[Dict[str, Any]]
):
    is_unstable = risk_score >= threshold
    if not is_unstable:
        return {"top_drivers": top_features, "insight": STABLE_INSIGHT}

    primary = top_features[0]["feature"] if top_features else "unknown"
    insight = _match_insight(primary)
    return {"top_drivers": top_features, "insight": insight}


def build_agent_protocol(
    risk_score: float,
    threshold: float,
    manager: AgentProtocolManager,
    ts_ms: int,
) -> Dict[str, Any]:
    """
    Determine the agent action protocol with consecutive-window debouncing
    and cooldown-based alert rate-limiting.

    Every call records the current SeverityLevel in *manager*.  The CRITICAL
    path is gated by two checks (evaluated in order):

      1. Cooldown active  → EMERGENCY_RESPONSE_ACTIVE  (re-escalation suppressed)
      2. Window confirmed → PENDING_EMERGENCY_ESCALATION (fresh escalation)
      3. Neither          → ELEVATED_MONITORING          (spike suppressed)

    Return schema
    -------------
    {
      "action_state"          : str   # machine-readable state enum
      "suggested_action"      : str   # human-readable operator guidance
      "escalation_required"   : bool  # True → upstream notification required
      "human_override_required": bool # True → blocked until operator acks
      "justification"         : str   # plain-English derivation of the decision
    }

    Parameters
    ----------
    risk_score : float              Model probability output [0, 1].
    threshold  : float              Minimum score to exceed NORMAL severity.
    manager    : AgentProtocolManager
                                    Per-incident state.  Must be the same
                                    instance across calls for the same
                                    incident so history accumulates correctly.
    ts_ms      : int                Wall-clock epoch-ms of this prediction cycle.
    """
    # ------------------------------------------------------------------
    # 1. Map the instantaneous risk score to a severity level.
    # ------------------------------------------------------------------
    if risk_score >= 0.8:
        current_severity = SeverityLevel.CRITICAL
    elif risk_score >= 0.6:
        current_severity = SeverityLevel.HIGH
    elif risk_score >= threshold:
        current_severity = SeverityLevel.ELEVATED
    else:
        current_severity = SeverityLevel.NORMAL

    # ------------------------------------------------------------------
    # 2. Record always — history must build continuously so the confirmation
    #    window accurately reflects unbroken runs of CRITICAL readings.
    # ------------------------------------------------------------------
    manager.record_severity(current_severity)

    # ------------------------------------------------------------------
    # 3. Non-critical paths — return immediately, no gating needed.
    # ------------------------------------------------------------------
    if current_severity == SeverityLevel.NORMAL:
        return {
            "action_state": "NORMAL_OPERATIONS",
            "suggested_action": "Maintain current pump pressure and flow rate.",
            "escalation_required": False,
            "human_override_required": False,
            "justification": "All hydraulic parameters are within normal operating ranges.",
        }
    if current_severity == SeverityLevel.ELEVATED:
        return {
            "action_state": "ELEVATED_MONITORING",
            "suggested_action": (
                "Increase monitoring frequency and verify sensor readings "
                "against physical gauges."
            ),
            "escalation_required": False,
            "human_override_required": False,
            "justification": (
                "Risk indicators are elevated but below the critical escalation threshold."
            ),
        }
    if current_severity == SeverityLevel.HIGH:
        return {
            "action_state": "REDUCE_THROTTLE",
            "suggested_action": (
                "Reduce pump throttle by 20% and monitor intake pressure "
                "for signs of cavitation."
            ),
            "escalation_required": True,
            "human_override_required": False,
            "justification": (
                "High hydraulic risk detected. "
                "Discharge pressure instability requires immediate operator attention."
            ),
        }

    # ------------------------------------------------------------------
    # 4. CRITICAL path — three sub-cases in priority order.
    #
    #   a) Cooldown active   → EMERGENCY_RESPONSE_ACTIVE
    #      Emergency already escalated; rate-limiting prevents re-dispatch.
    #      human_override_required=True because the operator must still resolve
    #      the ongoing situation and call acknowledge_emergency().
    #
    #   b) Window confirmed  → PENDING_EMERGENCY_ESCALATION
    #      Fresh confirmed emergency (or cooldown elapsed + still CRITICAL).
    #      Requires human acknowledgment before clearing the flag.
    #
    #   c) Neither           → ELEVATED_MONITORING ("Spike Suppressed")
    #      Transient CRITICAL reading without enough sustained history.
    # ------------------------------------------------------------------
    if manager.is_in_cooldown(ts_ms):
        logger.info(
            "EMERGENCY_RESPONSE_ACTIVE: ts_ms=%d within cooldown "
            "(last_emergency_ts_ms=%d, cooldown=%dms) — suppressing re-escalation.",
            ts_ms,
            manager.last_emergency_ts_ms,
            manager.cooldown_ms,
        )
        return {
            "action_state": "EMERGENCY_RESPONSE_ACTIVE",
            "suggested_action": (
                "Emergency protocol active. Maintain current response posture "
                "and await stand-down from incident commander."
            ),
            "escalation_required": False,
            "human_override_required": True,
            "justification": (
                "Emergency response is in progress. "
                "Re-escalation is suppressed during the cooldown window."
            ),
        }

    if manager.is_emergency_confirmed():
        manager.mark_emergency_emitted(ts_ms)
        return {
            "action_state": "PENDING_EMERGENCY_ESCALATION",
            "suggested_action": (
                "Initiate emergency protocol. Evacuate affected sector and "
                "establish backup water supply immediately."
            ),
            "escalation_required": True,
            "human_override_required": True,
            "justification": (
                f"Catastrophic hydraulic state sustained for "
                f"{manager.confirmation_window:.1f} consecutive seconds."
            ),
        }

    # Spike: CRITICAL reading present but confirmation window not yet satisfied.
    logger.warning(
        "Spike Suppressed: CRITICAL reading at ts_ms=%d not sustained for "
        "%d consecutive cycle(s) (history tail: %s). Returning ELEVATED_MONITORING.",
        ts_ms,
        manager.confirmation_window,
        [str(s) for s in manager.severity_history()[-manager.confirmation_window:]],
    )
    return {
        "action_state": "ELEVATED_MONITORING",
        "suggested_action": (
            "Increase monitoring frequency. "
            "Verify sensor integrity — a transient critical reading was detected."
        ),
        "escalation_required": False,
        "human_override_required": False,
        "justification": (
            f"Transient CRITICAL reading detected but not confirmed by the "
            f"{manager.confirmation_window}-cycle consecutive-window gate."
        ),
    }


class TelemetryReading(BaseModel):
    ts_ms: int = Field(..., gt=0, description="Event timestamp in epoch ms")
    stream_type: str = Field(..., description="pump, nozzle, or supply")
    payload: Dict[str, Any] = Field(default_factory=dict)


MAX_BUFFER_WINDOW_MS: int = 60_000  # 60 seconds — matches the largest rolling window


class TelemetryBuffer:
    """
    Thread-safe, time-sorted rolling buffer of TelemetryReading objects.

    Readings are stored in a deque ordered by ts_ms (ascending). On each
    ``add`` call, readings older than MAX_BUFFER_WINDOW_MS relative to the
    newest arrival are pruned so the deque never grows unbounded.

    The buffer is keyed per incident_id and lives for the lifetime of the
    service process (see ``_incident_buffers`` below).
    """

    def __init__(self, max_window_ms: int = MAX_BUFFER_WINDOW_MS) -> None:
        self._max_window_ms = max_window_ms
        self._buf: deque = deque()          # deque[TelemetryReading], oldest-first
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, reading: TelemetryReading) -> None:
        """Insert *reading* and prune readings that have fallen outside the window."""
        with self._lock:
            # Insert in sorted position so the deque stays time-ordered even
            # if readings arrive slightly out of order.
            if self._buf and reading.ts_ms < self._buf[-1].ts_ms:
                keys = [r.ts_ms for r in self._buf]
                idx = bisect.bisect_left(keys, reading.ts_ms)
                self._buf.insert(idx, reading)
            else:
                self._buf.append(reading)

            self._prune()

    def _prune(self) -> None:
        """Remove readings older than max_window_ms relative to the newest entry."""
        if not self._buf:
            return
        cutoff_ms = self._buf[-1].ts_ms - self._max_window_ms
        while self._buf and self._buf[0].ts_ms < cutoff_ms:
            self._buf.popleft()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_window(self, window_ms: int) -> List[TelemetryReading]:
        """
        Return all readings within the most recent *window_ms* milliseconds.

        The returned list is a snapshot (not a view) ordered oldest-first.
        """
        with self._lock:
            if not self._buf:
                return []
            cutoff_ms = self._buf[-1].ts_ms - window_ms
            return [r for r in self._buf if r.ts_ms >= cutoff_ms]

    def get_all(self) -> List[TelemetryReading]:
        """Return a snapshot of all buffered readings, oldest-first."""
        with self._lock:
            return list(self._buf)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


# One buffer per incident_id; persists for the lifetime of the process.
_incident_buffers: Dict[str, TelemetryBuffer] = {}
_buffers_lock = threading.Lock()


def _get_or_create_buffer(incident_id: str) -> TelemetryBuffer:
    with _buffers_lock:
        if incident_id not in _incident_buffers:
            _incident_buffers[incident_id] = TelemetryBuffer()
        return _incident_buffers[incident_id]


# One AgentProtocolManager per incident_id; created alongside the TelemetryBuffer
# so both share the same lifecycle (process lifetime, keyed by incident_id).
_incident_protocol_managers: Dict[str, AgentProtocolManager] = {}
_protocol_managers_lock = threading.Lock()


def _get_or_create_protocol_manager(incident_id: str) -> AgentProtocolManager:
    with _protocol_managers_lock:
        if incident_id not in _incident_protocol_managers:
            _incident_protocol_managers[incident_id] = AgentProtocolManager(
                confirmation_window=settings.emergency_confirmation_window,
                cooldown_ms=settings.emergency_cooldown_seconds * 1_000,
            )
        return _incident_protocol_managers[incident_id]


class PredictionRequest(BaseModel):
    incident_id: str = Field(..., min_length=1)
    telemetry: List[TelemetryReading] = Field(..., min_length=1)

    @field_validator("telemetry")
    @classmethod
    def validate_telemetry_not_empty(cls, v):
        if not v:
            raise ValueError("At least one telemetry reading is required")
        return v


class InferenceResult(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=1.0)
    is_unstable: bool
    threshold_used: float


class ReasoningResult(BaseModel):
    top_drivers: List[Dict[str, Any]]
    insight: str


class AgentProtocol(BaseModel):
    # Machine-readable state enum (used for routing / automation logic).
    action_state: str
    # Human-readable guidance for the incident commander / operator.
    suggested_action: str
    # True when the event requires immediate upstream notification.
    escalation_required: bool
    # True when the system is blocked until a human explicitly acknowledges.
    human_override_required: bool
    # Plain-English justification derived from model state and manager history.
    justification: str


class PredictionResponse(BaseModel):
    incident_id: str
    inference: InferenceResult
    reasoning: ReasoningResult
    agent_protocol: AgentProtocol
    model_version: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


# ---------------------------------------------------------------------------
# Feature-construction constants — must stay in sync with features.py
# ---------------------------------------------------------------------------

# Payload key → short column suffix, per stream type.
# Combined with stream_type prefix to form the full column name used during
# training (e.g. "pump_discharge_pressure", "supply_residual_pressure").
_STREAM_KEY_MAP: Dict[str, Dict[str, str]] = {
    "pump": {
        "engine_rpm": "rpm",
        "throttle_pct": "throttle",
        "intake_pressure_psi": "intake_pressure",
        "discharge_pressure_psi": "discharge_pressure",
        "tank_level_gal": "tank_level",
    },
    "nozzle": {
        "nozzle_pressure_psi": "nozzle_pressure",
        "flow_gpm": "flow_estimate",
        "nozzle_setting_gpm": "nozzle_setting",
    },
    "supply": {
        "residual_pressure_psi": "residual_pressure",
        "static_pressure_psi": "static_pressure",
    },
}

# Rolling window sizes in milliseconds — mirrors features.py DEFAULT_WINDOW_SIZES=[10,30,60].
_WINDOW_MS: List[int] = [10_000, 30_000, 60_000]
_WINDOW_LABELS: List[str] = ["10s", "30s", "60s"]


def construct_features(
    telemetry: List[TelemetryReading], feature_columns: List[str]
) -> np.ndarray:
    """
    Build a single feature vector from a time-sorted TelemetryReading snapshot
    (sourced from TelemetryBuffer.get_all()).

    Rolling-stat parity with features.py:
      • Shift(1) guard  — each window uses readings strictly BEFORE current_ts,
                          matching the groupby().shift(1) applied in training.
      • min_periods=1   — mean / min / max compute with ≥ 1 prior reading.
      • ddof=1 for std  — requires ≥ 2 prior readings; otherwise NaN, matching
                          pandas Rolling.std() default.
      • Time-based windows — readings where
          current_ts_ms - reading_ts_ms < window_ms  (no row-count assumption).
      • Domain features mirror _add_domain_features() in features.py exactly,
        including replace(0, NaN) for the nozzle/pump pressure ratio and the
        polyfit slope for supply residual trend.
    """
    if not telemetry:
        return np.full((1, len(feature_columns)), np.nan, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # 1. Decode payload into per-column time series                       #
    #    col_series: {col_name: [(ts_ms, value), ...]}  oldest-first      #
    # ------------------------------------------------------------------ #
    col_series: Dict[str, List[Tuple[int, float]]] = {}

    for reading in telemetry:
        key_map = _STREAM_KEY_MAP.get(reading.stream_type, {})
        for k, raw_v in reading.payload.items():
            if not isinstance(raw_v, (int, float)):
                continue
            v = float(raw_v)
            if v != v:  # NaN guard
                continue
            short = key_map.get(k, k)
            col_name = f"{reading.stream_type}_{short}"
            col_series.setdefault(col_name, []).append((reading.ts_ms, v))

    if not col_series:
        return np.full((1, len(feature_columns)), np.nan, dtype=np.float64)

    # Buffer guarantees oldest-first order; sort defensively in case caller
    # passes an unsorted snapshot.
    for col in col_series:
        col_series[col].sort(key=lambda x: x[0])

    # current_ts: timestamp of the most recent observation across all streams.
    current_ts: int = max(pts[-1][0] for pts in col_series.values())

    feature_dict: Dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # 2. Current (latest) value for each column                           #
    # ------------------------------------------------------------------ #
    current_vals: Dict[str, float] = {}
    for col, pts in col_series.items():
        # Latest reading at or before current_ts.
        candidates = [v for ts, v in pts if ts <= current_ts]
        if candidates:
            current_vals[col] = candidates[-1]
            feature_dict[col] = candidates[-1]

    # ------------------------------------------------------------------ #
    # 3. Rolling stats — mirrors _add_rolling_features() in features.py  #
    # ------------------------------------------------------------------ #
    for col, pts in col_series.items():
        # "prior" replicates shift(1): exclude the reading at current_ts
        # so the current observation is never part of its own window.
        prior: List[Tuple[int, float]] = [(ts, v) for ts, v in pts if ts < current_ts]

        for w_ms, w_label in zip(_WINDOW_MS, _WINDOW_LABELS):
            cutoff_ts = current_ts - w_ms
            window_vals = np.array(
                [v for ts, v in prior if ts >= cutoff_ts], dtype=np.float64
            )
            n = len(window_vals)

            # mean / min / max: min_periods=1 — compute with at least one reading.
            feature_dict[f"{col}_mean_{w_label}"] = float(np.mean(window_vals))          if n >= 1 else np.nan
            feature_dict[f"{col}_min_{w_label}"]  = float(np.min(window_vals))           if n >= 1 else np.nan
            feature_dict[f"{col}_max_{w_label}"]  = float(np.max(window_vals))           if n >= 1 else np.nan
            # std: ddof=1 — matches pandas Rolling.std(); NaN when n < 2.
            feature_dict[f"{col}_std_{w_label}"]  = float(np.std(window_vals, ddof=1))   if n >= 2 else np.nan

    # ------------------------------------------------------------------ #
    # 4. Domain features — mirrors _add_domain_features() in features.py #
    # ------------------------------------------------------------------ #
    ip: float = current_vals.get("pump_intake_pressure", np.nan)
    dp: float = current_vals.get("pump_discharge_pressure", np.nan)
    np_: float = current_vals.get("nozzle_nozzle_pressure", np.nan)
    tl: float = current_vals.get("pump_tank_level", np.nan)
    rp: float = current_vals.get("supply_residual_pressure", np.nan)

    # -- pressure_differential & pressure_diff_roc ----------------------
    if not (np.isnan(ip) or np.isnan(dp)):
        diff_now = dp - ip
        feature_dict["pressure_differential"] = diff_now

        # Build timestamp-keyed lookups for intake and discharge pressure.
        # Both sensors arrive in the same pump-stream readings, so their
        # timestamps align; intersecting the two key-sets gives us moments
        # where a consistent differential can be computed.
        ip_by_ts: Dict[int, float] = {
            ts: v for ts, v in col_series.get("pump_intake_pressure", [])
        }
        dp_by_ts: Dict[int, float] = {
            ts: v for ts, v in col_series.get("pump_discharge_pressure", [])
        }
        # Keep only timestamps where *both* sensors are present and that
        # pre-date the current observation (mirrors shift(1) in features.py).
        shared_prior_ts: List[int] = sorted(
            ts for ts in set(ip_by_ts) & set(dp_by_ts) if ts < current_ts
        )
        if shared_prior_ts:
            prev_ts = shared_prior_ts[-1]
            prev_diff = dp_by_ts[prev_ts] - ip_by_ts[prev_ts]
            # Use the actual wall-clock delta (seconds) so the gradient is
            # physically meaningful regardless of sample rate variation.
            dt_sec = (current_ts - prev_ts) / 1000.0
            feature_dict["pressure_diff_roc"] = (
                (diff_now - prev_diff) / dt_sec if dt_sec > 0.0 else np.nan
            )
        else:
            feature_dict["pressure_diff_roc"] = np.nan

    # -- tank_level_roc & tank_time_to_empty ----------------------------
    if not np.isnan(tl):
        tank_prior = [v for ts, v in col_series.get("pump_tank_level", []) if ts < current_ts]
        if tank_prior:
            roc = tl - tank_prior[-1]
            feature_dict["tank_level_roc"] = roc
            # mirrors: np.where(tank_level_roc < 0, -level / roc, NaN)
            feature_dict["tank_time_to_empty"] = (-tl / roc) if roc < 0 else np.nan
        else:
            feature_dict["tank_level_roc"] = np.nan
            feature_dict["tank_time_to_empty"] = np.nan

    # -- nozzle_pump_ratio & nozzle_pump_divergence ---------------------
    # features.py definition (exact parity required):
    #   nozzle_pump_ratio     = nozzlepressurepsi / dischargepressurepsi.replace(0, NaN)
    #   nozzle_pump_divergence = diff() of the ratio across consecutive 1-Hz rows
    #
    # NOTE: features.py contains no friction-loss term, hose-length coefficient,
    # or diameter constant.  Do NOT add any such coefficient here — it would
    # create a training/inference feature-drift that the model has never seen.
    # If a physics correction is needed in future, add it to features.py first
    # and mirror the identical value (ideally from a shared config) here.
    if not (np.isnan(np_) or np.isnan(dp)):
        # mirrors: dischargepressurepsi.replace(0, np.nan)
        dp_safe = dp if dp != 0.0 else np.nan
        ratio: float = (np_ / dp_safe) if not np.isnan(dp_safe) else np.nan
        feature_dict["nozzle_pump_ratio"] = ratio

        # nozzle and pump are different stream types whose ts_ms values do not
        # coincide in the live buffer.  Stripping timestamps and taking [-1]
        # independently (the old approach) risks pairing a nozzle reading from
        # time T₁ with a pump reading from a different time T₂, producing a
        # prev_ratio computed from temporally inconsistent sensor values.
        #
        # Fix: anchor on the most-recent prior nozzle timestamp, then
        # forward-fill pump_discharge to that instant.  This mirrors the 1-Hz
        # resample + outer merge that features.py performs before calling diff().
        np_prior_pts: List[Tuple[int, float]] = [
            (ts, v)
            for ts, v in col_series.get("nozzle_nozzle_pressure", [])
            if ts < current_ts
        ]  # col_series entries are already sorted oldest-first (line ~407)
        dp_all_pts: List[Tuple[int, float]] = col_series.get(
            "pump_discharge_pressure", []
        )

        if np_prior_pts and dp_all_pts and not np.isnan(ratio):
            prev_np_ts, prev_np_v = np_prior_pts[-1]
            # Most recent pump discharge reading at or before the prior nozzle
            # instant — the forward-fill equivalent for cross-stream alignment.
            dp_at_prev = [v for ts, v in dp_all_pts if ts <= prev_np_ts]
            if dp_at_prev:
                prev_dp_safe = dp_at_prev[-1] if dp_at_prev[-1] != 0.0 else np.nan
                prev_ratio: float = (
                    (prev_np_v / prev_dp_safe)
                    if not np.isnan(prev_dp_safe)
                    else np.nan
                )
                feature_dict["nozzle_pump_divergence"] = (
                    (ratio - prev_ratio) if not np.isnan(prev_ratio) else np.nan
                )
            else:
                feature_dict["nozzle_pump_divergence"] = np.nan
        else:
            feature_dict["nozzle_pump_divergence"] = np.nan

    # -- supply_residual_trend_{10,30}s ---------------------------------
    # mirrors: shifted rolling polyfit on residualpressurepsi in features.py.
    # "shifted" → uses prior readings only (ts < current_ts).
    if not np.isnan(rp):
        rp_prior = [(ts, v) for ts, v in col_series.get("supply_residual_pressure", []) if ts < current_ts]
        for w_ms, w_label in [(10_000, "10s"), (30_000, "30s")]:
            cutoff_ts = current_ts - w_ms
            window_rp = [v for ts, v in rp_prior if ts >= cutoff_ts]
            if len(window_rp) > 1:
                slope = float(np.polyfit(range(len(window_rp)), window_rp, 1)[0])
            else:
                # mirrors: lambda x: 0.0 if len(x) <= 1
                slope = 0.0
            feature_dict[f"supply_residual_trend_{w_label}"] = slope

    # ------------------------------------------------------------------ #
    # 5. Assemble vector in model-expected column order                   #
    # ------------------------------------------------------------------ #
    vector = [feature_dict.get(col, np.nan) for col in feature_columns]
    return np.array(vector, dtype=np.float64).reshape(1, -1)


def explain_prediction(
    feature_vector: np.ndarray,
    feature_columns: List[str],
    explainer,
    pipeline,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    if explainer is None:
        model = pipeline.named_steps.get("model")
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            top_idx = np.argsort(importances)[::-1][:top_k]
            return [
                {
                    "feature": feature_columns[i],
                    "importance": round(float(importances[i]), 4),
                    "type": "global_importance",
                }
                for i in top_idx
            ]
        return []

    try:
        imputer = pipeline.named_steps.get("imputer")
        if imputer is not None:
            X_imp = imputer.transform(feature_vector)
        else:
            X_imp = feature_vector

        shap_values = explainer.shap_values(X_imp)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        top_idx = np.argsort(np.abs(sv))[::-1][:top_k]
        return [
            {
                "feature": feature_columns[i],
                "shap_value": round(float(sv[i]), 4),
                "feature_value": (
                    round(float(feature_vector[0, i]), 4)
                    if not np.isnan(feature_vector[0, i])
                    else None
                ),
                "type": "shap",
            }
            for i in top_idx
        ]
    except Exception as e:
        logger.warning(f"SHAP explanation failed (non-fatal): {e}")
        return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting WaterOps inference service...")
    try:
        model_state.load(settings.model_dir)
        logger.info("Model loaded successfully — service is ready")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
    yield
    logger.info("Shutting down WaterOps inference service")


app = FastAPI(
    title="WaterOps Risk Predictor",
    description="Predicts water supply instability risk from telemetry data",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("WATEROPS_CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Inference-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


@app.get("/livez", response_model=HealthResponse, tags=["health"])
async def liveness():
    return HealthResponse(
        status="alive",
        model_loaded=model_state.ready,
        model_version=model_state.metadata.get("version"),
    )


@app.get("/readyz", response_model=HealthResponse, tags=["health"])
async def readiness():
    if not model_state.ready:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="ready",
        model_loaded=True,
        model_version=model_state.metadata.get("version"),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(request: PredictionRequest):
    if not model_state.ready:
        raise HTTPException(
            status_code=503, detail="Model not loaded — service not ready"
        )

    # Retrieve (or create) the two per-incident stateful objects that persist
    # across API calls: the telemetry rolling buffer and the protocol manager.
    buf = _get_or_create_buffer(request.incident_id)
    pm  = _get_or_create_protocol_manager(request.incident_id)

    for reading in request.telemetry:
        buf.add(reading)

    # Use the full 60-second history for feature construction rather than only
    # the readings that arrived in this single request.
    buffered_telemetry = buf.get_all()
    logger.debug(
        "Buffer[%s]: %d readings spanning %dms",
        request.incident_id,
        len(buffered_telemetry),
        (buffered_telemetry[-1].ts_ms - buffered_telemetry[0].ts_ms)
        if len(buffered_telemetry) > 1
        else 0,
    )

    start = time.perf_counter()
    try:
        features = construct_features(
            buffered_telemetry, model_state.feature_columns
        )
    except Exception as e:
        logger.error(f"Feature construction failed: {e}")
        raise HTTPException(
            status_code=422, detail=f"Failed to construct features: {e}"
        )

    try:
        risk_score = float(
            model_state.pipeline.predict_proba(features)[:, 1][0]
        )
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Model prediction failed")

    top_features = explain_prediction(
        features,
        model_state.feature_columns,
        model_state.explainer,
        model_state.pipeline,
        top_k=5,
    )

    reasoning = build_reasoning(risk_score, model_state.threshold, top_features)
    agent_protocol = build_agent_protocol(
        risk_score,
        model_state.threshold,
        pm,
        ts_ms=int(time.time() * 1000),
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "Prediction: incident=%s risk=%.4f unstable=%s action_state=%s "
        "escalation=%s latency=%.1fms",
        request.incident_id,
        risk_score,
        risk_score >= model_state.threshold,
        agent_protocol["action_state"],
        agent_protocol["escalation_required"],
        elapsed_ms,
    )

    return PredictionResponse(
        incident_id=request.incident_id,
        inference=InferenceResult(
            risk_score=round(risk_score, 4),
            is_unstable=bool(risk_score >= model_state.threshold),
            threshold_used=model_state.threshold,
        ),
        reasoning=ReasoningResult(
            top_drivers=reasoning["top_drivers"],
            insight=reasoning["insight"],
        ),
        agent_protocol=AgentProtocol(
            action_state=agent_protocol["action_state"],
            suggested_action=agent_protocol["suggested_action"],
            escalation_required=agent_protocol["escalation_required"],
            human_override_required=agent_protocol["human_override_required"],
            justification=agent_protocol["justification"],
        ),
        model_version=model_state.metadata.get("version", "unknown"),
        inference_time_ms=round(elapsed_ms, 1),
    )


def main():
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(
        description="WaterOps Component D — Inference Service (JSONL-aligned)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument(
        "--model-dir",
        default="./artifacts",
        help="Path to model artifacts",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of Uvicorn workers (use 1 for model serving)",
    )

    args = parser.parse_args()

    os.environ["WATEROPS_MODEL_DIR"] = args.model_dir
    os.environ["WATEROPS_LOG_LEVEL"] = args.log_level

    # Run using the in-module app object (no waterops.serve import string)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
