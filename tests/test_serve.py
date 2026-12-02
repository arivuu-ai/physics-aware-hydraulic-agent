"""
tests/test_serve.py — Model load, /predict endpoint, response schema
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

# We import specific helpers from serve to test in isolation
# before testing the full endpoint
import serve as serve_module
from serve import (
    ModelState,
    build_agent_protocol,
    build_reasoning,
    construct_features,
)
from protocol_manager import AgentProtocolManager, SeverityLevel


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------

class TestBuildAgentProtocol:
    """
    Tests for build_agent_protocol() with consecutive-window debouncing.

    Each test constructs a fresh AgentProtocolManager (confirmation_window=3)
    so state does not leak between cases.
    """

    TS = 1_700_000_000_000  # arbitrary epoch-ms anchor

    def _manager(self, confirmation_window: int = 3) -> AgentProtocolManager:
        return AgentProtocolManager(
            window_size=max(5, confirmation_window),
            confirmation_window=confirmation_window,
        )

    # ------------------------------------------------------------------
    # Non-critical paths — unchanged semantics, just new call signature
    # ------------------------------------------------------------------

    def test_below_threshold_maintain(self):
        result = build_agent_protocol(
            risk_score=0.3, threshold=0.5,
            manager=self._manager(), ts_ms=self.TS,
        )
        assert result["action_state"] == "NORMAL_OPERATIONS"
        assert result["escalation_required"] is False
        assert result["human_override_required"] is False

    def test_medium_risk_reduce_throttle(self):
        result = build_agent_protocol(
            risk_score=0.65, threshold=0.5,
            manager=self._manager(), ts_ms=self.TS,
        )
        assert result["action_state"] == "REDUCE_THROTTLE"
        assert result["escalation_required"] is True
        assert result["human_override_required"] is False

    def test_elevated_risk_increase_monitoring(self):
        result = build_agent_protocol(
            risk_score=0.55, threshold=0.5,
            manager=self._manager(), ts_ms=self.TS,
        )
        assert result["action_state"] == "ELEVATED_MONITORING"
        assert result["escalation_required"] is False
        assert result["human_override_required"] is False

    # ------------------------------------------------------------------
    # Spike suppression — single CRITICAL must NOT produce EMERGENCY
    # ------------------------------------------------------------------

    def test_single_critical_spike_is_suppressed(self):
        """
        A lone CRITICAL reading must be downgraded to ELEVATED_MONITORING.
        Regression guard: the old build_agent_protocol returned EMERGENCY_RESPONSE
        on the very first high-risk prediction.  That is now a bug.
        """
        manager = self._manager(confirmation_window=3)
        result = build_agent_protocol(
            risk_score=0.85, threshold=0.5,
            manager=manager, ts_ms=self.TS,
        )
        assert result["action_state"] == "ELEVATED_MONITORING", (
            "A single CRITICAL reading must not trigger escalation. "
            f"The window gate requires 3 sustained cycles. Got {result['action_state']!r}"
        )
        assert result["escalation_required"] is False
        assert result["human_override_required"] is False
        assert "transient" in result["justification"].lower()

    def test_spike_then_normal_is_suppressed(self):
        """
        CRITICAL followed immediately by NORMAL must never produce an emergency
        and must not set waiting_for_human_confirmation.
        """
        manager = self._manager(confirmation_window=3)
        build_agent_protocol(
            risk_score=0.85, threshold=0.5, manager=manager, ts_ms=self.TS,
        )
        result = build_agent_protocol(
            risk_score=0.2, threshold=0.5, manager=manager, ts_ms=self.TS + 1_000,
        )
        assert result["action_state"] == "NORMAL_OPERATIONS"
        assert not manager.waiting_for_human_confirmation, (
            "waiting_for_human_confirmation must stay False — "
            "no emergency was ever emitted."
        )
        assert manager.last_emergency_ts_ms is None

    # ------------------------------------------------------------------
    # Confirmation — N consecutive CRITICAL → PENDING_EMERGENCY_ESCALATION
    # ------------------------------------------------------------------

    def test_emergency_confirmed_after_n_consecutive_cycles(self):
        """
        Exactly confirmation_window=3 consecutive CRITICAL readings must
        produce PENDING_EMERGENCY_ESCALATION on the third call and set
        waiting_for_human_confirmation=True on the manager.
        """
        manager = self._manager(confirmation_window=3)
        ts_base = self.TS

        # Cycles 1 and 2: CRITICAL but not yet confirmed → spike suppressed
        for cycle in range(2):
            result = build_agent_protocol(
                risk_score=0.9, threshold=0.5,
                manager=manager, ts_ms=ts_base + cycle * 1_000,
            )
            assert result["action_state"] == "ELEVATED_MONITORING", (
                f"Cycle {cycle + 1}: expected spike suppression, "
                f"got {result['action_state']!r}"
            )

        # Cycle 3: window satisfied → PENDING_EMERGENCY_ESCALATION
        ts_emergency = ts_base + 2_000
        result = build_agent_protocol(
            risk_score=0.9, threshold=0.5,
            manager=manager, ts_ms=ts_emergency,
        )
        assert result["action_state"] == "PENDING_EMERGENCY_ESCALATION"
        assert result["escalation_required"] is True
        assert result["human_override_required"] is True
        assert "3.0 consecutive seconds" in result["justification"]
        assert manager.waiting_for_human_confirmation
        assert manager.last_emergency_ts_ms == ts_emergency

    def test_confirmation_window_is_configurable(self):
        """N=1 immediately confirms — PENDING_EMERGENCY_ESCALATION on first CRITICAL."""
        manager = AgentProtocolManager(window_size=1, confirmation_window=1)
        result = build_agent_protocol(
            risk_score=0.85, threshold=0.5, manager=manager, ts_ms=self.TS,
        )
        assert result["action_state"] == "PENDING_EMERGENCY_ESCALATION", (
            "With confirmation_window=1, the first CRITICAL reading must "
            f"confirm immediately. Got {result['action_state']!r}"
        )
        assert result["escalation_required"] is True
        assert result["human_override_required"] is True

    def test_window_resets_after_non_critical_interruption(self):
        """
        Two CRITICAL readings interrupted by one NORMAL must restart the run.
        With confirmation_window=3, this means no emergency on the third call.
        """
        manager = self._manager(confirmation_window=3)
        ts = self.TS
        build_agent_protocol(risk_score=0.9, threshold=0.5, manager=manager, ts_ms=ts)
        build_agent_protocol(risk_score=0.2, threshold=0.5, manager=manager, ts_ms=ts + 1_000)
        result = build_agent_protocol(risk_score=0.9, threshold=0.5, manager=manager, ts_ms=ts + 2_000)
        # history tail is [NORMAL, CRITICAL] — window not satisfied
        assert result["action_state"] == "ELEVATED_MONITORING", (
            "A non-CRITICAL reading in the window must reset the confirmation run."
        )

    def test_acknowledge_emergency_clears_flag(self):
        """
        acknowledge_emergency() must clear waiting_for_human_confirmation
        without resetting last_emergency_ts_ms (audit record is preserved).
        """
        manager = AgentProtocolManager(window_size=1, confirmation_window=1)
        build_agent_protocol(
            risk_score=0.9, threshold=0.5, manager=manager, ts_ms=self.TS,
        )
        assert manager.waiting_for_human_confirmation

        manager.acknowledge_emergency()

        assert not manager.waiting_for_human_confirmation, (
            "acknowledge_emergency() must clear waiting_for_human_confirmation."
        )
        assert manager.last_emergency_ts_ms == self.TS, (
            "last_emergency_ts_ms must be preserved as an audit record after ack."
        )

    # ------------------------------------------------------------------
    # Cooldown / Alert Rate Limiter
    # ------------------------------------------------------------------

    def _confirmed_manager(
        self, confirmation_window: int = 1, cooldown_ms: int = 60_000
    ) -> tuple[AgentProtocolManager, int]:
        """
        Return a manager that has already emitted PENDING_EMERGENCY_ESCALATION.

        confirmation_window=1 so we need only a single CRITICAL call to confirm.
        Returns (manager, ts_of_emergency).
        """
        manager = AgentProtocolManager(
            window_size=max(5, confirmation_window),
            confirmation_window=confirmation_window,
            cooldown_ms=cooldown_ms,
        )
        ts_emergency = self.TS
        result = build_agent_protocol(
            risk_score=0.9, threshold=0.5, manager=manager, ts_ms=ts_emergency,
        )
        assert result["action_state"] == "PENDING_EMERGENCY_ESCALATION", (
            f"Helper failed to produce an initial escalation, "
            f"got {result['action_state']!r}"
        )
        return manager, ts_emergency

    def test_critical_during_cooldown_returns_active(self):
        """
        A CRITICAL reading inside the cooldown window must return
        EMERGENCY_RESPONSE_ACTIVE with escalation_required=False and
        human_override_required=True (operator must resolve the ongoing event).
        """
        cooldown_ms = 60_000
        manager, ts_emergency = self._confirmed_manager(cooldown_ms=cooldown_ms)

        result = build_agent_protocol(
            risk_score=0.9, threshold=0.5,
            manager=manager, ts_ms=ts_emergency + 1_000,
        )
        assert result["action_state"] == "EMERGENCY_RESPONSE_ACTIVE", (
            "CRITICAL reading during cooldown must return EMERGENCY_RESPONSE_ACTIVE, "
            f"got {result['action_state']!r}"
        )
        assert result["escalation_required"] is False, (
            "escalation_required must be False during cooldown — already escalated."
        )
        assert result["human_override_required"] is True, (
            "human_override_required must remain True — operator has not resolved."
        )

    def test_repeated_critical_during_cooldown_stays_active(self):
        """
        Multiple CRITICAL readings within the cooldown window must ALL return
        EMERGENCY_RESPONSE_ACTIVE regardless of cycle count.
        """
        cooldown_ms = 60_000
        manager, ts_emergency = self._confirmed_manager(cooldown_ms=cooldown_ms)

        for delta_ms in [1_000, 5_000, 30_000, 59_000]:
            result = build_agent_protocol(
                risk_score=0.9, threshold=0.5,
                manager=manager, ts_ms=ts_emergency + delta_ms,
            )
            assert result["action_state"] == "EMERGENCY_RESPONSE_ACTIVE", (
                f"At +{delta_ms}ms (within {cooldown_ms}ms cooldown) expected "
                f"EMERGENCY_RESPONSE_ACTIVE, got {result['action_state']!r}"
            )

    def test_non_critical_during_cooldown_follows_normal_path(self):
        """
        Non-CRITICAL readings during cooldown must reflect the improved
        physical state — the cooldown only gates CRITICAL re-escalation.
        """
        manager, ts_emergency = self._confirmed_manager(cooldown_ms=60_000)

        result = build_agent_protocol(
            risk_score=0.2, threshold=0.5,
            manager=manager, ts_ms=ts_emergency + 5_000,
        )
        assert result["action_state"] == "NORMAL_OPERATIONS", (
            "NORMAL reading during cooldown must return NORMAL_OPERATIONS, not "
            f"an emergency state. Got {result['action_state']!r}"
        )

    def test_cooldown_expiry_allows_fresh_escalation(self):
        """
        Once the cooldown expires, confirmation logic applies again.
        With confirmation_window=1, the next CRITICAL immediately re-escalates.
        """
        cooldown_ms = 500
        manager, ts_emergency = self._confirmed_manager(
            confirmation_window=1, cooldown_ms=cooldown_ms,
        )

        ts_after = ts_emergency + cooldown_ms   # exactly at boundary → expired
        result = build_agent_protocol(
            risk_score=0.9, threshold=0.5,
            manager=manager, ts_ms=ts_after,
        )
        assert result["action_state"] == "PENDING_EMERGENCY_ESCALATION", (
            f"After cooldown expiry at ts_ms={ts_after}, expected a new "
            f"escalation, got {result['action_state']!r}"
        )
        assert result["escalation_required"] is True
        assert result["human_override_required"] is True
        assert manager.last_emergency_ts_ms == ts_after

    def test_cooldown_is_configurable_via_manager(self):
        """cooldown_ms=0 → never enters active state; every confirmed CRITICAL re-escalates."""
        manager = AgentProtocolManager(
            window_size=1, confirmation_window=1, cooldown_ms=0,
        )
        ts = self.TS
        result1 = build_agent_protocol(
            risk_score=0.9, threshold=0.5, manager=manager, ts_ms=ts,
        )
        assert result1["action_state"] == "PENDING_EMERGENCY_ESCALATION"

        result2 = build_agent_protocol(
            risk_score=0.9, threshold=0.5, manager=manager, ts_ms=ts + 1,
        )
        assert result2["action_state"] == "PENDING_EMERGENCY_ESCALATION", (
            "With cooldown_ms=0, every confirmed CRITICAL must re-escalate."
        )

    def test_cooldown_not_active_before_any_emergency(self):
        """No emergency emitted yet → is_in_cooldown must be False."""
        manager = self._manager(confirmation_window=3)
        assert not manager.is_in_cooldown(self.TS)


class TestBuildReasoning:
    def test_stable_insight_below_threshold(self):
        result = build_reasoning(
            risk_score=0.2,
            threshold=0.5,
            top_features=[{"feature": "intake_pressure_psi", "shap_value": 0.01}],
        )
        assert "normal parameters" in result["insight"].lower()

    def test_unstable_returns_domain_insight(self):
        result = build_reasoning(
            risk_score=0.9,
            threshold=0.5,
            top_features=[{"feature": "tank_level_roc", "shap_value": 0.5}],
        )
        assert "tank" in result["insight"].lower() or "Urgent" in result["insight"]


class TestConstructFeatures:
    def test_returns_correct_shape(self):
        from serve import TelemetryReading
        readings = [
            TelemetryReading(
                ts_ms=1700000000000,
                stream_type="pump",
                payload={"intake_pressure_psi": 65.0, "discharge_pressure_psi": 120.0},
            ),
        ]
        feature_columns = [
            "pump_intake_pressure_psi",
            "pump_discharge_pressure_psi",
            "pump_intake_pressure_psi_mean_10s",
        ]
        result = construct_features(readings, feature_columns)
        assert result.shape == (1, 3)

    def test_missing_features_filled_with_nan(self):
        from serve import TelemetryReading
        readings = [
            TelemetryReading(
                ts_ms=1700000000000,
                stream_type="pump",
                payload={"intake_pressure_psi": 65.0},
            ),
        ]
        feature_columns = ["pump_intake_pressure_psi", "nonexistent_feature"]
        result = construct_features(readings, feature_columns)
        assert result.shape == (1, 2)
        assert np.isnan(result[0, 1])


class TestModelState:
    def test_initial_state_not_ready(self):
        state = ModelState()
        assert state.ready is False
        assert state.pipeline is None
        assert state.threshold == 0.5

    def test_load_missing_files_raises(self, tmp_path):
        state = ModelState()
        with pytest.raises(FileNotFoundError):
            state.load(str(tmp_path))


# ---------------------------------------------------------------------------
# Integration test for /predict and health endpoints
# ---------------------------------------------------------------------------

class TestEndpoints:
    @pytest.fixture
    def client(self):
        """Create a test client with a mocked model state."""
        # Mock the model so we don't need real artifacts
        serve_module.model_state.ready = True
        serve_module.model_state.threshold = 0.5
        serve_module.model_state.metadata = {"version": "test_v1"}
        serve_module.model_state.feature_columns = [
            "pump_intake_pressure_psi",
            "pump_discharge_pressure_psi",
        ]

        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.predict_proba.return_value = np.array([[0.7, 0.3]])
        mock_pipeline.named_steps = {"model": MagicMock(), "imputer": None}
        serve_module.model_state.pipeline = mock_pipeline
        serve_module.model_state.explainer = None

        from serve import app
        return TestClient(app)

    def test_liveness(self, client):
        resp = client.get("/livez")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "alive"
        assert data["model_loaded"] is True

    def test_readiness(self, client):
        resp = client.get("/readyz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"

    def test_predict_returns_valid_response(self, client):
        payload = {
            "incident_id": "incident_test",
            "telemetry": [
                {
                    "ts_ms": 1700000000000,
                    "stream_type": "pump",
                    "payload": {
                        "intake_pressure_psi": 65.0,
                        "discharge_pressure_psi": 120.0,
                    },
                }
            ],
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "inference" in data
        assert "reasoning" in data
        assert "agent_protocol" in data
        assert 0.0 <= data["inference"]["risk_score"] <= 1.0
        assert isinstance(data["inference"]["is_unstable"], bool)
        assert data["model_version"] == "test_v1"

    def test_predict_empty_telemetry_rejected(self, client):
        payload = {
            "incident_id": "incident_test",
            "telemetry": [],
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_missing_incident_id_rejected(self, client):
        payload = {
            "telemetry": [
                {
                    "ts_ms": 1700000000000,
                    "stream_type": "pump",
                    "payload": {"intake_pressure_psi": 65.0},
                }
            ],
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_response_schema_fields(self, client):
        payload = {
            "incident_id": "incident_test",
            "telemetry": [
                {
                    "ts_ms": 1700000000000,
                    "stream_type": "pump",
                    "payload": {"intake_pressure_psi": 65.0},
                }
            ],
        }
        resp = client.post("/predict", json=payload)
        data = resp.json()
        # Check nested schema
        assert "risk_score" in data["inference"]
        assert "is_unstable" in data["inference"]
        assert "threshold_used" in data["inference"]
        assert "top_drivers" in data["reasoning"]
        assert "insight" in data["reasoning"]
        assert "action_state" in data["agent_protocol"]
        assert "suggested_action" in data["agent_protocol"]
        assert "escalation_required" in data["agent_protocol"]
        assert "human_override_required" in data["agent_protocol"]
        assert "justification" in data["agent_protocol"]
        assert "inference_time_ms" in data
