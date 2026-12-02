"""
tests/test_protocol_safety.py — Protocol safety invariants

Two end-to-end safety scenarios that drive build_agent_protocol() through a
full prediction sequence and assert that the consecutive-window and cooldown
gates behave exactly as specified.

Scenarios
---------
test_incident_007_suppression
    10 NORMAL → 1 CRITICAL spike → 10 NORMAL.
    Invariant: the spike must be swallowed by the confirmation-window gate;
    PENDING_EMERGENCY_ESCALATION must NEVER appear and escalation_required must
    NEVER be True throughout the entire 21-prediction sequence.

test_sustained_emergency
    5 consecutive CRITICAL predictions, confirmation_window=3.
    Invariants:
      - predictions 1 and 2 are spike-suppressed → ELEVATED_MONITORING
      - prediction 3 (the Nth) fires the confirmed escalation →
        PENDING_EMERGENCY_ESCALATION with escalation_required=True
      - predictions 4 and 5 are rate-limited → EMERGENCY_RESPONSE_ACTIVE with
        escalation_required=False (cooldown window active)
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from typing import Any, Dict, List

from protocol_manager import AgentProtocolManager, SeverityLevel
from serve import build_agent_protocol


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

THRESHOLD: float = 0.5          # model decision boundary
NORMAL_SCORE: float = 0.10      # firmly NORMAL  (< THRESHOLD, < 0.6, < 0.8)
CRITICAL_SCORE: float = 0.90    # firmly CRITICAL (>= 0.8)

BASE_TS_MS: int = 1_700_000_000_000   # arbitrary epoch-ms anchor
STEP_MS: int = 1_000                  # 1-second cadence between predictions


def _run_sequence(
    scores: List[float],
    manager: AgentProtocolManager,
    base_ts_ms: int = BASE_TS_MS,
    step_ms: int = STEP_MS,
) -> List[Dict[str, Any]]:
    """
    Drive build_agent_protocol() through *scores* in order, returning the
    list of response dicts (one per prediction cycle).

    Timestamps advance by *step_ms* on every call so cooldown arithmetic is
    deterministic.
    """
    results: List[Dict[str, Any]] = []
    for i, score in enumerate(scores):
        ts_ms = base_ts_ms + i * step_ms
        result = build_agent_protocol(score, THRESHOLD, manager, ts_ms=ts_ms)
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Scenario 1 — Incident-007 spike suppression
# ---------------------------------------------------------------------------

class TestIncident007Suppression:
    """
    A single CRITICAL spike embedded in a long NORMAL run must never reach
    the escalation path.

    Sequence: 10 × NORMAL → 1 × CRITICAL → 10 × NORMAL   (21 cycles total)

    The confirmation window is set to its default (3 consecutive CRITICAL
    cycles required).  The single spike cannot satisfy this gate, so:
      - PENDING_EMERGENCY_ESCALATION must never appear.
      - escalation_required must always be False.
    """

    CONFIRMATION_WINDOW: int = AgentProtocolManager.DEFAULT_CONFIRMATION_WINDOW  # 3
    COOLDOWN_MS: int = AgentProtocolManager.DEFAULT_COOLDOWN_MS                  # 60 000

    @pytest.fixture(scope="class")
    def results(self) -> List[Dict[str, Any]]:
        scores: List[float] = (
            [NORMAL_SCORE] * 10
            + [CRITICAL_SCORE]          # single spike at index 10
            + [NORMAL_SCORE] * 10
        )
        assert len(scores) == 21, "Fixture must produce exactly 21 predictions"

        manager = AgentProtocolManager(
            window_size=max(self.CONFIRMATION_WINDOW, 5),
            confirmation_window=self.CONFIRMATION_WINDOW,
            cooldown_ms=self.COOLDOWN_MS,
        )
        return _run_sequence(scores, manager)

    # -- shape sanity ---------------------------------------------------------

    def test_sequence_length(self, results: List[Dict[str, Any]]) -> None:
        """All 21 prediction cycles must produce a response."""
        assert len(results) == 21

    def test_all_results_have_required_fields(
        self, results: List[Dict[str, Any]]
    ) -> None:
        required = {
            "action_state",
            "suggested_action",
            "escalation_required",
            "human_override_required",
            "justification",
        }
        for i, r in enumerate(results):
            missing = required - r.keys()
            assert not missing, f"Cycle {i}: missing fields {missing}"

    # -- core safety invariants -----------------------------------------------

    def test_emergency_escalation_never_fired(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        PENDING_EMERGENCY_ESCALATION must not appear at any index.

        A single CRITICAL spike (confirmation_window=3) cannot satisfy the
        consecutive-window gate, so the full escalation path is unreachable.
        """
        emergency_indices = [
            i
            for i, r in enumerate(results)
            if r["action_state"] == "PENDING_EMERGENCY_ESCALATION"
        ]
        assert emergency_indices == [], (
            f"PENDING_EMERGENCY_ESCALATION appeared at prediction indices "
            f"{emergency_indices} — spike suppression gate failed."
        )

    def test_escalation_required_never_true(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        escalation_required must be False for every cycle.

        NORMAL_SCORE (0.10) never reaches HIGH or CRITICAL severity.  The
        single CRITICAL spike is gated to ELEVATED_MONITORING (spike
        suppressed), which also carries escalation_required=False.
        """
        true_indices = [
            i for i, r in enumerate(results) if r["escalation_required"] is True
        ]
        assert true_indices == [], (
            f"escalation_required=True appeared at prediction indices "
            f"{true_indices} — these cycles should not escalate."
        )

    def test_emergency_response_active_never_fired(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        EMERGENCY_RESPONSE_ACTIVE must also never appear.

        Without a prior mark_emergency_emitted() call, the cooldown path is
        unreachable; this asserts that no spurious cooldown state leaks through.
        """
        active_indices = [
            i
            for i, r in enumerate(results)
            if r["action_state"] == "EMERGENCY_RESPONSE_ACTIVE"
        ]
        assert active_indices == [], (
            f"EMERGENCY_RESPONSE_ACTIVE appeared at prediction indices "
            f"{active_indices} — no emergency was emitted so cooldown cannot "
            f"be active."
        )

    # -- expected state of individual cycles ----------------------------------

    def test_normal_cycles_return_normal_operations(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """All 20 NORMAL-score cycles must return NORMAL_OPERATIONS."""
        normal_indices = list(range(0, 10)) + list(range(11, 21))
        for i in normal_indices:
            assert results[i]["action_state"] == "NORMAL_OPERATIONS", (
                f"Cycle {i} (NORMAL score): expected NORMAL_OPERATIONS, "
                f"got {results[i]['action_state']!r}"
            )

    def test_spike_cycle_is_elevated_monitoring(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        The single CRITICAL spike (index 10) must be suppressed to
        ELEVATED_MONITORING — not escalated.
        """
        spike_result = results[10]
        assert spike_result["action_state"] == "ELEVATED_MONITORING", (
            f"Spike at index 10: expected ELEVATED_MONITORING (suppressed), "
            f"got {spike_result['action_state']!r}"
        )

    def test_spike_justification_mentions_transient(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """Spike-suppression justification must reference the transient nature."""
        justification = results[10]["justification"].lower()
        assert "transient" in justification, (
            f"Expected 'transient' in spike justification, got: "
            f"{results[10]['justification']!r}"
        )

    def test_human_override_never_required(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """human_override_required must be False throughout — no emergency occurred."""
        override_indices = [
            i
            for i, r in enumerate(results)
            if r["human_override_required"] is True
        ]
        assert override_indices == [], (
            f"human_override_required=True appeared at indices {override_indices}."
        )


# ---------------------------------------------------------------------------
# Scenario 2 — Sustained emergency: confirmation then rate-limiting
# ---------------------------------------------------------------------------

class TestSustainedEmergency:
    """
    5 consecutive CRITICAL predictions with confirmation_window=3.

    Expected per-cycle outcome
    --------------------------
    Index  Score     Accumulated history   Expected action_state
    -----  --------  --------------------  ------------------------------
      0    CRITICAL  [C]                   ELEVATED_MONITORING  (1 < 3, suppressed)
      1    CRITICAL  [C, C]                ELEVATED_MONITORING  (2 < 3, suppressed)
      2    CRITICAL  [C, C, C]             PENDING_EMERGENCY_ESCALATION  (3 == N → fire)
      3    CRITICAL  [C, C, C, C]          EMERGENCY_RESPONSE_ACTIVE  (cooldown, 1 s elapsed)
      4    CRITICAL  [C, C, C, C, C]       EMERGENCY_RESPONSE_ACTIVE  (cooldown, 2 s elapsed)

    Cooldown is set to 60 000 ms; predictions are spaced 1 000 ms apart, so
    indices 3 and 4 are unambiguously within the cooldown window.
    """

    CONFIRMATION_WINDOW: int = 3          # N — explicit, not from default
    COOLDOWN_MS: int = 60_000             # 60 seconds
    TOTAL_CYCLES: int = 5
    ESCALATION_INDEX: int = CONFIRMATION_WINDOW - 1  # index 2 (0-based)

    @pytest.fixture(scope="class")
    def results(self) -> List[Dict[str, Any]]:
        scores: List[float] = [CRITICAL_SCORE] * self.TOTAL_CYCLES

        manager = AgentProtocolManager(
            window_size=self.TOTAL_CYCLES,   # window large enough to hold all
            confirmation_window=self.CONFIRMATION_WINDOW,
            cooldown_ms=self.COOLDOWN_MS,
        )
        return _run_sequence(scores, manager)

    # -- shape ----------------------------------------------------------------

    def test_sequence_length(self, results: List[Dict[str, Any]]) -> None:
        assert len(results) == self.TOTAL_CYCLES

    # -- pre-confirmation: spike suppression (indices 0 and 1) ---------------

    def test_first_critical_is_suppressed(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        Index 0: only 1 CRITICAL observation; confirmation_window=3 not met.
        Must be treated as a spike → ELEVATED_MONITORING.
        """
        assert results[0]["action_state"] == "ELEVATED_MONITORING", (
            f"Index 0: expected ELEVATED_MONITORING (spike suppressed), "
            f"got {results[0]['action_state']!r}"
        )
        assert results[0]["escalation_required"] is False
        assert results[0]["human_override_required"] is False

    def test_second_critical_is_suppressed(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        Index 1: only 2 consecutive CRITICAL observations; still below N=3.
        Must remain spike-suppressed → ELEVATED_MONITORING.
        """
        assert results[1]["action_state"] == "ELEVATED_MONITORING", (
            f"Index 1: expected ELEVATED_MONITORING (still below window), "
            f"got {results[1]['action_state']!r}"
        )
        assert results[1]["escalation_required"] is False
        assert results[1]["human_override_required"] is False

    # -- Nth prediction: confirmed escalation (index 2) ----------------------

    def test_nth_critical_fires_escalation(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        Index 2 (the Nth = 3rd consecutive CRITICAL) must fire the confirmed
        escalation → PENDING_EMERGENCY_ESCALATION.
        """
        assert results[self.ESCALATION_INDEX]["action_state"] == (
            "PENDING_EMERGENCY_ESCALATION"
        ), (
            f"Index {self.ESCALATION_INDEX}: expected PENDING_EMERGENCY_ESCALATION "
            f"after {self.CONFIRMATION_WINDOW} consecutive CRITICAL cycles, "
            f"got {results[self.ESCALATION_INDEX]['action_state']!r}"
        )

    def test_nth_escalation_required_is_true(
        self, results: List[Dict[str, Any]]
    ) -> None:
        assert results[self.ESCALATION_INDEX]["escalation_required"] is True, (
            f"Index {self.ESCALATION_INDEX}: escalation_required must be True "
            f"on confirmed emergency."
        )

    def test_nth_human_override_required_is_true(
        self, results: List[Dict[str, Any]]
    ) -> None:
        assert results[self.ESCALATION_INDEX]["human_override_required"] is True

    def test_nth_justification_mentions_consecutive_seconds(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        Justification must embed the confirmation_window count so operators
        understand why the escalation fired.
        """
        justification = results[self.ESCALATION_INDEX]["justification"]
        assert f"{self.CONFIRMATION_WINDOW}.0 consecutive seconds" in justification, (
            f"Expected '{self.CONFIRMATION_WINDOW}.0 consecutive seconds' in "
            f"justification, got: {justification!r}"
        )

    # -- post-escalation: cooldown rate-limiting (indices 3 and 4) -----------

    @pytest.mark.parametrize("idx", [3, 4])
    def test_post_escalation_cycles_are_rate_limited(
        self, results: List[Dict[str, Any]], idx: int
    ) -> None:
        """
        Indices 3 and 4 fall within the 60-second cooldown window
        (only 1 s and 2 s have elapsed respectively).  Re-escalation must be
        suppressed → EMERGENCY_RESPONSE_ACTIVE.
        """
        assert results[idx]["action_state"] == "EMERGENCY_RESPONSE_ACTIVE", (
            f"Index {idx}: expected EMERGENCY_RESPONSE_ACTIVE (rate-limited), "
            f"got {results[idx]['action_state']!r}"
        )

    @pytest.mark.parametrize("idx", [3, 4])
    def test_rate_limited_cycles_do_not_re_escalate(
        self, results: List[Dict[str, Any]], idx: int
    ) -> None:
        """During cooldown, escalation_required must be False (no re-dispatch)."""
        assert results[idx]["escalation_required"] is False, (
            f"Index {idx}: escalation_required must be False during cooldown "
            f"(re-escalation suppressed)."
        )

    @pytest.mark.parametrize("idx", [3, 4])
    def test_rate_limited_cycles_require_human_override(
        self, results: List[Dict[str, Any]], idx: int
    ) -> None:
        """
        human_override_required must stay True during cooldown — the operator
        must still resolve the active incident and call acknowledge_emergency().
        """
        assert results[idx]["human_override_required"] is True, (
            f"Index {idx}: human_override_required must remain True during "
            f"active cooldown."
        )

    # -- aggregate invariants across all 5 cycles ----------------------------

    def test_exactly_one_escalation_emitted(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        PENDING_EMERGENCY_ESCALATION must appear exactly once — at index 2.
        Indices 3 and 4 must use the cooldown path, not re-trigger the
        escalation.
        """
        escalation_indices = [
            i
            for i, r in enumerate(results)
            if r["action_state"] == "PENDING_EMERGENCY_ESCALATION"
        ]
        assert escalation_indices == [self.ESCALATION_INDEX], (
            f"Expected PENDING_EMERGENCY_ESCALATION exactly at index "
            f"[{self.ESCALATION_INDEX}], got {escalation_indices}."
        )

    def test_no_normal_operations_during_critical_run(
        self, results: List[Dict[str, Any]]
    ) -> None:
        """
        NORMAL_OPERATIONS must never appear when every risk score is CRITICAL
        (0.90 >> 0.8 threshold).
        """
        normal_indices = [
            i
            for i, r in enumerate(results)
            if r["action_state"] == "NORMAL_OPERATIONS"
        ]
        assert normal_indices == [], (
            f"NORMAL_OPERATIONS appeared at indices {normal_indices} during "
            f"an all-CRITICAL sequence."
        )
