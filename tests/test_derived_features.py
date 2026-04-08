"""
tests/test_derived_features.py — Failure-scenario regression tests for
pressure_diff_roc and nozzle_pump_divergence.

Scenario: Hose-Burst Failure
-----------------------------
5 seconds of 1 Hz telemetry, three streams sampled simultaneously:

  t (s)  intake_psi  discharge_psi  nozzle_psi
  -----  ----------  -------------  ----------
    0       65.0         120.0        110.0
    1       64.0         120.0         95.0
    2       63.0         120.0         80.0
    3       62.0         120.0         65.0
    4       61.0         120.0         50.0   ← current_ts

Physical interpretation
  • Pump discharge is steady — the apparatus is still delivering full pressure.
  • Intake drops 1 PSI/s  — rising demand due to the burst pulling more flow.
  • Nozzle collapses 15 PSI/s — catastrophic pressure loss at the attack line.

Hand-derived expected values
-----------------------------
pressure_diff_roc
  diff_now  = dp(t=4) − ip(t=4) = 120.0 − 61.0 = 59.0 PSI
  diff_prev = dp(t=3) − ip(t=3) = 120.0 − 62.0 = 58.0 PSI   (shared prior ts)
  dt_sec    = (BASE_TS+4000 − BASE_TS+3000) / 1000 = 1.0 s
  roc       = (59.0 − 58.0) / 1.0 = +1.0 PSI/sec

nozzle_pump_divergence
  ratio_now  = nozzle(t=4) / dp(t=4) = 50.0 / 120.0 = 5/12
  ratio_prev = nozzle(t=3) / dp(t=3) = 65.0 / 120.0 = 13/24
               (anchored on most-recent prior nozzle ts, pump forward-filled)
  divergence = 5/12 − 13/24 = 10/24 − 13/24 = −3/24 = −0.125

If either feature returns 0.0, the test must fail — 0.0 during a dynamic
event means the prior lookup resolved to the same instant as the current
observation (a timestamp-alignment regression).
"""

from __future__ import annotations

import numpy as np
import pytest

from serve import TelemetryReading, construct_features

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_TS_MS: int = 1_700_000_000_000   # arbitrary epoch-ms anchor
TOLERANCE:  float = 1e-9

# Hand-derived expected values — see module docstring for full derivation.
EXPECTED_PRESSURE_DIFF_ROC:      float =  1.0      # PSI/sec
EXPECTED_NOZZLE_PUMP_DIVERGENCE: float = -0.125    # dimensionless ratio delta/step


# ---------------------------------------------------------------------------
# Scenario builder
# ---------------------------------------------------------------------------

def _build_hose_burst_readings() -> list[TelemetryReading]:
    """
    Return 10 TelemetryReading objects (5 pump + 5 nozzle, one pair per second).

    Payload keys are chosen to match _STREAM_KEY_MAP in serve.py so that
    construct_features resolves the correct internal column names:
      pump  : intake_pressure_psi  → pump_intake_pressure
              discharge_pressure_psi → pump_discharge_pressure
      nozzle: nozzle_pressure_psi  → nozzle_nozzle_pressure
    """
    intake_series:   list[float] = [65.0, 64.0, 63.0, 62.0, 61.0]
    nozzle_series:   list[float] = [110.0, 95.0, 80.0, 65.0, 50.0]
    discharge_psi:   float       = 120.0

    readings: list[TelemetryReading] = []
    for i, (ip, nz) in enumerate(zip(intake_series, nozzle_series)):
        ts = BASE_TS_MS + i * 1_000
        readings.append(
            TelemetryReading(
                ts_ms=ts,
                stream_type="pump",
                payload={
                    "intake_pressure_psi":    ip,
                    "discharge_pressure_psi": discharge_psi,
                },
            )
        )
        readings.append(
            TelemetryReading(
                ts_ms=ts,
                stream_type="nozzle",
                payload={"nozzle_pressure_psi": nz},
            )
        )
    return readings


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

class TestHoseBurstFailureScenario:
    """
    Regression suite for pressure_diff_roc and nozzle_pump_divergence under a
    hose-burst failure condition (steady pump, collapsing nozzle pressure).

    A single call to construct_features is made per test-class run; individual
    test methods each inspect one aspect of the result so failures are isolated
    and the error message points to the exact regression.
    """

    # Feature column list — only the two domain features under test are needed.
    # construct_features places them in the output vector in list order.
    FEATURE_COLUMNS: list[str] = [
        "pressure_diff_roc",
        "nozzle_pump_divergence",
    ]

    @pytest.fixture(scope="class")
    def features(self) -> dict[str, float]:
        """
        Run construct_features once on the failure scenario and return a
        {feature_name: value} dict for use by every test method in the class.
        """
        readings = _build_hose_burst_readings()
        vec = construct_features(readings, self.FEATURE_COLUMNS)
        return {col: float(vec[0, idx]) for idx, col in enumerate(self.FEATURE_COLUMNS)}

    # ------------------------------------------------------------------ #
    # pressure_diff_roc                                                   #
    # ------------------------------------------------------------------ #

    def test_pressure_diff_roc_is_not_nan(self, features: dict[str, float]) -> None:
        """
        Feature must be a real number when ≥2 pump readings exist.
        NaN means the ip_by_ts ∩ dp_by_ts intersection found no shared prior
        timestamp — a data-wiring or key-mapping bug.
        """
        assert not np.isnan(features["pressure_diff_roc"]), (
            "pressure_diff_roc is NaN. "
            "construct_features found no shared prior timestamp in the "
            "ip_by_ts / dp_by_ts intersection. "
            "Verify that 'intake_pressure_psi' and 'discharge_pressure_psi' "
            "map correctly through _STREAM_KEY_MAP."
        )

    def test_pressure_diff_roc_is_not_zero(self, features: dict[str, float]) -> None:
        """
        Intake pressure is dropping 1 PSI/s while discharge holds steady, so
        the pressure differential is widening.  A return of 0.0 means the
        prior differential equalled the current one — i.e. the prior lookup
        resolved to the *same* timestamp as current_ts, producing a zero delta.
        That is always a timestamp-alignment bug.
        """
        val = features["pressure_diff_roc"]
        assert val != 0.0, (
            f"pressure_diff_roc = {val!r} during a dynamic failure event. "
            f"Expected {EXPECTED_PRESSURE_DIFF_ROC} PSI/sec. "
            "A value of 0.0 indicates the shared_prior_ts lookup resolved to "
            "the current observation rather than a genuine prior reading."
        )

    def test_pressure_diff_roc_is_positive(self, features: dict[str, float]) -> None:
        """
        Discharge steady, intake falling → differential is growing → ROC > 0.
        A negative sign would indicate inverted columns or a sign convention
        reversal relative to features.py.
        """
        val = features["pressure_diff_roc"]
        assert val > 0.0, (
            f"pressure_diff_roc = {val:.6f}. Expected a positive value because "
            "discharge is steady while intake is falling (differential widens)."
        )

    def test_pressure_diff_roc_exact_value(self, features: dict[str, float]) -> None:
        """
        Full regression guard against off-by-one dt errors or wrong prev_ts.

        Derivation:
          diff_now  = 120.0 − 61.0 = 59.0 PSI
          diff_prev = 120.0 − 62.0 = 58.0 PSI   (t=3, most-recent shared prior)
          dt_sec    = 1.0 s
          roc       = (59.0 − 58.0) / 1.0 = +1.0 PSI/sec
        """
        val = features["pressure_diff_roc"]
        assert abs(val - EXPECTED_PRESSURE_DIFF_ROC) < TOLERANCE, (
            f"pressure_diff_roc = {val:.9f}, expected {EXPECTED_PRESSURE_DIFF_ROC:.9f}. "
            f"Absolute error {abs(val - EXPECTED_PRESSURE_DIFF_ROC):.2e} "
            f"exceeds tolerance {TOLERANCE}."
        )

    # ------------------------------------------------------------------ #
    # nozzle_pump_divergence                                              #
    # ------------------------------------------------------------------ #

    def test_nozzle_pump_divergence_is_not_nan(self, features: dict[str, float]) -> None:
        """
        Feature must be a real number when ≥2 nozzle readings and ≥1 pump
        discharge reading exist.  NaN means the prior-nozzle lookup or the
        pump forward-fill step failed to find a usable value.
        """
        assert not np.isnan(features["nozzle_pump_divergence"]), (
            "nozzle_pump_divergence is NaN. "
            "Check that 'nozzle_pressure_psi' resolves to 'nozzle_nozzle_pressure' "
            "and that dp_at_prev finds at least one pump discharge reading at or "
            "before the prior nozzle timestamp."
        )

    def test_nozzle_pump_divergence_is_not_zero(self, features: dict[str, float]) -> None:
        """
        Nozzle pressure is collapsing at 15 PSI/s while pump discharge is
        steady — the nozzle/pump ratio must be changing.  A return of 0.0
        means the prior ratio equals the current ratio, which directly
        contradicts the scenario.  This signals that prev_np_ts resolved to
        the same instant as current_ts (the prior filter `ts < current_ts`
        may have been dropped or inverted).
        """
        val = features["nozzle_pump_divergence"]
        assert val != 0.0, (
            f"nozzle_pump_divergence = {val!r} during a rapid nozzle-pressure "
            f"failure. Expected {EXPECTED_NOZZLE_PUMP_DIVERGENCE}. "
            "A value of 0.0 means the prior ratio lookup returned the same "
            "nozzle pressure as the current reading."
        )

    def test_nozzle_pump_divergence_is_negative(self, features: dict[str, float]) -> None:
        """
        Nozzle collapsing while pump is steady → ratio is shrinking → divergence < 0.
        A positive sign means the numerator/denominator columns are swapped or
        the diff direction is inverted relative to features.py.
        """
        val = features["nozzle_pump_divergence"]
        assert val < 0.0, (
            f"nozzle_pump_divergence = {val:.6f}. Expected a negative value "
            "because the nozzle/pump ratio is decreasing as nozzle pressure collapses."
        )

    def test_nozzle_pump_divergence_exact_value(self, features: dict[str, float]) -> None:
        """
        Full regression guard against cross-stream timestamp mis-alignment
        or a wrong forward-fill anchor.

        Derivation:
          ratio_now  = 50.0 / 120.0  = 5/12   ≈ 0.41667
          ratio_prev = 65.0 / 120.0  = 13/24  ≈ 0.54167
                       (nozzle anchored at t=3; pump forward-filled to t=3)
          divergence = 5/12 − 13/24 = 10/24 − 13/24 = −3/24 = −0.125
        """
        val = features["nozzle_pump_divergence"]
        assert abs(val - EXPECTED_NOZZLE_PUMP_DIVERGENCE) < TOLERANCE, (
            f"nozzle_pump_divergence = {val:.9f}, "
            f"expected {EXPECTED_NOZZLE_PUMP_DIVERGENCE:.9f}. "
            f"Absolute error {abs(val - EXPECTED_NOZZLE_PUMP_DIVERGENCE):.2e} "
            f"exceeds tolerance {TOLERANCE}."
        )

    # ------------------------------------------------------------------ #
    # Structural guard                                                    #
    # ------------------------------------------------------------------ #

    def test_feature_vector_shape(self, features: dict[str, float]) -> None:
        """Sanity check: construct_features must return both requested features."""
        assert set(features.keys()) == set(self.FEATURE_COLUMNS), (
            f"Feature vector keys {set(features.keys())} do not match "
            f"requested columns {set(self.FEATURE_COLUMNS)}."
        )
