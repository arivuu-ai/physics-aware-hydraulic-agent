"""
tests/test_feature_parity.py — Train/serve feature parity test

Strategy
--------
1.  Generate 75 rows of deterministic 1 Hz telemetry (three stream types).
2.  Push the same data through two paths:

    a. Training path  — WaterOpsFeatureEngine._resample_stream →
                        _merge_streams → _add_domain_features →
                        _add_rolling_features
                        (label attachment and warm-up filtering are skipped
                        because we want to inspect every row, including the
                        warm-up period.)

    b. Inference path — TelemetryBuffer + construct_features, fed one
                        *timestamp* at a time to simulate real-time streaming.

3.  Build a canonical {train_col → serve_col} mapping and compare values.

Scope of comparison
-------------------
Both pipelines compute:
  • Current sensor values  (e.g. pump_intake_pressure)
  • Rolling mean/std/min/max on raw sensor columns  (all three windows)
  • Domain features  (pressure_differential, tank_level_roc, …)

Training additionally computes rolling stats *on domain features*
(e.g. pressure_differential_mean_10s).  Those are intentionally excluded
from this test because the inference pipeline does not produce them yet;
that gap is tracked separately.

Warmup note — supply_residual_trend_* rows 1–29
-----------------------------------------------
Training's shift(1) plants a NaN at shifted[0].  When pandas rolling.apply
passes this NaN-containing window to np.polyfit, polyfit returns NaN for
rows 1–29 (while the NaN is still within the 30-second rolling window).
The inference pipeline has no such artifact: it simply passes fewer valid
readings to polyfit, triggering the `len(x) <= 1 → 0.0` fallback.

This divergence is an intentional training artifact that disappears at row 30
and is entirely moot in production because _filter_valid_rows discards the
first 60 seconds.  The parity test calls it out explicitly rather than
silently ignoring it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from features import WaterOpsFeatureEngine
from serve import TelemetryBuffer, TelemetryReading, construct_features

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOLERANCE: float = 1e-6
N_ROWS: int = 75          # > 60 so the 60 s window fills completely
BASE_TS_MS: int = 1_700_000_000_000

# Rows the training pipeline keeps after warm-up filtering (history_window=60 s).
# Features at these row indices are what the model was actually trained on.
WARMUP_ROWS: int = 60

# The longest supply_residual_trend window; NaN artifact clears at this index.
TREND_STABLE_ROW: int = 30

# ---------------------------------------------------------------------------
# Column name bridge
# ---------------------------------------------------------------------------

# Maps training-side raw column names (no stream-type prefix) to the
# inference-side names produced by construct_features / _STREAM_KEY_MAP.
_SENSOR_MAP: dict[str, str] = {
    "intakepressurepsi":    "pump_intake_pressure",
    "dischargepressurepsi": "pump_discharge_pressure",
    "tanklevelgal":         "pump_tank_level",
    "nozzlepressurepsi":    "nozzle_nozzle_pressure",
    "residualpressurepsi":  "supply_residual_pressure",
}

# Domain features share the same column name on both sides.
_DOMAIN_FEATURES: list[str] = [
    "pressure_differential",
    "pressure_diff_roc",
    "tank_level_roc",
    "tank_time_to_empty",
    "nozzle_pump_ratio",
    "nozzle_pump_divergence",
    "supply_residual_trend_10s",
    "supply_residual_trend_30s",
]

_WINDOW_LABELS: list[str] = ["10s", "30s", "60s"]
_STATS: list[str] = ["mean", "std", "min", "max"]


def _build_column_map() -> dict[str, str]:
    """
    Return {train_col: serve_col} for every feature that both pipelines
    compute.  Rolling stats on domain features are *excluded*.
    """
    mapping: dict[str, str] = dict(_SENSOR_MAP)
    for train_col, serve_col in _SENSOR_MAP.items():
        for stat in _STATS:
            for w in _WINDOW_LABELS:
                mapping[f"{train_col}_{stat}_{w}"] = f"{serve_col}_{stat}_{w}"
    for feat in _DOMAIN_FEATURES:
        mapping[feat] = feat
    return mapping


TRAIN_TO_SERVE: dict[str, str] = _build_column_map()

# Ordered list of serve-side feature names fed to construct_features.
SERVE_FEATURE_COLUMNS: list[str] = sorted(TRAIN_TO_SERVE.values())

# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------

def _stream_dataframes() -> dict[str, pd.DataFrame]:
    """
    Return per-stream DataFrames with deterministic 1 Hz values.

    Linear trends are chosen so every domain feature is non-trivial:
    • intake/discharge differ  → pressure_differential varies
    • tank drains              → tank_level_roc = -2.0, time_to_empty finite
    • nozzle < discharge       → nozzle_pump_ratio < 1
    • residual declines        → supply_residual_trend slopes are negative
    """
    pump_rows: list[dict[str, Any]] = []
    nozzle_rows: list[dict[str, Any]] = []
    supply_rows: list[dict[str, Any]] = []

    for i in range(N_ROWS):
        ts = BASE_TS_MS + i * 1000
        pump_rows.append({
            "incident_id":        "parity_test",
            "tsms":               ts,
            "intakepressurepsi":   60.0 + 0.10 * i,
            "dischargepressurepsi": 120.0 + 0.20 * i,
            "tanklevelgal":        500.0 -  2.0 * i,
        })
        nozzle_rows.append({
            "incident_id":     "parity_test",
            "tsms":            ts,
            "nozzlepressurepsi": 100.0 + 0.05 * i,
        })
        supply_rows.append({
            "incident_id":       "parity_test",
            "tsms":              ts,
            "residualpressurepsi": 80.0 - 0.30 * i,
        })

    return {
        "pump":   pd.DataFrame(pump_rows),
        "nozzle": pd.DataFrame(nozzle_rows),
        "supply": pd.DataFrame(supply_rows),
    }


# ---------------------------------------------------------------------------
# Pipeline runners
# ---------------------------------------------------------------------------

def _run_training_pipeline(
    stream_dfs: dict[str, pd.DataFrame], tmp_path: Path
) -> pd.DataFrame:
    """
    Write per-stream parquets and run the WaterOpsFeatureEngine steps that
    produce the feature matrix, without label attachment or warm-up filtering.

    Returns a DataFrame sorted by tsms with one row per timestamp.
    """
    for stype, df in stream_dfs.items():
        df.to_parquet(tmp_path / f"{stype}.parquet", index=False, engine="pyarrow")

    engine = WaterOpsFeatureEngine(
        curated_dir=str(tmp_path),
        window_sizes=[10, 30, 60],
        history_window_sec=0,
        log_level="WARNING",
    )

    streams: dict[str, pd.DataFrame] = {}
    for stype in ["pump", "nozzle", "supply"]:
        raw = engine._load_stream(stype)
        if not raw.empty:
            streams[stype] = engine._resample_stream(raw, stype)

    merged = engine._merge_streams(streams)
    # Order matters: domain features are computed before rolling features so
    # rolling stats on domain columns are also produced (we test only the
    # raw-sensor rolling stats + domain point values here).
    merged = engine._add_domain_features(merged)
    merged = engine._add_rolling_features(merged)
    return merged.sort_values("tsms").reset_index(drop=True)


def _run_serve_pipeline(
    stream_dfs: dict[str, pd.DataFrame],
) -> dict[int, dict[str, float]]:
    """
    Convert each stream DataFrame to TelemetryReading objects and feed them
    one *timestamp* at a time into a TelemetryBuffer.  construct_features is
    called after every timestamp so the result mirrors what /predict would
    return in a live streaming scenario.

    Returns {ts_ms: {serve_col: value}}.
    """
    # Maps raw parquet column → API payload key, per stream type.
    _PAYLOAD_MAP: dict[str, dict[str, str]] = {
        "pump": {
            "intakepressurepsi":    "intake_pressure_psi",
            "dischargepressurepsi": "discharge_pressure_psi",
            "tanklevelgal":         "tank_level_gal",
        },
        "nozzle": {
            "nozzlepressurepsi":  "nozzle_pressure_psi",
        },
        "supply": {
            "residualpressurepsi": "residual_pressure_psi",
        },
    }

    # Collect all readings keyed by timestamp so every stream's readings
    # for a given second are added to the buffer together before we compute.
    readings_by_ts: dict[int, list[TelemetryReading]] = {}
    for stype, df in stream_dfs.items():
        pmap = _PAYLOAD_MAP[stype]
        for _, row in df.iterrows():
            ts = int(row["tsms"])
            payload = {
                pk: float(row[rc])
                for rc, pk in pmap.items()
                if rc in row.index and pd.notna(row[rc])
            }
            if payload:
                readings_by_ts.setdefault(ts, []).append(
                    TelemetryReading(ts_ms=ts, stream_type=stype, payload=payload)
                )

    buf = TelemetryBuffer()
    results: dict[int, dict[str, float]] = {}

    for ts in sorted(readings_by_ts):
        for reading in readings_by_ts[ts]:
            buf.add(reading)

        vec = construct_features(buf.get_all(), SERVE_FEATURE_COLUMNS)
        results[ts] = {
            col: float(vec[0, idx])
            for idx, col in enumerate(SERVE_FEATURE_COLUMNS)
        }

    return results


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------

def _compare_rows(
    train_df: pd.DataFrame,
    serve_results: dict[int, dict[str, float]],
    *,
    start_row: int = 0,
    end_row: int | None = None,
    include_features: set[str] | None = None,
    exclude_features: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Compare training and serve feature values row-by-row.

    ``include_features``  — if given, compare only train_cols in this set
    ``exclude_features``  — if given, skip train_cols in this set

    Returns a list of mismatch dicts, one per (row, feature) pair that fails.
    An empty list means perfect parity within TOLERANCE.
    """
    mismatches: list[dict[str, Any]] = []
    end = end_row if end_row is not None else len(train_df)

    for idx in range(start_row, end):
        train_row = train_df.iloc[idx]
        ts = int(train_row["tsms"])
        serve_row = serve_results.get(ts, {})

        for train_col, serve_col in TRAIN_TO_SERVE.items():
            if include_features is not None and train_col not in include_features:
                continue
            if exclude_features is not None and train_col in exclude_features:
                continue

            t_val = train_row.get(train_col, np.nan)
            s_val = serve_row.get(serve_col, np.nan)

            t_nan = pd.isna(t_val)
            s_nan = pd.isna(s_val)

            if t_nan and s_nan:
                continue  # both NaN → match

            if t_nan != s_nan:
                mismatches.append({
                    "row":       idx,
                    "ts_ms":     ts,
                    "feature":   serve_col,
                    "train_col": train_col,
                    "train_val": t_val,
                    "serve_val": s_val,
                    "delta":     "NaN mismatch",
                })
                continue

            delta = abs(float(t_val) - float(s_val))
            if delta > TOLERANCE:
                mismatches.append({
                    "row":       idx,
                    "ts_ms":     ts,
                    "feature":   serve_col,
                    "train_col": train_col,
                    "train_val": float(t_val),
                    "serve_val": float(s_val),
                    "delta":     f"{delta:.6e}",
                })

    return mismatches


def _mismatch_report(mismatches: list[dict[str, Any]]) -> str:
    """Format a human-readable table of feature mismatches for pytest output."""
    col_w = 46
    header = (
        f"{'row':>5}  {'feature':<{col_w}}  "
        f"{'train_val':>20}  {'serve_val':>20}  {'delta':>14}"
    )
    sep = "─" * len(header)
    lines = [
        f"\n{len(mismatches)} feature parity failure(s):\n",
        header,
        sep,
    ]
    for m in mismatches[:50]:   # cap output for very large failures
        lines.append(
            f"{m['row']:>5}  {m['feature']:<{col_w}}  "
            f"{str(m['train_val']):>20}  {str(m['serve_val']):>20}  "
            f"{str(m['delta']):>14}"
        )
    if len(mismatches) > 50:
        lines.append(f"  … and {len(mismatches) - 50} more.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestFeatureParity:
    """End-to-end parity between features.py (train) and serve.py (inference)."""

    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------

    @pytest.fixture(scope="class")
    def pipeline_outputs(self, tmp_path_factory):
        """
        Compute both pipeline outputs once per test class to avoid redundant
        I/O and CPU work across test methods.
        """
        tmp_path = tmp_path_factory.mktemp("parity")
        stream_dfs = _stream_dataframes()
        train_df   = _run_training_pipeline(stream_dfs, tmp_path)
        serve_map  = _run_serve_pipeline(stream_dfs)
        return train_df, serve_map

    # ------------------------------------------------------------------
    # Structural / alignment tests
    # ------------------------------------------------------------------

    def test_training_produces_expected_row_count(self, pipeline_outputs):
        """Training pipeline must produce exactly N_ROWS (no rows dropped without labels)."""
        train_df, _, = pipeline_outputs
        assert len(train_df) == N_ROWS, (
            f"Expected {N_ROWS} training rows, got {len(train_df)}"
        )

    def test_serve_produces_feature_for_every_timestamp(self, pipeline_outputs):
        """construct_features must produce a result for every training timestamp."""
        train_df, serve_map = pipeline_outputs
        missing = [
            ts for ts in train_df["tsms"].tolist()
            if ts not in serve_map
        ]
        assert not missing, (
            f"{len(missing)} training timestamps absent from serve output: "
            f"{missing[:5]}…"
        )

    # ------------------------------------------------------------------
    # Warm-up / shift-guard behaviour
    # ------------------------------------------------------------------

    def test_first_row_rolling_features_are_nan_in_both(self, pipeline_outputs):
        """
        At row 0 (no prior history) all rolling stats must be NaN in both
        pipelines.  This verifies the shift(1) leakage guard fires correctly.
        """
        train_df, serve_map = pipeline_outputs
        first_ts  = int(train_df.iloc[0]["tsms"])
        train_row = train_df.iloc[0]
        serve_row = serve_map[first_ts]

        rolling_train_cols = {
            tc for tc in TRAIN_TO_SERVE
            if any(f"_{stat}_" in tc for stat in _STATS)
        }
        for train_col in rolling_train_cols:
            serve_col = TRAIN_TO_SERVE[train_col]
            assert pd.isna(train_row.get(train_col, np.nan)), (
                f"Training {train_col} should be NaN at row 0 (shift guard)"
            )
            assert pd.isna(serve_row.get(serve_col, np.nan)), (
                f"Serve {serve_col} should be NaN at row 0 (no prior history)"
            )

    # ------------------------------------------------------------------
    # Rolling stat parity
    # ------------------------------------------------------------------

    def test_rolling_mean_parity_post_warmup(self, pipeline_outputs):
        """
        After the 60-second warm-up every _mean_* feature must match to
        TOLERANCE.  This is the most critical check: it validates time-based
        windowing, the shift(1) guard, and aggregation equivalence.
        """
        train_df, serve_map = pipeline_outputs
        mean_cols = {tc for tc in TRAIN_TO_SERVE if "_mean_" in tc}
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=WARMUP_ROWS,
            include_features=mean_cols,
        )
        assert not mismatches, _mismatch_report(mismatches)

    def test_rolling_std_parity_post_warmup(self, pipeline_outputs):
        """
        std uses ddof=1 in training (pandas default) and ddof=1 in the
        refactored construct_features (explicit).  This test catches any
        remaining ddof divergence.
        """
        train_df, serve_map = pipeline_outputs
        std_cols = {tc for tc in TRAIN_TO_SERVE if "_std_" in tc}
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=WARMUP_ROWS,
            include_features=std_cols,
        )
        assert not mismatches, _mismatch_report(mismatches)

    def test_rolling_min_max_parity_post_warmup(self, pipeline_outputs):
        """_min_* and _max_* features must match after the warm-up period."""
        train_df, serve_map = pipeline_outputs
        min_max_cols = {
            tc for tc in TRAIN_TO_SERVE
            if "_min_" in tc or "_max_" in tc
        }
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=WARMUP_ROWS,
            include_features=min_max_cols,
        )
        assert not mismatches, _mismatch_report(mismatches)

    def test_rolling_stats_during_warmup_no_nan_mismatch(self, pipeline_outputs):
        """
        During warm-up (rows 0–59) rolling mean/min/max must not have a NaN
        vs non-NaN mismatch.  Training's pandas rolling skips NaN identically
        to inference omitting values without prior history.

        (std is excluded here because n=1 NaN behaviour differs slightly:
        both produce NaN but via different code paths; the post-warmup test
        covers it definitively.)
        """
        train_df, serve_map = pipeline_outputs
        rolling_excl_std = {
            tc for tc in TRAIN_TO_SERVE
            if any(f"_{s}_" in tc for s in ("mean", "min", "max"))
        }
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=0,
            end_row=WARMUP_ROWS,
            include_features=rolling_excl_std,
        )
        assert not mismatches, _mismatch_report(mismatches)

    # ------------------------------------------------------------------
    # Domain feature parity
    # ------------------------------------------------------------------

    def test_domain_features_parity_post_first_row(self, pipeline_outputs):
        """
        From row 1 onwards, all domain features
        (pressure_differential, tank_level_roc, nozzle_pump_ratio, …) must
        match TOLERANCE.

        Row 0 is skipped because diff()-derived features (roc, divergence)
        are NaN at the first observation in both pipelines; that is tested
        separately below.
        """
        train_df, serve_map = pipeline_outputs
        domain_cols = set(_DOMAIN_FEATURES) - {
            "supply_residual_trend_10s",
            "supply_residual_trend_30s",
        }
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=1,
            include_features=domain_cols,
        )
        assert not mismatches, _mismatch_report(mismatches)

    def test_diff_domain_features_are_nan_at_row_zero(self, pipeline_outputs):
        """
        pressure_diff_roc, tank_level_roc, and nozzle_pump_divergence must be
        NaN at row 0 in both pipelines (no predecessor to diff against).
        """
        train_df, serve_map = pipeline_outputs
        first_ts  = int(train_df.iloc[0]["tsms"])
        serve_row = serve_map[first_ts]
        train_row = train_df.iloc[0]

        diff_features = [
            "pressure_diff_roc",
            "tank_level_roc",
            "nozzle_pump_divergence",
        ]
        for feat in diff_features:
            assert pd.isna(train_row.get(feat, np.nan)), (
                f"Training {feat} should be NaN at row 0"
            )
            assert pd.isna(serve_row.get(feat, np.nan)), (
                f"Serve {feat} should be NaN at row 0"
            )

    def test_supply_residual_trend_parity_after_window_fills(self, pipeline_outputs):
        """
        supply_residual_trend_10s and supply_residual_trend_30s must match
        once the longest trend window (30 s) has fully filled and training's
        shifted NaN has rotated out of both windows.

        Rows 0–29 are intentionally excluded: training's shift(1) NaN causes
        np.polyfit to return NaN during that range (the NaN is still inside the
        rolling window), while inference returns 0.0 or a valid slope. This
        is a known warm-up artifact that _filter_valid_rows discards in
        production; it does not affect the model's training data.
        """
        train_df, serve_map = pipeline_outputs
        trend_cols = {"supply_residual_trend_10s", "supply_residual_trend_30s"}
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=TREND_STABLE_ROW,
            include_features=trend_cols,
        )
        assert not mismatches, _mismatch_report(mismatches)

    def test_supply_residual_trend_warmup_artifact_documented(self, pipeline_outputs):
        """
        Confirm the known warm-up artifact: in training, supply_residual_trend_*
        returns NaN for rows 1–29 (polyfit receives training's shifted NaN).
        In inference, construct_features returns 0.0 (len<=1 fallback) or a
        valid slope.  After TREND_STABLE_ROW the artifact is gone.

        This test *documents* the gap rather than asserting a failure, so it
        passes regardless.  If a future refactor of features.py removes this
        artifact the test should be updated to expect full-range parity.
        """
        train_df, serve_map = pipeline_outputs
        trend_cols = {"supply_residual_trend_10s", "supply_residual_trend_30s"}

        warmup_mismatches = _compare_rows(
            train_df, serve_map,
            start_row=1,
            end_row=TREND_STABLE_ROW,
            include_features=trend_cols,
        )
        post_warmup_mismatches = _compare_rows(
            train_df, serve_map,
            start_row=TREND_STABLE_ROW,
            include_features=trend_cols,
        )

        # Document: there IS divergence during warm-up.
        assert warmup_mismatches, (
            "Expected supply_residual_trend warmup divergence (rows 1–29) "
            "but none found — the training pipeline may have changed. "
            "Update TREND_STABLE_ROW and this test."
        )
        # But NOT after the window fills.
        assert not post_warmup_mismatches, (
            "supply_residual_trend divergence persists beyond row "
            f"{TREND_STABLE_ROW}:\n" + _mismatch_report(post_warmup_mismatches)
        )

    # ------------------------------------------------------------------
    # Full-vector parity (catch-all)
    # ------------------------------------------------------------------

    def test_full_vector_parity_post_warmup(self, pipeline_outputs):
        """
        Post-warmup gold standard: every feature in TRAIN_TO_SERVE must match
        within TOLERANCE for rows WARMUP_ROWS … N_ROWS-1.

        Excludes supply_residual_trend_* rows 0–29 (covered by the
        targeted trend test above); all other features are included.

        This is the primary regression guard: a future change to either
        features.py or serve.py that silently breaks numerical parity will
        be caught here with a precise per-feature diagnostic.
        """
        train_df, serve_map = pipeline_outputs
        mismatches = _compare_rows(
            train_df, serve_map,
            start_row=WARMUP_ROWS,
            # supply_residual_trend is stable post-warmup so include it.
        )
        assert not mismatches, _mismatch_report(mismatches)
