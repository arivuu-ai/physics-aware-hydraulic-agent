"""
protocol_manager.py — AgentProtocolManager

Maintains per-incident temporal state for the agent protocol layer.
This class is the foundation for debouncing EMERGENCY_RESPONSE so that
a single noisy sensor spike never triggers an emergency dispatch.

It is intentionally decoupled from build_agent_protocol(): that function
still computes the instantaneous protocol from a risk score.  This class
observes the *history* of those decisions and will later gate whether an
EMERGENCY_RESPONSE is actually forwarded to the caller.

State managed
-------------
  _severity_history           — rolling deque of the last N SeverityLevel values,
                                 oldest-first.  N is configurable at construction
                                 time (default: DEFAULT_WINDOW).
  _last_emergency_ts_ms       — epoch-ms of the most recent EMERGENCY_RESPONSE
                                 emission; None if never emitted for this incident.
  _waiting_for_human_confirmation — True once an EMERGENCY_RESPONSE has been emitted
                                 and not yet acknowledged by a human operator.

Thread safety
-------------
All public methods acquire _lock before touching mutable state, matching the
same pattern used by TelemetryBuffer in serve.py.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from enum import Enum
from typing import List, Optional


logger = logging.getLogger("waterops.protocol_manager")


# ---------------------------------------------------------------------------
# SeverityLevel — ordered enumeration
# ---------------------------------------------------------------------------

class SeverityLevel(Enum):
    """
    Ordered severity levels, corresponding 1-to-1 with the ``priority`` field
    returned by build_agent_protocol() in serve.py.

    Ordering is defined explicitly (NORMAL < ELEVATED < HIGH < CRITICAL) so
    that AgentProtocolManager can reason about sustained vs. peak severity
    without relying on string comparisons.
    """

    NORMAL   = "NORMAL"
    ELEVATED = "ELEVATED"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"

    # ------------------------------------------------------------------
    # Numeric rank — used for comparison operators below
    # ------------------------------------------------------------------

    @property
    def rank(self) -> int:
        _ranks = {
            "NORMAL":   0,
            "ELEVATED": 1,
            "HIGH":     2,
            "CRITICAL": 3,
        }
        return _ranks[self.value]

    # ------------------------------------------------------------------
    # Rich comparison — allows  SeverityLevel.CRITICAL > SeverityLevel.HIGH
    # ------------------------------------------------------------------

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SeverityLevel):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SeverityLevel):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SeverityLevel):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SeverityLevel):
            return NotImplemented
        return self.rank >= other.rank

    def __str__(self) -> str:  # keeps log output clean
        return self.value


# ---------------------------------------------------------------------------
# AgentProtocolManager
# ---------------------------------------------------------------------------

class AgentProtocolManager:
    """
    Per-incident stateful observer for the agent protocol layer.

    Instantiate one per incident_id alongside the TelemetryBuffer, using the
    same _get_or_create_* factory pattern in serve.py.

    Parameters
    ----------
    window_size : int
        Number of consecutive severity observations to retain.  The rolling
        deque never grows beyond this size; the oldest entry is evicted when
        the window is full.  Default: DEFAULT_WINDOW (5).
    """

    DEFAULT_WINDOW: int = 5
    # Minimum number of consecutive CRITICAL observations required before
    # EMERGENCY_RESPONSE is allowed.  Exposed via WATEROPS_CONFIRMATION_WINDOW
    # environment variable in serve.py.
    DEFAULT_CONFIRMATION_WINDOW: int = 3
    # Duration (ms) after an EMERGENCY_RESPONSE during which subsequent
    # CRITICAL readings return EMERGENCY_RESPONSE_ACTIVE instead of
    # re-escalating.  Exposed via WATEROPS_COOLDOWN_SECONDS in serve.py.
    DEFAULT_COOLDOWN_MS: int = 60_000

    def __init__(
        self,
        window_size: int = DEFAULT_WINDOW,
        confirmation_window: int = DEFAULT_CONFIRMATION_WINDOW,
        cooldown_ms: int = DEFAULT_COOLDOWN_MS,
    ) -> None:
        if confirmation_window < 1:
            raise ValueError(
                f"confirmation_window must be ≥ 1, got {confirmation_window}"
            )
        if confirmation_window > window_size:
            raise ValueError(
                f"confirmation_window ({confirmation_window}) must be ≤ "
                f"window_size ({window_size})"
            )
        if cooldown_ms < 0:
            raise ValueError(
                f"cooldown_ms must be ≥ 0, got {cooldown_ms}"
            )
        self._window_size: int = window_size
        self._confirmation_window: int = confirmation_window
        self._cooldown_ms: int = cooldown_ms

        # Rolling history of the last window_size severity levels (oldest-first).
        # deque(maxlen=N) evicts from the left automatically — no manual pruning.
        self._severity_history: deque[SeverityLevel] = deque(maxlen=window_size)

        # Epoch-ms of the last EMERGENCY_RESPONSE emitted for this incident.
        # None means no emergency has ever been dispatched.
        self._last_emergency_ts_ms: Optional[int] = None

        # True once an EMERGENCY_RESPONSE is emitted; cleared by acknowledge().
        self._waiting_for_human_confirmation: bool = False

        self._lock: threading.Lock = threading.Lock()

    # ------------------------------------------------------------------
    # Mutation — called by the prediction pipeline
    # ------------------------------------------------------------------

    def record_severity(self, severity: SeverityLevel) -> None:
        """
        Append *severity* to the rolling history.

        The oldest entry is evicted automatically when the window is full.
        This method does NOT make any dispatching decision — it purely
        accumulates observations for later inspection.
        """
        with self._lock:
            self._severity_history.append(severity)
        logger.debug(
            "Recorded severity %s; history depth=%d/%d",
            severity,
            len(self._severity_history),
            self._window_size,
        )

    def mark_emergency_emitted(self, ts_ms: int) -> None:
        """
        Record that an EMERGENCY_RESPONSE was dispatched at *ts_ms*.

        Sets ``waiting_for_human_confirmation = True``.  Call this immediately
        after the EMERGENCY_RESPONSE protocol is sent to the caller so that
        subsequent duplicate EMERGENCY_RESPONSEs can be suppressed until an
        operator acknowledges.
        """
        with self._lock:
            self._last_emergency_ts_ms = ts_ms
            self._waiting_for_human_confirmation = True
        logger.info(
            "EMERGENCY_RESPONSE marked emitted at ts_ms=%d; "
            "waiting_for_human_confirmation=True",
            ts_ms,
        )

    def acknowledge_emergency(self) -> None:
        """
        Clear the ``waiting_for_human_confirmation`` flag.

        Call this when a human operator confirms receipt of the emergency alert
        (e.g. via a dedicated ``/acknowledge`` endpoint).  Does NOT reset the
        severity history or ``last_emergency_ts_ms`` — those are retained as
        an immutable audit record for post-incident review.
        """
        with self._lock:
            self._waiting_for_human_confirmation = False
        logger.info("Emergency acknowledged; waiting_for_human_confirmation=False")

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def waiting_for_human_confirmation(self) -> bool:
        """True if an EMERGENCY_RESPONSE has been emitted but not yet acknowledged."""
        with self._lock:
            return self._waiting_for_human_confirmation

    @property
    def last_emergency_ts_ms(self) -> Optional[int]:
        """Epoch-ms of the most recent EMERGENCY_RESPONSE, or None."""
        with self._lock:
            return self._last_emergency_ts_ms

    def severity_history(self) -> List[SeverityLevel]:
        """
        Return a snapshot of the rolling severity history, oldest-first.

        Returns a copy so callers cannot mutate internal state.
        """
        with self._lock:
            return list(self._severity_history)

    @property
    def window_size(self) -> int:
        """Maximum number of severity observations retained."""
        return self._window_size

    @property
    def confirmation_window(self) -> int:
        """
        Minimum number of consecutive CRITICAL observations required before
        ``is_emergency_confirmed()`` returns True.
        """
        return self._confirmation_window

    def is_emergency_confirmed(self) -> bool:
        """
        Return True if the last ``confirmation_window`` severity observations
        are ALL ``SeverityLevel.CRITICAL``; False otherwise.

        Also returns False if fewer than ``confirmation_window`` observations
        have been recorded — there is not yet enough history to be certain.

        This is the core consecutive-window gate: a single CRITICAL spike will
        never satisfy this check, so a transient noisy reading cannot trigger
        EMERGENCY_RESPONSE on its own.

        Examples
        --------
        confirmation_window=3, history=[CRITICAL, CRITICAL, NORMAL]  → False
        confirmation_window=3, history=[NORMAL, CRITICAL, CRITICAL, CRITICAL] → True
        confirmation_window=3, history=[CRITICAL, CRITICAL]           → False (< 3)
        """
        with self._lock:
            history = list(self._severity_history)
        n = self._confirmation_window
        if len(history) < n:
            return False
        return all(s == SeverityLevel.CRITICAL for s in history[-n:])

    @property
    def cooldown_ms(self) -> int:
        """
        Duration in milliseconds after an EMERGENCY_RESPONSE during which
        subsequent CRITICAL readings produce EMERGENCY_RESPONSE_ACTIVE instead
        of triggering a new escalation.
        """
        return self._cooldown_ms

    def is_in_cooldown(self, ts_ms: int) -> bool:
        """
        Return True if *ts_ms* falls within the cooldown window that started
        at the most recent ``mark_emergency_emitted()`` call.

        Specifically: ``last_emergency_ts_ms`` is set and
        ``ts_ms - last_emergency_ts_ms < cooldown_ms``.

        Returns False if no emergency has ever been emitted or if the cooldown
        period has fully elapsed.

        Parameters
        ----------
        ts_ms : int
            The timestamp of the current prediction cycle (epoch-ms).
        """
        with self._lock:
            if self._last_emergency_ts_ms is None:
                return False
            elapsed_ms = ts_ms - self._last_emergency_ts_ms
        in_cooldown = 0 <= elapsed_ms < self._cooldown_ms
        logger.debug(
            "is_in_cooldown: ts_ms=%d last_emergency=%d elapsed=%dms "
            "cooldown=%dms → %s",
            ts_ms,
            self._last_emergency_ts_ms,
            elapsed_ms,
            self._cooldown_ms,
            in_cooldown,
        )
        return in_cooldown

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"AgentProtocolManager("
                f"window={self._window_size}, "
                f"confirm={self._confirmation_window}, "
                f"cooldown_ms={self._cooldown_ms}, "
                f"history={[str(s) for s in self._severity_history]}, "
                f"last_emergency_ts_ms={self._last_emergency_ts_ms}, "
                f"waiting_for_confirmation={self._waiting_for_human_confirmation})"
            )

    def __len__(self) -> int:
        """Number of severity observations currently held."""
        with self._lock:
            return len(self._severity_history)
