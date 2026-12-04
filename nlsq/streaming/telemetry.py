"""Telemetry for monitoring defense layer activations.

This module provides telemetry tracking for the 4-layer defense strategy
used during L-BFGS warmup in the adaptive hybrid streaming optimizer.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import deque

__all__ = [
    "DefenseLayerTelemetry",
    "get_defense_telemetry",
    "reset_defense_telemetry",
]


class DefenseLayerTelemetry:
    """Telemetry for monitoring 4-layer defense strategy activations.

    Tracks when each defense layer is triggered during warmup to help
    with production monitoring and tuning. This class maintains thread-safe
    statistics that can be queried or exported for monitoring dashboards.

    The 4 layers tracked are:
        - Layer 1: Warm start detection (skips warmup)
        - Layer 2: Adaptive step size selection (refinement/careful/exploration)
        - Layer 3: Cost-increase guard (aborts warmup if loss increases)
        - Layer 4: Step clipping (limits update magnitude)

    Attributes
    ----------
    layer1_warm_start_triggers : int
        Count of warm start detection activations (warmup skipped)
    layer2_lr_mode_counts : dict[str, int]
        Counts per LR mode: {"refinement": n, "careful": m, "exploration": k}
    layer3_cost_guard_triggers : int
        Count of cost-increase guard aborts
    layer4_clip_triggers : int
        Count of step clipping activations
    total_warmup_calls : int
        Total number of warmup phase executions
    total_lbfgs_iterations : int
        Total number of L-BFGS steps taken across all warmups
    lbfgs_line_search_failures : int
        Raw line-search-failure events (one step can be reported twice)
    lbfgs_line_search_failed_steps : int
        Distinct L-BFGS steps with a reported line-search failure
    """

    def __init__(self) -> None:
        """Initialize telemetry with zeroed counters."""
        self._lock = threading.RLock()
        # Warmup tokens stay unique across reset(): a warmup that is still live
        # keeps its token, which a restarted counter would hand out again.
        self._token_seq: int = 0
        # Tokens of warmups that started and have not called record_warmup_end.
        self._live_warmups: set[int] = set()
        self._generation: int = 0  # number of resets
        self.reset()

    def reset(self) -> None:
        """Reset the counters.

        Warmups still in flight stay counted in ``total_warmup_calls``: they can
        still report per-warmup events, which must not exceed their denominator.
        """
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        """Reset counters; caller must hold self._lock."""
        self._generation += 1
        self.layer1_warm_start_triggers: int = 0
        self.layer2_lr_mode_counts: dict[str, int] = {
            "refinement": 0,
            "careful": 0,
            "exploration": 0,
            "fixed": 0,
        }
        self.layer3_cost_guard_triggers: int = 0
        self.layer4_clip_triggers: int = 0
        self.total_warmup_calls: int = len(self._live_warmups)

        # L-BFGS-specific telemetry counters
        self.lbfgs_history_buffer_fill_events: int = 0
        self.lbfgs_line_search_failures: int = 0
        self.total_lbfgs_iterations: int = 0
        self.lbfgs_line_search_failed_steps: int = 0
        # Steps already counted as failed, per warmup token: the exception path and the
        # deferred loss-increase check can both report a step, in either order.
        self._failed_steps: dict[int, set[int]] = {}
        # Failures reported by a warmup that began before this reset belong to the
        # old counters; counting them against the new denominator exceeds 100%.
        self._first_valid_token: int = self._token_seq + 1

        # Detailed event log (last N events)
        self._max_events: int = 1000
        self._event_log: deque[dict] = deque(maxlen=self._max_events)

    def record_warmup_start(self) -> int:
        """Record start of a warmup phase; return its token.

        Pass the token as ``warmup=`` to :meth:`record_lbfgs_line_search_failure` so
        concurrent warmups are told apart.

        Returns
        -------
        int
            Token identifying this warmup.
        """
        with self._lock:
            self.total_warmup_calls += 1
            self._token_seq += 1
            self._live_warmups.add(self._token_seq)
            return self._token_seq

    def record_warmup_end(self, token: int | None) -> None:
        """Mark a warmup finished so its de-duplication state may be evicted.

        Parameters
        ----------
        token : int or None
            Token returned by :meth:`record_warmup_start`.
        """
        with self._lock:
            self._live_warmups.discard(token)

    def record_lbfgs_iteration(self) -> int:
        """Record one L-BFGS step (denominator of the per-iteration rates).

        Returns
        -------
        int
            Reset generation the step was counted in. Pass it as ``generation=``
            to :meth:`record_layer4_clip` for the same step.
        """
        with self._lock:
            self.total_lbfgs_iterations += 1
            return self._generation

    def record_layer1_trigger(self, relative_loss: float, threshold: float) -> None:
        """Record Layer 1 warm start detection trigger.

        Parameters
        ----------
        relative_loss : float
            Relative loss that triggered warm start
        threshold : float
            Threshold value that was exceeded
        """
        with self._lock:
            self.layer1_warm_start_triggers += 1
            self._log_event_locked(
                "layer1_warm_start",
                {"relative_loss": relative_loss, "threshold": threshold},
            )

    def record_layer2_lr_mode(self, mode: str, relative_loss: float) -> None:
        """Record Layer 2 adaptive LR mode selection.

        Parameters
        ----------
        mode : str
            Selected LR mode: "refinement", "careful", "exploration", or "fixed"
        relative_loss : float
            Relative loss that determined the mode
        """
        with self._lock:
            if mode in self.layer2_lr_mode_counts:
                self.layer2_lr_mode_counts[mode] += 1
            self._log_event_locked(
                "layer2_lr_mode",
                {"mode": mode, "relative_loss": relative_loss},
            )

    def record_layer3_trigger(
        self,
        cost_ratio: float,
        tolerance: float,
        iteration: int,
    ) -> None:
        """Record Layer 3 cost-increase guard trigger.

        Parameters
        ----------
        cost_ratio : float
            Cost increase ratio that triggered the guard
        tolerance : float
            Tolerance threshold that was exceeded
        iteration : int
            Iteration number when triggered
        """
        with self._lock:
            self.layer3_cost_guard_triggers += 1
            self._log_event_locked(
                "layer3_cost_guard",
                {
                    "cost_ratio": cost_ratio,
                    "tolerance": tolerance,
                    "iteration": iteration,
                },
            )

    def record_layer4_clip(
        self, original_norm: float, max_norm: float, generation: int | None = None
    ) -> None:
        """Record Layer 4 step clipping activation.

        Parameters
        ----------
        original_norm : float
            Original update norm before clipping
        max_norm : float
            Maximum allowed norm (clipping threshold)
        generation : int, optional
            Value returned by :meth:`record_lbfgs_iteration` for the clipped step.
            The clip is dropped if the counters were reset since, because its step
            is no longer counted. Default: always count it.
        """
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self.layer4_clip_triggers += 1
            self._log_event_locked(
                "layer4_clip",
                {"original_norm": original_norm, "max_norm": max_norm},
            )

    def record_lbfgs_history_fill(self, iteration: int) -> None:
        """Record L-BFGS history buffer fill event.

        Called when the L-BFGS history buffer becomes fully populated,
        signaling transition from cold start to full L-BFGS mode.

        Parameters
        ----------
        iteration : int
            Iteration number when history buffer filled
        """
        with self._lock:
            self.lbfgs_history_buffer_fill_events += 1
            self._log_event_locked(
                "lbfgs_history_fill",
                {"iteration": iteration},
            )

    def record_lbfgs_line_search_failure(
        self,
        iteration: int,
        reason: str = "",
        warmup: int | None = None,
    ) -> None:
        """Record L-BFGS line search failure event.

        Called when the L-BFGS line search fails to find an acceptable step.

        Parameters
        ----------
        iteration : int
            Iteration number when line search failed
        reason : str, optional
            Reason for line search failure
        warmup : int, optional
            Token returned by :meth:`record_warmup_start` for the reporting warmup; a
            step is counted once per ``(warmup, iteration)``. Default: the most recent
            warmup, which is only right when warmups do not overlap.
        """
        with self._lock:
            if warmup is not None and warmup < self._first_valid_token:
                return
            self.lbfgs_line_search_failures += 1
            token = self._token_seq if warmup is None else warmup
            seen = self._failed_steps.setdefault(token, set())
            for old in [
                t
                for t in self._failed_steps
                if t < token - 64 and t not in self._live_warmups
            ]:
                del self._failed_steps[old]  # bounded: finished, long-past warmups
            if iteration not in seen:
                seen.add(iteration)
                self.lbfgs_line_search_failed_steps += 1
            self._log_event_locked(
                "lbfgs_line_search_failure",
                {"iteration": iteration, "reason": reason},
            )

    def _log_event_locked(self, event_type: str, data: dict) -> None:
        """Log an event with timestamp. Caller must hold self._lock.

        Parameters
        ----------
        event_type : str
            Type of event
        data : dict
            Event data
        """
        event = {"type": event_type, "timestamp": time.time(), "data": data}
        self._event_log.append(event)

    def get_trigger_rates(self) -> dict[str, float]:
        """Get trigger rates as true percentages (0-100) of their own event count.

        Denominators:

        - per-warmup events (``layer1``, ``layer2_*``, ``layer3``,
          ``lbfgs_history_buffer_fill``): ``total_warmup_calls``
        - per-L-BFGS-step events (``layer4_clip``, ``lbfgs_line_search_failure``,
          the latter counting distinct failed steps): ``total_lbfgs_iterations``

        Returns
        -------
        dict[str, float]
            Trigger rates for each layer as percentages (0-100)
        """
        with self._lock:

            def pct(n: int, d: int) -> float:
                # events recorded without a step generation/warmup token can
                # straddle a reset()
                return min(100.0, 100.0 * n / d) if d > 0 else 0.0

            calls = self.total_warmup_calls
            iters = self.total_lbfgs_iterations
            modes = self.layer2_lr_mode_counts
            return {
                "layer1_warm_start_rate": pct(self.layer1_warm_start_triggers, calls),
                "layer2_refinement_rate": pct(modes["refinement"], calls),
                "layer2_careful_rate": pct(modes["careful"], calls),
                "layer2_exploration_rate": pct(modes["exploration"], calls),
                "layer2_fixed_rate": pct(modes["fixed"], calls),
                "layer3_cost_guard_rate": pct(self.layer3_cost_guard_triggers, calls),
                "layer4_clip_rate": pct(self.layer4_clip_triggers, iters),
                "lbfgs_history_buffer_fill_rate": pct(
                    self.lbfgs_history_buffer_fill_events, calls
                ),
                "lbfgs_line_search_failure_rate": pct(
                    self.lbfgs_line_search_failed_steps, iters
                ),
            }

    def get_summary(self) -> dict:
        """Get summary statistics for all defense layers.

        Returns
        -------
        dict
            Summary with counts and rates for each layer
        """
        with self._lock:
            rates = self.get_trigger_rates()
            return {
                "total_warmup_calls": self.total_warmup_calls,
                "layer1": {
                    "name": "warm_start_detection",
                    "triggers": self.layer1_warm_start_triggers,
                    "rate_pct": rates["layer1_warm_start_rate"],
                },
                "layer2": {
                    "name": "adaptive_lr_selection",
                    "mode_counts": self.layer2_lr_mode_counts.copy(),
                    "rates_pct": {
                        "refinement": rates["layer2_refinement_rate"],
                        "careful": rates["layer2_careful_rate"],
                        "exploration": rates["layer2_exploration_rate"],
                        "fixed": rates["layer2_fixed_rate"],
                    },
                },
                "layer3": {
                    "name": "cost_increase_guard",
                    "triggers": self.layer3_cost_guard_triggers,
                    "rate_pct": rates["layer3_cost_guard_rate"],
                },
                "layer4": {
                    "name": "step_clipping",
                    "triggers": self.layer4_clip_triggers,
                    "rate_pct": rates["layer4_clip_rate"],
                },
            }

    def get_recent_events(self, n: int = 10) -> list[dict]:
        """Get most recent N events.

        Parameters
        ----------
        n : int
            Number of recent events to return

        Returns
        -------
        list[dict]
            Most recent events
        """
        with self._lock:
            # detached copies: callers must not edit the collector's history
            return copy.deepcopy(list(self._event_log)[-n:]) if n > 0 else []

    def export_metrics(self) -> dict:
        """Export metrics in a format suitable for monitoring systems.

        Returns
        -------
        dict
            Metrics with consistent naming for Prometheus/Grafana/etc.
        """
        with self._lock:
            return {
                "nlsq_defense_warmup_calls_total": self.total_warmup_calls,
                "nlsq_defense_layer1_triggers_total": self.layer1_warm_start_triggers,
                "nlsq_defense_layer2_refinement_total": self.layer2_lr_mode_counts[
                    "refinement"
                ],
                "nlsq_defense_layer2_careful_total": self.layer2_lr_mode_counts[
                    "careful"
                ],
                "nlsq_defense_layer2_exploration_total": self.layer2_lr_mode_counts[
                    "exploration"
                ],
                "nlsq_defense_layer2_fixed_total": self.layer2_lr_mode_counts["fixed"],
                "nlsq_defense_layer3_triggers_total": self.layer3_cost_guard_triggers,
                "nlsq_defense_layer4_triggers_total": self.layer4_clip_triggers,
                "nlsq_defense_lbfgs_history_fill_total": (
                    self.lbfgs_history_buffer_fill_events
                ),
                "nlsq_defense_lbfgs_line_search_failures_total": (
                    self.lbfgs_line_search_failures
                ),
            }


# Global telemetry instance for monitoring
_defense_telemetry: DefenseLayerTelemetry | None = None
_defense_telemetry_lock = threading.Lock()


def get_defense_telemetry() -> DefenseLayerTelemetry:
    """Get global defense layer telemetry instance.

    Returns
    -------
    DefenseLayerTelemetry
        Global telemetry instance (created on first call)
    """
    global _defense_telemetry  # noqa: PLW0603
    if _defense_telemetry is None:
        with _defense_telemetry_lock:
            if _defense_telemetry is None:
                _defense_telemetry = DefenseLayerTelemetry()
    return _defense_telemetry


def reset_defense_telemetry() -> None:
    """Reset global defense layer telemetry."""
    global _defense_telemetry  # noqa: PLW0602
    with _defense_telemetry_lock:
        if _defense_telemetry is not None:
            _defense_telemetry.reset()
