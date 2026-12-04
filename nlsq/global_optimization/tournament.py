"""
Tournament Selector for Global Optimization
============================================

This module provides the TournamentSelector class for progressive elimination
in multi-start optimization on streaming/large datasets. Tournament selection
is memory-efficient as it evaluates candidates on data batches without loading
the full dataset.

Key Features
------------
- Progressive elimination: N -> N/2 -> N/4 -> ... -> top M candidates
- Memory-efficient evaluation on streaming data batches
- Configurable elimination fraction and batches per round
- Checkpoint/resume support for fault tolerance
- Graceful handling of numerical failures

Examples
--------
Basic tournament selection:

>>> from nlsq.global_optimization import TournamentSelector, GlobalOptimizationConfig
>>> import numpy as np
>>>
>>> # Generate candidates
>>> candidates = np.random.randn(20, 3)  # 20 candidates, 3 parameters
>>>
>>> config = GlobalOptimizationConfig(
...     n_starts=20,
...     elimination_rounds=3,
...     elimination_fraction=0.5,
...     batches_per_round=50,
... )
>>>
>>> selector = TournamentSelector(candidates, config)
>>>
>>> def model(x, a, b, c):
...     return a * x**2 + b * x + c
>>>
>>> def data_batch_generator():
...     for _ in range(200):
...         x_batch = np.random.randn(100)
...         y_batch = 1.0 * x_batch**2 + 2.0 * x_batch + 3.0
...         yield x_batch, y_batch
>>>
>>> best_candidates = selector.run_tournament(
...     data_batch_iterator=data_batch_generator(),
...     model=model,
...     top_m=1,
... )

See Also
--------
GlobalOptimizationConfig : Configuration for multi-start optimization
MultiStartOrchestrator : Orchestrates multi-start for standard datasets
AdaptiveHybridStreamingOptimizer : Streaming optimizer with tournament integration
"""

from collections.abc import Callable, Iterator
from typing import Any

import jax.numpy as jnp
import numpy as np

from nlsq.config import (
    ComplexOutputError,
    model_output,
    require_x64,
    to_float64,
    x64_restored,
)
from nlsq.global_optimization.config import GlobalOptimizationConfig
from nlsq.utils.logging import get_logger

__all__ = ["TournamentSelector"]


class _OutputShapeError(ValueError):
    """Model output does not have one value per observation (a caller bug)."""


class TournamentSelector:
    """Tournament selector for progressive elimination in multi-start optimization.

    This class implements tournament-style progressive elimination for selecting
    the best starting points when optimizing on large/streaming datasets. Instead
    of evaluating all candidates on the full dataset, candidates are evaluated
    on streaming batches and the worst performers are eliminated each round.

    The tournament proceeds as:
    - Round 1: N candidates -> Keep top (1 - elimination_fraction) * N
    - Round 2: Survivors -> Keep top (1 - elimination_fraction) * survivors
    - ...
    - Final: Return top M candidates

    Parameters
    ----------
    candidates : np.ndarray
        Array of shape (n_candidates, n_params) containing candidate starting points.
    config : GlobalOptimizationConfig
        Configuration controlling tournament parameters:
        - elimination_rounds: Number of elimination rounds
        - elimination_fraction: Fraction to eliminate each round (default 0.5)
        - batches_per_round: Number of batches to evaluate per round

    Attributes
    ----------
    n_candidates : int
        Total number of candidates.
    n_params : int
        Number of parameters per candidate.
    survival_mask : np.ndarray
        Boolean mask indicating which candidates are still alive.
    cumulative_losses : np.ndarray
        Accumulated loss for each candidate (inf for eliminated).
    current_round : int
        Current tournament round (0-indexed).
    round_history : list
        History of each round with statistics.

    Examples
    --------
    >>> import numpy as np
    >>> from nlsq.global_optimization import TournamentSelector, GlobalOptimizationConfig
    >>>
    >>> candidates = np.random.randn(16, 3)
    >>> config = GlobalOptimizationConfig(
    ...     n_starts=16,
    ...     elimination_rounds=3,
    ...     elimination_fraction=0.5,
    ...     batches_per_round=10,
    ... )
    >>> selector = TournamentSelector(candidates, config)
    >>> print(f"Starting with {selector.n_candidates} candidates")
    Starting with 16 candidates

    Notes
    -----
    Tournament selection is particularly effective for:
    - Large datasets where full evaluation is expensive
    - Streaming datasets that don't fit in memory
    - High-dimensional parameter spaces with many local minima

    The elimination_fraction parameter controls the aggressiveness of pruning:
    - 0.5 (default): Eliminate half each round (log2(N) rounds to get to 1)
    - 0.25: Eliminate 25% each round (slower, more conservative)
    - 0.75: Eliminate 75% each round (faster, more aggressive)
    """

    def __init__(
        self,
        candidates: np.ndarray,
        config: GlobalOptimizationConfig,
    ):
        """Initialize tournament selector.

        Parameters
        ----------
        candidates : np.ndarray
            Array of shape (n_candidates, n_params) with candidate starting points.
        config : GlobalOptimizationConfig
            Configuration for tournament parameters.

        Raises
        ------
        ValueError
            If ``candidates`` is empty.
        """
        # the model is handed these values
        self.candidates = to_float64(np.asarray(candidates), integers=True)
        self.config = config
        self.logger = get_logger("tournament")

        # Checked before the ndim==1 reshape below: a 1-D empty array (e.g.
        # np.array([])) would otherwise reshape to shape (1, 0) and slip
        # past a post-reshape `shape[0] == 0` check as a single degenerate
        # zero-parameter candidate.
        if self.candidates.size == 0:
            raise ValueError("candidates must contain at least one row")

        # Validate candidates shape
        if self.candidates.ndim == 1:
            # Single candidate
            self.candidates = self.candidates.reshape(1, -1)

        self.n_candidates = self.candidates.shape[0]
        self.n_params = self.candidates.shape[1]

        # Tournament state
        self.survival_mask = np.ones(self.n_candidates, dtype=bool)
        # cumulative_losses = loss_sums / obs_counts: the full-data mean (weighted)
        # squared residual over everything a candidate has been scored on, so rounds
        # and batches count by observations, not equally.
        self.cumulative_losses = np.zeros(self.n_candidates)
        self.loss_sums = np.zeros(self.n_candidates)
        self.obs_counts = np.zeros(self.n_candidates)
        self.evaluation_counts = np.zeros(self.n_candidates, dtype=int)
        self.current_round = 0
        self.round_history: list[dict[str, Any]] = []

        # Tracking for diagnostics
        self.total_batches_evaluated = 0
        self.numerical_failures = 0

    @property
    def n_survivors(self) -> int:
        """Number of currently surviving candidates.

        Returns
        -------
        int
            Count of candidates whose ``survival_mask`` entry is ``True``.
        """
        return int(np.sum(self.survival_mask))

    def run_tournament(
        self,
        data_batch_iterator: Iterator[tuple[np.ndarray, np.ndarray]],
        model: Callable,
        top_m: int = 1,
    ) -> list[np.ndarray]:
        """Run full tournament selection.

        Executes all elimination rounds and returns the top M surviving candidates.

        Parameters
        ----------
        data_batch_iterator : Iterator
            Iterator yielding ``(x_batch, y_batch)`` or ``(x_batch, y_batch,
            sigma_batch)`` tuples. With sigma the ranking loss is the weighted
            ``mean(((y - f) / sigma)**2)``; without it, the plain mean square.
            Batches are weighted by their number of observations. Rows with
            ``sigma=inf`` have zero weight and are not observations; a batch
            with no other rows is skipped and does not count toward
            ``batches_per_round``.
        model : Callable
            Model function with signature ``model(x, *params) -> predictions``.
        top_m : int, default=1
            Number of top candidates to return.

        Returns
        -------
        list[np.ndarray]
            List of top M candidate parameter arrays, sorted by loss (best first).

        Notes
        -----
        The iterator is consumed during tournament execution. Ensure it yields
        enough batches: elimination_rounds * batches_per_round.

        If the iterator runs out of batches before completing all rounds,
        the tournament will return the best candidates found so far.
        """
        require_x64()
        self.logger.info(
            f"Starting tournament with {self.n_candidates} candidates, "
            f"{self.config.elimination_rounds} rounds, "
            f"elimination_fraction={self.config.elimination_fraction}",
        )

        # Handle edge case: no elimination rounds
        if self.config.elimination_rounds == 0:
            self.logger.debug("No elimination rounds configured, evaluating once")
            self._evaluate_initial_round(data_batch_iterator, model)
            return self.get_top_candidates(top_m)

        # Run elimination rounds
        for round_num in range(self.current_round, self.config.elimination_rounds):
            if self.n_survivors <= top_m:
                if not np.any(self.evaluation_counts):
                    self._evaluate_initial_round(data_batch_iterator, model)
                self.logger.info(
                    f"Round {round_num}: Only {self.n_survivors} survivors, "
                    f"stopping early (need {top_m})",
                )
                break

            try:
                self._run_single_round(data_batch_iterator, model, round_num, top_m)
            except StopIteration:
                self.logger.warning(
                    f"Data exhausted during round {round_num}, returning best so far",
                )
                break

            self.current_round = round_num + 1

        self.logger.info(
            f"Tournament complete: {self.n_survivors} survivors from "
            f"{self.n_candidates} candidates",
        )

        return self.get_top_candidates(top_m)

    def _run_single_round(
        self,
        data_batch_iterator: Iterator[tuple[np.ndarray, np.ndarray]],
        model: Callable,
        round_number: int,
        top_m: int = 1,
    ) -> None:
        """Run a single elimination round.

        Parameters
        ----------
        data_batch_iterator : Iterator
            Data batch iterator.
        model : Callable
            Model function.
        round_number : int
            Current round number (0-indexed).
        top_m : int, default=1
            Number of survivors the caller ultimately needs -- elimination
            within this round must never drop the survivor count below
            this, even though run_tournament()'s own early-stop check only
            runs BETWEEN rounds (so a single round could otherwise
            over-eliminate past top_m in one step).
        """
        n_survivors_before = self.n_survivors

        self.logger.debug(
            f"Round {round_number}: Evaluating {n_survivors_before} survivors "
            f"on {self.config.batches_per_round} batches",
        )

        # Reset losses for this round (sums of per-observation squares, so batches
        # of unequal size are weighted by observation count)
        round_losses = np.zeros(self.n_candidates)
        round_obs = np.zeros(self.n_candidates)
        round_loss_counts = np.zeros(self.n_candidates, dtype=int)
        batches_this_round = 0

        # Evaluate on batches. Batches with no observations (empty, or all
        # sigma=inf) are skipped without counting toward batches_per_round: a round
        # that saw none must neither eliminate (all losses tie) nor be consumed.
        while batches_this_round < self.config.batches_per_round:
            try:
                with x64_restored():  # user code
                    batch = next(data_batch_iterator)
            except StopIteration:
                if batches_this_round == 0:
                    raise  # No observations at all: the round is not consumed
                break  # Use partial evaluation

            n_rows, n_obs = self._count_observations(batch)
            if n_obs == 0:  # nothing to score: every candidate would tie
                continue
            with x64_restored():  # runs the user model
                batch_losses = self._evaluate_candidates_on_batch(*batch, model)

            # Accumulate losses for survivors. A failed batch carries loss=inf,
            # which is accumulated (not skipped) so a candidate that fails on
            # hard batches cannot out-score one that is finite on all of them.
            for i in range(self.n_candidates):
                if self.survival_mask[i]:
                    # mean over all rows * n_rows = the sum of squares
                    round_losses[i] += batch_losses[i] * n_rows
                    round_obs[i] += n_obs
                    round_loss_counts[i] += 1

            self.total_batches_evaluated += 1
            batches_this_round += 1

        # Compute average loss for this round (avoid division by zero)
        # Use safe division with masked array to prevent warning
        with np.errstate(divide="ignore", invalid="ignore"):
            avg_round_losses = np.where(
                round_loss_counts > 0,
                round_losses / np.maximum(round_obs, 1),
                np.inf,
            )

        # Update cumulative losses
        self._accumulate(round_losses, round_obs)
        self.evaluation_counts += round_loss_counts

        # Perform elimination. Capped so this round can never drop the
        # survivor count below top_m (the public contract of
        # get_top_candidates/run_tournament) -- previously only bounded by
        # "leave at least 1 survivor", which could eliminate straight past
        # top_m in a single round when top_m > 1.
        n_to_eliminate = int(n_survivors_before * self.config.elimination_fraction)
        n_to_eliminate = max(
            0,
            min(n_to_eliminate, n_survivors_before - max(1, top_m)),
        )

        if n_to_eliminate > 0:
            # A candidate that failed (inf loss) in any earlier batch or round stays
            # disqualified: rank it worst even if it is finite in this round.
            self._eliminate_worst(
                n_to_eliminate,
                np.where(np.isfinite(self.loss_sums), avg_round_losses, np.inf),
            )

        # Record round history
        self.round_history.append(
            {
                "round": round_number,
                "n_survivors_before": n_survivors_before,
                "n_survivors_after": self.n_survivors,
                "n_eliminated": n_survivors_before - self.n_survivors,
                "batches_evaluated": batches_this_round,
                "mean_loss": float(np.mean(avg_round_losses[self.survival_mask]))
                if self.n_survivors > 0
                else np.inf,
            },
        )

        self.logger.debug(
            f"Round {round_number} complete: {n_survivors_before} -> {self.n_survivors} survivors",
        )

    def _evaluate_initial_round(
        self,
        data_batch_iterator: Iterator[tuple[np.ndarray, np.ndarray]],
        model: Callable,
    ) -> None:
        """Evaluate all candidates on initial batches (no elimination rounds case)."""
        sums = np.zeros(self.n_candidates)
        n_obs_total = 0
        n_batches = 0
        while n_batches < self.config.batches_per_round:
            try:
                with x64_restored():  # user code
                    batch = next(data_batch_iterator)
            except StopIteration:
                break

            n_rows, n_obs = self._count_observations(batch)
            if n_obs == 0:  # such batches do not count toward batches_per_round
                continue
            n_batches += 1
            with x64_restored():  # runs the user model
                batch_losses = self._evaluate_candidates_on_batch(*batch, model)

            # Failed batches carry loss=inf and are accumulated, not skipped.
            sums += batch_losses * n_rows
            n_obs_total += n_obs
            self.evaluation_counts += 1

            self.total_batches_evaluated += 1

        self._accumulate(sums, np.full(self.n_candidates, float(n_obs_total)))

    @staticmethod
    def _count_observations(batch: tuple) -> tuple[int, int]:
        """``(rows, rows with non-zero weight)``: ``sigma=inf`` rows have none."""
        n_rows = int(np.size(batch[1]))
        if len(batch) < 3:
            return n_rows, n_rows
        infinite = np.isinf(np.asarray(batch[2], dtype=float))
        # Any other shape is rejected by _evaluate_candidates_on_batch
        if infinite.shape not in ((), np.shape(batch[1])):
            return n_rows, n_rows
        n_zero = int(np.sum(np.broadcast_to(infinite, np.shape(batch[1]))))
        return n_rows, n_rows - n_zero

    def _accumulate(self, sums: np.ndarray, obs: np.ndarray) -> None:
        """Add squared-residual sums and observation counts, refresh the ratio."""
        self.loss_sums += sums
        self.obs_counts += obs
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                self.obs_counts > 0,
                self.loss_sums / np.maximum(self.obs_counts, 1),
                0.0,
            )
        self.cumulative_losses = np.where(self.survival_mask, ratio, np.inf)

    def _evaluate_candidates_on_batch(
        self,
        x_batch: np.ndarray,
        y_batch: np.ndarray,
        *rest: Any,
    ) -> np.ndarray:
        """Evaluate all surviving candidates on a single batch.

        Parameters
        ----------
        x_batch : np.ndarray
            Independent variable batch.
        y_batch : np.ndarray
            Dependent variable batch.
        *rest
            ``(model,)`` or ``(sigma_batch, model)``. With ``sigma_batch`` the
            loss is the weighted ``mean(((y - f) / sigma)**2)``, matching the
            objective of the final fit.

        Returns
        -------
        np.ndarray
            Loss values for each candidate (inf for eliminated or failed).
        """
        *sigma_opt, model = rest
        sigma_jax = to_float64(jnp.asarray(sigma_opt[0])) if sigma_opt else None
        x_jax = to_float64(jnp.asarray(x_batch))
        # float64 so integer inputs cannot wrap around when squared
        y_jax = jnp.asarray(y_batch, dtype=jnp.float64)
        # As curve_fit: scalar or one sigma per observation. A column or a
        # covariance matrix would silently broadcast against the residuals.
        if sigma_jax is not None and sigma_jax.ndim and sigma_jax.shape != y_jax.shape:
            raise ValueError(
                f"batch sigma must be a scalar or have the shape of y {y_jax.shape}, "
                f"got {sigma_jax.shape}"
            )

        losses = np.full(self.n_candidates, np.inf)

        for i in range(self.n_candidates):
            if not self.survival_mask[i]:
                continue  # Skip eliminated candidates

            try:
                params = self.candidates[i]
                predictions = jnp.asarray(model_output(model(x_jax, *params)))
                if predictions.shape not in (y_jax.shape, (), (1,)):
                    # Broadcasting (n, 1) against (n,) would score an (n, n) matrix.
                    raise _OutputShapeError(
                        f"model output shape {predictions.shape} does not match "
                        f"y batch shape {y_jax.shape}"
                    )
                residuals = y_jax - predictions
                if sigma_jax is not None:
                    # sigma=inf rows add nothing, even if y or the model is
                    # non-finite there (nan / inf is nan)
                    residuals = jnp.where(
                        jnp.isinf(sigma_jax), 0.0, residuals / sigma_jax
                    )

                # Compute mean squared error
                loss = float(jnp.mean(residuals**2))

                if np.isfinite(loss):
                    losses[i] = loss
                else:
                    self.numerical_failures += 1
                    self.logger.debug(f"Candidate {i}: Non-finite loss {loss}")

            except (_OutputShapeError, ComplexOutputError):
                raise
            except Exception as e:
                self.numerical_failures += 1
                self.logger.debug(f"Candidate {i} failed evaluation: {str(e)[:50]}")
                # Keep loss as inf

        return losses

    def _eliminate_worst(
        self,
        n_to_eliminate: int,
        round_losses: np.ndarray,
    ) -> None:
        """Eliminate the worst-performing candidates.

        Parameters
        ----------
        n_to_eliminate : int
            Number of candidates to eliminate.
        round_losses : np.ndarray
            Loss values for this round.
        """
        # Get indices of current survivors
        survivor_indices = np.where(self.survival_mask)[0]

        # Sort survivors by their round loss (worst first)
        survivor_losses = round_losses[survivor_indices]
        sorted_order = np.argsort(-survivor_losses)  # Descending (worst first)

        # Eliminate the worst n_to_eliminate
        for i in range(min(n_to_eliminate, len(sorted_order))):
            idx_to_eliminate = survivor_indices[sorted_order[i]]
            self.survival_mask[idx_to_eliminate] = False
            # Mark as eliminated in cumulative losses
            self.cumulative_losses[idx_to_eliminate] = np.inf

    def get_top_candidates(self, top_m: int = 1) -> list[np.ndarray]:
        """Get the top M candidates by cumulative loss.

        Parameters
        ----------
        top_m : int, default=1
            Number of top candidates to return.

        Returns
        -------
        list[np.ndarray]
            List of top candidate parameter arrays, sorted by loss (best first).

        Raises
        ------
        ValueError
            If ``top_m`` is not a positive integer.
        RuntimeError
            If no candidate qualifies: no data batches were evaluated, or
            every surviving candidate has a non-finite loss.
        """
        if not isinstance(top_m, int) or isinstance(top_m, bool) or top_m < 1:
            raise ValueError(f"top_m must be a positive integer, got {top_m}")

        # cumulative_losses starts at 0.0 for every candidate, which is
        # finite -- so a candidate that was never actually evaluated (e.g.
        # data_batch_iterator yielded zero batches) would otherwise look
        # identical to a genuine zero-loss winner, or even outrank a
        # candidate that WAS scored. Two gates close both gaps:
        #   1. `evaluated` (eligibility): required whenever a real
        #      selection among more candidates than top_m was possible
        #      (selection_needed) -- otherwise an unevaluated candidate's
        #      default 0.0 loss is indistinguishable from a genuine winner.
        #      Skipped when top_m already covers every candidate (e.g. a
        #      single-candidate tournament) -- there every candidate is
        #      returned regardless, so nothing to gate.
        #   2. `effective_losses` (ranking): once *any* candidate has real
        #      evaluation data, an eligible-but-unevaluated survivor (the
        #      selection_needed=False case above) must still never rank
        #      ahead of one that was actually scored.
        was_evaluated = self.evaluation_counts > 0
        any_evaluated = bool(np.any(was_evaluated))

        selection_needed = self.n_candidates > top_m
        evaluated = was_evaluated if selection_needed else True

        effective_losses = (
            np.where(was_evaluated, self.cumulative_losses, np.inf)
            if any_evaluated
            else self.cumulative_losses
        )

        valid_indices = np.where(
            self.survival_mask & np.isfinite(effective_losses) & evaluated,
        )[0]

        if len(valid_indices) == 0:
            if not any_evaluated and bool(np.any(self.survival_mask)):
                msg = (
                    "Tournament selection failed: no data batches were "
                    "evaluated (the data batch iterator yielded no observations "
                    "with non-zero weight)."
                )
            else:
                msg = (
                    "Tournament selection failed: no valid survivors "
                    "(every candidate produced a non-finite loss)."
                )
            self.logger.warning(msg)
            raise RuntimeError(msg)

        # Sort by (evaluation-aware) loss
        losses = effective_losses[valid_indices]
        sorted_order = np.argsort(losses)

        # Return top M
        top_indices = valid_indices[sorted_order[:top_m]]
        return [self.candidates[i].copy() for i in top_indices]

    def to_checkpoint(self) -> dict[str, Any]:
        """Serialize tournament state to a checkpoint dictionary.

        Returns
        -------
        dict
            Checkpoint state that can be serialized and saved.

        Examples
        --------
        >>> from nlsq.utils.safe_serialize import safe_dumps
        >>> checkpoint = selector.to_checkpoint()
        >>> with open('tournament_checkpoint.json', 'wb') as f:
        ...     f.write(safe_dumps(checkpoint))
        """
        return {
            "candidates": self.candidates.copy(),
            "survival_mask": self.survival_mask.copy(),
            "cumulative_losses": self.cumulative_losses.copy(),
            "evaluation_counts": self.evaluation_counts.copy(),
            "loss_sums": self.loss_sums.copy(),
            "obs_counts": self.obs_counts.copy(),
            "current_round": self.current_round,
            "round_history": self.round_history.copy(),
            "total_batches_evaluated": self.total_batches_evaluated,
            "numerical_failures": self.numerical_failures,
            "n_candidates": self.n_candidates,
            "n_params": self.n_params,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict[str, Any],
        config: GlobalOptimizationConfig,
    ) -> "TournamentSelector":
        """Restore tournament selector from checkpoint.

        Parameters
        ----------
        checkpoint : dict
            Checkpoint state from to_checkpoint().
        config : GlobalOptimizationConfig
            Configuration (must match original).

        Returns
        -------
        TournamentSelector
            Restored tournament selector.

        Raises
        ------
        ValueError
            If the checkpoint lacks ``loss_sums`` / ``obs_counts`` (written by
            an older version), if ``candidates`` is empty, or if a per-candidate
            array in the checkpoint does not have shape ``(n_candidates,)``.

        Examples
        --------
        >>> from nlsq.utils.safe_serialize import safe_loads
        >>> with open('tournament_checkpoint.json', 'rb') as f:
        ...     checkpoint = safe_loads(f.read())
        >>> selector = TournamentSelector.from_checkpoint(checkpoint, config)
        """
        candidates = checkpoint["candidates"]
        selector = cls(candidates=candidates, config=config)
        if "loss_sums" not in checkpoint or "obs_counts" not in checkpoint:
            raise ValueError(
                "tournament checkpoint is from an older version (it lacks "
                "'loss_sums'/'obs_counts', so its per-round mean losses cannot be "
                "combined by observation count); rerun the tournament"
            )
        for key in (
            "survival_mask",
            "cumulative_losses",
            "evaluation_counts",
            "loss_sums",
            "obs_counts",
        ):
            if np.shape(checkpoint[key]) != (selector.n_candidates,):
                raise ValueError(
                    f"checkpoint {key!r} has shape {np.shape(checkpoint[key])}, "
                    f"expected ({selector.n_candidates},)"
                )

        # Restore state
        selector.survival_mask = checkpoint["survival_mask"].copy()
        selector.cumulative_losses = np.asarray(
            checkpoint["cumulative_losses"], dtype=float
        ).copy()
        selector.evaluation_counts = checkpoint["evaluation_counts"].copy()
        selector.loss_sums = np.asarray(checkpoint["loss_sums"], dtype=float).copy()
        selector.obs_counts = np.asarray(checkpoint["obs_counts"], dtype=float).copy()
        selector.current_round = checkpoint["current_round"]
        selector.round_history = checkpoint["round_history"].copy()
        selector.total_batches_evaluated = checkpoint["total_batches_evaluated"]
        selector.numerical_failures = checkpoint["numerical_failures"]

        return selector

    def get_diagnostics(self) -> dict[str, Any]:
        """Get tournament diagnostics.

        Returns
        -------
        dict
            Dictionary with tournament statistics and history.
        """
        avg_loss = np.mean(self.cumulative_losses[self.survival_mask])

        return {
            "n_candidates_initial": self.n_candidates,
            "n_survivors": self.n_survivors,
            "elimination_rate": 1.0 - (self.n_survivors / self.n_candidates),
            "rounds_completed": self.current_round,
            "total_batches_evaluated": self.total_batches_evaluated,
            "numerical_failures": self.numerical_failures,
            "mean_survivor_loss": float(avg_loss) if np.isfinite(avg_loss) else None,
            "round_history": self.round_history,
        }
