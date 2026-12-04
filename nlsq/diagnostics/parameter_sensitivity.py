"""Parameter sensitivity spectrum analysis for nonlinear least squares models.

This module provides the ParameterSensitivityAnalyzer class for analyzing
eigenvalue spectra to identify well-determined vs poorly-determined parameter
directions based on the spread of eigenvalues in the Fisher Information Matrix.

Models with wide eigenvalue spread are common in complex nonlinear models where:
- Eigenvalues of the FIM span many orders of magnitude
- Some parameter combinations are well-determined (stiff)
- Others are poorly-determined

The analyzer generates actionable issues:
- SENS-001: Wide parameter sensitivity spectrum detected
- SENS-002: Low effective dimensionality

References
----------
- Gutenkunst et al. (2007) "Universally Sloppy Parameter Sensitivities
  in Systems Biology Models"
- Transtrum et al. (2010) "Perspective: Sloppiness and emergent theories
  in physics, biology, and beyond"
"""

import time

import numpy as np

from nlsq.config import require_x64
from nlsq.diagnostics.identifiability import (
    _as_float64,
    _column_log_scale,
    _directions_to_original,
    _equilibrate_columns,
    _fim_scale,
    _host_eigh,
    _host_svd,
    _storage_eps,
)
from nlsq.diagnostics.recommendations import get_recommendation
from nlsq.diagnostics.types import (
    DiagnosticsConfig,
    HealthStatus,
    IssueCategory,
    IssueSeverity,
    ModelHealthIssue,
    ParameterSensitivityReport,
    _validate_fim,
)


class ParameterSensitivityAnalyzer:
    """Analyzer for parameter sensitivity spectrum from Jacobian matrices.

    This class analyzes the eigenvalue spectrum of the Fisher Information
    Matrix (FIM) to identify well-determined vs poorly-determined parameter
    directions. It detects wide eigenvalue spread when eigenvalues span many
    orders of magnitude.

    Parameters
    ----------
    config : DiagnosticsConfig | None
        Configuration containing thresholds for sensitivity analysis.
        If None, uses default configuration.

    Attributes
    ----------
    config : DiagnosticsConfig
        Configuration for the analyzer.

    Notes
    -----
    Detection logic:

    - A model is considered to have wide eigenvalue spread when its eigenvalue
      range exceeds a threshold derived from the config's sloppy_threshold.
    - The sloppy_threshold (default 1e-6) defines when a direction is
      classified as poorly-determined: eigenvalue < threshold * max_eigenvalue.
    - The overall is_sloppy flag is set when eigenvalue range (in orders
      of magnitude) is significant enough to cause practical issues.

    Examples
    --------
    >>> import numpy as np
    >>> from nlsq.diagnostics import DiagnosticsConfig
    >>> from nlsq.diagnostics.parameter_sensitivity import ParameterSensitivityAnalyzer
    >>> config = DiagnosticsConfig()
    >>> analyzer = ParameterSensitivityAnalyzer(config)
    >>> J = np.random.randn(100, 3)  # 100 data points, 3 parameters
    >>> report = analyzer.analyze(J)
    >>> print(report.is_sloppy)
    False
    """

    # Default threshold for wide eigenvalue spread detection: 2.0 orders of magnitude
    # This is a conservative threshold that identifies models where some
    # parameter combinations are 100x less well-determined than others.
    # More strict analysis uses 6+ orders of magnitude per the literature.
    DEFAULT_SLOPPY_DETECTION_ORDERS = 2.0

    # Threshold for stiff direction classification: 10% of max eigenvalue
    STIFF_RATIO_THRESHOLD = 0.1

    # Threshold for poorly-determined direction classification: 1% of max eigenvalue
    SLOPPY_RATIO_THRESHOLD = 0.01

    def __init__(self, config: DiagnosticsConfig | None = None) -> None:
        """Initialize the parameter sensitivity analyzer.

        Parameters
        ----------
        config : DiagnosticsConfig | None
            Configuration containing analysis thresholds.
            If None, uses default configuration.
        """
        self.config = config if config is not None else DiagnosticsConfig()

    def analyze(self, jacobian: np.ndarray) -> ParameterSensitivityReport:
        """Analyze parameter sensitivity spectrum from a Jacobian matrix.

        Computes the Fisher Information Matrix (FIM) as J.T @ J and
        analyzes its eigenvalue spectrum for wide eigenvalue spread.

        Parameters
        ----------
        jacobian : np.ndarray
            Jacobian matrix of shape (n_data, n_params).

        Returns
        -------
        ParameterSensitivityReport
            Report containing analysis results and any detected issues.

        Notes
        -----
        The analysis includes:

        1. FIM computation: FIM = J.T @ J
        2. Eigenvalue decomposition for spectrum analysis
        3. Eigenvalue range computation (log10 ratio)
        4. Stiff/poorly-determined direction classification
        5. Effective dimensionality using participation ratio
        6. Issue detection based on thresholds

        The Jacobian is analyzed as stored (entries treated as exact, solved in
        float64), so rounding already present in a float32-computed Jacobian is
        not modeled; ``analyze_from_fim`` instead uses the supplied FIM's storage
        precision for its zero cutoff.
        """
        require_x64()
        start_time = time.perf_counter()

        # Validate input
        validation_result = self._validate_jacobian(jacobian, start_time)
        if validation_result is not None:
            return validation_result

        n_params = jacobian.shape[1]

        # Analyze the eigenvalue spectrum directly from SVD(jacobian) rather
        # than forming FIM = J.T @ J first. Forming the normal equations
        # squares J's condition number before analysis, which can lose
        # several orders of magnitude of precision to float64 rounding in
        # the explicit matrix product -- exactly in the ill-conditioned
        # ("sloppy") regime this diagnostic exists to characterize.
        return self._analyze_eigenvalue_spectrum(
            jacobian,
            n_params,
            start_time,
            from_jacobian=True,
        )

    def analyze_from_fim(self, fim: np.ndarray) -> ParameterSensitivityReport:
        """Analyze parameter sensitivity spectrum from a pre-computed FIM.

        Parameters
        ----------
        fim : np.ndarray
            Fisher Information Matrix of shape (n_params, n_params).

        Returns
        -------
        ParameterSensitivityReport
            Report containing analysis results and any detected issues.
        """
        require_x64()
        start_time = time.perf_counter()

        # Validate FIM
        validation_error = _validate_fim(fim)
        if validation_error is not None:
            return ParameterSensitivityReport(
                available=False,
                error_message=validation_error,
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        n_params = fim.shape[0]
        return self._analyze_eigenvalue_spectrum(fim, n_params, start_time)

    def _validate_jacobian(
        self,
        jacobian: np.ndarray,
        start_time: float,
    ) -> ParameterSensitivityReport | None:
        """Validate the Jacobian matrix.

        Parameters
        ----------
        jacobian : np.ndarray
            Jacobian matrix to validate.
        start_time : float
            Start time for timing computation.

        Returns
        -------
        ParameterSensitivityReport | None
            Error report if validation fails, None otherwise.
        """
        # Check for empty Jacobian
        if jacobian.size == 0:
            return ParameterSensitivityReport(
                available=False,
                error_message="Empty Jacobian matrix",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        # Check dimensions
        if jacobian.ndim != 2:
            return ParameterSensitivityReport(
                available=False,
                error_message=f"Jacobian must be 2D, got {jacobian.ndim}D",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        # Complex input would need Hermitian (conjugate) handling: not supported
        if np.iscomplexobj(jacobian):
            return ParameterSensitivityReport(
                available=False,
                error_message="Complex Jacobians are not supported (real input required)",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        # Check for NaN
        if np.any(np.isnan(jacobian)):
            return ParameterSensitivityReport(
                available=False,
                error_message="Jacobian contains NaN values",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        # Check for Inf
        if np.any(np.isinf(jacobian)):
            return ParameterSensitivityReport(
                available=False,
                error_message="Jacobian contains Inf values",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        return None

    def _compute_fim(self, jacobian: np.ndarray) -> np.ndarray:
        """Compute the Fisher Information Matrix.

        Parameters
        ----------
        jacobian : np.ndarray
            Jacobian matrix of shape (n_data, n_params).

        Returns
        -------
        np.ndarray
            Fisher Information Matrix of shape (n_params, n_params).
        """
        return jacobian.T @ jacobian

    def _analyze_eigenvalue_spectrum(
        self,
        fim_or_jacobian: np.ndarray,
        n_params: int,
        start_time: float,
        from_jacobian: bool = False,
    ) -> ParameterSensitivityReport:
        """Analyze the eigenvalue spectrum of the FIM.

        Parameters
        ----------
        fim_or_jacobian : np.ndarray
            Fisher Information Matrix, or the Jacobian itself when
            ``from_jacobian=True``.
        n_params : int
            Number of parameters.
        start_time : float
            Start time for timing computation.
        from_jacobian : bool
            If True, ``fim_or_jacobian`` is the Jacobian and eigenstructure
            is computed directly from SVD(jacobian) without ever forming
            FIM = J.T @ J. If False, ``fim_or_jacobian`` is a pre-computed
            FIM (used by ``analyze_from_fim``, where the caller already
            chose to form it).

        Returns
        -------
        ParameterSensitivityReport
            Analysis results.
        """
        issues: list[ModelHealthIssue] = []
        health_status = HealthStatus.HEALTHY

        # Compute eigenvalue decomposition
        try:
            if from_jacobian:
                eigenvalues, eigenvectors = (
                    self._compute_eigendecomposition_from_jacobian(
                        fim_or_jacobian,
                    )
                )
            else:
                eigenvalues, eigenvectors = self._compute_eigendecomposition(
                    fim_or_jacobian,
                )
        except Exception as e:
            # Graceful degradation on eigenvalue computation failure
            computation_time = (time.perf_counter() - start_time) * 1000
            return ParameterSensitivityReport(
                available=False,
                error_message=f"Eigenvalue computation failed: {e!s}",
                is_sloppy=False,
                eigenvalues=np.array([]),
                eigenvectors=None,
                eigenvalue_range=0.0,
                effective_dimensionality=0.0,
                stiff_indices=[],
                sloppy_indices=[],
                issues=[],
                health_status=HealthStatus.CRITICAL,
                computation_time_ms=computation_time,
            )

        # Compute eigenvalue range (log10 ratio of max to min non-zero eigenvalue)
        eigenvalue_range = self._compute_eigenvalue_range(eigenvalues)

        # Compute detection threshold
        # The sloppy_threshold config parameter (default 1e-6) is used for direction
        # classification. For overall detection, we use a threshold that
        # identifies significant eigenvalue spread (at least 2 orders of magnitude).
        sloppy_threshold_log = -np.log10(self.config.sloppy_threshold)
        sloppy_detection_threshold = max(
            sloppy_threshold_log / 3.0,
            self.DEFAULT_SLOPPY_DETECTION_ORDERS,
        )

        # Check for wide eigenvalue spread (SENS-001)
        # Use Python bool() to ensure is_sloppy is a native bool, not np.bool_
        is_sloppy = bool(eigenvalue_range > sloppy_detection_threshold)

        # Classify stiff vs poorly-determined directions
        # Pass is_sloppy to use adaptive thresholds when model has wide spread
        stiff_indices, sloppy_indices = self._classify_directions(
            eigenvalues,
            is_sloppy,
        )

        # Compute effective dimensionality using participation ratio
        effective_dimensionality = self._compute_effective_dimensionality(eigenvalues)

        if is_sloppy:
            issue = self._create_sens_001_issue(
                eigenvalue_range,
                sloppy_detection_threshold,
            )
            issues.append(issue)
            health_status = HealthStatus.WARNING

        # Zero effective dimensionality means the FIM has no positive
        # eigenvalues at all -- no parameter combination is determined by
        # the data. This is a critical identifiability failure, not merely
        # "sloppy" (eigenvalue_range is 0.0 in this case since there is no
        # non-zero spread to measure, so it must not be reported healthy).
        if effective_dimensionality <= 0.0:
            issue = self._create_sens_003_issue(n_params)
            issues.append(issue)
            health_status = HealthStatus.CRITICAL
        elif effective_dimensionality < n_params / 2.0:
            # Check for low effective dimensionality (SENS-002)
            # Threshold: effective_dim < n_params / 2
            issue = self._create_sens_002_issue(effective_dimensionality, n_params)
            issues.append(issue)
            # Keep as INFO since this is informational, not necessarily a problem
            # health_status already set by SENS-001 if applicable

        computation_time = (time.perf_counter() - start_time) * 1000

        return ParameterSensitivityReport(
            available=True,
            is_sloppy=is_sloppy,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            eigenvalue_range=float(eigenvalue_range),
            effective_dimensionality=float(effective_dimensionality),
            stiff_indices=stiff_indices,
            sloppy_indices=sloppy_indices,
            issues=issues,
            health_status=health_status,
            computation_time_ms=computation_time,
        )

    def _compute_eigendecomposition(
        self,
        fim: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute eigenvalue decomposition of the FIM.

        Uses SVD for numerical stability since FIM = J.T @ J is symmetric
        positive semi-definite. The singular values are the eigenvalues,
        and V are the eigenvectors.

        Parameters
        ----------
        fim : np.ndarray
            Fisher Information Matrix.

        Returns
        -------
        eigenvalues : np.ndarray
            Eigenvalues sorted in descending order.
        eigenvectors : np.ndarray
            Eigenvectors as columns, corresponding to sorted eigenvalues.
        """
        # Unit-invariant spectrum: D^-1/2 F D^-1/2 with D = diag(F).
        storage_eps = _storage_eps(fim)
        fim = _as_float64(fim)
        d = _fim_scale(fim)
        fim = fim / np.outer(d, d)
        # For a symmetric matrix U and V coincide (eigenvectors).
        eigenvalues, eigenvectors = _host_eigh(fim)

        # Directions were found in equilibrated coordinates; report them in the
        # original parameter space.
        eigenvectors = _directions_to_original(eigenvectors, np.log(d))

        # Ensure eigenvalues are non-negative (numerical precision may give tiny negatives)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        # Round-off noise on a formed FIM is ~ n * eps * max_eig.
        eigenvalues[eigenvalues <= eigenvalues[:1] * fim.shape[0] * storage_eps] = 0.0

        return eigenvalues, eigenvectors

    def _compute_eigendecomposition_from_jacobian(
        self,
        jacobian: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute FIM eigendecomposition directly from SVD(jacobian).

        FIM = J.T @ J has eigenvalues s**2 and eigenvectors V, where
        J = U @ diag(s) @ V.T is the SVD of J -- this is analytically
        exact and avoids ever forming or decomposing J.T @ J, which would
        square J's condition number before analysis.

        Parameters
        ----------
        jacobian : np.ndarray
            Jacobian matrix of shape (n_data, n_params).

        Returns
        -------
        eigenvalues : np.ndarray
            Eigenvalues (s**2) sorted in descending order.
        eigenvectors : np.ndarray
            Eigenvectors as columns, corresponding to sorted eigenvalues.
        """
        # Column-equilibrate: the spectrum must not depend on parameter/data units.
        column_scale = _column_log_scale(jacobian)
        jacobian = _equilibrate_columns(jacobian)
        # With fewer observations than parameters the thin SVD drops the right
        # nullspace; request full V and pad s with the n - m zeros.
        wide = jacobian.shape[0] < jacobian.shape[1]
        s, eigenvectors = _host_svd(jacobian, full_matrices=wide)
        if wide:
            s = np.concatenate([s, np.zeros(jacobian.shape[1] - s.size, s.dtype)])

        # s**2 underflows below ~1e-162 and overflows above ~1e154; every derived
        # metric is scale-invariant, so rescale by s_max in those regimes only
        # (reported eigenvalues are then relative to the largest one).
        s_max = float(np.max(s)) if s.size else 0.0
        if np.isfinite(s_max) and s_max > 0 and not (1e-100 < s_max < 1e100):
            s = s / s_max
        eigenvalues = s**2

        # Sort in descending order (should already be sorted by SVD)
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sort_idx]
        eigenvectors = _directions_to_original(eigenvectors[:, sort_idx], column_scale)

        # Ensure eigenvalues are non-negative (numerical precision may give tiny negatives)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        # Singular values <= s_max * eps are numerically zero: a rank-deficient J
        # otherwise gives finite ~1e-33 eigenvalues and round-off-driven thresholds.
        # (No max(m, n) factor: that would zero the 15 orders of range the
        # analytic-SVD test resolves.)
        # The Jacobian is analyzed as stored (entries treated as exact, solved in
        # float64); only a supplied FIM gets the storage-precision cutoff.
        tol = np.finfo(s.dtype).eps ** 2
        eigenvalues[eigenvalues <= eigenvalues[:1] * tol] = 0.0

        return eigenvalues, eigenvectors

    def _compute_eigenvalue_range(self, eigenvalues: np.ndarray) -> float:
        """Compute the eigenvalue range as log10(max/min).

        Parameters
        ----------
        eigenvalues : np.ndarray
            Eigenvalues sorted in descending order.

        Returns
        -------
        float
            Log10 range of eigenvalues (orders of magnitude).
            Returns 0.0 if all eigenvalues are zero or there is a single eigenvalue;
            ``inf`` if any eigenvalue is zero (rank deficiency).
        """
        if len(eigenvalues) <= 1 or np.max(eigenvalues) <= 0:
            return 0.0

        max_eigenvalue = np.max(eigenvalues)
        min_eigenvalue = np.min(eigenvalues)

        # Null directions (rank deficiency) are infinitely sloppy, not absent.
        if min_eigenvalue <= 0:
            return float("inf")
        return float(np.log10(max_eigenvalue / min_eigenvalue))

    def _classify_directions(
        self,
        eigenvalues: np.ndarray,
        is_sloppy: bool,
    ) -> tuple[list[int], list[int]]:
        """Classify directions as stiff or poorly-determined based on eigenvalues.

        Stiff directions have eigenvalues close to the maximum.
        Poorly-determined directions have eigenvalues much smaller than the maximum.

        Parameters
        ----------
        eigenvalues : np.ndarray
            Eigenvalues sorted in descending order.
        is_sloppy : bool
            Whether the model has wide eigenvalue spread.

        Returns
        -------
        stiff_indices : list[int]
            Indices of stiff (well-determined) directions.
        sloppy_indices : list[int]
            Indices of poorly-determined directions.
        """
        if len(eigenvalues) == 0:
            return [], []

        max_eigenvalue = np.max(eigenvalues)

        if max_eigenvalue <= 0:
            # All zero eigenvalues - all are poorly-determined
            return [], list(range(len(eigenvalues)))

        # For models with wide eigenvalue spread, use adaptive thresholds
        # For well-conditioned models, use fixed thresholds
        if is_sloppy:
            # Classify directions relative to the spectrum
            # Poorly-determined: bottom 1/3 of eigenvalues (by value, not count)
            # Stiff: top 1/3 of eigenvalues
            # Use geometric mean of sqrt of ratio as threshold
            # For a 3-order range, sqrt = 1.5 orders, so threshold = 10^(-1.5) ~ 0.03
            eigenvalue_range = self._compute_eigenvalue_range(eigenvalues)
            if eigenvalue_range == np.inf:
                # Zeroed (null) directions are sloppy by ratio 0. Bound the range
                # with the round-off floor (the best resolution a formed FIM has)
                # so FIM and Jacobian paths pick comparable thresholds. Raise every
                # eigenvalue below the floor, not just zeros: a sub-floor eigenvalue
                # left as the minimum makes the threshold round-off dependent.
                floor = max_eigenvalue * len(eigenvalues) * np.finfo(float).eps
                eigenvalue_range = self._compute_eigenvalue_range(
                    np.maximum(eigenvalues, floor)
                )
            if 0 < eigenvalue_range < np.inf:
                # Threshold based on eigenvalue range
                # For 3-order range: poorly-determined < 10^(-1.5) * max ~ 3% of max
                # For 6-order range: poorly-determined < 10^(-3) * max ~ 0.1% of max
                sloppy_threshold = 10.0 ** (-eigenvalue_range / 2.0)
                stiff_threshold = 10.0 ** (-eigenvalue_range / 4.0)
            else:
                sloppy_threshold = self.SLOPPY_RATIO_THRESHOLD
                stiff_threshold = self.STIFF_RATIO_THRESHOLD
        else:
            # Well-conditioned: use config-based thresholds
            sloppy_threshold = self.config.sloppy_threshold
            stiff_threshold = self.STIFF_RATIO_THRESHOLD

        stiff_indices = []
        sloppy_indices = []

        for i, eigenvalue in enumerate(eigenvalues):
            ratio = eigenvalue / max_eigenvalue

            if ratio < sloppy_threshold:
                sloppy_indices.append(i)
            elif ratio >= stiff_threshold:
                stiff_indices.append(i)
            # Intermediate eigenvalues are neither

        return stiff_indices, sloppy_indices

    def _compute_effective_dimensionality(self, eigenvalues: np.ndarray) -> float:
        """Compute effective dimensionality using participation ratio.

        The participation ratio is defined as:
            effective_dim = (sum(eigenvalues))^2 / sum(eigenvalues^2)

        This equals n for n equal eigenvalues, and 1 when one eigenvalue dominates.

        Parameters
        ----------
        eigenvalues : np.ndarray
            Eigenvalues of the FIM.

        Returns
        -------
        float
            Effective dimensionality in [0, n_params].
        """
        # Filter to positive eigenvalues to avoid numerical issues
        positive_eigenvalues = eigenvalues[eigenvalues > 0]

        if len(positive_eigenvalues) == 0:
            return 0.0

        # Participation ratio is scale invariant. Normalize before squaring
        # so finite tiny/large spectra cannot underflow to zero or overflow.
        scaled_eigenvalues = positive_eigenvalues / np.max(positive_eigenvalues)
        sum_eigenvalues = np.sum(scaled_eigenvalues)
        sum_eigenvalues_squared = np.sum(scaled_eigenvalues**2)

        # Participation ratio
        effective_dim = (sum_eigenvalues**2) / sum_eigenvalues_squared

        return float(effective_dim)

    def _create_sens_001_issue(
        self,
        eigenvalue_range: float,
        threshold: float,
    ) -> ModelHealthIssue:
        """Create SENS-001 issue for wide eigenvalue spread detection.

        Parameters
        ----------
        eigenvalue_range : float
            Log10 range of eigenvalues.
        threshold : float
            Threshold used for detection (in orders of magnitude).

        Returns
        -------
        ModelHealthIssue
            Issue describing wide parameter sensitivity spectrum.
        """
        return ModelHealthIssue(
            category=IssueCategory.SENSITIVITY,
            severity=IssueSeverity.WARNING,
            code="SENS-001",
            message=(
                f"Wide parameter sensitivity spectrum detected: eigenvalue spectrum spans "
                f"{eigenvalue_range:.1f} orders of magnitude. "
                "Some parameter combinations are poorly determined."
            ),
            affected_parameters=None,
            details={
                "eigenvalue_range": eigenvalue_range,
                "threshold_orders_of_magnitude": threshold,
            },
            recommendation=get_recommendation("SENS-001"),
        )

    def _create_sens_003_issue(self, n_params: int) -> ModelHealthIssue:
        """Create SENS-003 issue for zero effective dimensionality.

        Parameters
        ----------
        n_params : int
            Total number of parameters.

        Returns
        -------
        ModelHealthIssue
            Issue describing a completely uninformative FIM/Jacobian.
        """
        return ModelHealthIssue(
            category=IssueCategory.SENSITIVITY,
            severity=IssueSeverity.CRITICAL,
            code="SENS-003",
            message=(
                "Zero effective dimensionality: the Fisher Information Matrix "
                f"has no positive eigenvalues across all {n_params} parameters. "
                "No parameter combination is determined by the data at all."
            ),
            affected_parameters=None,
            details={"n_params": n_params},
            recommendation=get_recommendation("SENS-003"),
        )

    def _create_sens_002_issue(
        self,
        effective_dimensionality: float,
        n_params: int,
    ) -> ModelHealthIssue:
        """Create SENS-002 issue for low effective dimensionality.

        Parameters
        ----------
        effective_dimensionality : float
            Computed effective dimensionality.
        n_params : int
            Total number of parameters.

        Returns
        -------
        ModelHealthIssue
            Issue describing low effective dimensionality.
        """
        return ModelHealthIssue(
            category=IssueCategory.SENSITIVITY,
            severity=IssueSeverity.INFO,
            code="SENS-002",
            message=(
                f"Low effective dimensionality: {effective_dimensionality:.1f} "
                f"out of {n_params} parameters. "
                "The model may be overparameterized for the available data."
            ),
            affected_parameters=None,
            details={
                "effective_dimensionality": effective_dimensionality,
                "n_params": n_params,
                "ratio": effective_dimensionality / n_params if n_params > 0 else 0.0,
            },
            recommendation=get_recommendation("SENS-002"),
        )
