"""SVD computation with GPU/CPU fallback for robustness.

This module provides:
- compute_svd_with_fallback: Deterministic full SVD with GPU/CPU/NumPy fallback chain

IMPORTANT: As of v0.3.5, this module uses ONLY full deterministic SVD.
Randomized/approximate SVD has been completely removed because it causes
optimization divergence in iterative least-squares solvers.

Historical note (v0.3.1-v0.3.4):
  Randomized SVD was available but caused 3-25x worse fitting errors in
  iterative least-squares applications due to accumulated approximation error
  across trust-region iterations. See tests/stability/test_svd_regression.py for evidence.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import svd as jax_svd

from nlsq.config import require_x64, to_float64


def _runtime_error_types() -> tuple[type[BaseException], ...]:
    """JAX/XLA runtime-error classes available on the installed jax/jaxlib."""
    types: list[type[BaseException]] = []
    jax_err = getattr(jax.errors, "JaxRuntimeError", None)
    if jax_err is not None:
        types.append(jax_err)
    try:  # legacy location (jaxlib < 0.5)
        from jaxlib.xla_extension import XlaRuntimeError

        types.append(XlaRuntimeError)
    except (ImportError, AttributeError):
        pass
    return tuple(types)


def is_gpu_error(error: Exception | str) -> bool:
    """Check if an exception indicates a GPU/CUDA-specific failure.

    Prefers type-based matching against jax.errors.JaxRuntimeError (or the
    legacy jaxlib.xla_extension.XlaRuntimeError on older jaxlib). Falls back to string heuristics for
    older JAX (<0.8) or error types that don't inherit from XlaRuntimeError:

    - Legacy: "cuSolver internal error" (JAX <0.8)
    - FFI: "No FFI handler registered for cusolver_gesvdj_ffi" (JAX >=0.8)
    - XLA status: "INTERNAL: ..." (gRPC/XLA status code prefix, case-sensitive)

    Parameters
    ----------
    error : Exception or str
        The exception, or its message, to classify.

    Returns
    -------
    bool
        True if ``error`` is a JAX runtime error type or its message contains
        ``cusolver`` or ``cublas``, mentions both ``ffi`` and ``cuda``, or starts
        with ``INTERNAL:``.
    """
    # Type-based check: robust against JAX error message format changes
    if not isinstance(error, str):
        for runtime_error in _runtime_error_types():
            if isinstance(error, runtime_error):
                return True

    # String fallback: covers older JAX and non-XlaRuntimeError GPU failures
    msg = str(error)
    msg_lower = msg.lower()
    return (
        "cusolver" in msg_lower
        or "cublas" in msg_lower
        or ("ffi" in msg_lower and "cuda" in msg_lower)
        or msg.startswith("INTERNAL:")
    )


# Backwards-compatible private alias used by tests
_is_gpu_error = is_gpu_error


def compute_svd_with_fallback(
    J_h: jnp.ndarray,
    full_matrices: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute full deterministic SVD with multiple fallback strategies.

    This is the primary SVD function for NLSQ. It uses full (exact) SVD
    to ensure numerical precision and reproducibility in optimization.

    Fallback chain:
    1. JAX GPU SVD (if GPU available)
    2. JAX CPU SVD (if GPU fails with cuSolver error)
    3. NumPy SVD (last resort)

    Parameters
    ----------
    J_h : jnp.ndarray
        Jacobian matrix in hat space
    full_matrices : bool
        Whether to compute full matrices (default: False for efficiency)

    Returns
    -------
    U : jnp.ndarray
        Left singular vectors
    s : jnp.ndarray
        Singular values (sorted in descending order)
    V : jnp.ndarray
        Right singular vectors (note: V is the conjugate transpose of Vh, NOT Vt;
        for real input this is the plain transpose)

    Raises
    ------
    FloatingPointError
        If the final NumPy SVD also returns non-finite factors.
    numpy.linalg.LinAlgError
        Also raised by the NumPy tier if its SVD does not converge.
        If the first SVD attempt fails with a GPU error or non-finite factors and
        ``J_h`` itself contains non-finite values. Any other exception from the
        first attempt is re-raised unchanged.
    """
    require_x64()
    J_h = to_float64(J_h, integers=True)

    def _finite_or_raise(U, s, V, tier: str):
        # A backend can "succeed" (no exception) while still returning
        # NaN/Inf factors on numerical failure (e.g. a degenerate/singular
        # input on some cuSolver paths). Accepting those silently would
        # poison the trust-region step with NaN that never triggers the
        # fallback chain below. Treat non-finite output the same as a raised
        # exception so the next tier gets a chance.
        all_finite = (
            jnp.all(jnp.isfinite(U))
            & jnp.all(jnp.isfinite(s))
            & jnp.all(jnp.isfinite(V))
        )
        if not bool(all_finite):
            raise FloatingPointError(f"{tier} SVD returned non-finite factors")
        return U, s, V

    try:
        # First attempt: Direct GPU computation
        U, s, Vt = jax_svd(J_h, full_matrices=full_matrices)
        return _finite_or_raise(U, s, jnp.conj(Vt).T, "GPU")
    except Exception as gpu_error:
        # Check if it's a GPU-specific error (cuSolver or CUDA FFI), or a
        # non-finite result caught by _finite_or_raise above.
        if is_gpu_error(gpu_error) or isinstance(gpu_error, FloatingPointError):
            # Non-finite input can never succeed in any tier; fail once instead
            # of running every tier with misleading "GPU SVD failed" warnings.
            # (Checked only on failure: no host sync on the success path.)
            if not bool(jnp.all(jnp.isfinite(J_h))):
                raise np.linalg.LinAlgError(
                    "SVD input contains non-finite values"
                ) from gpu_error
            warnings.warn(
                f"GPU SVD failed ({gpu_error}), attempting CPU fallback",
                RuntimeWarning,
            )

            try:
                # Second attempt: CPU computation
                cpu_device = jax.devices("cpu")[0]
                with jax.default_device(cpu_device):
                    # Move data to CPU
                    J_h_cpu = jax.device_put(J_h, cpu_device)
                    U, s, Vt = jax_svd(J_h_cpu, full_matrices=full_matrices)
                    return _finite_or_raise(U, s, jnp.conj(Vt).T, "CPU")
            except Exception as cpu_error:
                # Third attempt: Use numpy as last resort
                warnings.warn(
                    f"CPU JAX SVD also failed ({cpu_error}), using NumPy SVD",
                    RuntimeWarning,
                )
                # Convert to numpy, compute, convert back
                J_h_np = np.array(J_h)
                U_np, s_np, Vt_np = np.linalg.svd(J_h_np, full_matrices=full_matrices)

                # Convert back to JAX arrays
                U = jnp.array(U_np)
                s = jnp.array(s_np)
                V = jnp.array(np.conj(Vt_np).T)

                # No further fallback tier exists -- fail loudly rather than
                # silently returning a NaN-poisoned factorization.
                return _finite_or_raise(U, s, V, "NumPy")
        else:
            # Not a GPU-specific error, re-raise
            raise


def initialize_gpu_safely():
    """Configure GPU memory env vars to avoid cuSolver fragmentation.

    The authoritative configuration now happens in ``nlsq/__init__.py`` *before*
    JAX is imported, because the XLA PJRT GPU client only reads these variables
    at backend-initialization time. This function is retained for backward
    compatibility and best-effort use by callers that invoke it very early, but
    note: by the time it runs from ``nlsq.core.trf`` (module import) JAX is
    already imported, so any value set here may be ignored. It uses the
    *correct* XLA variable names — earlier code wrote non-existent
    ``JAX_PREALLOCATE_GPU_MEMORY`` / ``JAX_GPU_MEMORY_FRACTION`` names that XLA
    never reads, so the settings had no effect at all.
    """
    try:
        import os

        # Disable preallocation to avoid fragmentation (correct XLA var name).
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        # Cap device-memory fraction (correct XLA var name; replaces the
        # non-existent JAX_GPU_MEMORY_FRACTION used previously).
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")

    except Exception as e:
        warnings.warn(f"Could not configure GPU memory settings: {e}")
