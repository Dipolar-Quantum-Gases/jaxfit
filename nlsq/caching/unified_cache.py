"""Unified JAX JIT compilation cache for NLSQ.

This module consolidates three independent cache implementations
(compilation_cache.py, caching.py, smart_cache.py) into a single unified cache
with shape-relaxed keys, comprehensive statistics tracking, and optimized memory management.

Key Features
------------
- Shape-relaxed cache keys: (func_hash, dtype, rank) instead of full shapes
- Statistics: hits, misses, wrapper creations, hit_rate. The "compilation"
  counters and ``compile_time_ms`` count and time ``jax.jit(...)`` *wrapper
  construction*, which is lazy and takes well under a millisecond. Tracing and
  XLA compilation happen on the wrapper's first call and are not measured.
- LRU eviction with configurable maxsize
- Strong references: an entry keeps its function, and anything the function
  closes over, alive until LRU eviction or ``clear_cache()``
- Thread-safe operations via per-instance threading.Lock

Scope
-----
Only ``cached_jit`` / ``get_or_compile`` callers use this cache. curve_fit's own
compilation goes through ``jax.jit`` and ``least_squares``' wrapper cache, so
``cache_config`` has no effect on it, and ``result["cache_stats"]`` reflects
this cache only. ``disk_cache_enabled`` is accepted but not implemented.

Design Goals
------------
1. Reuse one jit wrapper across calls whose arguments share dtype and rank
   (JAX still re-traces per concrete shape inside the wrapper)
2. Backward compatibility with existing cache APIs (gradual migration)
3. Zero breaking changes to curve_fit API
"""

import hashlib
import inspect
import logging
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from functools import wraps
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from nlsq.caching._closure_serial import closure_serial as _closure_serial
from nlsq.config import require_x64

logger = logging.getLogger(__name__)


def _in_x64(jitted: Callable) -> Callable:
    """``jitted`` behind a guard that switches 64-bit precision on before each call."""

    def guard(method: Callable) -> Callable:
        def guarded(*args, **kwargs):
            require_x64()
            return method(*args, **kwargs)

        return wraps(method)(guarded)

    outer = guard(jitted)
    for name in ("lower", "trace", "eval_shape", "clear_cache", "_cache_size"):
        if hasattr(jitted, name):  # keep the jit object's own interface
            attr = getattr(jitted, name)
            # the first three trace the function, in the precision then in force
            setattr(
                outer,
                name,
                guard(attr) if name in ("lower", "trace", "eval_shape") else attr,
            )
    return outer


class UnifiedCache:
    """Unified compilation cache merging three legacy cache patterns.

    This cache provides:

    - Shape-relaxed keys: cache based on (func_hash, dtype, rank) not exact shapes
    - Stats: hits, misses, hit_rate, cache_size, and wrapper-creation counts and
      time (``compilations`` / ``compile_time_ms`` do not include XLA compile time)
    - LRU eviction when maxsize exceeded
    - Strong references to cached functions (and their closures) until LRU
      eviction or ``clear()``
    - Thread-safe operations via per-instance lock

    Attributes
    ----------
    maxsize : int
        Maximum number of compiled functions to cache
    enable_stats : bool
        Whether to track cache statistics
    disk_cache_enabled : bool
        Not implemented; ``True`` emits a warning and has no effect.

    Examples
    --------
    >>> cache = UnifiedCache(maxsize=128, enable_stats=True)
    >>> def my_func(x, a):
    ...     return a * x ** 2
    >>> x = jnp.array([1.0, 2.0, 3.0])
    >>> compiled = cache.get_or_compile(my_func, (x, 1.0), {}, static_argnums=(1,))
    >>> result = compiled(x, 1.0)
    >>> stats = cache.get_stats()
    >>> print(f"Hit rate: {stats['hit_rate']:.2%}")
    """

    def __init__(
        self,
        maxsize: int = 128,
        enable_stats: bool = True,
        disk_cache_enabled: bool = False,  # Deferred to Phase 2 (Task Group 9)
    ):
        """Initialize unified cache.

        Parameters
        ----------
        maxsize : int, default=128
            Maximum number of compiled functions to cache (LRU eviction)
        enable_stats : bool, default=True
            Track cache statistics (hits, misses, wrapper-creation time)
        disk_cache_enabled : bool, default=False
            Not implemented. ``True`` emits a ``UserWarning`` and is ignored.

        Raises
        ------
        ValueError
            If ``maxsize`` is less than 1.
        """
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self.maxsize = maxsize
        self.enable_stats = enable_stats
        if disk_cache_enabled:
            warnings.warn(
                "UnifiedCache disk caching is not implemented; "
                "disk_cache_enabled=True has no effect.",
                UserWarning,
                stacklevel=2,
            )
        self.disk_cache_enabled = disk_cache_enabled

        # LRU cache: OrderedDict preserves insertion order for efficient eviction
        self._cache: OrderedDict[str, Callable] = OrderedDict()

        # jax.jit wrapper-construction time per cache key (ms); not XLA compile time
        self._compile_times: dict[str, float] = {}

        # Statistics tracking
        if enable_stats:
            self._stats = {
                "hits": 0,
                "misses": 0,
                "compilations": 0,
                "evictions": 0,
                "cache_size": 0,
            }
        else:
            self._stats = {}

        # Per-instance lock for thread-safe cache operations
        self._lock = threading.Lock()
        self._generation = 0

    @staticmethod
    def _identity_tag(func: Callable) -> str:
        """Per-object identity token for ``func`` (weakref-registry serial).

        Bound methods are re-created on every attribute access, so they are
        keyed by their ``__self__``; everything else by the callable itself.
        """
        if inspect.ismethod(func):
            # Different methods of one instance must not share a tag.
            return (
                f"{UnifiedCache._identity_tag(func.__self__)}:"
                f"{UnifiedCache._identity_tag(func.__func__)}"
            )
        try:
            return str(_closure_serial(func))
        except TypeError:  # unhashable / non-weakrefable target
            return f"id{id(func)}"

    def _get_function_hash(self, func: Callable) -> str:
        """Generate an in-memory cache hash for a function.

        Combines function source code, signature, module and name with a
        per-object identity token. Source text alone does not determine
        behavior (closures, bound methods, callable instances,
        ``functools.partial`` and same-line lambdas all share source or
        have none), so the token is always mixed in. Nothing here is
        persisted to disk; the hash is only valid within this process.

        Parameters
        ----------
        func : Callable
            Function to hash

        Returns
        -------
        func_hash : str
            Hexadecimal hash string (16 characters)
        """
        tag = self._identity_tag(func)
        try:
            source = inspect.getsource(func)
            signature = str(inspect.signature(func))
            module = getattr(func, "__module__", "unknown")
            name = getattr(func, "__name__", "unknown")
            combined = f"{module}.{name}:{signature}\n{source}\n{tag}"
            return hashlib.sha256(combined.encode()).hexdigest()[:16]

        except (OSError, TypeError, ValueError):
            # Fallback for built-in functions, lambdas, or C functions
            try:
                if hasattr(func, "__code__"):
                    code = func.__code__
                    code_hash = hashlib.sha256(code.co_code).hexdigest()[:8]
                    return f"code_{code_hash}_{code.co_argcount}_{tag}"
                name = getattr(
                    func,
                    "__qualname__",
                    getattr(func, "__name__", "unknown"),
                )
                module = getattr(func, "__module__", "unknown")
                return hashlib.sha256(f"{module}.{name}\n{tag}".encode()).hexdigest()[
                    :16
                ]
            except (AttributeError, TypeError, ValueError):
                name = getattr(
                    func,
                    "__qualname__",
                    getattr(func, "__name__", "unknown"),
                )
                return hashlib.sha256(f"{name}\n{tag}".encode()).hexdigest()[:16]

    def _get_array_signature(self, arr) -> str:
        """Get signature for array based on dtype and rank (shape-relaxed).

        This is the key innovation: instead of caching by exact shape,
        cache by (dtype, rank) to enable reuse across different array sizes.

        Parameters
        ----------
        arr : array-like
            JAX or NumPy array

        Returns
        -------
        signature : str
            Signature string: "{dtype}_rank{rank}"
        """
        if isinstance(arr, (np.ndarray, jnp.ndarray, jax.Array)):
            dtype = str(arr.dtype)
            rank = len(arr.shape)
            return f"{dtype}_rank{rank}"
        # For non-arrays (scalars, etc.), use type name
        return type(arr).__name__

    def _generate_cache_key(
        self,
        func: Callable,
        args: tuple,
        kwargs: dict,
        static_argnums: tuple[int, ...],
        donate_argnums: tuple[int, ...] = (),
        func_hash: str | None = None,
    ) -> str:
        """Generate cache key from function and arguments (shape-relaxed).

        Cache key structure:
        (func_hash, static_argnums, donate_argnums, dtype_rank_signatures)

        This enables cache hits across different array sizes with same dtype/rank,
        sharing one jit wrapper across array sizes.

        Parameters
        ----------
        func : Callable
            Function to cache
        args : tuple
            Positional arguments
        kwargs : dict
            Keyword arguments
        static_argnums : tuple of int
            Indices of static arguments
        donate_argnums : tuple of int, default=()
            Indices of arguments to donate for memory efficiency. Must be
            part of the key: get_or_compile() actually compiles with this,
            and two calls differing only in donate_argnums would otherwise
            collide and reuse a compiled function that donates the wrong
            buffers.
        func_hash : str, optional
            Precomputed ``_get_function_hash(func)``; hashing reads the source
            file, so ``cached_jit`` computes it once per decorated function.

        Returns
        -------
        cache_key : str
            MD5 hash of key components
        """
        key_parts = []

        # 1. Function hash
        if func_hash is None:
            func_hash = self._get_function_hash(func)
        key_parts.append(f"func:{func_hash}")

        # 2. Static/donate argnums
        key_parts.append(f"static:{static_argnums}")
        key_parts.append(f"donate:{donate_argnums}")

        # 3. Array signatures (shape-relaxed: dtype + rank only)
        for i, arg in enumerate(args):
            if i in static_argnums:
                # Static args included in key by value
                key_parts.append(f"arg{i}_static:{type(arg).__name__}:{arg!r}")
            else:
                # Non-static args: use dtype + rank only (not full shape)
                sig = self._get_array_signature(arg)
                key_parts.append(f"arg{i}:{sig}")

        # 4. Keyword arguments: always traced dynamically by jax.jit (there is
        # no static_argnames), so key by dtype/rank or type, never by value.
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"kwarg_{k}:{self._get_array_signature(v)}")

        # Generate MD5 hash of key string
        key_str = "|".join(key_parts)
        return hashlib.md5(key_str.encode(), usedforsecurity=False).hexdigest()

    def get_or_compile(
        self,
        func: Callable,
        args: tuple,
        kwargs: dict,
        static_argnums: tuple[int, ...] = (),
        donate_argnums: tuple[int, ...] = (),
        func_hash: str | None = None,
    ) -> Callable:
        """Get the cached ``jax.jit`` wrapper for ``func`` or build and cache it.

        Statistics count wrapper constructions; the XLA compilation itself
        happens lazily on the returned function's first call.

        Thread-safe: the lock is held for dict operations only and released
        during expensive JIT compilation to avoid serializing parallel
        compilations.  A re-check after compilation prevents duplicate
        stores when multiple threads miss on the same key simultaneously.

        Parameters
        ----------
        func : Callable
            Function to compile
        args : tuple
            Arguments to function (for signature generation)
        kwargs : dict
            Keyword arguments
        static_argnums : tuple of int, default=()
            Indices of static arguments for JIT
        donate_argnums : tuple of int, default=()
            Indices of arguments to donate for memory efficiency
        func_hash : str, optional
            Precomputed ``_get_function_hash(func)`` (see ``_generate_cache_key``)

        Returns
        -------
        compiled_func : Callable
            JIT-compiled function (from cache or newly compiled)
        """
        require_x64()
        # Generate cache key (pure computation, no shared state)
        cache_key = self._generate_cache_key(
            func, args, kwargs, static_argnums, donate_argnums, func_hash
        )

        # Check cache under lock; record miss stats in the same acquisition
        with self._lock:
            if cache_key in self._cache:
                if self.enable_stats:
                    self._stats["hits"] += 1
                self._cache.move_to_end(cache_key)
                hit = self._cache[cache_key]
            else:
                hit = None
                # Cache miss -- update stats while we still hold the lock
                if self.enable_stats:
                    self._stats["misses"] += 1
                generation = self._generation
        if hit is not None:
            # Logged outside the (non-reentrant) lock: a handler may call get_stats().
            logger.debug(f"Cache hit for key {cache_key[:8]}...")
            return hit

        # Build the jit wrapper outside the lock. This is lazy: tracing and XLA
        # compilation happen on the wrapper's first call, not here.
        logger.debug(f"Cache miss for key {cache_key[:8]}..., building jit wrapper")
        start_time = time.time()
        jit_target = func
        if not inspect.isfunction(func):
            # JAX also keys on callable equality. A distinct Python function
            # keeps equal callable instances/bound methods from sharing traces.
            @wraps(func)
            def jit_target(*args, **kwargs):
                return func(*args, **kwargs)

        compiled_func = _in_x64(
            jax.jit(
                jit_target,
                static_argnums=static_argnums,
                donate_argnums=donate_argnums,
            )
        )
        compile_time_ms = (time.time() - start_time) * 1000

        # Store under lock (re-check to avoid duplicate compilation)
        evicted: Callable | None = None  # released after the lock is dropped
        evicted_key: str | None = None
        with self._lock:
            if generation != self._generation:
                return compiled_func
            if self.enable_stats:
                # Counted only once jax.jit accepted the options above.
                self._stats["compilations"] += 1
            # Another thread may have stored while we compiled
            if cache_key in self._cache:
                # Use the already-stored version, discard ours
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            self._compile_times[cache_key] = compile_time_ms

            if len(self._cache) >= self.maxsize:
                evicted_key = next(iter(self._cache))
                evicted = self._cache.pop(evicted_key)
                self._compile_times.pop(evicted_key, None)
                if self.enable_stats:
                    self._stats["evictions"] += 1

            self._cache[cache_key] = compiled_func

            if self.enable_stats:
                self._stats["cache_size"] = len(self._cache)

        if evicted_key is not None:
            logger.debug(f"Evicted cache entry {evicted_key[:8]}... (LRU)")
        del evicted
        return compiled_func

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        Returns
        -------
        stats : dict
            Cache statistics including:

            - hits : int - Number of cache hits
            - misses : int - Number of cache misses
            - compilations : int - Number of ``jax.jit`` wrappers built (not XLA
              compilations)
            - evictions : int - Number of LRU evictions
            - cache_size : int - Current cache size
            - hit_rate : float - Cache hit rate (hits / total_requests)
            - compile_time_ms : float - Total wrapper-construction time in
              milliseconds for the entries still cached. This excludes tracing
              and XLA compilation (kept under this key for compatibility).
            - jit_wrap_time_ms : float - Same value as ``compile_time_ms``
        """
        if not self.enable_stats:
            return {"enabled": False}

        with self._lock:
            total_requests = self._stats["hits"] + self._stats["misses"]
            hit_rate = (
                self._stats["hits"] / total_requests if total_requests > 0 else 0.0
            )
            total_compile_time_ms = sum(self._compile_times.values())
            return {
                **self._stats,
                "hit_rate": hit_rate,
                "total_requests": total_requests,
                "compile_time_ms": total_compile_time_ms,
                "jit_wrap_time_ms": total_compile_time_ms,
            }

    def clear(self):
        """Clear all cached compilations and reset statistics."""
        with self._lock:
            self._generation += 1
            # Swap, not clear(): dropping the wrappers can run user finalizers,
            # which must not execute while the non-reentrant lock is held.
            dropped = self._cache
            self._cache = OrderedDict()
            self._compile_times = {}

            if self.enable_stats:
                self._stats = {
                    "hits": 0,
                    "misses": 0,
                    "compilations": 0,
                    "evictions": 0,
                    "cache_size": 0,
                }

        del dropped
        # The wrappers share JAX's per-function trace cache; without this a
        # rebuilt wrapper would reuse the stale trace of an unchanged function.
        jax.clear_caches()
        logger.info("Unified cache cleared")

    def __repr__(self) -> str:
        """String representation of cache."""
        if self.enable_stats:
            stats = self.get_stats()
            return (
                f"UnifiedCache(size={stats['cache_size']}/{self.maxsize}, "
                f"hit_rate={stats['hit_rate']:.2%}, "
                f"compilations={stats['compilations']})"
            )
        with self._lock:
            size = len(self._cache)
        return f"UnifiedCache(size={size}/{self.maxsize})"


# Global unified cache instance
_global_unified_cache: UnifiedCache | None = None
_global_unified_cache_lock = threading.Lock()


def get_global_cache() -> UnifiedCache:
    """Get or create global unified cache instance (thread-safe).

    Returns
    -------
    cache : UnifiedCache
        Global unified cache instance
    """
    global _global_unified_cache  # noqa: PLW0603
    if _global_unified_cache is not None:  # Fast path (no lock)
        return _global_unified_cache
    with _global_unified_cache_lock:
        if _global_unified_cache is None:  # Double-check under lock
            _global_unified_cache = UnifiedCache(maxsize=128, enable_stats=True)
        return _global_unified_cache


def clear_cache():
    """Clear the global unified cache and curve_fit's model-wrapper cache.

    The ``MemoryManager`` array pool is not cleared; use
    ``get_memory_manager().clear_pool()`` for that.

    Also calls ``jax.clear_caches()`` (via ``UnifiedCache.clear``): the cached
    wrappers share JAX's own per-function trace cache, which would otherwise
    keep serving the old compilation of an unchanged function object. Every
    JIT-compiled function in the process is therefore recompiled on its next call.
    """
    global _global_unified_cache  # noqa: PLW0602
    if _global_unified_cache is not None:
        _global_unified_cache.clear()
    # Lazy: least_squares imports this module.
    from nlsq.core.least_squares import clear_wrapper_cache

    clear_wrapper_cache()
    jax.clear_caches()  # also covers a never-created global cache


def cached_jit(
    func: Callable | None = None,
    static_argnums: tuple[int, ...] = (),
    donate_argnums: tuple[int, ...] = (),
) -> Callable:
    """Decorator for cached JIT compilation using unified cache.

    This decorator provides automatic caching of JIT-compiled functions
    with shape-relaxed keys for better cache reuse.

    Parameters
    ----------
    func : Callable, optional
        Function to decorate
    static_argnums : tuple of int, default=()
        Indices of static arguments
    donate_argnums : tuple of int, default=()
        Indices of arguments to donate

    Returns
    -------
    decorated : Callable
        Decorated function with cached compilation

    Examples
    --------
    >>> @cached_jit(static_argnums=(1,))
    ... def my_function(x, n):
    ...     return x ** n

    >>> @cached_jit
    ... def simple_function(x):
    ...     return x ** 2
    """

    def decorator(f: Callable) -> Callable:
        cache = get_global_cache()
        func_hash: list[str] = []  # lazily filled: hashing reads the source file

        @wraps(f)
        def wrapper(*args, **kwargs):
            if not func_hash:
                func_hash.append(cache._get_function_hash(f))
            compiled_func = cache.get_or_compile(
                f,
                args,
                kwargs,
                static_argnums=static_argnums,
                donate_argnums=donate_argnums,
                func_hash=func_hash[0],
            )
            return compiled_func(*args, **kwargs)

        # Store reference to original function
        wrapper.__wrapped__ = f
        return wrapper

    if func is None:
        # Called with arguments: @cached_jit(static_argnums=(1,))
        return decorator
    # Called without arguments: @cached_jit
    return decorator(func)


def get_cache_stats() -> dict[str, Any]:
    """Get statistics from the global unified cache.

    Returns
    -------
    stats : dict
        Cache statistics
    """
    return get_global_cache().get_stats()
