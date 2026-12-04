"""Diagnostic Plugin System for domain-specific extensions.

This module provides an extensible plugin architecture for domain-specific
diagnostic checks. Users can create custom plugins that integrate with
the standard health report.

The plugin system consists of:
- DiagnosticPlugin: Protocol defining the plugin interface
- PluginRegistry: Thread-safe global registry for plugins
- run_plugins(): Function to execute all registered plugins

Example
-------
>>> from nlsq.diagnostics import (
...     DiagnosticPlugin,
...     PluginRegistry,
...     PluginResult,
...     ModelHealthIssue,
...     IssueCategory,
...     IssueSeverity,
... )
>>> import numpy as np
>>>
>>> class MyDomainPlugin:
...     @property
...     def name(self) -> str:
...         return "my-domain"
...
...     def analyze(
...         self,
...         jacobian: np.ndarray,
...         parameters: np.ndarray,
...         residuals: np.ndarray,
...         **context
...     ) -> PluginResult:
...         issues = []
...         # Domain-specific analysis...
...         return PluginResult(
...             plugin_name=self.name,
...             data={"custom_metric": 1.0},
...             issues=issues,
...         )
>>>
>>> # Register the plugin
>>> PluginRegistry.register(MyDomainPlugin())
"""

from __future__ import annotations

import contextlib
import threading
import time
import warnings
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from nlsq.config import (
    require_x64,
    to_float64,
    x64_restored,
)
from nlsq.diagnostics.types import (
    IssueCategory,
    IssueSeverity,
    ModelHealthIssue,
    PluginResult,
)


@runtime_checkable
class DiagnosticPlugin(Protocol):
    """Protocol for diagnostic plugins.

    Users implement this protocol to create custom diagnostics that
    integrate with NLSQ's health report system.

    Attributes
    ----------
    name : str
        Unique plugin name. Should be a short, descriptive identifier.
        Convention: lowercase with hyphens (e.g., "optical-scattering").

    Protocol
    --------
    analyze(jacobian, parameters, residuals, **context)
        Run the plugin's analysis and return results.

    Example
    -------
    >>> class OpticalScatteringPlugin:
    ...     @property
    ...     def name(self) -> str:
    ...         return "optical-scattering"
    ...
    ...     def analyze(
    ...         self,
    ...         jacobian: np.ndarray,
    ...         parameters: np.ndarray,
    ...         residuals: np.ndarray,
    ...         **context
    ...     ) -> PluginResult:
    ...         issues = []
    ...         # Domain-specific analysis...
    ...         if any(parameters < 0):
    ...             issues.append(ModelHealthIssue(...))
    ...         return PluginResult(
    ...             plugin_name=self.name,
    ...             data={"my_metric": value},
    ...             issues=issues,
    ...         )
    ...
    >>> # Register the plugin
    >>> PluginRegistry.register(OpticalScatteringPlugin())
    """

    @property
    def name(self) -> str:
        """Unique plugin name.

        Should be a short, descriptive identifier.
        Convention: lowercase with hyphens (e.g., "optical-scattering").

        Returns
        -------
        str
            The plugin's unique name.
        """
        ...

    def analyze(
        self,
        jacobian: np.ndarray,
        parameters: np.ndarray,
        residuals: np.ndarray,
        **context: Any,
    ) -> PluginResult:
        """Run plugin analysis.

        Parameters
        ----------
        jacobian : np.ndarray
            Jacobian matrix at solution (n_residuals x n_params).
        parameters : np.ndarray
            Fitted parameters.
        residuals : np.ndarray
            Residuals at solution.
        **context : Any
            Additional context passed from curve_fit:
            - xdata: Independent variable data
            - ydata: Dependent variable data
            - bounds: Parameter bounds
            - model: Model function
            - config: DiagnosticsConfig

        Returns
        -------
        PluginResult
            Analysis results with any detected issues.
        """
        ...


DiagnosticPlugin.__module__ = "nlsq.diagnostics"
DiagnosticPlugin.analyze.__module__ = "nlsq.diagnostics"


class PluginRegistry:
    """Global registry for diagnostic plugins.

    Thread-safe singleton for managing plugin registration.
    Plugins are stored by name and can be registered, unregistered,
    retrieved, or listed.

    This class uses class-level storage and methods, so it acts as
    a singleton without explicit instantiation.

    Example
    -------
    >>> from nlsq.diagnostics import PluginRegistry
    >>> # Register a plugin
    >>> PluginRegistry.register(my_plugin)
    >>> # Get a plugin by name
    >>> plugin = PluginRegistry.get("my-plugin")
    >>> # List all plugins
    >>> all_plugins = PluginRegistry.all()
    >>> # Clear all plugins (for testing)
    >>> PluginRegistry.clear()
    """

    _plugins: ClassVar[dict[str, DiagnosticPlugin]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def register(cls, plugin: DiagnosticPlugin) -> None:
        """Register a diagnostic plugin.

        Parameters
        ----------
        plugin : DiagnosticPlugin
            Plugin instance to register.

        Raises
        ------
        ValueError
            If a plugin with the same name is already registered.

        Example
        -------
        >>> PluginRegistry.register(MyPlugin())
        """
        # Read the name before taking the (non-reentrant) lock: a `name`
        # property that touches the registry would otherwise deadlock.
        name = plugin.name
        if not isinstance(name, str) or not name:
            raise ValueError(f"Plugin name must be a non-empty str, got {name!r}")
        with cls._lock:
            if name in cls._plugins:
                raise ValueError(
                    f"Plugin '{name}' is already registered. "
                    "Use unregister() first to replace it.",
                )
            cls._plugins[name] = plugin

    @classmethod
    def unregister(cls, name: str) -> bool:
        """Unregister a plugin by name.

        Parameters
        ----------
        name : str
            Name of the plugin to unregister.

        Returns
        -------
        bool
            True if the plugin was found and removed, False otherwise.

        Example
        -------
        >>> PluginRegistry.register(MyPlugin())  # MyPlugin.name == "my-plugin"
        >>> PluginRegistry.unregister("my-plugin")
        True
        >>> PluginRegistry.unregister("my-plugin")  # already removed
        False
        """
        # Pop under the lock but drop the last reference after releasing it: a
        # plugin finalizer that consults the registry would deadlock otherwise.
        with cls._lock:
            removed = cls._plugins.pop(name, None)
        found = removed is not None
        del removed
        return found

    @classmethod
    def get(cls, name: str) -> DiagnosticPlugin | None:
        """Get a plugin by name.

        Parameters
        ----------
        name : str
            Name of the plugin to retrieve.

        Returns
        -------
        DiagnosticPlugin | None
            Plugin instance if found, None otherwise.

        Example
        -------
        >>> plugin = PluginRegistry.get("my-plugin")
        >>> if plugin is not None:
        ...     result = plugin.analyze(...)
        """
        with cls._lock:
            return cls._plugins.get(name)

    @classmethod
    def all(cls) -> list[DiagnosticPlugin]:
        """Get all registered plugins.

        Returns
        -------
        list[DiagnosticPlugin]
            List of all registered plugin instances.
            This is a copy; modifying it does not affect the registry.

        Example
        -------
        >>> for plugin in PluginRegistry.all():
        ...     print(plugin.name)
        """
        with cls._lock:
            return list(cls._plugins.values())

    @classmethod
    def _items(cls) -> list[tuple[str, DiagnosticPlugin]]:
        """Snapshot of (registered name, plugin) pairs."""
        with cls._lock:
            return list(cls._plugins.items())

    @classmethod
    def clear(cls) -> None:
        """Unregister all plugins.

        Primarily for testing purposes.

        Example
        -------
        >>> PluginRegistry.clear()
        >>> assert len(PluginRegistry.all()) == 0
        """
        with cls._lock:  # swap out, so finalizers run after the lock is released
            old = list(cls._plugins.values())
            cls._plugins.clear()
        del old


def _normalize_issue(issue: Any) -> ModelHealthIssue | None:
    """Rebuild a duck-typed issue as a canonical :class:`ModelHealthIssue`.

    Aggregation, warnings and serialization read every field and compare the
    severity/category *enums*, so an accepted issue must carry real enum members
    and usable types. Returns ``None`` if any field is missing or invalid.
    """
    try:
        affected = issue.affected_parameters
        if affected is not None:
            if not isinstance(affected, (tuple, list)):
                return None
            # Parameter indices: Python/NumPy integers only (bool is not an index).
            if not all(
                isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                for i in affected
            ):
                return None
            affected = tuple(int(i) for i in affected)
        if not isinstance(issue.details, dict):
            return None
        return ModelHealthIssue(
            category=IssueCategory[issue.category.name],
            severity=IssueSeverity[issue.severity.name],
            code=_require_str(issue.code),
            message=_require_str(issue.message),
            affected_parameters=affected,
            details=issue.details,
            recommendation=_require_str(issue.recommendation),
        )
    except (AttributeError, TypeError, KeyError, ValueError):
        return None


def _require_str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("expected str")
    return value


def run_plugins(
    jacobian: np.ndarray,
    parameters: np.ndarray,
    residuals: np.ndarray,
    **context: Any,
) -> dict[str, PluginResult]:
    """Execute all registered plugins with exception isolation.

    This function runs each registered plugin's analyze() method and
    collects the results. If a plugin raises an exception, it is caught,
    logged via warnings, and the plugin's result is marked as unavailable.
    Other plugins continue executing normally (FR-014).

    Parameters
    ----------
    jacobian : np.ndarray
        Jacobian matrix at solution (n_residuals x n_params).
    parameters : np.ndarray
        Fitted parameters.
    residuals : np.ndarray
        Residuals at solution.
    **context : Any
        Additional context for plugins:
        - xdata: Independent variable data
        - ydata: Dependent variable data
        - bounds: Parameter bounds
        - model: Model function
        - config: DiagnosticsConfig

    Returns
    -------
    dict[str, PluginResult]
        Mapping of plugin name to result.
        If a plugin fails, its result has available=False with error_message.

    Example
    -------
    >>> from nlsq.diagnostics import run_plugins
    >>> results = run_plugins(jacobian, params, residuals, xdata=x, ydata=y)
    >>> for name, result in results.items():
    ...     if result.available:
    ...         print(f"{name}: {len(result.issues)} issues")
    ...     else:
    ...         print(f"{name}: FAILED - {result.error_message}")
    """
    require_x64()
    jacobian = to_float64(jacobian)
    parameters = to_float64(parameters)
    residuals = to_float64(residuals)
    results: dict[str, PluginResult] = {}

    # Plugins get read-only views: an in-place edit raises (and is isolated below)
    # instead of silently rewriting the caller's data and the fit's residuals.
    def _frozen(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            value = value.view()
            value.flags.writeable = False
        return value

    jacobian, parameters, residuals = (
        _frozen(jacobian),
        _frozen(parameters),
        _frozen(residuals),
    )
    context = {k: _frozen(v) for k, v in context.items()}

    # Key by the registered name, not a re-read ``plugin.name`` that a plugin
    # could change (and so overwrite another plugin's result).
    for plugin_name, plugin in PluginRegistry._items():
        start_time = time.perf_counter()

        try:
            with x64_restored():  # user code
                result = plugin.analyze(
                    jacobian=jacobian,
                    parameters=parameters,
                    residuals=residuals,
                    **context,
                )

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Handle None or malformed return: a plugin that returns None or
            # something that isn't a PluginResult did not actually complete
            # its analysis, so it must be reported unavailable -- not
            # silently converted into an empty, issue-free "success".
            # Use duck typing to handle module identity issues with pytest-xdist.
            if result is None or not (
                hasattr(result, "plugin_name")
                and hasattr(result, "available")
                and hasattr(result, "data")
                and hasattr(result, "issues")
            ):
                results[plugin_name] = PluginResult(
                    plugin_name=plugin_name,
                    available=False,
                    error_message=(
                        f"Plugin '{plugin_name}' returned "
                        f"{result!r} instead of a PluginResult"
                    ),
                    data={},
                    issues=[],
                    computation_time_ms=elapsed_ms,
                )
                continue

            # Attribute the result to the registered key, not whatever
            # `plugin_name` the plugin itself claims in its return value --
            # otherwise a plugin can misreport its identity and corrupt
            # report/serialization attribution under a different key.
            # Later aggregation reads severity/code/category/message of every
            # issue: drop (and warn about) malformed ones instead of letting
            # one bad plugin crash the whole health report.
            if not isinstance(result.issues, (list, tuple)):
                with contextlib.suppress(Warning):  # warnings-as-errors
                    warnings.warn(
                        f"Diagnostic plugin '{plugin_name}' returned issues of "
                        f"type {type(result.issues).__name__}, expected a list "
                        "or tuple; marking the plugin unavailable",
                        UserWarning,
                        stacklevel=2,
                    )
                results[plugin_name] = PluginResult(
                    plugin_name=plugin_name,
                    available=False,
                    error_message=(
                        f"issues must be a list or tuple, got "
                        f"{type(result.issues).__name__}"
                    ),
                    data={},
                    issues=[],
                    computation_time_ms=elapsed_ms,
                )
                continue
            issues = []
            for issue in result.issues:
                normalized = _normalize_issue(issue)
                if normalized is not None:
                    issues.append(normalized)
                else:
                    # Under warnings-as-errors the warning must not discard
                    # the plugin's valid issues.
                    with contextlib.suppress(Warning):
                        warnings.warn(
                            f"Diagnostic plugin '{plugin_name}' returned an "
                            f"invalid issue {issue!r}; ignoring it",
                            UserWarning,
                            stacklevel=2,
                        )
            available = bool(result.available)  # array-valued -> ValueError, isolated
            results[plugin_name] = PluginResult(
                plugin_name=plugin_name,
                available=available,
                error_message=result.error_message,
                data=result.data,
                issues=issues,
                computation_time_ms=elapsed_ms,
            )

        except Exception as e:
            # Exception isolation per FR-014 -- covers name access too.
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Emit warning about plugin failure. Under warnings-as-errors the
            # warning would escape and abort the remaining plugins; the failure
            # is already recorded in the unavailable result below.
            with contextlib.suppress(Warning):
                warnings.warn(
                    f"Diagnostic plugin '{plugin_name}' failed: {e}",
                    UserWarning,
                    stacklevel=2,
                )

            # Create unavailable result with error message
            results[plugin_name] = PluginResult(
                plugin_name=plugin_name,
                available=False,
                error_message=str(e),
                data={},
                issues=[],
                computation_time_ms=elapsed_ms,
            )

    return results
