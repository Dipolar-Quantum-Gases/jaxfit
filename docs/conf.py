# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import logging
import os
import posixpath
import sys
import warnings
from pathlib import Path

# Filter out specific warnings that we can't easily suppress
warnings.filterwarnings("ignore", category=UserWarning, module="sphinx")

# Suppress duplicate object description warnings from autodoc/autosummary
# These occur when classes are documented both in autosummary stubs and main module docs
warnings.filterwarnings(
    "ignore",
    message=r"duplicate object description",
    category=UserWarning,
)

# Configure Sphinx logging to suppress duplicate object warnings
logging.getLogger("sphinx.domains.python").setLevel(logging.ERROR)

add_path = os.path.abspath("../..")
sys.path.insert(0, os.path.abspath("../.."))
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
)  # notebook_utils

# Module aliases for backward compatibility with documentation
# The package was reorganized in v0.4.2 but docs still reference old paths
import importlib

_MODULE_ALIASES = {
    "nlsq.adaptive_hybrid_streaming": "nlsq.streaming.adaptive_hybrid",
    "nlsq.fallback": "nlsq.stability.fallback",
    "nlsq.bound_inference": "nlsq.precision.bound_inference",
    "nlsq.least_squares": "nlsq.core.least_squares",
    "nlsq.svd_fallback": "nlsq.stability.svd_fallback",
    "nlsq.loss_functions": "nlsq.core.loss_functions",
    "nlsq.functions": "nlsq.core.functions",
    "nlsq.sparse_jacobian": "nlsq.core.sparse_jacobian",
    "nlsq.memory_manager": "nlsq.caching.memory_manager",
    "nlsq.error_messages": "nlsq.utils.error_messages",
    "nlsq.algorithm_selector": "nlsq.precision.algorithm_selector",
    "nlsq.profiling": "nlsq.utils.profiling",
    # Note: nlsq.diagnostics is a real top-level package (Model Health Diagnostics System)
    # The old nlsq.utils.diagnostics module still exists for optimization monitoring
    "nlsq.hybrid_streaming_config": "nlsq.streaming.hybrid_config",
    "nlsq.large_dataset": "nlsq.streaming.large_dataset",
    "nlsq.logging": "nlsq.utils.logging",
    "nlsq.parameter_estimation": "nlsq.precision.parameter_estimation",
    "nlsq.workflow": "nlsq.core.workflow",
    "nlsq.recovery": "nlsq.stability.recovery",
    "nlsq.unified_cache": "nlsq.caching.unified_cache",
    "nlsq.profiler": "nlsq.utils.profiler",
    "nlsq.minpack": "nlsq.core.minpack",
    "nlsq.parameter_normalizer": "nlsq.precision.parameter_normalizer",
    "nlsq.trf": "nlsq.core.trf",
    "nlsq.profiler_visualization": "nlsq.utils.profiler_visualization",
    "nlsq.validators": "nlsq.utils.validators",
    "nlsq.stability": "nlsq.stability.guard",
}

for alias, real_module in _MODULE_ALIASES.items():
    try:
        mod = importlib.import_module(real_module)
        sys.modules[alias] = mod
    except ImportError:
        pass  # Module not available, skip alias


# -- Project information -----------------------------------------------------

project = "NLSQ"
copyright = (
    "2024-2025, Wei Chen (Argonne National Laboratory) | 2022, Original JAXFit Authors"
)
author = "Wei Chen"

# Get version dynamically
# (imports already done above)

try:
    from nlsq import __version__

    release = __version__
    version = ".".join(__version__.split(".")[:2])  # short version
except ImportError:
    release = "unknown"
    version = "unknown"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx.ext.doctest",
    "sphinx.ext.coverage",
    "sphinx.ext.duration",
    "sphinx_copybutton",  # Copy button for code blocks
    "myst_parser",  # Enabled for developer documentation in Markdown
    "sphinx_design",  # For grid cards and tabs in documentation
]

suppress_warnings = [
    "ref.citation",  # Many duplicated citations in numpy/scipy docstrings.
    "ref.footnote",  # Many unreferenced footnotes in numpy/scipy docstrings
    "ref.python",  # Suppress ambiguous cross-reference warnings for classes in multiple modules
    "toc.excluded",  # Suppress toctree warnings for documents in multiple toctrees
    "toc.not_included",  # Suppress warnings for autosummary-generated files not in explicit toctree
    "autosummary",  # Suppress autosummary warnings
    "autodoc",  # Suppress autodoc warnings including duplicate object descriptions
    "autodoc.import_object",  # Suppress missing import warnings for experimental features
    "app.add_node",  # Suppress node warnings
    "app.add_directive",  # Suppress directive warnings
    "app.add_role",  # Suppress role warnings
    "duplicate",  # Suppress duplicate object description warnings
    "py:duplicate",  # Suppress Python domain duplicate warnings
    "object",  # Suppress object-related warnings
]

# Additional Sphinx configuration to handle duplicate warnings
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

# One parameter per line for signatures over 80 characters, in HTML and PDF: wrapped
# as one block, a long signature ran off a PDF page.
python_maximum_signature_line_length = 80

# Configure autodoc to not warn about duplicate descriptions
autodoc_warningiserror = False

# Handle duplicate object warnings by making Sphinx less strict
keep_warnings = False

# Nitpick configuration to ignore specific warnings
nitpicky = False

# When nitpicky mode is enabled via -n flag, ignore common type description patterns
# These are informal type descriptions in docstrings, not actual class references
nitpick_ignore = [
    ("py:class", "callable"),
    ("py:class", "optional"),
    ("py:class", "array_like"),
    ("py:class", "arrays"),
    ("py:class", "function"),
    ("py:class", "default True"),
    ("py:class", "default False"),
    ("py:class", "np.ndarray"),
    # Suppress ambiguous cross-reference warnings for classes defined in multiple modules
    ("py:class", "OptimizeResult"),
    ("py:class", "PerformanceProfiler"),
    # JAX array types (not in intersphinx)
    ("py:class", "jnp.ndarray"),
    ("py:class", "jax.Array"),
    # Python stdlib types sometimes not resolved
    ("py:class", "Path"),
    ("py:class", "pathlib.Path"),
    # Internal class references in docstrings
    ("py:class", "auto"),
    ("py:class", "ClusterInfo"),
    ("py:class", "OptimizationGoal"),
    ("py:class", "LDMemoryConfig"),
    ("py:class", "MultiGPUConfig"),
    ("py:class", "UnifiedCache"),
    ("py:class", "CheckpointInfo"),
    ("py:class", "AggregateStats"),
    ("py:class", "CommonError"),
    # Default value patterns in signatures
    ("py:class", "default=128"),
    ("py:class", "default=True"),
    ("py:class", "default=False"),
    ("py:class", "default="),
    # Base class references
    ("py:class", "nlsq.workflow.OptimizationGoal"),
    ("py:class", "nlsq.types.CheckpointInfo"),
    ("py:class", "nlsq.types.AggregateStats"),
    ("py:class", "nlsq.types.CommonError"),
    # Common docstring type patterns
    ("py:class", "ndarray"),
    ("py:class", "n"),
    ("py:class", "shape"),
    ("py:class", "array-like"),
    ("py:class", "csr_matrix"),
    ("py:class", "Figure"),
    ("py:class", "Logger"),
    ("py:class", "jnp.dtype"),
    # Internal config/state classes
    ("py:class", "OptimizationState"),
    ("py:class", "MemoryConfig"),
    ("py:class", "LargeDatasetConfig"),
    ("py:class", "DatasetStats"),
    ("py:class", "nlsq.callbacks.CallbackBase"),
    # More default value patterns
    ("py:class", "default=100"),
    ("py:class", "default=10"),
    ("py:class", "default='auto'"),
    ("py:class", "default=1.0"),
    ("py:class", "default=0.0"),
    ("py:class", "default=None"),
]

# Ignore py:obj references that Sphinx can't resolve
nitpick_ignore_regex = [
    # Function/class references
    (r"py:obj", r".*curve_fit.*"),
    (r"py:obj", r".*Config.*"),
    (r"py:obj", r".*Normalizer.*"),
    (r"py:obj", r".*Selector.*"),
    (r"py:obj", r".*Upgrader.*"),
    (r"py:obj", r".*Monitor.*"),
    (r"py:obj", r".*Fitter.*"),
    (r"py:obj", r".*Tracker.*"),
    (r"py:obj", r".*Orchestrator.*"),
    (r"py:obj", r"nlsq\..*"),  # All nlsq module references
    (r"py:obj", r"estimate_p0.*"),
    (r"py:obj", r"detect_function.*"),
    (r"py:obj", r"fit$"),
    (r"py:obj", r"_save_checkpoint"),
    (r"py:obj", r"_load_checkpoint"),
    (r"py:obj", r"_process_batch.*"),
    # Default value patterns
    (r"py:class", r"default.*"),
    (r"py:class", r"default \d+.*"),
    # String literal types from docstrings
    (r"py:class", r"'.*'"),
    (r"py:class", r"\{.*"),
    # Descriptive type patterns
    (r"py:class", r"ndarray.*"),
    (r"py:class", r"sparse.*"),
    (r"py:class", r"various.*"),
    (r"py:class", r"\d+"),  # Numeric literals
]

# Additional specific ignores for internal classes
nitpick_ignore += [
    # Internal optimizer classes
    ("py:class", "AutoDiffJacobian"),
    ("py:class", "ConvergenceMetrics"),
    ("py:class", "LinearOperator"),
    ("py:class", "LogLevel"),
    # Single-letter type hints from math notation
    ("py:class", "k"),
    ("py:class", "m"),
    ("py:class", "p"),
    ("py:class", "x"),
    # Internal NLSQ classes
    ("py:class", "TrustRegionReflective"),
    ("py:class", "PrecisionUpgrader"),
    ("py:class", "PrecisionState"),
    ("py:class", "NLSQLogger"),
    ("py:class", "LossFunctionsJIT"),
    ("py:class", "JITCompilationCache"),
    ("py:class", "CurveFitResult"),
    ("py:class", "BestParameterTracker"),
    ("py:class", "nlsq.result.CurveFitResult"),
    # Descriptive types
    ("py:class", "file-like object"),
    ("py:class", "2-tuple"),
    # py:obj references
    ("py:obj", "AdaptiveHybridStreamingOptimizer"),
    ("py:obj", "PrecisionState"),
    ("py:obj", "OptimizationState"),
    ("py:obj", "ConvergenceMetrics"),
    ("py:obj", "format_error_message"),
    ("py:obj", "estimate_initial_parameters"),
    ("py:obj", "device_put"),
    ("py:obj", "apply_automatic_fixes"),
    ("py:obj", "analyze_failure"),
    # py:mod references
    ("py:mod", "notebook_utils"),
    ("py:mod", "nlsq.profiling"),
]

# Regex patterns for closing braces in dict types
nitpick_ignore_regex += [
    (r"py:class", r".*\}$"),  # Catch dict closing braces like 'halton'}
    (r"py:class", r"False\}"),
    (r"py:class", r".*with shape.*"),  # "int with shape", "ndarray with shape"
    (r"py:class", r".*object$"),  # "config object", "file-like object"
]

# Final specific ignores
nitpick_ignore += [
    # Module references
    ("py:mod", "nlsq.diagnostics"),
    # More internal classes
    ("py:class", "result"),
    ("py:class", "OptimizationError"),
    ("py:class", "nlsq.trf.TrustRegionJITFunctions"),
    ("py:class", "nlsq.ParameterNormalizer"),
    ("py:class", "nlsq.large_dataset.LDMemoryConfig"),
    ("py:class", "nlsq.LargeDatasetHandler"),
    ("py:class", "nlsq.large_dataset.DataChunker"),
    ("py:class", "matplotlib.axes.Axes"),
    ("py:class", "generator"),
    ("py:class", "CallbackBase"),
    # Plotly and GUI classes
    ("py:class", "go.Figure"),
    ("py:class", "FitConfig"),
    ("py:class", "plotly.graph_objects.Figure"),
    ("py:class", "pd.DataFrame"),
    ("py:class", "ProgressCallback"),
    ("py:class", "ValidationResult"),
    ("py:class", "DataLoader"),
    ("py:class", "ModelRegistry"),
    ("py:class", "ResultExporter"),
    ("py:class", "ModelFunction"),
    # Bound inference types (variable names parsed as types)
    ("py:class", "x_min"),
    ("py:class", "y_min"),
    ("py:class", "x_range"),
]

# Custom event handler removed - caused TypeError

# Autodoc configuration
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "exclude-members": "__weakref__",
    "show-inheritance": True,
}
autosummary_generate = True
autodoc_mock_imports = []
autodoc_typehints_format = "short"

# Napoleon configuration for Google/NumPy docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_type_aliases = None

# Notebooks are not included in the documentation build
# Example notebooks are available in the examples/ directory

# MyST configuration
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

# Source file types - RST for main docs, Markdown for developer docs
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "jax": ("https://jax.readthedocs.io/en/latest/", None),
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    ".nlsq_cache",
    "agents",  # agent-skill config (issue tracker, triage labels), not published docs
    "adr",  # architecture decision records, not published docs
    "superpowers",  # agent plans/specs, not published docs
]
autodoc_typehints = "description"

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"
html_title = f"{project} Documentation"
html_static_path = ["_static"]

# Furo theme options
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#2563eb",
        "color-brand-content": "#1d4ed8",
    },
    "dark_css_variables": {
        "color-brand-primary": "#60a5fa",
        "color-brand-content": "#93c5fd",
    },
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "top_of_page_button": "edit",
}

# Additional HTML options
html_show_sourcelink = True
html_show_sphinx = True
html_show_copyright = True
html_last_updated_fmt = "%b %d, %Y"

# Logo and favicon
# html_logo = "_static/NLSQ_logo.png"
# html_favicon = "_static/favicon.ico"

# -- Linkcheck configuration -------------------------------------------------

# Ignore known broken or problematic links
linkcheck_ignore = [
    # Files that may not exist in remote repo yet
    r"https://github\.com/imewei/nlsq/blob/main/CODE_OF_CONDUCT\.md",
    r"https://github\.com/imewei/NLSQ/blob/main/.*",  # Case-sensitive URLs
    # Rate-limited or auth-required URLs
    r"https://github\.com/orgs/community/.*",
]

# Handle known redirects gracefully
linkcheck_allowed_redirects = {
    r"https://doi\.org/.*": r"https://arxiv\.org/.*",
    r"https://jax\.readthedocs\.io/.*": r"https://docs\.jax\.dev/.*",
    r"https://nlsq\.readthedocs\.io/?$": r"https://nlsq\.readthedocs\.io/en/latest/",
    r"https://numpydoc\.readthedocs\.io/?$": r"https://numpydoc\.readthedocs\.io/en/latest/",
    r"https://www\.sphinx-doc\.org/?$": r"https://www\.sphinx-doc\.org/en/master/",
    r"https://codeql\.github\.com/.*": r"https://docs\.github\.com/.*",
    r"https://support\.github\.com/?$": r"https://support\.github\.com/request/landing",
}

# Linkcheck settings
linkcheck_timeout = 30
linkcheck_retries = 2
linkcheck_workers = 5

# -- Copy button configuration -----------------------------------------------
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True

# -- Options for LaTeX output ------------------------------------------------
latex_engine = "xelatex"
latex_elements = {
    "papersize": "letterpaper",
    "pointsize": "11pt",
    "cmappkg": "",
    # hmargin: margins 0.03in narrower than the default 1in, so the longest class
    # signature fits.
    "sphinxsetup": "verbatimforcewraps=true,verbatimmaxoverfull=0,hmargin=0.97in",
    # 80-column code blocks and diagrams are wider than the text at body size.
    "fvset": r"\fvset{fontsize=\small}",
    # Sphinx rolls longtable back to v4.13, whose \LT@p@ftntext is not \long, so
    # hyperref's \CheckCommand warns. Same body, declared \long before hyperref.
    "extrapackages": r"""
\makeatletter
\long\def\LT@p@ftntext#1{%
  \edef\@tempa{\the\LT@p@ftn\noexpand\footnotetext[\the\c@footnote]}%
  \global\LT@p@ftn\expandafter{\@tempa{#1}}}
\makeatother
""",
    "preamble": r"""
\usepackage{unicode-math}
\usepackage{bm}
\setlength{\headheight}{13.6pt}
\addtolength{\topmargin}{-1.6pt}
\usepackage{etoolbox}
% One index column: dotted module paths do not fit in two.
\usepackage[columns=1,font=footnotesize]{idxlayout}
% Narrow table columns: smaller type and a floor on the column width.
\AtBeginEnvironment{tabulary}{\footnotesize}
\setlength{\tymin}{46pt}
% Splitting a code block or admonition box across pages (framed.sty) can leave a
% piece up to 3.4pt too tall, or underfull. Tolerated inside those two only.
\AtBeginEnvironment{sphinxVerbatim}{\vfuzz=3.5pt \vbadness=10000 }
\AtBeginEnvironment{sphinxheavybox}{\vfuzz=3.5pt \vbadness=10000 }
\makeatletter
% Room for four-digit page numbers in the contents.
\renewcommand*\@pnumwidth{2.4em}
% Ragged right in text, lists and table cells: long identifiers cannot justify.
\AtBeginDocument{\@rightskip\@flushglue\rightskip\@rightskip}
\appto\@arrayparboxrestore{\@rightskip\@flushglue\rightskip\@rightskip}
% Let identifiers wrap after underscores.
\AtBeginDocument{%
  \let\nlsq@underscore\_%
  \protected\def\_{\nlsq@underscore\allowbreak}}
% Some code blocks inside a framed box do not break across pages, so Examples and
% Notes boxes ran off the page. Draw those (also "Example") with rules only; any
% other title stays boxed. The \needspace keeps a heading with what follows it.
\let\nlsq@boxed\sphinxadmonition
\let\nlsq@endboxed\endsphinxadmonition
\renewenvironment{sphinxadmonition}[2]{%
  \ifboolexpr{test {\ifstrequal{#2}{Examples}} or test {\ifstrequal{#2}{Example}}
              or test {\ifstrequal{#2}{Notes}}}
    {\def\nlsq@end{\end{sphinxlightbox}}%
     \sphinxcolorlet{spx@notice@bordercolor}{sphinx#1BorderColor}%
     \spx@notice@border 1pt\relax
     \needspace{8\baselineskip}%
     \begin{sphinxlightbox}\sphinxstrong{#2}\par}%
    {\def\nlsq@end{\nlsq@endboxed}%
     \nlsq@boxed{#1}{#2}}%
}{\nlsq@end}
\makeatother
""",
}

latex_documents = [
    (
        "index",
        "nlsq.tex",
        "NLSQ Documentation",
        author,
        "manual",
    ),
]

# -- Options for MathJax -----------------------------------------------------
mathjax3_config = {
    "tex": {
        "macros": {
            "vec": [r"\boldsymbol{#1}", 1],
            "mat": [r"\mathbf{#1}", 1],
        }
    }
}


# -- Redirects for removed pages ---------------------------------------------
# Published URL (no suffix) -> replacement page. Written as meta-refresh pages after an HTML build.
REMOVED_PAGE_REDIRECTS = {
    "tutorials/01_first_fit": "tutorials/routine/getting_started/first_fit",
    "tutorials/02_understanding_results": "tutorials/routine/getting_started/understanding_results",
    "tutorials/03_fitting_with_bounds": "tutorials/routine/data_handling/bounds",
    "tutorials/05_large_datasets": "tutorials/routine/data_handling/large_datasets",
    "tutorials/06_gpu_acceleration": "tutorials/routine/gpu_acceleration/gpu_usage",
    "gui/user_guide": "tutorials/routine/gui_desktop/index",
}


def _write_removed_page_redirects(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    for old, new in REMOVED_PAGE_REDIRECTS.items():
        target = posixpath.relpath(new, start=posixpath.dirname(old)) + ".html"
        page = Path(app.outdir) / f"{old}.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<meta http-equiv='refresh' content='0; url={target}'>"
            f"<link rel='canonical' href='{target}'><title>Moved</title></head>"
            f"<body>This page moved to <a href='{target}'>{new}</a>.</body></html>",
            encoding="utf-8",
        )


# -- Issue-code list ----------------------------------------------------------
# The class docstring hides the dict's value: printed as one signature, it ran off a
# PDF page. List the entries as bullets instead.
def _list_recommendations(app, what, name, obj, options, lines):
    if name == "nlsq.diagnostics.RECOMMENDATIONS":
        bullets = [f"* ``{code}``: {text}" for code, text in obj.items()]
        lines.extend(["", *bullets, ""])


# -- Sphinx setup hook -------------------------------------------------------
def setup(app):
    """Configure Sphinx after initialization."""
    app.connect("build-finished", _write_removed_page_redirects)
    app.connect("autodoc-process-docstring", _list_recommendations)
    import logging as _logging
    import re

    # Create a custom filter to suppress duplicate object warnings
    class DuplicateObjectFilter(_logging.Filter):
        """Filter out duplicate object description warnings."""

        def filter(self, record):
            msg = record.getMessage()
            return "duplicate object description" not in msg

    # Apply filter to Sphinx loggers
    for logger_name in [
        "sphinx",
        "sphinx.domains",
        "sphinx.domains.python",
        "sphinx.ext.autodoc",
    ]:
        logger = _logging.getLogger(logger_name)
        logger.addFilter(DuplicateObjectFilter())
