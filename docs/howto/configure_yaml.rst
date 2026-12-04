YAML Configuration Structure
============================

This page explains the common structure of a workflow configuration file
and points to the full template for reference.

Start with the template
-----------------------

The repository ships a full template:

- `workflow_config_template.yaml <https://github.com/imewei/nlsq/blob/main/nlsq/cli/templates/workflow_config_template.yaml>`_

Copy the template and edit only the fields you need for your run.

Common sections
---------------

The CLI accepts these top-level keys (anything else is rejected with a
"did you mean" hint):

- ``data``: input file, column mapping, and loader options
- ``model``: model type (``builtin``, ``polynomial``, ``custom``) and name
- ``fitting``: ``p0``, ``bounds``, ``method``, ``ftol``/``xtol``/``gtol``,
  ``max_nfev``, ``loss``, ``absolute_sigma``, ``check_finite``
- ``export``: output files; ``nlsq fit`` errors when this section is missing
- ``metadata``: free-form run description
- ``validation``: input and result checks
- ``visualization``: plot settings
- ``hybrid_streaming``: accepted but not applied; ``nlsq fit`` logs a warning
  and fits with defaults

Multi-start search and memory controls have no YAML equivalent. Use the
Python API instead (``curve_fit(..., multistart=True)`` and
``curve_fit_large``); see :doc:`common_workflows`.

Minimal example
---------------

.. code-block:: yaml

   data:
     input_file: ./data/experiment_01.csv
     columns: { x: 0, y: 1 }

   model:
     type: builtin
     name: exponential_decay

   fitting:
     p0: [2.0, 0.5, 0.0]
     max_nfev: 200

   export:
     results_file: ./runs/experiment_01/results.json

Run it with ``nlsq fit workflow.yaml``.

Hybrid streaming and defense layers
-----------------------------------

A ``hybrid_streaming`` YAML section does not change any fit. ``nlsq fit`` ignores
it, and the desktop app neither loads it from a file nor passes any
hybrid-streaming or defense setting to a fit.

To configure the optimizer, pass a ``HybridStreamingConfig`` from Python to
``curve_fit_large(..., strategy=Hybrid(config=config))``, as in the warm-start
example in :doc:`common_workflows`. The defense layers are its
``enable_warm_start_detection``, ``warm_start_threshold``,
``enable_adaptive_warmup_lr``, ``enable_cost_guard``, ``cost_increase_tolerance``,
``enable_step_clipping`` and ``max_warmup_step_size`` fields.

See :doc:`../reference/configuration` for the complete configuration reference.

Workflow options
----------------

For user-level options like loss functions, callbacks, and solver choices,
see :doc:`../reference/configuration`.

Advanced customization
----------------------

If you need programmatic workflow construction or custom models, start
with :doc:`../developer/index`.
