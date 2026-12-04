Workflow Pages
==============

The GUI guides you through a 5-page workflow for curve fitting.

Page 1: Data Loading
--------------------

**Purpose**: Import your data into NLSQ.

**Features:**

- Load a file ("Browse..." or Ctrl+O)
- Paste from clipboard
- Preview data table
- Select X and Y columns (1D Curve) or X, Y and Z columns (2D Surface)
- View data statistics

**How to use:**

1. Click "Browse..." and choose a file, or paste text and click "Parse Clipboard
   Data". A new table starts in 1D Curve mode; choose 2D Surface to assign a Z
   column
2. Select the X column (independent variable)
3. Select the Y column (dependent variable)
4. Optionally select a sigma column (uncertainties)
5. Click "Apply Data", then Ctrl+2

**Supported formats:**

- CSV
- ASCII, whitespace-separated (``.txt``, ``.dat``, ``.asc``)
- NumPy NPZ
- HDF5
- Pasted text

Page 2: Model Selection
-----------------------

**Purpose**: Choose a mathematical model for fitting.

**Features:**

- Built-in models (exponential, Gaussian, etc.)
- Polynomial (select degree)
- Custom Python model (advanced)
- Model preview with formula

**How to use:**

1. Choose "Built-in Model", "Polynomial" or "Custom Function"
2. Choose a specific model
3. View the mathematical formula
4. Click "Apply Model", then Ctrl+3

**Built-in models:**

- Linear
- Exponential Decay
- Exponential Growth
- Gaussian
- Lorentzian
- Power Law
- Sigmoid

Polynomials of degree 0-10 are available under "Polynomial".

Page 3: Fitting Options
-----------------------

**Purpose**: Configure fit parameters and run the fit.

**Features:**

- Workflow preset selection (Fast/Robust/Quality)
- Initial parameter guess (auto or manual)
- Parameter bounds (optional)
- Advanced options (tolerances, iterations)
- Live cost function plot

**How to use:**

1. Select a preset:
   - **Fast**: Quick local fit with looser tolerances
   - **Robust**: Multi-start global optimization
   - **Quality**: Thorough search with tight tolerances

2. Set initial guess (or use auto-estimate)

3. Optionally set bounds on parameters

4. Click "Run Fit" (or Ctrl+R)

5. Watch the live cost plot during fitting

**Guided vs Advanced Mode:**

- **Guided**: Simple preset selection
- **Advanced**: Full control over tolerances, iterations, etc.

Page 4: Results
---------------

**Purpose**: View and analyze fit results.

**Features:**

- Fitted parameters with uncertainties
- Goodness-of-fit statistics (R², RMSE, MAE, AIC, BIC)
- Interactive fit plot
- Residual plot and residual histogram

**How to use:**

1. Review fitted parameters
2. Examine the fit plot (zoom, pan, export)
3. Check residuals for systematic patterns
4. View statistics panel
5. Open the Export page (Ctrl+5), or return to adjust

**Quality indicators:**

- R² close to 1.0 indicates good fit
- Random residuals (no patterns)

Page 5: Export
--------------

**Purpose**: Save results in various formats.

**Features:**

- ZIP session bundle (complete backup)
- JSON (parameters and metadata)
- CSV (data with fit curve)
- Python code generation
- Plot export (PNG, PDF, SVG)

Exports describe the fit currently displayed: they use the settings (including the
sigma convention) that fit ran with, not the current state of the options page.
Files are written atomically and an existing file keeps its permission mode.

**Export formats:**

1. **ZIP Bundle**: ``data.csv``, ``results.json``, ``fit_script.py`` and
   ``config.yaml``. The GUI cannot reload a bundle as a session.

2. **JSON**: Structured results (excerpt):

   .. code-block:: json

      {
        "parameters": {
          "A": {"value": 2.5, "uncertainty": 0.02, "ci_lower": 2.46, "ci_upper": 2.54}
        },
        "statistics": {"r_squared": 0.998, "rmse": 0.05}
      }

3. **CSV**: Data table with fit values:

   .. code-block:: text

      x,y,y_fit,residuals
      0,1.0,1.02,-0.02
      1,0.62,0.61,0.01
      ...

4. **Python Code**: Reproducible script:

   .. code-block:: python

      from nlsq import fit
      import jax.numpy as jnp


      def model(x, A, k, c):
          return A * jnp.exp(-k * x) + c


      popt, pcov = fit(model, xdata, ydata, p0=[2.5, 0.5, 0.3])

Navigation
----------

**Keyboard shortcuts:**

- Ctrl+1 to Ctrl+5: Jump to specific page
- Ctrl+R: Run fit (from any page)
- Ctrl+PgDown / Ctrl+PgUp: Next / previous page

**Page guards:**

- Cannot proceed to Results without running fit
- Cannot export without valid results

Next Steps
----------

- :doc:`presets` - Learn about fitting presets
- :doc:`../troubleshooting/common_issues` - Troubleshooting
