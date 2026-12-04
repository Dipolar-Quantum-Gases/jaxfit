# 09 - Advanced Gallery (fit() API + GlobalOptimizationConfig)

This gallery contains the same examples as `04_gallery/` but updated to use NLSQ's
v0.3.x advanced features:

- **`fit()` API**: Unified entry point with automatic workflow selection
- **Multi-start**: `multistart=True, n_starts=...`
- **`GlobalOptimizationConfig`**: Multi-start optimization for robust parameter estimation

## Relationship to 04_gallery/

| Original (04_gallery/)           | Advanced (09_gallery_advanced/)           |
|----------------------------------|-------------------------------------------|
| Uses `curve_fit()` directly      | Uses `fit()` with multi-start             |
| Single local optimization        | Multi-start global optimization           |
| Manual parameter tuning          | Automatic workflow selection              |
| Works well with good guesses     | Robust even with poor initial guesses     |

## Examples by Domain

### Biology (3 examples)

| File | Description | Key Features |
|------|-------------|--------------|
| `biology/dose_response.ipynb` | EC50/IC50 determination | Hill equation, 4PL model, multi-drug comparison |
| `biology/enzyme_kinetics.ipynb` | Michaelis-Menten kinetics | K_M and V_max, competitive inhibition |
| `biology/growth_curves.ipynb` | Bacterial growth | Logistic growth, doubling time, growth phases |

### Chemistry (2 examples)

| File | Description | Key Features |
|------|-------------|--------------|
| `chemistry/reaction_kinetics.ipynb` | Rate constant determination | 1st/2nd order kinetics, half-life, model selection |
| `chemistry/titration_curves.ipynb` | pKa determination | Henderson-Hasselbalch, buffer capacity, diprotic acids |

### Engineering (3 examples)

| File | Description | Key Features |
|------|-------------|--------------|
| `engineering/materials_characterization.ipynb` | Stress-strain analysis | Young's modulus, yield strength, strain hardening |
| `engineering/sensor_calibration.ipynb` | Nonlinear sensor calibration | Polynomial models, model comparison, uncertainty |
| `engineering/system_identification.ipynb` | Transfer function fitting | Time constant, step response, rise/settling time |

### Physics (4 examples)

| File | Description | Key Features |
|------|-------------|--------------|
| `physics/damped_oscillation.ipynb` | Damping coefficient extraction | Quality factor, phase space, FFT analysis |
| `physics/radioactive_decay.ipynb` | Half-life determination | Exponential decay, uncertainty propagation |
| `physics/spectroscopy_peaks.ipynb` | Multi-peak deconvolution | Gaussian/Lorentzian, background subtraction |
| `physics/surface_fitting_2d.ipynb` | 2D surface fitting | Rotated Gaussian, multi-peak, `auto_global` |

## API Patterns Demonstrated

### Basic fit() with Multi-Start

```python
from nlsq import fit

# Robust fitting with 5 multi-starts (recommended for most cases)
popt, pcov = fit(
    model_function,
    xdata,
    ydata,
    p0=initial_guess,
    bounds=(lower, upper),
    multistart=True,
    n_starts=5,
)
```

### Global Optimization

```python
# Thorough global search with 20 multi-starts
popt, pcov = fit(
    model_function,
    xdata,
    ydata,
    p0=initial_guess,
    bounds=(lower, upper),
    multistart=True,
    n_starts=20,
)
```

### Custom Multi-Start Configuration

```python
from nlsq import GlobalOptimizationConfig, fit

# Full control over multi-start optimization
config = GlobalOptimizationConfig(
    n_starts=15,
    sampler="lhs",  # Latin Hypercube Sampling
    center_on_p0=True,
    scale_factor=1.0,
)

popt, pcov = fit(
    model_function,
    xdata,
    ydata,
    p0=initial_guess,
    bounds=(lower, upper),
    multistart=True,
    n_starts=15,
    sampler="lhs",
)
```

## Comparison: curve_fit() vs fit()

### Using curve_fit() (Section 04)

```python
from nlsq import curve_fit

# Single-start local optimization
popt, pcov = curve_fit(
    model_function,
    xdata,
    ydata,
    p0=initial_guess,
    bounds=(lower, upper),
)
```

### Using fit() (Section 09)

```python
from nlsq import fit

# Multi-start with automatic workflow selection
popt, pcov = fit(
    model_function,
    xdata,
    ydata,
    p0=initial_guess,
    bounds=(lower, upper),
    multistart=True,
    n_starts=5,
)
```

## How Many Starts

| Call | Starts | Best For |
|------|--------|----------|
| default | 1 | Well-conditioned problems, known good initial guess |
| `multistart=True, n_starts=5` | 5 | Most applications, moderate noise, uncertain initial guess |
| `multistart=True, n_starts=20` | 20 | Multimodal problems, spectroscopy, complex models |

## Global Optimization is Critical For

- **Spectroscopy peak fitting**: Multi-peak models have many local minima
- **Dose-response curves**: EC50/IC50 estimation with uncertain range
- **Multi-parameter models**: >5 parameters with correlations
- **Noisy data**: When initial guess quality is uncertain

## Related Sections

- **Section 07**: `07_global_optimization/` - Detailed global optimization tutorials
- **Section 08**: `08_workflow_system/` - Full workflow system documentation
- **Section 04**: `04_gallery/` - Original examples using curve_fit()

## Running Examples

```bash
# Run a single example
python examples/scripts/09_gallery_advanced/biology/dose_response.py

# Run all biology examples
for f in examples/scripts/09_gallery_advanced/biology/*.py; do python "$f"; done

# Run all examples in the gallery
for d in biology chemistry engineering physics; do
    for f in examples/scripts/09_gallery_advanced/$d/*.py; do
        python "$f"
    done
done
```

## Output

Each example:
1. Prints detailed analysis to stdout
2. Saves a multi-panel figure to `figures/<example_name>/fig_01.png`
3. Demonstrates multiple fit() API usage patterns
