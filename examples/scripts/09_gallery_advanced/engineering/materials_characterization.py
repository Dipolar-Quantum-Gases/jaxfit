"""
Advanced Materials Characterization with fit() API and workflow presets.

This example demonstrates fitting stress-strain curves to extract mechanical
properties of materials using NLSQ's advanced fit() API and global optimization.

Compared to 04_gallery/engineering/materials_characterization.py:
- Uses fit() instead of curve_fit() for automatic workflow selection
- Demonstrates workflow="auto_global" for multi-start optimization
- Shows how workflows ('auto', 'auto_global') improve fitting reliability

Key Concepts:
- Elastic modulus (Young's modulus) extraction
- Yield strength determination (0.2% offset method)
- Strain hardening coefficient calculation
- Power law (Hollomon) equation fitting
- Global optimization for robust parameter estimation
"""

import os
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from nlsq import fit

# Generated files go to examples/outputs/ (gitignored); `make clean-examples` removes it.
_HERE = Path(__file__).resolve()
EXAMPLES_DIR = next(p for p in _HERE.parents if p.name == "examples")
OUTPUT_DIR = (
    EXAMPLES_DIR
    / "outputs"
    / "artifacts"
    / "__".join(_HERE.relative_to(EXAMPLES_DIR / "scripts").with_suffix("").parts)
)

QUICK = os.environ.get("NLSQ_EXAMPLES_QUICK") == "1"

# Set random seed
rng = np.random.default_rng(42)  # Generator-based noise


def linear_elastic(strain, E):
    """
    Linear elastic stress-strain relationship (Hooke's Law).

    sigma = E * epsilon

    Parameters
    ----------
    strain : array_like
        Engineering strain (dimensionless)
    E : float
        Young's modulus (GPa)

    Returns
    -------
    stress : array_like
        Engineering stress (MPa)
    """
    return E * 1000 * strain  # Convert GPa to MPa


def hollomon_model(eps, K, n):
    """
    Power law strain hardening model (Hollomon equation).

    sigma = K * epsilon^n

    Parameters
    ----------
    eps : array_like
        Plastic strain
    K : float
        Strength coefficient (MPa)
    n : float
        Strain hardening exponent

    Returns
    -------
    stress : array_like
        True stress (MPa)
    """
    return K * jnp.power(eps + 1e-6, n)


def offset_yield(strain, stress, E_GPa, offset=0.002):
    """Return (strain, stress) where the curve crosses the offset line, or None."""
    differences = stress - E_GPa * 1000 * (strain - offset)
    idx = np.where(np.diff(np.sign(differences)) < 0)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    w = differences[i] / (differences[i] - differences[i + 1])
    return (
        strain[i] + w * (strain[i + 1] - strain[i]),
        stress[i] + w * (stress[i + 1] - stress[i]),
    )


# Simulate aluminum alloy (6061-T6 like properties)
E_true = 69.0  # GPa (Young's modulus)
sigma_y_true = 275.0  # MPa (yield strength)
UTS_true = 310.0  # MPa (ultimate tensile strength)
# Strain at the 0.2% offset yield point: elastic strain + 0.2% plastic offset
epsilon_y_true = sigma_y_true / (E_true * 1000) + 0.002

# Generate strain data (0% to 12% strain), dense in the elastic window so the
# modulus fit has enough points
strain = np.unique(
    np.concatenate(
        [
            np.linspace(0, 0.008, 40 if QUICK else 60),
            np.linspace(0.008, 0.12, 80 if QUICK else 240),
        ]
    )
)

# Build stress-strain curve in three regions: elastic, then a short yield plateau
# at sigma_y up to the 0.2% offset strain (so the 0.2% offset method returns
# exactly sigma_y_true), then power-law hardening
mask_elastic = strain <= epsilon_y_true
stress_elastic = np.minimum(E_true * 1000 * strain[mask_elastic], sigma_y_true)

mask_plastic = (strain > epsilon_y_true) & (strain <= 0.08)
strain_plastic = strain[mask_plastic] - epsilon_y_true
# K is set so the curve reaches UTS_true at 8% strain (start of necking)
n_hardening = 0.3
K_hardening = (UTS_true - sigma_y_true) / (0.08 - epsilon_y_true) ** n_hardening  # MPa
stress_plastic = sigma_y_true + K_hardening * strain_plastic**n_hardening

mask_necking = strain > 0.08
stress_necking = UTS_true - 200 * (strain[mask_necking] - 0.08)

stress_true = np.concatenate([stress_elastic, stress_plastic, stress_necking])

# Add measurement noise (strain: 1e-5 extensometer resolution, stress: 2 MPa)
strain_noise = rng.normal(0, 1e-5, size=len(strain))
stress_noise = rng.normal(0, 2.0, size=len(stress_true))

strain_measured = strain + strain_noise
stress_measured = stress_true + stress_noise

sigma_strain = 1e-5 * np.ones_like(strain_measured)
sigma_stress = 2.0 * np.ones_like(stress_measured)


print("=" * 70)
print("MATERIALS CHARACTERIZATION: ADVANCED FITTING WITH fit() API")
print("=" * 70)

# =============================================================================
# Elastic Region Analysis
# =============================================================================
print("\n" + "-" * 70)
print("ELASTIC REGION ANALYSIS")
print("-" * 70)

elastic_limit = 0.5 * sigma_y_true
mask_fit_elastic = stress_measured < elastic_limit

# Method 1: fit() with 'auto' workflow
print("\nMethod 1: fit() with 'auto' workflow")
popt_elastic, pcov_elastic = fit(
    linear_elastic,
    strain_measured[mask_fit_elastic],
    stress_measured[mask_fit_elastic],
    p0=[70],
    sigma=sigma_stress[mask_fit_elastic],
    absolute_sigma=True,
    workflow="auto",
)

E_fit = popt_elastic[0]
E_err = np.sqrt(pcov_elastic[0, 0])

print(f"  Young's Modulus (E): {E_fit:.2f} +/- {E_err:.2f} GPa")
print(f"  True value:          {E_true:.2f} GPa")
print(
    f"  Error:               {abs(E_fit - E_true):.2f} GPa "
    + f"({100 * abs(E_fit - E_true) / E_true:.1f}%)"
)

# Method 2: fit() with 'auto_global' workflow
# Note: auto_global requires bounds for multi-start sampling
print("\nMethod 2: fit() with 'auto_global' workflow")
popt_elastic_g, pcov_elastic_g = fit(
    linear_elastic,
    strain_measured[mask_fit_elastic],
    stress_measured[mask_fit_elastic],
    p0=[70],
    bounds=([0], [500]),  # Young's modulus bounds in GPa
    sigma=sigma_stress[mask_fit_elastic],
    absolute_sigma=True,
    workflow="auto_global",
    n_starts=6 if QUICK else 20,
)

E_g = popt_elastic_g[0]
E_err_g = np.sqrt(pcov_elastic_g[0, 0])

print(f"  Young's Modulus (E): {E_g:.2f} +/- {E_err_g:.2f} GPa")


# =============================================================================
# Yield Strength Determination
# =============================================================================
print("\n" + "-" * 70)
print("YIELD STRENGTH DETERMINATION (0.2% Offset Method)")
print("-" * 70)

offset = 0.002
yield_point = offset_yield(strain_measured, stress_measured, E_fit, offset)

if yield_point is not None:
    epsilon_y_fit, sigma_y_fit = yield_point

    print(f"  Yield Strength (sigma_y):  {sigma_y_fit:.1f} MPa")
    print(
        f"  Yield Strain (epsilon_y):  {epsilon_y_fit:.4f} ({100 * epsilon_y_fit:.2f}%)"
    )
    print(f"  True yield strength:       {sigma_y_true:.1f} MPa")
    print(f"  Error:                     {abs(sigma_y_fit - sigma_y_true):.1f} MPa")
else:
    sigma_y_fit = sigma_y_true
    epsilon_y_fit = epsilon_y_true
    print("Warning: Could not determine yield point, using estimates")

if QUICK:
    print("⏩ Quick mode: skipping hardening/necking analyses and plots.")
    sys.exit(0)


# =============================================================================
# Plastic Region Analysis (Strain Hardening)
# =============================================================================
print("\n" + "-" * 70)
print("PLASTIC REGION ANALYSIS (Strain Hardening) with fit() API")
print("-" * 70)

mask_fit_plastic = (strain_measured > epsilon_y_fit) & (strain_measured < 0.08)

if np.sum(mask_fit_plastic) > 10:
    # Hardening part of the curve: sigma - sigma_y = K * epsilon_p^n
    strain_plastic_fit = strain_measured[mask_fit_plastic] - epsilon_y_fit
    stress_plastic_fit = stress_measured[mask_fit_plastic] - sigma_y_fit

    # Method 1: fit() with auto workflow
    print("\nMethod 1: fit() with 'auto' workflow")
    popt_plastic, pcov_plastic = fit(
        hollomon_model,
        strain_plastic_fit,
        stress_plastic_fit,
        p0=[50, 0.3],
        sigma=sigma_stress[mask_fit_plastic],
        bounds=([1, 0.01], [1000, 1.0]),
        absolute_sigma=True,
        workflow="auto",
    )

    K_fit, n_fit = popt_plastic
    perr_plastic = np.sqrt(np.diag(pcov_plastic))
    K_err, n_err = perr_plastic

    print(f"  Strength Coefficient (K): {K_fit:.1f} +/- {K_err:.1f} MPa")
    print(f"  Hardening Exponent (n):   {n_fit:.3f} +/- {n_err:.3f}")
    print(f"  True values:              K={K_hardening:.1f} MPa, n={n_hardening:.3f}")

    # Method 2: fit() with auto_global workflow
    print("\nMethod 2: fit() with 'auto_global' workflow")
    popt_plastic_g, pcov_plastic_g = fit(
        hollomon_model,
        strain_plastic_fit,
        stress_plastic_fit,
        p0=[50, 0.3],
        sigma=sigma_stress[mask_fit_plastic],
        bounds=([1, 0.01], [1000, 1.0]),
        absolute_sigma=True,
        workflow="auto_global",
    )

    K_g, n_g = popt_plastic_g
    perr_g = np.sqrt(np.diag(pcov_plastic_g))

    print(f"  Strength Coefficient (K): {K_g:.1f} +/- {perr_g[0]:.1f} MPa")
    print(f"  Hardening Exponent (n):   {n_g:.3f} +/- {perr_g[1]:.3f}")

    # Method 3: workflow="auto_global" with custom settings
    print("\nMethod 3: workflow='auto_global' with custom settings")
    popt_plastic_c, pcov_plastic_c = fit(
        hollomon_model,
        strain_plastic_fit,
        stress_plastic_fit,
        p0=[50, 0.3],
        sigma=sigma_stress[mask_fit_plastic],
        bounds=([1, 0.01], [1000, 1.0]),
        absolute_sigma=True,
        workflow="auto_global",
        n_starts=15,
        sampler="lhs",
    )

    K_c, n_c = popt_plastic_c
    perr_c = np.sqrt(np.diag(pcov_plastic_c))

    print(f"  Strength Coefficient (K): {K_c:.1f} +/- {perr_c[0]:.1f} MPa")
    print(f"  Hardening Exponent (n):   {n_c:.3f} +/- {perr_c[1]:.3f}")

    # Strain hardening rate
    eps_avg = np.mean(strain_plastic_fit)
    hardening_rate = n_fit * K_fit * eps_avg ** (n_fit - 1)
    print(
        f"\n  Strain hardening rate: {hardening_rate:.1f} MPa (at eps_p = {eps_avg:.4f})"
    )


# =============================================================================
# Ultimate Tensile Strength
# =============================================================================
print("\n" + "-" * 70)
print("ULTIMATE TENSILE STRENGTH")
print("-" * 70)

UTS_fit = np.max(stress_measured)
UTS_strain = strain_measured[np.argmax(stress_measured)]

print(f"  Ultimate Tensile Strength: {UTS_fit:.1f} MPa")
print(f"  Strain at UTS:             {UTS_strain:.4f} ({100 * UTS_strain:.2f}%)")
print(f"  True UTS:                  {UTS_true:.1f} MPa")
print(f"  Error:                     {abs(UTS_fit - UTS_true):.1f} MPa")


# =============================================================================
# Material Properties Summary
# =============================================================================
print("\n" + "=" * 70)
print("MATERIAL PROPERTIES SUMMARY")
print("=" * 70)

strain_at_fracture = strain_measured[-1]
elongation = 100 * strain_at_fracture
toughness = np.trapezoid(stress_measured, strain_measured)

print("\nElastic Properties:")
print(f"  Young's Modulus (E):      {E_fit:.2f} GPa")
print(f"  Proportional Limit:       ~{elastic_limit:.0f} MPa")

print("\nStrength Properties:")
print(f"  Yield Strength (0.2%):    {sigma_y_fit:.1f} MPa")
print(f"  Ultimate Tensile Strength: {UTS_fit:.1f} MPa")
print(f"  Strength Ratio (UTS/sigma_y): {UTS_fit / sigma_y_fit:.2f}")

print("\nPlastic Properties:")
print(f"  Hardening Coefficient (K): {K_fit:.1f} MPa")
print(f"  Hardening Exponent (n):    {n_fit:.3f}")
print(f"  Elongation at fracture:    {elongation:.1f}%")
print(f"  Toughness (area):          {toughness:.2f} MPa")

# Material classification
print("\nMaterial Classification:")
if E_fit > 150:
    print("  -> High stiffness (E > 150 GPa)")
elif E_fit > 45:
    print("  -> Medium stiffness (45 < E < 150 GPa)")
    print("  -> Likely aluminum alloy")
else:
    print("  -> Low stiffness (E < 45 GPa)")

if elongation > 20:
    print("  -> Ductile material (elongation > 20%)")
elif elongation > 5:
    print("  -> Moderately ductile (5% < elongation < 20%)")
else:
    print("  -> Brittle material (elongation < 5%)")


# =============================================================================
# Visualization
# =============================================================================
fig = plt.figure(figsize=(16, 12))

# Plot 1: Full stress-strain curve
ax1 = plt.subplot(3, 2, 1)
ax1.plot(
    strain_measured * 100,
    stress_measured,
    "o",
    alpha=0.4,
    markersize=3,
    label="Experimental data",
)

strain_fine = np.linspace(0, epsilon_y_fit, 100)
ax1.plot(
    strain_fine * 100,
    linear_elastic(strain_fine, E_fit),
    "g-",
    linewidth=2.5,
    label=f"Elastic fit (E={E_fit:.1f} GPa)",
)

if np.sum(mask_fit_plastic) > 10:
    strain_plastic_fine = np.linspace(0, np.max(strain_plastic_fit), 100)
    stress_plastic_fine = sigma_y_fit + hollomon_model(
        strain_plastic_fine, K_fit, n_fit
    )
    ax1.plot(
        (strain_plastic_fine + epsilon_y_fit) * 100,
        stress_plastic_fine,
        "b-",
        linewidth=2.5,
        label=f"Plastic fit (n={n_fit:.3f})",
    )

ax1.axhline(
    sigma_y_fit,
    color="orange",
    linestyle="--",
    linewidth=1.5,
    label=f"Yield ({sigma_y_fit:.0f} MPa)",
)
ax1.axhline(
    UTS_fit,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"UTS ({UTS_fit:.0f} MPa)",
)
ax1.axvline(epsilon_y_fit * 100, color="orange", linestyle=":", alpha=0.5)

ax1.set_xlabel("Strain (%)", fontsize=12)
ax1.set_ylabel("Stress (MPa)", fontsize=12)
ax1.set_title("Stress-Strain Curve - fit() API", fontsize=14, fontweight="bold")
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

# Plot 2: Elastic region with 0.2% offset line
ax2 = plt.subplot(3, 2, 2)
mask_zoom = strain_measured * 100 < 1.5
ax2.plot(
    strain_measured[mask_zoom] * 100,
    stress_measured[mask_zoom],
    "o",
    alpha=0.6,
    markersize=4,
    label="Data",
)

strain_elastic_plot = np.linspace(0, 0.015, 100)
ax2.plot(
    strain_elastic_plot * 100,
    linear_elastic(strain_elastic_plot, E_fit),
    "g-",
    linewidth=2.5,
    label=f"Elastic (E={E_fit:.1f} GPa)",
)

ax2.plot(
    strain_elastic_plot * 100,
    E_fit * 1000 * (strain_elastic_plot - offset),
    "r--",
    linewidth=2,
    label="0.2% offset line",
)

ax2.plot(
    epsilon_y_fit * 100,
    sigma_y_fit,
    "o",
    markersize=10,
    color="orange",
    label=f"Yield point ({sigma_y_fit:.0f} MPa)",
)

ax2.set_xlabel("Strain (%)")
ax2.set_ylabel("Stress (MPa)")
ax2.set_title("Yield Strength (0.2% Offset Method)")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Plastic region (log-log for power law)
ax3 = plt.subplot(3, 2, 3)
if np.sum(mask_fit_plastic) > 10:
    ax3.loglog(
        strain_plastic_fit,
        stress_plastic_fit,
        "o",
        alpha=0.5,
        markersize=4,
        label="Data",
    )

    strain_log = np.logspace(
        np.log10(strain_plastic_fit.min()), np.log10(strain_plastic_fit.max()), 100
    )
    stress_log = hollomon_model(strain_log, K_fit, n_fit)
    ax3.loglog(
        strain_log,
        stress_log,
        "b-",
        linewidth=2.5,
        label=f"sigma = {K_fit:.0f}*eps^{n_fit:.3f}",
    )

    ax3.set_xlabel("Plastic Strain (log scale)")
    ax3.set_ylabel("Stress - sigma_y (MPa, log scale)")
    ax3.set_title("Strain Hardening (Log-Log Plot)")
    ax3.legend()
    ax3.grid(True, alpha=0.3, which="both")

# Plot 4: Strain hardening rate
ax4 = plt.subplot(3, 2, 4)
if np.sum(mask_fit_plastic) > 10:
    dstress = np.gradient(
        stress_measured[mask_fit_plastic], strain_measured[mask_fit_plastic]
    )

    ax4.plot(
        strain_measured[mask_fit_plastic] * 100,
        dstress,
        "o",
        alpha=0.5,
        markersize=4,
        label="Numerical dsigma/deps",
    )

    eps_range = strain_plastic_fit
    analytical_dstress = n_fit * K_fit * eps_range ** (n_fit - 1)
    ax4.plot(
        (eps_range + epsilon_y_fit) * 100,
        analytical_dstress,
        "b-",
        linewidth=2,
        label="Analytical (power law)",
    )

    ax4.set_xlabel("Strain (%)")
    ax4.set_ylabel("Strain Hardening Rate (MPa)")
    ax4.set_title("Strain Hardening Rate (dsigma/deps)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

# Plot 5: Residuals (elastic region)
ax5 = plt.subplot(3, 2, 5)
residuals_elastic = stress_measured[mask_fit_elastic] - linear_elastic(
    strain_measured[mask_fit_elastic], E_fit
)
ax5.plot(
    strain_measured[mask_fit_elastic] * 100,
    residuals_elastic,
    "o",
    alpha=0.5,
    markersize=4,
)
ax5.axhline(0, color="r", linestyle="--", linewidth=1.5)
ax5.axhline(2, color="gray", linestyle=":", alpha=0.5)
ax5.axhline(-2, color="gray", linestyle=":", alpha=0.5)

ax5.set_xlabel("Strain (%)")
ax5.set_ylabel("Residual (MPa)")
ax5.set_title("Elastic Fit Residuals")
ax5.grid(True, alpha=0.3)

# Plot 6: Toughness visualization
ax6 = plt.subplot(3, 2, 6)
ax6.fill_between(
    strain_measured * 100,
    0,
    stress_measured,
    alpha=0.3,
    label=f"Toughness = {toughness:.1f} MPa",
)
ax6.plot(strain_measured * 100, stress_measured, "b-", linewidth=2)

ax6.set_xlabel("Strain (%)")
ax6.set_ylabel("Stress (MPa)")
ax6.set_title("Toughness (Energy Absorption)")
ax6.legend(loc="upper left")
ax6.grid(True, alpha=0.3)

plt.tight_layout()
# Save figure to file
fig_dir = OUTPUT_DIR
fig_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(fig_dir / "fig_01.png", dpi=300, bbox_inches="tight")
plt.close()


print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("Material properties successfully characterized using fit() API:")
print("\n  Material type: Aluminum alloy (6061-T6 like)")
print(f"  Young's Modulus:  {E_fit:.2f} GPa")
print(f"  Yield Strength:   {sigma_y_fit:.0f} MPa (0.2% offset)")
print(f"  UTS:              {UTS_fit:.0f} MPa")
print(f"  Hardening (n):    {n_fit:.3f}")
print(f"  Elongation:       {elongation:.1f}%")
print(f"  Toughness:        {toughness:.1f} MPa")
print("\nAPI Methods Used:")
print("  - fit() with workflow='auto' for elastic and plastic regions")
print("  - fit() with workflow='auto_global' for thorough parameter search")
print("  - fit() with workflow='auto_global' and custom n_starts/sampler")
print("\nThis example demonstrates:")
print("  - Elastic modulus extraction with fit() API")
print("  - Yield strength determination (0.2% offset method)")
print("  - Strain hardening analysis (Hollomon equation)")
print("  - Ultimate tensile strength identification")
print("  - Global optimization for robust parameter estimation")
print("=" * 70)
