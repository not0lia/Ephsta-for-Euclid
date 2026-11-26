"""
model_comparison.py

BIC / AIC / likelihood-ratio-test framework for comparing the 1-star,
2-star, and 3-star PSF fits.

Important: the chi2 values fed in here should be the *pure* pixel chi2
(observed vs model, aperture-restricted), NOT the amoeba objective
function's returned value if that included star_position_penalty or
Physical_bounds_penalty terms. Those penalties exist purely to keep the
optimizer inside the physical/valid region during the fit; they are not
part of the actual goodness-of-fit and must not leak into BIC/AIC/LRT.
At a properly converged solution they should be ~0 -- check_penalty_free
below is a cheap sanity check for that, not a guarantee.
"""

import numpy as np
from scipy import stats
import pandas as pd


def count_aperture_pixels(width, height, fit_radx, fit_rady):
    """
    Count how many pixels actually enter the chi2 sum for a given
    elliptical aperture, mirroring Chi_square_sized's own pixel-inclusion
    test exactly: x^2/fit_radx^2 + y^2/fit_rady^2 < 1, with (x,y) measured
    as integer offsets from the cutout's own center (width/2, height/2,
    C integer division).

    Parameters
    ----------
    width, height : int
        Cutout dimensions (e.g. sub_width_global for both).
    fit_radx, fit_rady : float
        Aperture radii used in the fit (e.g. aper_rad, aper_rad).

    Returns
    -------
    n : int
        Number of pixels included in the chi2 sum.
    """
    cx, cy = width // 2, height // 2
    x = np.arange(width) - cx
    y = np.arange(height) - cy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    inside = (xx**2 / fit_radx**2 + yy**2 / fit_rady**2) < 1.0
    return int(np.sum(inside))


def check_penalty_free(chi2_reported, chi2_pure, tol=1.0):
    """
    Sanity check: warn if the reported (amoeba-objective) chi2 differs
    meaningfully from the pure pixel chi2, which would mean a nonzero
    penalty term is contaminating the comparison.

    Parameters
    ----------
    chi2_reported : float
        chi2 as returned by the amoeba objective function.
    chi2_pure : float
        chi2 recomputed independently (e.g. via Chi_square_sized alone,
        with no penalty terms added) at the same best-fit parameters.
    tol : float
        Absolute chi2 difference tolerated before warning.

    Returns
    -------
    bool
        True if the two agree within tol (safe to use for BIC/AIC/LRT).
    """
    diff = abs(chi2_reported - chi2_pure)
    if diff > tol:
        print(
            f"WARNING: reported chi2 ({chi2_reported:.3f}) differs from "
            f"pure chi2 ({chi2_pure:.3f}) by {diff:.3f} -- a penalty term "
            f"is likely nonzero at this solution. Investigate before "
            f"trusting BIC/AIC/LRT results; the fit may not have fully "
            f"converged inside the physical/valid region."
        )
        return False
    return True


def compute_bic(chi2, k, n):
    """
    Bayesian Information Criterion, assuming Gaussian errors so that
    chi2 plays the role of -2*log-likelihood (up to an additive constant
    that's the same across models being compared, and so cancels in
    differences).

    BIC = chi2 + k*ln(n)

    Lower BIC is preferred. Differences (not absolute values) are what's
    meaningful; see BIC_INTERPRETATION below for standard thresholds.
    """
    return chi2 + k * np.log(n)


def compute_aic(chi2, k, n, corrected=True):
    """
    Akaike Information Criterion (optionally small-sample corrected,
    AICc), same Gaussian-chi2 rationale as compute_bic.

    AIC  = chi2 + 2k
    AICc = AIC + 2k(k+1)/(n-k-1)   [use when n is not >> k, e.g. small
                                     apertures with many free parameters]

    Lower AIC/AICc is preferred.
    """
    aic = chi2 + 2 * k
    if not corrected:
        return aic
    if n - k - 1 <= 0:
        print(
            f"WARNING: n-k-1 <= 0 (n={n}, k={k}) -- AICc is undefined "
            f"(too few pixels for this many free parameters given this "
            f"aperture). Returning uncorrected AIC instead."
        )
        return aic
    return aic + (2 * k * (k + 1)) / (n - k - 1)


def likelihood_ratio_test(chi2_simple, chi2_complex, k_simple, k_complex):
    """
    Likelihood ratio / Δχ² test for two NESTED models (simple model is a
    special case of the complex one -- true here: 1-star is 2-star with
    ratio->0; 2-star is 3-star with mu3=0).

    Under the null hypothesis that the simpler model is correct,
    Δχ² = chi2_simple - chi2_complex is asymptotically chi2-distributed
    with dof = k_complex - k_simple. A small p-value means the added
    complexity gives a significantly better fit than chance alone would.

    Returns
    -------
    dict with keys: delta_chi2, dof, p_value
    """
    delta_chi2 = chi2_simple - chi2_complex
    dof = k_complex - k_simple
    if delta_chi2 < 0:
        print(
            f"WARNING: delta_chi2 = {delta_chi2:.3f} < 0 -- the more "
            f"complex model fit WORSE than the simpler one. This can "
            f"happen if the complex model's optimizer didn't converge "
            f"properly; the LRT p-value below is not meaningful in that "
            f"case."
        )
        p_value = 1.0
    else:
        p_value = stats.chi2.sf(delta_chi2, dof)
    return {"delta_chi2": delta_chi2, "dof": dof, "p_value": p_value}


BIC_INTERPRETATION = [
    (0, 2, "weak evidence"),
    (2, 6, "positive evidence"),
    (6, 10, "strong evidence"),
    (10, np.inf, "very strong evidence"),
]


def interpret_delta_bic(delta_bic):
    """
    Standard Kass & Raftery (1995) verbal scale for |ΔBIC| between two
    models, applied to the model with the lower BIC.
    """
    abs_delta = abs(delta_bic)
    for lo, hi, label in BIC_INTERPRETATION:
        if lo <= abs_delta < hi:
            return label
    return "very strong evidence"


def compare_models(results, n):
    """
    Orchestrator: build a full comparison table across an arbitrary set
    of nested models (typically {"1star", "2star", "3star"}), plus
    pairwise likelihood-ratio tests between adjacent models in
    complexity order.

    Parameters
    ----------
    results : dict
        {model_name: {"chi2": float, "k": int}}, in increasing order of
        complexity (e.g. {"1star": {...}, "2star": {...}, "3star": {...}}).
        chi2 must be the PURE pixel chi2 (see module docstring).
    n : int
        Number of pixels used in the chi2 sum (same aperture/cutout
        assumed across all models -- from count_aperture_pixels).

    Returns
    -------
    table : pandas.DataFrame
        One row per model: chi2, k, BIC, AICc, ΔBIC, ΔAICc (relative to
        the best/lowest-BIC model).
    lrt_table : pandas.DataFrame
        One row per adjacent pair of models: Δχ², dof, p-value,
        significant (p<0.05).
    """
    names = list(results.keys())

    rows = []
    for name in names:
        chi2 = results[name]["chi2"]
        k = results[name]["k"]
        rows.append({
            "model": name,
            "chi2": chi2,
            "k": k,
            "BIC": compute_bic(chi2, k, n),
            "AICc": compute_aic(chi2, k, n, corrected=True),
        })
    table = pd.DataFrame(rows)

    best_bic = table["BIC"].min()
    best_aicc = table["AICc"].min()
    table["delta_BIC"] = table["BIC"] - best_bic
    table["delta_AICc"] = table["AICc"] - best_aicc
    table["BIC_evidence_vs_best"] = table["delta_BIC"].apply(
        lambda d: "best model" if d == 0 else interpret_delta_bic(d)
    )

    lrt_rows = []
    for simple_name, complex_name in zip(names[:-1], names[1:]):
        lrt = likelihood_ratio_test(
            results[simple_name]["chi2"], results[complex_name]["chi2"],
            results[simple_name]["k"], results[complex_name]["k"],
        )
        lrt_rows.append({
            "simple_model": simple_name,
            "complex_model": complex_name,
            "delta_chi2": lrt["delta_chi2"],
            "dof": lrt["dof"],
            "p_value": lrt["p_value"],
            "significant_p<0.05": lrt["p_value"] < 0.05,
        })
    lrt_table = pd.DataFrame(lrt_rows)

    return table, lrt_table
