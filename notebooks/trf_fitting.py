"""
trf_fitting.py

Trust-Region-Reflective (TRF) least-squares fits of the 1-, 2- and 3-star
models with scipy.optimize.least_squares, as a cross-check of amoeba.

The residuals come from the C functions Residuals_2star_python and
Residuals_3star_python: one gain/read-noise weighted residual per pixel
inside the fitting aperture (0 outside), so sum(residual**2) is the same
pure chi2 as Chi_square_sized. They use the library's `gain` and `ron`
globals: set them for the dither before fitting.

The 1-star model is the 2-star model with ratio = 0 (star 2 has no flux and
star 1 sits on the photocentre), so it needs no extra C function.

Bounds are a window around the starting point x0 (local refinement, which
also avoids the 360-degree wrap of the angles). Every bound is an argument:
nothing about the event is hard-coded here. If x0 lies outside the bounds
(e.g. an amoeba solution outside the physical range), it is moved just
inside them and a warning is printed.

Parameter vectors
-----------------
1-star: [xcg, ycg, tf, sky]
2-star: [xcg, ycg, tf, theta, distance, ratio, sky]
3-star: [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky]
"""

import ctypes

import numpy as np
from scipy.optimize import least_squares

DoublePtr = ctypes.POINTER(ctypes.c_double)

LABELS_1STAR = ["xcg", "ycg", "tf", "sky"]
LABELS_2STAR = ["xcg", "ycg", "tf", "theta", "distance", "ratio", "sky"]
LABELS_3STAR = ["xcg", "ycg", "tf", "theta2", "d2", "mu2", "theta3", "d3", "mu3", "sky"]


def declare_residual_functions(ephsta):
    """Argument types of the C residual functions (needed for the float `sky`/`rad`)."""
    ephsta.Residuals_2star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                              DoublePtr]
    ephsta.Residuals_2star_python.restype = None
    ephsta.Residuals_3star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                              DoublePtr, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                              ctypes.c_double, DoublePtr]
    ephsta.Residuals_3star_python.restype = None


# ---------------------------------------------------------------------------
# Residual vectors
# ---------------------------------------------------------------------------

def make_residuals_2star_fn(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad):
    """residuals(x), x = [xcg, ycg, tf, theta, distance, ratio, sky]."""
    declare_residual_functions(ephsta)

    def residuals(x):
        parms = np.ascontiguousarray(x[:6], dtype=np.float64)
        residual = np.zeros(width * width, dtype=np.float64)
        ephsta.Residuals_2star_python(parms.ctypes.data_as(DoublePtr), image_c, width, psf_c, psf2_c,
                                      psf_w, h_s, float(x[6]), float(aper_rad),
                                      residual.ctypes.data_as(DoublePtr))
        return residual

    return residuals


def make_residuals_1star_fn(ephsta, image_c, width, psf_c, psf_w, h_s, aper_rad):
    """residuals(x), x = [xcg, ycg, tf, sky]: the 2-star model with ratio = 0."""
    res2 = make_residuals_2star_fn(ephsta, image_c, width, psf_c, psf_c, psf_w, h_s, aper_rad)

    def residuals(x):
        return res2([x[0], x[1], x[2], 0.0, 0.0, 0.0, x[3]])

    return residuals


def make_residuals_3star_fn(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad):
    """residuals(x), x = [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky]."""
    declare_residual_functions(ephsta)

    def residuals(x):
        parms = np.ascontiguousarray(x[:9], dtype=np.float64)
        residual = np.zeros(width * width, dtype=np.float64)
        ephsta.Residuals_3star_python(parms.ctypes.data_as(DoublePtr), image_c, width, psf_c, psf2_c,
                                      psf3_c, psf_w, h_s, float(x[9]), float(aper_rad),
                                      residual.ctypes.data_as(DoublePtr))
        return residual

    return residuals


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

def clip_into_bounds(x0, lower, upper, labels, margin=1e-6, verbose=True):
    """
    least_squares needs x0 strictly inside the bounds. Move any parameter
    that is outside (or on) a bound just inside it, and say so.
    Returns (x0_clipped, list of messages).
    """
    x0 = np.array(x0, dtype=float)
    lo, hi = np.array(lower, dtype=float), np.array(upper, dtype=float)
    eps = margin * np.maximum(hi - lo, 1e-12)
    msgs = []
    for i, lab in enumerate(labels):
        if not lo[i] + eps[i] <= x0[i] <= hi[i] - eps[i]:
            new = min(max(x0[i], lo[i] + eps[i]), hi[i] - eps[i])
            msgs.append(f"{lab} = {x0[i]:.5g} outside [{lo[i]:.5g}, {hi[i]:.5g}], started from {new:.5g}")
            x0[i] = new
    if verbose:
        for m in msgs:
            print(f"NOTE (TRF start): {m}")
    return x0, msgs


def bounds_1star(x0, *, xy_window, tf_range, sky_range):
    """
    x0 = [xcg, ycg, tf, sky]
    xy_window : px, +- around x0's xcg/ycg
    tf_range, sky_range : multiplicative (min, max) around x0's tf/sky
    """
    lower = [x0[0] - xy_window, x0[1] - xy_window, x0[2] * tf_range[0], x0[3] * sky_range[0]]
    upper = [x0[0] + xy_window, x0[1] + xy_window, x0[2] * tf_range[1], x0[3] * sky_range[1]]
    return lower, upper


def bounds_2star(x0, *, xy_window, tf_range, sky_range, theta_halfwidth, distance_range, ratio_range):
    """
    x0 = [xcg, ycg, tf, theta, distance, ratio, sky]
    xy_window : px, +- around x0's xcg/ycg
    tf_range, sky_range : multiplicative (min, max) around x0's tf/sky
    theta_halfwidth : deg, +- around x0's theta
    distance_range : absolute (min, max) separation, px
    ratio_range : absolute (min, max) flux ratio
    """
    lower = [x0[0] - xy_window, x0[1] - xy_window, x0[2] * tf_range[0], x0[3] - theta_halfwidth,
             distance_range[0], ratio_range[0], x0[6] * sky_range[0]]
    upper = [x0[0] + xy_window, x0[1] + xy_window, x0[2] * tf_range[1], x0[3] + theta_halfwidth,
             distance_range[1], ratio_range[1], x0[6] * sky_range[1]]
    return lower, upper


def bounds_3star(x0, *, xy_window, tf_range, sky_range, theta_halfwidth, distance_range, distance_range_star3,
                 ratio_range):
    """
    x0 = [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky]
    Star 2 and star 3 are placed relative to star 1 (Param_equations_3star):
    distance_range applies to d2 (star 1 -> star 2, the pair of interest, same
    range as the 2-star separation), distance_range_star3 to d3 (star 1 ->
    star 3). ratio_range applies to mu2 and mu3.
    (The star 2 - star 3 minimum separation and mu2 + mu3 < max_total_ratio
    cannot be box bounds; they are checked after the fit and enforced as
    priors in the MCMC.)
    """
    lower = [x0[0] - xy_window, x0[1] - xy_window, x0[2] * tf_range[0],
             x0[3] - theta_halfwidth, distance_range[0], ratio_range[0],
             x0[6] - theta_halfwidth, distance_range_star3[0], ratio_range[0],
             x0[9] * sky_range[0]]
    upper = [x0[0] + xy_window, x0[1] + xy_window, x0[2] * tf_range[1],
             x0[3] + theta_halfwidth, distance_range[1], ratio_range[1],
             x0[6] + theta_halfwidth, distance_range_star3[1], ratio_range[1],
             x0[9] * sky_range[1]]
    return lower, upper


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def _run(residuals_fn, x0, lower, upper, labels, verbose):
    x0c, msgs = clip_into_bounds(x0, lower, upper, labels, verbose=verbose)
    res = least_squares(residuals_fn, x0c, bounds=(lower, upper), method="trf")
    res.chi2 = float(np.sum(res.fun ** 2))
    res.x0 = x0c
    res.start_notes = msgs
    res.bounds = (np.array(lower), np.array(upper))
    res.at_bound = [labels[i] for i in range(len(labels))
                    if np.isclose(res.x[i], lower[i], rtol=0, atol=1e-6 * max(upper[i] - lower[i], 1e-12))
                    or np.isclose(res.x[i], upper[i], rtol=0, atol=1e-6 * max(upper[i] - lower[i], 1e-12))]
    return res


def run_trf_1star(ephsta, image_c, width, psf_c, psf_w, h_s, aper_rad, x0, *, bounds, verbose=True):
    """bounds: dict with the keyword arguments of bounds_1star."""
    fn = make_residuals_1star_fn(ephsta, image_c, width, psf_c, psf_w, h_s, aper_rad)
    lower, upper = bounds_1star(x0, **bounds)
    return _run(fn, x0, lower, upper, LABELS_1STAR, verbose)


def run_trf_2star(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad, x0, *, bounds, verbose=True):
    """
    bounds: dict with the keyword arguments of bounds_2star.

    Returns scipy's OptimizeResult with extra attributes: chi2 (=
    sum(fun**2)), x0 (the start actually used), start_notes, bounds and
    at_bound (parameters that ended on a bound).
    """
    fn = make_residuals_2star_fn(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad)
    lower, upper = bounds_2star(x0, **bounds)
    return _run(fn, x0, lower, upper, LABELS_2STAR, verbose)


def run_trf_3star(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad, x0, *, bounds,
                  verbose=True):
    """bounds: dict with the keyword arguments of bounds_3star."""
    fn = make_residuals_3star_fn(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad)
    lower, upper = bounds_3star(x0, **bounds)
    return _run(fn, x0, lower, upper, LABELS_3STAR, verbose)
