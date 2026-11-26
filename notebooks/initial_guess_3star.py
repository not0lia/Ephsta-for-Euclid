"""
initial_guess_3star.py

Builds an initial guess for Ten_parameter_solution's 10-parameter 3-star
fit, from:
  1. a converged 2-star fit (mapped directly to theta2/d2/mu2 -- exact,
     since the 2-star model is the mu3=0 special case of the 3-star model)
  2. the 2-star fit's residual image (used to estimate theta3/d3/mu3 for
     the leftover, unmodeled flux)
"""

import numpy as np
from astropy.io import fits


def two_star_to_3star_guess(x_cg, y_cg, tf, sky, theta, distance, ratio):
    """
    Direct mapping from a converged 2-star solution to the first 7 of the
    10 Ten_parameter_solution parameters. Exact -- no approximation --
    since the 2-star model is algebraically the mu3=0 special case of the
    3-star model.

    Returns
    -------
    dict with keys: xcg, ycg, tf, sky, theta2, d2, mu2
    """
    return {
        "xcg": x_cg,
        "ycg": y_cg,
        "tf": tf,
        "sky": sky,
        "theta2": theta,
        "d2": distance,
        "mu2": ratio,
    }


def estimate_third_star(
    residual,
    star1_xy,
    tf,
    exclusion_radius=1.5,
    aperture_radius=1.5,
    min_mu3=0.02,
):
    """
    Estimate (theta3, d3, mu3) for a candidate 3rd star from the 2-star
    fit's residual image.

    Position is estimated as a flux-weighted (sub-pixel) centroid within
    `aperture_radius` of the brightest candidate pixel, rather than just
    using that pixel's integer position -- a single peak pixel is not a
    precise position estimator (the true centroid of a point source
    generally doesn't sit exactly on a pixel center), so this gives a
    meaningfully better starting point for the amoeba refinement.

    Parameters
    ----------
    residual : 2D ndarray
        (observed - 2-star model), e.g. from res_file.
    star1_xy : (float, float)
        Star1's pixel position in the residual's own (col, row) frame,
        i.e. (cutout_center + x1_offset, cutout_center + y1_offset) --
        matching the x1/y1 values main.c prints (already offset to
        absolute pixel coordinates).
    tf : float
        Total flux from the 2-star fit, used to convert the residual's
        aperture flux sum into an approximate mu3 = F3/tf.
    exclusion_radius : float
        Pixels around star1 AND star2 to exclude when searching for the
        3rd star's peak (avoids picking up PSF-subtraction residual noise
        right at the fitted stars' own cores).
    aperture_radius : float
        Radius (pixels) around the peak pixel used both for the
        flux-weighted centroid and the mu3 flux-sum estimate.
    min_mu3 : float
        Floor applied to the returned mu3 guess, so the initial simplex
        never starts with an unreasonably tiny (numerically fragile)
        third-star flux.

    Returns
    -------
    dict with keys: theta3, d3, mu3, peak_xy (for diagnostics/plotting)
    """
    height, width = residual.shape
    yy, xx = np.indices((height, width))

    x1, y1 = star1_xy

    dist_from_star1 = np.hypot(xx - x1, yy - y1)
    search_mask = dist_from_star1 > exclusion_radius

    masked = np.where(search_mask, residual, -np.inf)
    peak_row, peak_col = np.unravel_index(np.argmax(masked), masked.shape)

    # Flux-weighted sub-pixel centroid within aperture_radius of the peak
    # pixel, using only positive residual values (negative dips are
    # over-subtraction noise, not signal from a real source).
    aperture_mask = np.hypot(xx - peak_col, yy - peak_row) <= aperture_radius
    weights = np.clip(residual, 0, None) * aperture_mask
    weight_sum = weights.sum()
    if weight_sum > 0:
        centroid_col = (weights * xx).sum() / weight_sum
        centroid_row = (weights * yy).sum() / weight_sum
    else:
        # fall back to the peak pixel itself if the aperture has no net
        # positive flux (shouldn't normally happen at the residual's own
        # brightest point, but guards against a degenerate case)
        centroid_col, centroid_row = float(peak_col), float(peak_row)

    dx = centroid_col - x1
    dy = centroid_row - y1
    d3 = np.hypot(dx, dy)
    theta3 = np.degrees(np.arctan2(dy, dx))

    flux_sum = np.sum(residual[aperture_mask])
    mu3 = max(flux_sum / tf, min_mu3)

    return {
        "theta3": theta3,
        "d3": d3,
        "mu3": mu3,
        "peak_xy": (peak_col, peak_row),
        "centroid_xy": (centroid_col, centroid_row),
    }


def build_3star_initial_guess(
    x_cg, y_cg, tf, sky, theta, distance, ratio,
    residual, cutout_half_size,
    exclusion_radius=1.5, aperture_radius=1.5, min_mu3=0.02,
):
    """
    Orchestrator: combine the 2-star mapping and the residual-based 3rd
    star estimate into the full 10-element `sol` array expected by
    Ten_parameter_solution (1-indexed; sol[0] is unused).

    Parameters
    ----------
    x_cg, y_cg, tf, sky, theta, distance, ratio : float
        Converged 2-star fit values (e.g. sol[1..7] from main.c's
        printed "Final solution of the simplex").
    residual : 2D ndarray
        The 2-star fit's residual image.
    cutout_half_size : int
        h_s; cutout width = 2*h_s+1, used to convert x_cg/y_cg (offsets
        from the cutout center) into absolute pixel coordinates for star1
        and star2, matching the residual image's own pixel frame.
    exclusion_radius, aperture_radius, min_mu3 : see estimate_third_star

    Returns
    -------
    sol : ndarray, shape (11,), 1-indexed (sol[0]=0, unused)
    diagnostics : dict (star1_xy, star2_xy, third_star estimate, for
                  plotting/sanity-checking before running the fit)
    """
    guess = two_star_to_3star_guess(x_cg, y_cg, tf, sky, theta, distance, ratio)

    center = cutout_half_size
    theta_rad = np.radians(theta)
    delta1 = ratio * distance
    delta2 = (1.0 - ratio) * distance
    x1 = center + (-delta1 * np.cos(theta_rad) + x_cg)
    y1 = center + (-delta1 * np.sin(theta_rad) + y_cg)
    x2 = center + (delta2 * np.cos(theta_rad) + x_cg)
    y2 = center + (delta2 * np.sin(theta_rad) + y_cg)

    third = estimate_third_star(
        residual, (x1, y1), tf,
        exclusion_radius=exclusion_radius,
        aperture_radius=aperture_radius,
        min_mu3=min_mu3,
    )

    sol = np.zeros(11, dtype=np.float64)
    sol[1] = guess["xcg"]
    sol[2] = guess["ycg"]
    sol[3] = guess["tf"]
    sol[4] = guess["sky"]
    sol[5] = guess["theta2"]
    sol[6] = guess["d2"]
    sol[7] = guess["mu2"]
    sol[8] = third["theta3"]
    sol[9] = third["d3"]
    sol[10] = third["mu3"]

    diagnostics = {
        "star1_xy": (x1, y1),
        "star2_xy": (x2, y2),
        "third_star": third,
    }
    return sol, diagnostics


def default_step_sizes_3star(
    sol,
    tf_frac=0.01,
    sky_frac=0.01,
    xy_step=0.05,
    theta2_step=5.0,
    d2_step=0.1,
    mu2_step=0.02,
    theta3_step=10.0,
    d3_step=0.3,
    mu3_step=0.02,
    min_tf_step=1.0,
    min_sky_step=0.5,
):
    """
    Derive Ten_parameter_solution's initial-simplex step sizes from the
    starting guess itself, rather than hardcoding fixed values.

    Most parameters (xcg, ycg, theta, d, mu) are already in "universal"
    units (pixels, degrees, flux fraction) where a fixed default step is
    reasonable regardless of the event's brightness. tf and sky are
    counts, which vary enormously across events (and across an
    injection-recovery grid spanning many SNRs) -- a fixed step there
    would be a large, clumsy fraction of a faint event's flux and a tiny,
    overcautious fraction of a bright one. These two are instead scaled
    as a fraction of the starting guess's own tf/sky.

    theta3/d3 get larger default steps than theta2/d2, matching the
    asymmetry in build_3star_initial_guess's own confidence: theta2/d2
    come from the already-converged 2-star fit, theta3/d3 come from the
    cruder residual-based estimate.

    Parameters
    ----------
    sol : ndarray, shape (11,)
        1-indexed starting guess, as returned by build_3star_initial_guess
        (sol[0] is unused). Only sol[3] (tf) and sol[4] (sky) are read
        here; the rest of the entries just use their fixed defaults.
    tf_frac, sky_frac : float
        Step size as a fraction of the starting tf/sky.
    xy_step, theta2_step, d2_step, mu2_step, theta3_step, d3_step, mu3_step : float
        Fixed default steps for the remaining parameters (see module-level
        discussion for typical values).
    min_tf_step, min_sky_step : float
        Floors preventing a degenerate near-zero step if the starting
        tf/sky guess is itself very small.

    Returns
    -------
    s : ndarray, shape (10,)
        Ready to pass as Ten_parameter_solution's step-size argument.
    """
    tf_step = max(tf_frac * sol[3], min_tf_step)
    sky_step = max(sky_frac * sol[4], min_sky_step)

    return np.array([
        xy_step, xy_step, tf_step, sky_step,
        theta2_step, d2_step, mu2_step,
        theta3_step, d3_step, mu3_step,
    ], dtype=np.float64)