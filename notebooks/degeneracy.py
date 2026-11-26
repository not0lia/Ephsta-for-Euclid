"""
degeneracy.py

Reading the grid-search outputs of ephsta and looking for degenerate
2-star solutions.

Files written by ephsta in each dither directory
------------------------------------------------
<chi2map_file>        one row per grid point (theta, distance, ratio fixed,
                      xcg / ycg / tf / sky fitted by the 3-parameter amoeba):
                      chi2  ratio  distance  ratio*distance^2  theta
model_solutions_3.dat best grid point after the 3-parameter refinement:
                      xcg  ycg  tf  sky  theta  distance  ratio  chi2
model_solutions.dat   final amoeba (7-parameter) solution:
                      xcg  ycg  tf  theta  distance  ratio  sky  chi2
                      (note: sky is in a different column than in
                      model_solutions_3.dat)
All three are APPENDED to by ephsta, so only the last run is read: the last
line of the solution files and the last nb**3 rows of the chi2 map.

Degeneracies
------------
The chi2 values of a crowded-field fit are far above the number of pixels
(reduced chi2 >> 1), so a fixed Δχ² threshold would be meaningless. The
threshold is applied to the SCALED Δχ²:

    Δχ²_scaled = (chi2 - chi2_min) / (chi2_min / dof)

i.e. after rescaling the pixel errors so that the best fit has reduced
chi2 = 1. A grid point is a degenerate candidate if it is a LOCAL minimum
of the (theta, distance, ratio) grid and its Δχ²_scaled is below the
threshold.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter

GRID_BEST_COLS = ["xcg", "ycg", "tf", "sky", "theta", "distance", "ratio", "chi2"]
AMOEBA_COLS = ["xcg", "ycg", "tf", "theta", "distance", "ratio", "sky", "chi2"]
CHI2MAP_COLS = ["chi2", "ratio", "distance", "ratio_d2", "theta"]


def _last_row(path, cols):
    rows = np.atleast_2d(np.loadtxt(path))
    if rows.shape[1] != len(cols):
        raise ValueError(f"{path}: expected {len(cols)} columns, found {rows.shape[1]}")
    if len(rows) > 1:
        print(f"NOTE: {path} holds {len(rows)} runs (ephsta appends); using the last one")
    return dict(zip(cols, rows[-1]))


def read_grid_best(path):
    """Best grid-search solution (model_solutions_3.dat), as a dict."""
    return _last_row(path, GRID_BEST_COLS)


def read_amoeba_solution(path):
    """Final amoeba solution (model_solutions.dat), as a dict."""
    return _last_row(path, AMOEBA_COLS)


def read_chi2map(path, nb):
    """The chi2 map of the last run (last nb**3 rows) as a DataFrame."""
    df = pd.DataFrame(np.atleast_2d(np.loadtxt(path)), columns=CHI2MAP_COLS)
    n = nb ** 3
    if len(df) > n:
        print(f"NOTE: {path} holds {len(df) // n} runs (ephsta appends); using the last {n} rows")
        df = df.iloc[-n:].reset_index(drop=True)
    elif len(df) < n:
        print(f"WARNING: {path} has {len(df)} rows, expected nb**3 = {n} (incomplete grid)")
    return df


def grid_cube(chi2map):
    """
    The chi2 map as a 3-D array chi2[i_ratio, i_theta, i_distance] with the
    grid values of each axis.
    """
    r = np.unique(chi2map["ratio"].round(6))
    t = np.unique(chi2map["theta"].round(6))
    d = np.unique(chi2map["distance"].round(6))
    cube = np.full((len(r), len(t), len(d)), np.nan)
    ir = np.searchsorted(r, chi2map["ratio"].round(6))
    it = np.searchsorted(t, chi2map["theta"].round(6))
    idd = np.searchsorted(d, chi2map["distance"].round(6))
    cube[ir, it, idd] = chi2map["chi2"].values
    return r, t, d, cube


def find_degenerate_candidates(chi2map, n_dof, threshold):
    """
    Local minima of the grid (each compared with its up-to-26 neighbours),
    with their Δχ² and scaled Δχ² relative to the grid minimum.

    Returns a DataFrame sorted by chi2 with columns chi2, theta, distance,
    ratio, dchi2, dchi2_scaled, is_global, degenerate (dchi2_scaled <=
    threshold and not the global minimum).
    """
    r, t, d, cube = grid_cube(chi2map)
    filled = np.where(np.isfinite(cube), cube, np.inf)
    is_min = (filled == minimum_filter(filled, size=3, mode="nearest")) & np.isfinite(cube)
    idx = np.argwhere(is_min)
    rows = [dict(chi2=cube[i, j, k], theta=t[j], distance=d[k], ratio=r[i]) for i, j, k in idx]
    out = pd.DataFrame(rows).sort_values("chi2").reset_index(drop=True)
    chi2_min = np.nanmin(cube)
    scale = chi2_min / n_dof
    out["dchi2"] = out["chi2"] - chi2_min
    out["dchi2_scaled"] = out["dchi2"] / scale
    out["is_global"] = np.isclose(out["chi2"], chi2_min)
    out["degenerate"] = (out["dchi2_scaled"] <= threshold) & ~out["is_global"]
    return out


def separation_ratio_plane(chi2map):
    """
    chi2 minimised over theta for each (distance, ratio) grid point.
    Returns (distances, ratios, plane[i_ratio, i_distance]).
    """
    r, t, d, cube = grid_cube(chi2map)
    return d, r, np.nanmin(cube, axis=1)


def distinct_solutions(solutions, tol_distance, tol_ratio, tol_theta):
    """
    Merge solutions (list of dicts with chi2, theta, distance, ratio and any
    other keys) that converged to the same place; keeps the lowest chi2 of
    each group. Angles are compared modulo 360.
    """
    kept = []
    for s in sorted(solutions, key=lambda s: s["chi2"]):
        same = False
        for k in kept:
            dtheta = abs((s["theta"] - k["theta"] + 180.0) % 360.0 - 180.0)
            if (abs(s["distance"] - k["distance"]) <= tol_distance and abs(s["ratio"] - k["ratio"]) <= tol_ratio
                    and dtheta <= tol_theta):
                same = True
                k["n_merged"] = k.get("n_merged", 1) + 1
                break
        if not same:
            kept.append(dict(s, n_merged=1))
    return kept


def plot_plane(ax, chi2map, n_dof, title=None, vmax_scaled=None, markers=()):
    """
    Draw the separation-ratio plane of one dither on `ax`: scaled Δχ² of
    the grid (minimised over theta) as colour, plus markers.

    markers : iterable of (label, distance, ratio, style-dict)
    """
    d, r, plane = separation_ratio_plane(chi2map)
    chi2_min = np.nanmin(plane)
    scaled = (plane - chi2_min) / (chi2_min / n_dof)
    dd = np.diff(d).mean() if len(d) > 1 else 1.0
    dr = np.diff(r).mean() if len(r) > 1 else 1.0
    im = ax.imshow(np.log10(1 + scaled), origin="lower", aspect="auto", cmap="viridis_r",
                   extent=[d[0] - dd / 2, d[-1] + dd / 2, r[0] - dr / 2, r[-1] + dr / 2],
                   vmax=None if vmax_scaled is None else np.log10(1 + vmax_scaled))
    for label, x, y, style in markers:
        ax.plot(x, y, linestyle="none", label=label, **style)
    ax.set_xlabel("separation (px)")
    ax.set_ylabel("flux ratio")
    if title:
        ax.set_title(title, fontsize=9)
    return im
