"""
dither_analysis.py

Per-dither steps of notebook 2: loading what notebook 1 produced, the TRF
fits (with the degenerate grid solutions), the MCMC runs, the conversion of
posterior samples to sky quantities, and the combination of all dithers.
"""

import ctypes
import json
import os

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

import degeneracy as dg
import ephsta_fit as ef
import euclid_products as ep
import mcmc_fitting as mf
import trf_fitting as tf
from initial_guess_3star import build_3star_initial_guess

DoublePtr = ctypes.POINTER(ctypes.c_double)
LABELS = {1: tf.LABELS_1STAR, 2: tf.LABELS_2STAR, 3: tf.LABELS_3STAR}
MODEL_NAME = {1: "1star", 2: "2star", 3: "3star"}


def _ptr(a):
    return a.ctypes.data_as(DoublePtr)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dither(d, row, dither_dir):
    """
    Everything notebook 2 needs for one dither, from notebook 1's outputs
    in dither_dir and the science header.
    """
    name = ep.dither_name(d)
    summ_path = os.path.join(dither_dir, f"{name}_summary.json")
    if not os.path.exists(summ_path):
        raise FileNotFoundError(f"{summ_path} not found: run notebook 1 on dither {d} first")
    with open(summ_path) as f:
        s = json.load(f)
    names = ep.dither_file_names(d)
    cfg = s["config"]
    image = np.ascontiguousarray(fits.getdata(os.path.join(dither_dir, names["sub_im_file"])).astype(np.float64))
    psf = np.ascontiguousarray(fits.getdata(os.path.join(dither_dir, names["psf_file"])).astype(np.float64))

    h = fits.getheader(row["sci"])
    wcs = WCS(h)
    # centre of the analysis cutouts as notebook 1 used it (it may have been shifted from the target pixel)
    if "cutout_centre_x" in s:
        ix, iy = int(s["cutout_centre_x"]), int(s["cutout_centre_y"])
    else:
        ix, iy, _, _ = ep.target_pixel(row)

    amoeba3 = {k: s[f"{k}_3s"] for k in ("xcg", "ycg", "tf", "sky", "theta2", "d2", "mu2", "theta3", "d3", "mu3")}
    amoeba3["chi2"] = s["chi2_3s"]
    return dict(
        dither=d, name=name, dir=dither_dir, quad=row["quad"], summary=s, config=cfg,
        image=image, psf=psf, width=image.shape[1], psf_w=psf.shape[0], h_s=int(cfg["h_s"]),
        aper_rad=float(cfg["aper_rad"]), gain=float(s["gain"]), ron=float(s["ron"]),
        n_pixels=int(s["n_pixels"]),
        grid_best=canonical_2star(dg.read_grid_best(os.path.join(dither_dir, "model_solutions_3.dat"))),
        amoeba2=canonical_2star(dg.read_amoeba_solution(os.path.join(dither_dir, "model_solutions.dat"))),
        amoeba3=canonical_3star(amoeba3),
        amoeba1=dict(xcg=s["xcg_1s"], ycg=s["ycg_1s"], tf=s["tf_1s"], sky=s["background"], chi2=s["chi2_1s"]),
        chi2map=dg.read_chi2map(os.path.join(dither_dir, names["chi2map_file"]), int(cfg["nb"])),
        ix=ix, iy=iy, x_event=float(row["X_CENTER"]), y_event=float(row["Y_CENTER"]),
        cd_arcsec=wcs.pixel_scale_matrix * 3600.0,     # [dE, dN] = cd_arcsec @ [dx, dy]
        zero_point=float(h.get("MAGZEROP", np.nan)),
        exptime=float(h.get("EXPTIME", np.nan)),
    )


def set_library(lib, dd, min_star_separation):
    """Point the library's globals at this dither (image, PSF, gain, ron, ...)."""
    settings = dict(dd["config"], min_star_separation=min_star_separation)
    lib.set_globals(dd["image"], dd["psf"], settings, dd["gain"], dd["ron"])
    tf.declare_residual_functions(lib.lib)


def _args(dd):
    """(image_c, width, psf_c, psf_w, h_s, aper_rad) for the fit functions."""
    return _ptr(dd["image"]), dd["width"], _ptr(dd["psf"]), dd["psf_w"], dd["h_s"], dd["aper_rad"]


# ---------------------------------------------------------------------------
# Starting points
# ---------------------------------------------------------------------------

def canonical_2star(sol):
    """
    The same pair of stars in standard form: distance >= 0, ratio <= 0.5,
    theta in [0, 360). amoeba is unconstrained and can return e.g. a negative
    distance (same stars, theta + 180) or ratio > 0.5 (stars swapped:
    ratio -> 1 - ratio, theta + 180; the photocentre is unchanged).
    """
    s = dict(sol)
    if s["distance"] < 0:
        s["distance"], s["theta"] = -s["distance"], s["theta"] + 180.0
    if s["ratio"] > 0.5:
        s["ratio"], s["theta"] = 1.0 - s["ratio"], s["theta"] + 180.0
    s["theta"] %= 360.0
    return s


def canonical_3star(sol):
    """Negative d2/d3 -> positive with theta + 180; angles in [0, 360)."""
    s = dict(sol)
    for d, t in (("d2", "theta2"), ("d3", "theta3")):
        if s[d] < 0:
            s[d], s[t] = -s[d], s[t] + 180.0
        s[t] %= 360.0
    return s


def vec1(s):
    return [s["xcg"], s["ycg"], s["tf"], s["sky"]]


def vec2(s):
    return [s["xcg"], s["ycg"], s["tf"], s["theta"], s["distance"], s["ratio"], s["sky"]]


def vec3(s):
    return [s["xcg"], s["ycg"], s["tf"], s["theta2"], s["d2"], s["mu2"], s["theta3"], s["d3"], s["mu3"], s["sky"]]


# ---------------------------------------------------------------------------
# TRF for one dither
# ---------------------------------------------------------------------------

def valid_3star(x, min_star_separation, max_total_ratio):
    """True if a 3-star vector has star 2 and star 3 at least min_star_separation apart and valid flux fractions."""
    return (mf.separation_23(x)[0] >= min_star_separation and x[5] + x[8] < max_total_ratio
            and x[5] >= 0 and x[8] >= 0)


def swap_23(x):
    """Same 3-star configuration with star 2 and star 3 relabelled."""
    x = list(x)
    return x[:3] + x[6:9] + x[3:6] + x[9:]


def trf_dither(lib, dd, bounds1, bounds2, bounds3, degeneracy_threshold, min_star_separation,
               max_total_ratio=1.0, merge_tol=(0.2, 0.03, 10.0), verbose=False):
    """
    1-star: TRF from the 1-star fit of notebook 1.

    2-star: TRF from the best grid solution (model_solutions_3.dat), from the
    final amoeba solution, and from each degenerate grid candidate. The
    lowest chi2 is the TRF best fit; the others are kept as the distinct
    (possibly degenerate) solutions.

    3-star: TRF from (a) the amoeba 3-star solution, (b) the same with stars 2
    and 3 relabelled, and (c) a guess built from the TRF 2-star residual. The
    lowest chi2 among the solutions with stars 2 and 3 at least
    min_star_separation apart and mu2 + mu3 < max_total_ratio is kept (if
    none does, the lowest chi2 overall, with a warning).
    """
    set_library(lib, dd, min_star_separation)
    image_c, width, psf_c, psf_w, h_s, aper = _args(dd)
    out = dict(dither=dd["dither"])

    r1 = tf.run_trf_1star(lib.lib, image_c, width, psf_c, psf_w, h_s, aper, vec1(dd["amoeba1"]),
                          bounds=bounds1, verbose=verbose)
    out["trf1"] = r1

    g = dd["grid_best"]
    cands = dg.find_degenerate_candidates(dd["chi2map"], dd["n_pixels"] - 7, degeneracy_threshold)
    out["candidates"] = cands
    starts2 = [("grid best", vec2(g)), ("amoeba", vec2(dd["amoeba2"]))]
    for _, c in cands[cands["degenerate"]].iterrows():
        starts2.append((f"grid candidate (d={c['distance']:.2f}, r={c['ratio']:.2f}, t={c['theta']:.0f})",
                        [g["xcg"], g["ycg"], g["tf"], c["theta"], c["distance"], c["ratio"], g["sky"]]))
    runs2 = []
    for origin, x0 in starts2:
        rc = tf.run_trf_2star(lib.lib, image_c, width, psf_c, psf_c, psf_w, h_s, aper, x0,
                              bounds=bounds2, verbose=verbose)
        rc.origin = origin
        runs2.append(rc)
    r2 = min(runs2, key=lambda r: r.chi2)
    out["trf2"] = r2
    out["trf2_from_grid_best"] = runs2[0]
    sols = [dict(zip(tf.LABELS_2STAR, rc.x), chi2=rc.chi2, origin=rc.origin) for rc in runs2]
    best_chi2 = r2.chi2
    scale = best_chi2 / (dd["n_pixels"] - 7)
    distinct = dg.distinct_solutions(sols, *merge_tol)
    for s in distinct:
        s["dchi2_scaled"] = (s["chi2"] - best_chi2) / scale
        s["degenerate"] = (s["chi2"] > best_chi2) and s["dchi2_scaled"] <= degeneracy_threshold
    out["trf2_solutions"] = pd.DataFrame(distinct)

    # 3-star: from amoeba, and from a guess built on the TRF 2-star residual
    tries = []
    a3 = dd["amoeba3"]
    tries.append(("amoeba 3-star", tf.run_trf_3star(lib.lib, image_c, width, psf_c, psf_c, psf_c, psf_w, h_s, aper,
                                                    vec3(a3), bounds=bounds3, verbose=verbose)))
    # the amoeba may have put the close companion as star 3 and the resolved neighbour as star 2
    tries.append(("amoeba 3-star, stars 2/3 swapped", tf.run_trf_3star(lib.lib, image_c, width, psf_c, psf_c, psf_c,
                                                                       psf_w, h_s, aper, swap_23(vec3(a3)),
                                                                       bounds=bounds3, verbose=verbose)))
    sol2 = dict(zip(tf.LABELS_2STAR, r2.x))
    _, model2 = ef.model_2star(lib, sol2, dd["image"])
    guess, _ = build_3star_initial_guess(sol2["xcg"], sol2["ycg"], sol2["tf"], sol2["sky"], sol2["theta"],
                                         sol2["distance"], sol2["ratio"], dd["image"] - model2,
                                         cutout_half_size=h_s)
    x0g = [guess[1], guess[2], guess[3], guess[5], guess[6], guess[7], guess[8], guess[9], guess[10], guess[4]]
    tries.append(("TRF 2-star + residual", tf.run_trf_3star(lib.lib, image_c, width, psf_c, psf_c, psf_c, psf_w,
                                                            h_s, aper, x0g, bounds=bounds3, verbose=verbose)))
    for o, r in tries:
        r.origin = o
        r.valid = valid_3star(r.x, min_star_separation, max_total_ratio)
    valid = [r for _, r in tries if r.valid]
    r3 = min(valid or [r for _, r in tries], key=lambda r: r.chi2)
    r3.alternatives = {o: (r.chi2, r.valid) for o, r in tries}
    out["trf3"] = r3
    out["trf3_tries"] = sorted([r for _, r in tries], key=lambda r: (not r.valid, r.chi2))

    # 2-star again, from each pair of stars of the 3-star TRF solution: when the
    # grid never came near the right pair, the 3-star fit often finds it
    extra = []
    for label, x0 in pairs_from_3star(r3.x):
        rc = tf.run_trf_2star(lib.lib, image_c, width, psf_c, psf_c, psf_w, h_s, aper, x0,
                              bounds=bounds2, verbose=verbose)
        rc.origin = f"3-star TRF, {label}"
        extra.append(rc)
    if extra:
        runs2 += extra
        r2 = min(runs2, key=lambda r: r.chi2)
        out["trf2"] = r2
        sols = [dict(zip(tf.LABELS_2STAR, rc.x), chi2=rc.chi2, origin=rc.origin) for rc in runs2]
        best_chi2 = r2.chi2
        scale = best_chi2 / (dd["n_pixels"] - 7)
        distinct = dg.distinct_solutions(sols, *merge_tol)
        for s in distinct:
            s["dchi2_scaled"] = (s["chi2"] - best_chi2) / scale
            s["degenerate"] = (s["chi2"] > best_chi2) and s["dchi2_scaled"] <= degeneracy_threshold
        out["trf2_solutions"] = pd.DataFrame(distinct)
    return out


def pairs_from_3star(x):
    """
    2-star starting points from each pair of stars of a 3-star solution
    x = [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky]. For a pair
    (a, b) with fluxes fa >= fb: photocentre = flux-weighted centroid,
    tf = fa + fb, ratio = fb / tf, theta and distance from a to b (the
    geometry of Param_equations).
    """
    (x1, y1), (x2, y2), (x3, y3) = mf.star_positions_3star_batch(x)
    tfl, mu2, mu3, sky = x[2], x[5], x[8], x[9]
    stars = [(x1[0], y1[0], tfl * (1 - mu2 - mu3)), (x2[0], y2[0], tfl * mu2), (x3[0], y3[0], tfl * mu3)]
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = stars[i], stars[j]
        if a[2] <= 0 or b[2] <= 0:
            continue
        if b[2] > a[2]:
            a, b = b, a
        f = a[2] + b[2]
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = np.hypot(dx, dy)
        if d <= 0:
            continue
        out.append((f"stars {i+1}+{j+1}", [(a[0] * a[2] + b[0] * b[2]) / f, (a[1] * a[2] + b[1] * b[2]) / f, f,
                                          np.degrees(np.arctan2(dy, dx)), d, b[2] / f, sky]))
    return out


def trf_warnings(dd, res, min_star_separation):
    """Problems with one dither's TRF fits."""
    w = []
    for k, m in (("trf1", "1-star"), ("trf2", "2-star"), ("trf3", "3-star")):
        r = res[k]
        if not r.success:
            w.append(f"{m} TRF did not converge (status {r.status}: {r.message})")
        if r.at_bound:
            w.append(f"{m} TRF ended on a bound: {', '.join(r.at_bound)}")
    p3 = res["trf3"].x
    sep = mf.separation_23(p3)[0]
    if sep < min_star_separation:
        w.append(f"3-star TRF: stars 2 and 3 {sep:.2f} px apart (< min_star_separation {min_star_separation})")
    if p3[5] + p3[8] >= 1:
        w.append(f"3-star TRF: mu2 + mu3 = {p3[5] + p3[8]:.3f} >= 1")
    for r in res["trf3_tries"]:
        if not r.valid and r.chi2 < res["trf3"].chi2:
            w.append(f"3-star TRF from {r.origin} reached a lower chi2 ({r.chi2:.1f}) but breaks the "
                     f"separation / flux-fraction constraints (rejected)")
    if res["trf3"].chi2 > res["trf2"].chi2:
        w.append("3-star TRF chi2 higher than 2-star: the 3-star fit did not reach the minimum")
    n_deg = int(res["trf2_solutions"]["degenerate"].sum())
    if n_deg:
        w.append(f"{n_deg} distinct degenerate 2-star solution(s) after TRF refinement")
    return w


# ---------------------------------------------------------------------------
# MCMC for one dither
# ---------------------------------------------------------------------------

def start_inside_prior(model, x0, bounds_fn, priors):
    """
    Move a start point inside the prior box (with a note), since emcee needs
    a valid start. Returns (x0, notes).
    """
    b = bounds_fn(x0, **priors)
    labels = LABELS[model]
    keys = {1: ["xcg", "ycg", "tf", "sky"],
            2: ["xcg", "ycg", "tf", "theta", "distance", "ratio", "sky"],
            3: ["xcg", "ycg", "tf", "theta2", "d2", "mu2", "theta3", "d3", "mu3", "sky"]}[model]
    lo = [b[k][0] for k in keys]
    hi = [b[k][1] for k in keys]
    return tf.clip_into_bounds(x0, lo, hi, labels, margin=1e-3, verbose=False)


def chi2_scale(dd, r, model):
    """
    Error-rescaling factor for one dither and model: (best chi2) / dof, never
    below 1, with the best chi2 over the TRF and amoeba fits of that model.
    """
    k = {1: 4, 2: 7, 3: 10}[model]
    chi2 = {1: [r["trf1"].chi2], 2: [r["trf2"].chi2, dd["amoeba2"]["chi2"]],
            3: [r["trf3"].chi2, dd["amoeba3"]["chi2"]]}[model]
    return max(1.0, min(chi2) / (dd["n_pixels"] - k))


def mcmc_dither(lib, dd, model, x0, priors, run, min_star_separation, seed=None, save_prefix=None,
                chi2_scale=1.0):
    """
    MCMC of one model on one dither from x0.

    priors : dict of the constraint arguments of make_log_posterior_<model>star
    run    : dict n_walkers, n_steps (and optionally scatter)
    Returns dict(sampler, summary, bounds, x0, start_notes) or raises
    ValueError if the start is outside the prior.
    """
    set_library(lib, dd, min_star_separation)
    image_c, width, psf_c, psf_w, h_s, aper = _args(dd)
    L = lib.lib
    if model == 1:
        x0, notes = start_inside_prior(1, x0, mf.prior_bounds_1star, priors)
        logp, b = mf.make_log_posterior_1star(L, image_c, width, psf_c, psf_w, h_s, aper, x0, **priors,
                                              chi2_scale=chi2_scale)
    elif model == 2:
        x0, notes = start_inside_prior(2, x0, mf.prior_bounds_2star, priors)
        logp, b = mf.make_log_posterior_2star(L, image_c, width, psf_c, psf_c, psf_w, h_s, aper, x0, **priors,
                                              chi2_scale=chi2_scale)
    else:
        x0, notes = start_inside_prior(3, x0, mf.prior_bounds_3star, priors)
        logp, b = mf.make_log_posterior_3star(L, image_c, width, psf_c, psf_c, psf_c, psf_w, h_s, aper, x0, **priors,
                                              chi2_scale=chi2_scale)
    scatter = run.get("scatter") or mf.default_scatter(model, x0)
    sampler = mf.run_mcmc(logp, x0, n_walkers=run["n_walkers"], n_steps=run["n_steps"], scatter=scatter, seed=seed,
                          model=model, cartesian=run.get("cartesian", True),
                          separation_prior=run.get("separation_prior", "uniform"))
    summary = mf.summarize_sampler(sampler, LABELS[model], chi2_scale=chi2_scale)
    if save_prefix:
        mf.save_chains(sampler, summary, LABELS[model], save_prefix)
    return dict(sampler=sampler, summary=summary, bounds=b, x0=np.asarray(x0), start_notes=notes)


def mcmc_first_valid(lib, dd, model, starts, priors, run, min_star_separation, seed=None, save_prefix=None,
                     chi2_scale=1.0):
    """
    Try the starting points in order and run the MCMC from the first one that
    lies inside the prior. starts: list of (label, x0). save_prefix may
    contain "{start}", replaced by "trf" or "amoeba".
    Returns (result, label, list of skipped starts with the reason).
    """
    skipped = []
    for label, x0 in starts:
        prefix = save_prefix.format(start=label.split(" ")[0]) if save_prefix else None
        try:
            res = mcmc_dither(lib, dd, model, x0, priors, run, min_star_separation, seed=seed,
                              save_prefix=prefix, chi2_scale=chi2_scale)
            return res, label, skipped
        except ValueError as e:
            skipped.append(f"{label}: {e}")
    raise ValueError("no starting point inside the prior (" + "; ".join(skipped) + ")")


def mcmc_starts(dd, r, model, prefer):
    """Ordered starting points for one model: the preferred one first, then the others."""
    if model == 1:
        s = [("trf", r["trf1"].x), ("amoeba", vec1(dd["amoeba1"]))]
    elif model == 2:
        s = [("trf", r["trf2"].x), ("amoeba", vec2(dd["amoeba2"]))]
    else:
        s = [("trf", r["trf3"].x)] + [(f"trf ({t.origin})", t.x) for t in r["trf3_tries"] if t is not r["trf3"]] \
            + [("amoeba", vec3(dd["amoeba3"])), ("amoeba (stars 2/3 swapped)", swap_23(vec3(dd["amoeba3"])))]
    if prefer == "amoeba":
        s = [x for x in s if x[0] == "amoeba"] + [x for x in s if x[0] != "amoeba"]
    return s


def mcmc_warnings(summary, bounds, model, edge_frac=0.02):
    """Problems with one MCMC run."""
    w = []
    if not summary["converged"]:
        w.append(f"chain only {summary['chain_over_tau']:.0f} x the autocorrelation time (want > 50)")
    acc = summary["acceptance"]
    if not 0.15 <= acc <= 0.6:
        w.append(f"acceptance fraction {acc:.2f} outside 0.15-0.6")
    flat = summary["flat"]
    for i, lab in enumerate(LABELS[model]):
        if lab in bounds and isinstance(bounds[lab], tuple):
            lo, hi = bounds[lab]
            width = hi - lo
            near = np.mean((flat[:, i] < lo + edge_frac * width) | (flat[:, i] > hi - edge_frac * width))
            if near > 0.1:
                w.append(f"{100*near:.0f}% of the {lab} samples at the edge of the prior [{lo:.4g}, {hi:.4g}]")
    return w


# ---------------------------------------------------------------------------
# Sky quantities from samples
# ---------------------------------------------------------------------------

def _sky_offsets(dd, x, y):
    """(dE, dN) in arcsec of cutout offsets (x, y) [px from the central pixel] from the event."""
    dx = dd["ix"] + np.asarray(x) - dd["x_event"]
    dy = dd["iy"] + np.asarray(y) - dd["y_event"]
    m = dd["cd_arcsec"]
    return m[0, 0] * dx + m[0, 1] * dy, m[1, 0] * dx + m[1, 1] * dy


def _sep_pa(dd, x1, y1, x2, y2):
    e1, n1 = _sky_offsets(dd, x1, y1)
    e2, n2 = _sky_offsets(dd, x2, y2)
    return np.hypot(e2 - e1, n2 - n1), np.degrees(np.arctan2(e2 - e1, n2 - n1)) % 360.0


def _mag(zp, flux, exptime):
    """
    AB magnitude of a flux in ADU (total in the exposure), with the Euclid VIS
    convention m_AB = -2.5 log10(ADU) + MAGZEROP + 2.5 log10(EXPTIME): the
    header zero point applies to a count rate (ADU/s).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, zp + 2.5 * np.log10(exptime) - 2.5 * np.log10(np.where(flux > 0, flux, 1.0)),
                        np.nan)


def derived_quantities(dd, model, samples):
    """
    Sky quantities for every sample (or a single parameter vector):
    1-star: dE, dN (arcsec from the event), mag, sky
    2-star: star1/2 dE, dN, sep (arcsec), pa (deg E of N, star1 -> star2), ratio, mag1, mag2, sky
    3-star: star1 dE, dN, sep12, pa12, sep13, pa13, mu2, mu3, mag1, mag2, mag3, sky
    Magnitudes: m_AB = MAGZEROP + 2.5 log10(EXPTIME) - 2.5 log10(flux in ADU),
    with each dither's own header values (see _mag).
    """
    s = np.atleast_2d(np.asarray(samples, dtype=float))
    zp, texp = dd["zero_point"], dd["exptime"]
    q = {}
    if model == 1:
        q["dE"], q["dN"] = _sky_offsets(dd, s[:, 0], s[:, 1])
        q["mag"] = _mag(zp, s[:, 2], texp)
        q["sky"] = s[:, 3]
    elif model == 2:
        (x1, y1), (x2, y2) = mf.star_positions_2star_batch(s)
        q["star1_dE"], q["star1_dN"] = _sky_offsets(dd, x1, y1)
        q["star2_dE"], q["star2_dN"] = _sky_offsets(dd, x2, y2)
        q["sep"], q["pa"] = _sep_pa(dd, x1, y1, x2, y2)
        q["ratio"] = s[:, 5]
        q["mag1"], q["mag2"] = _mag(zp, s[:, 2] * (1 - s[:, 5]), texp), _mag(zp, s[:, 2] * s[:, 5], texp)
        q["sky"] = s[:, 6]
    else:
        (x1, y1), (x2, y2), (x3, y3) = mf.star_positions_3star_batch(s)
        q["star1_dE"], q["star1_dN"] = _sky_offsets(dd, x1, y1)
        q["sep12"], q["pa12"] = _sep_pa(dd, x1, y1, x2, y2)
        q["sep13"], q["pa13"] = _sep_pa(dd, x1, y1, x3, y3)
        q["mu2"], q["mu3"] = s[:, 5], s[:, 8]
        q["mag1"] = _mag(zp, s[:, 2] * (1 - s[:, 5] - s[:, 8]), texp)
        q["mag2"], q["mag3"] = _mag(zp, s[:, 2] * s[:, 5], texp), _mag(zp, s[:, 2] * s[:, 8], texp)
        q["sky"] = s[:, 9]
    return q


ANGLE_KEYS = ("pa", "pa12", "pa13")


def posterior_stats(q):
    """Median and 16/84 percentile half-width (sigma) of each derived quantity;
    angles are unwrapped around their circular median first."""
    out = {}
    for k, v in q.items():
        v = v[np.isfinite(v)]
        if not len(v):
            out[k], out[f"{k}_err"] = np.nan, np.nan
            continue
        if k in ANGLE_KEYS:
            c = ep.circular_median(v)
            v = c + ep.wrap180(v - c)
        lo, med, hi = np.percentile(v, [16, 50, 84])
        out[k] = med % 360.0 if k in ANGLE_KEYS else med
        out[f"{k}_err"] = 0.5 * (hi - lo)
    return out


# ---------------------------------------------------------------------------
# Combining dithers
# ---------------------------------------------------------------------------

def combine(table, quantities, exclude=()):
    """
    Inverse-variance weighted mean of each quantity over the dithers (rows of
    `table`, with '<q>' and '<q>_err' columns), excluding `exclude`.

    Angles (pa*) are averaged on the circle. The Birge ratio
    sqrt(chi2 / (N - 1)) measures whether the scatter between dithers matches
    their errors; when it is > 1 the error of the mean is inflated by it.

    Returns a DataFrame: quantity, value, error, error_stat, n, birge, scatter.
    """
    t = table.drop(index=[d for d in exclude if d in table.index])
    rows = []
    for q in quantities:
        v, e = t[q].astype(float).values, t[f"{q}_err"].astype(float).values
        ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
        v, e = v[ok], e[ok]
        if not len(v):
            continue
        w = 1.0 / e ** 2
        if q in ANGLE_KEYS:
            ref = ep.circular_median(v)
            v = ref + ep.wrap180(v - ref)
        mean = np.sum(w * v) / np.sum(w)
        err_stat = 1.0 / np.sqrt(np.sum(w))
        n = len(v)
        birge = np.sqrt(np.sum(w * (v - mean) ** 2) / (n - 1)) if n > 1 else np.nan
        err = err_stat * max(1.0, birge) if np.isfinite(birge) else err_stat
        rows.append(dict(quantity=q, value=mean % 360.0 if q in ANGLE_KEYS else mean, error=err,
                         error_stat=err_stat, n=n, birge=birge, scatter=np.std(v, ddof=1) if n > 1 else np.nan))
    return pd.DataFrame(rows).set_index("quantity")


def plot_combined(table, combined, quantities, labels, title, exclude=(), ncol=3):
    """Per-dither posterior medians with error bars, and the combined value as a band."""
    import matplotlib.pyplot as plt

    n = len(quantities)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.1 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    x = np.arange(len(table))
    quads = sorted(table["quad"].unique())
    colors = dict(zip(quads, ["tab:blue", "tab:orange", "tab:green", "tab:purple"]))
    for ax, q in zip(axes.ravel(), quantities):
        v, e = table[q].astype(float).values, table[f"{q}_err"].astype(float).values
        if q in combined.index:
            c = combined.loc[q]
            if q in ANGLE_KEYS:
                v = c["value"] + ep.wrap180(v - c["value"])
            ax.axhspan(c["value"] - c["error"], c["value"] + c["error"], color="0.85")
            ax.axhline(c["value"], color="k", lw=1)
            ax.set_title(f"{labels.get(q, q)}\ncombined {c['value']:.4g} ± {c['error']:.2g}"
                         f" (Birge {c['birge']:.2f})", fontsize=8)
        for qd in quads:
            sel = (table["quad"] == qd).values
            ax.errorbar(x[sel], v[sel], yerr=e[sel], fmt="o", color=colors[qd], ms=4, label=f"quadrant {qd}")
        ex = np.array([d in exclude for d in table.index])
        ax.plot(x[ex], v[ex], "x", color="red", ms=10, label="excluded")
        ax.set_xticks(x, [str(d) for d in table.index], fontsize=7, rotation=90)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
