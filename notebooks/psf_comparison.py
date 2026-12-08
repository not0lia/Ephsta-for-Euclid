"""
Comparison of notebook-1 runs that differ only in the PSF model.

Each run is one analysis_subdir of the target (e.g. analysis_psf1,
analysis_psf2, ...), produced by notebook 1 with the same settings and a
different PSF. Everything here reads the per-dither outputs of notebook 1
(<dither>_summary.json, <dither>_sub_event.fits, <dither>_psf.fits) and
rebuilds the models from the fitted parameters with the ephsta library, so a
model can also be evaluated with another run's PSF.

The diagnostics rest on how a PSF error and a real faint star differ:
- a PSF error scales with the flux of the fitted star, is centred on it and
  mostly symmetric (normalisation / width / wings: ring, m = 0; ellipticity:
  m = 2), follows the detector (quadrant) and changes with the PSF model;
- a real star has the same sky position and flux in every dither, whatever
  the quadrant, the host's flux or the PSF model, and leaves a one-sided
  residual (m = 1 and odd terms).

Contents
--------
load_runs, check_runs          : read the runs and check they differ only in the PSF
psf_properties, psf_table      : normalisation, peak, FWHM, ellipticity, encircled energy
fit_table, systematics_table   : fitted parameters of every run; scatter between runs vs between dithers
difference_correlations        : which PSF property goes with which change in the fit
rebuild_models, psf_swap_models: models from the fitted parameters (with any PSF)
residual maps, model-difference and PSF-swap maps
multipoles                     : azimuthal decomposition (m = 0..3) of the residuals around the star
stack_residuals                : flux-normalised residuals stacked per quadrant, with coherence
field stars                    : isolated stars of similar brightness fitted the same way (control sample)
"""
import os
import json
import ctypes
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import zoom, shift as nd_shift, maximum_filter
from scipy.optimize import least_squares

import euclid_products as ep
import photometry_checks as pc

DoublePtr = ctypes.POINTER(ctypes.c_double)
RUN_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]
MODELS = (1, 2, 3)


def _ptr(a):
    return a.ctypes.data_as(DoublePtr)


def run_colors(runs):
    return {r: RUN_COLORS[i % len(RUN_COLORS)] for i, r in enumerate(runs)}


# ---------------------------------------------------------------------------
# Loading the runs
# ---------------------------------------------------------------------------

def load_runs(target_dir, runs, dithers_table=None, verbose=True):
    """
    Read the notebook-1 outputs of every run.

    runs : {label: analysis_subdir}, e.g. {"psf1": "analysis_psf1", "psf2": "analysis_psf2"}
    Returns {label: {d: dd}}, dd = dict(dither, quad, dir, summary, config, image, psf, gain, ron,
    h_s, aper_rad, cd (pixel offsets -> arcsec [dE, dN]), wcs, sci) for every dither that has a
    summary in that run.
    """
    if dithers_table is None:
        dithers_table = ep.find_dithers(target_dir)
    out = {}
    for label, sub in runs.items():
        base = os.path.join(target_dir, sub)
        if not os.path.isdir(base):
            raise FileNotFoundError(f"run '{label}': {base} does not exist")
        out[label] = {}
        for d in dithers_table.index:
            name = ep.dither_name(d)
            ddir = os.path.join(base, name)
            sp = os.path.join(ddir, f"{name}_summary.json")
            if not os.path.exists(sp):
                continue
            with open(sp) as f:
                s = json.load(f)
            names = ep.dither_file_names(d)
            row = dithers_table.loc[d]
            h = fits.getheader(row["sci"])
            w = WCS(h)
            out[label][d] = dict(
                dither=d, quad=row["quad"], dir=ddir, summary=s, config=s["config"],
                image=np.ascontiguousarray(fits.getdata(os.path.join(ddir, names["sub_im_file"])).astype(np.float64)),
                psf=np.ascontiguousarray(fits.getdata(os.path.join(ddir, names["psf_file"])).astype(np.float64)),
                gain=float(s["gain"]), ron=float(s["ron"]), h_s=int(s["config"]["h_s"]),
                aper_rad=float(s["config"]["aper_rad"]), cd=w.pixel_scale_matrix * 3600.0, wcs=w, sci=row["sci"],
                ix=int(s.get("cutout_centre_x", -1)), iy=int(s.get("cutout_centre_y", -1)))
        if verbose:
            print(f"{label:>10s}: {len(out[label]):2d} dithers in {base}")
    return out


def common_dithers(R):
    sets = [set(v) for v in R.values()]
    return sorted(set.intersection(*sets)) if sets else []


def check_runs(R, ref, tol_image=1e-6):
    """
    Everything that should be identical between the runs except the PSF: the fitted cutouts,
    the settings (config, without the background), gain, read noise, background estimate and
    cutout centre. Returns a DataFrame of the differences (empty: the runs differ only in the PSF).
    """
    rows = []
    for run, dds in R.items():
        if run == ref:
            continue
        for d in common_dithers({ref: R[ref], run: dds}):
            a, b = R[ref][d], dds[d]
            if a["image"].shape != b["image"].shape or np.max(np.abs(a["image"] - b["image"])) > tol_image:
                rows.append(dict(run=run, dither=d, item="fitted cutout", detail="different pixels"))
            for k in set(a["config"]) | set(b["config"]):
                if k == "background":
                    continue
                if a["config"].get(k) != b["config"].get(k):
                    rows.append(dict(run=run, dither=d, item=f"config {k}",
                                     detail=f"{a['config'].get(k)} vs {b['config'].get(k)}"))
            for k in ("gain", "ron", "background", "cutout_centre_x", "cutout_centre_y"):
                va, vb = a["summary"].get(k), b["summary"].get(k)
                if va is not None and vb is not None and not np.isclose(va, vb, rtol=1e-6):
                    rows.append(dict(run=run, dither=d, item=k, detail=f"{va} vs {vb}"))
        missing = sorted(set(R[ref]) ^ set(dds))
        if missing:
            rows.append(dict(run=run, dither=None, item="dithers", detail=f"not in both runs: {missing}"))
    return pd.DataFrame(rows, columns=["run", "dither", "item", "detail"])


# ---------------------------------------------------------------------------
# PSF properties
# ---------------------------------------------------------------------------

def _subsampled_radius_weights(n, r, sub=5):
    """Fraction of each pixel of an n x n stamp inside radius r of the central pixel's centre."""
    c = (n - 1) / 2.0
    o = (np.arange(sub) + 0.5) / sub - 0.5
    yy, xx = np.mgrid[0:n, 0:n]
    w = np.zeros((n, n))
    for dy in o:
        for dx in o:
            w += np.hypot(xx + dx - c, yy + dy - c) <= r
    return w / sub ** 2


def psf_properties(p, radii=(1, 2, 3, 5), weight_sigma=1.5, upsample=8):
    """
    Numbers describing one PSF stamp (native pixels, centred on the central pixel):
    sum (normalisation), peak, peak/sum, centroid (x, y, px from the central pixel),
    fwhm (px, from the area above half maximum of the spline-upsampled PSF),
    sigma_mom (px, from Gaussian-weighted second moments, corrected for the weight),
    e1, e2, e (ellipticity from the weighted moments, detector frame: e1 > 0 = elongated along x),
    pa_e (deg, direction of elongation, from +x towards +y),
    ee_r (encircled energy within r px, as a fraction of the sum), wing_frac = 1 - ee_3.
    """
    p = np.asarray(p, float)
    n = p.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n] - c
    s = p.sum()
    out = dict(sum=s, peak=p.max(), peak_frac=p.max() / s)
    w = np.exp(-(xx ** 2 + yy ** 2) / (2 * weight_sigma ** 2))
    pw = p * w
    m0 = pw.sum()
    x0, y0 = (pw * xx).sum() / m0, (pw * yy).sum() / m0
    # re-centre the weight once on the centroid
    w = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * weight_sigma ** 2))
    pw = p * w
    m0 = pw.sum()
    x0, y0 = (pw * xx).sum() / m0, (pw * yy).sum() / m0
    qxx = (pw * (xx - x0) ** 2).sum() / m0
    qyy = (pw * (yy - y0) ** 2).sum() / m0
    qxy = (pw * (xx - x0) * (yy - y0)).sum() / m0
    t = qxx + qyy
    out.update(cen_x=x0, cen_y=y0, e1=(qxx - qyy) / t, e2=2 * qxy / t)
    out["e"] = np.hypot(out["e1"], out["e2"])
    out["pa_e"] = np.degrees(0.5 * np.arctan2(out["e2"], out["e1"])) % 180.0
    tw = t / 2.0
    sw2 = weight_sigma ** 2
    out["sigma_mom"] = np.sqrt(tw * sw2 / (sw2 - tw)) if tw < sw2 else np.nan
    up = zoom(p, upsample, order=3)
    hm = up.max() / 2.0
    out["fwhm"] = 2.0 * np.sqrt((up >= hm).sum() / upsample ** 2 / np.pi)
    for r in radii:
        out[f"ee_{r}"] = (p * _subsampled_radius_weights(n, r)).sum() / s
    out["wing_frac"] = 1.0 - (p * _subsampled_radius_weights(n, 3)).sum() / s
    return out


PSF_PROPS = ("sum", "peak", "peak_frac", "fwhm", "sigma_mom", "e1", "e2", "e", "ee_1", "ee_2", "ee_3",
             "wing_frac", "cen_x", "cen_y")
PSF_PROP_LABELS = {"sum": "PSF sum (normalisation)", "peak": "peak", "peak_frac": "peak / sum",
                   "fwhm": "FWHM (px)", "sigma_mom": "sigma, weighted moments (px)", "e1": "e1 (detector)",
                   "e2": "e2 (detector)", "e": "|e|", "ee_1": "EE(1 px)", "ee_2": "EE(2 px)", "ee_3": "EE(3 px)",
                   "ee_5": "EE(5 px)", "wing_frac": "wing fraction (r > 3 px)", "cen_x": "centroid x (px)",
                   "cen_y": "centroid y (px)"}


def psf_table(R):
    """One row per (run, dither): the PSF properties."""
    rows = []
    for run, dds in R.items():
        for d, dd in dds.items():
            rows.append(dict(run=run, dither=d, quad=dd["quad"], **psf_properties(dd["psf"])))
    return pd.DataFrame(rows)


def radial_profile(p, rmax=None):
    n = p.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - c, yy - c)
    rmax = rmax or c
    edges = np.arange(0, rmax + 1.0, 1.0)
    rc = 0.5 * (edges[1:] + edges[:-1])
    prof = np.array([p[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    return rc, prof


# ---------------------------------------------------------------------------
# Fitted parameters
# ---------------------------------------------------------------------------

FIT_PARAMS = {
    "chi2_1s": "1-star chi2", "chi2_2s": "2-star chi2", "chi2_3s": "3-star chi2",
    "dBIC_1s_2s": "ΔBIC 1-star - 2-star", "dBIC_2s_3s": "ΔBIC 2-star - 3-star",
    "tf_1s": "1-star flux (ADU)", "sky_1s": "1-star sky (ADU)",
    "tf_2s": "2-star total flux (ADU)", "sky_2s": "2-star sky (ADU)",
    "sep_2s": "2-star separation (arcsec)", "ratio_2s": "2-star flux ratio ξ", "pa_2s": "2-star PA (deg E of N)",
    "tf_3s": "3-star total flux (ADU)", "sky_3s": "3-star sky (ADU)",
    "sep12_3s": "3-star sep. 1-2 (arcsec)", "mu2_3s": "3-star μ2", "pa12_3s": "3-star PA 1-2 (deg)",
    "sep13_3s": "3-star sep. 1-3 (arcsec)", "mu3_3s": "3-star μ3", "pa13_3s": "3-star PA 1-3 (deg)",
    "phot_1s_dE": "1-star photocentre ΔE (arcsec)", "phot_1s_dN": "1-star photocentre ΔN (arcsec)",
}
ANGLE_PARAMS = ("pa_2s", "pa12_3s", "pa13_3s")


def fit_table(R):
    """One row per (run, dither): the summary of notebook 1 (all fitted parameters)."""
    rows = []
    for run, dds in R.items():
        for d, dd in dds.items():
            s = {k: v for k, v in dd["summary"].items() if not isinstance(v, (dict, list))}
            s.update(run=run, dither=d, quad=dd["quad"])
            if "sky_1s" not in s:            # older notebook-1 runs: cg() 1-star fit with the background subtracted
                s["sky_1s"] = s.get("background", np.nan)
            rows.append(s)
    t = pd.DataFrame(rows)
    return t


def _angle_diff(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def _circ_std(a):
    a = np.radians(np.asarray(a, float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    R = np.hypot(np.cos(a).mean(), np.sin(a).mean())
    return np.degrees(np.sqrt(-2 * np.log(max(R, 1e-12))))


def systematics_table(ftab, params, ref):
    """
    For each parameter: the scatter between PSF models (std over runs at fixed dither, median over
    dithers: the PSF systematic), the scatter between dithers (std over dithers within a run, median
    over runs: noise + real dither-to-dither PSF changes), their ratio, the median shift of each run
    from the reference run, and the number of dithers whose best model changes with the PSF.
    """
    rows = []
    runs = list(dict.fromkeys(ftab["run"]))
    piv = {p: ftab.pivot(index="dither", columns="run", values=p) for p in params if p in ftab}
    for p, t in piv.items():
        t = t.dropna()
        if t.empty:
            continue
        ang = p in ANGLE_PARAMS
        between_psf = np.median([_circ_std(r) if ang else np.std(r, ddof=1) for r in t.values]) if len(runs) > 1 else np.nan
        between_d = np.median([_circ_std(t[c]) if ang else np.std(t[c], ddof=1) for c in t.columns])
        row = dict(parameter=p, label=FIT_PARAMS.get(p, p), median=np.median(t[ref]) if ref in t else np.nan,
                   scatter_between_psf=between_psf, scatter_between_dithers=between_d,
                   ratio=between_psf / between_d if between_d > 0 else np.nan)
        for c in t.columns:
            if c != ref:
                dv = _angle_diff(t[c], t[ref]) if ang else t[c] - t[ref]
                row[f"shift {c}-{ref}"] = np.median(dv)
        rows.append(row)
    return pd.DataFrame(rows).set_index("parameter")


def best_model_changes(ftab):
    t = ftab.pivot(index="dither", columns="run", values="best_model")
    t["same in all runs"] = t.nunique(axis=1) == 1
    return t


def difference_correlations(ptab, ftab, ref, props, params, min_pairs=6):
    """
    Correlation (Pearson r and Spearman rho) between the change of each fitted parameter and the
    change of each PSF property, run minus reference at the same dither, over all (dither, run)
    pairs. Returns a long DataFrame sorted by |rho|, and the merged differences.
    """
    from scipy.stats import pearsonr, spearmanr
    P = ptab.set_index(["run", "dither"])
    F = ftab.set_index(["run", "dither"])
    rows = []
    for run in dict.fromkeys(ptab["run"]):
        if run == ref:
            continue
        for d in sorted(set(ptab.loc[ptab.run == run, "dither"]) & set(ptab.loc[ptab.run == ref, "dither"])):
            if (run, d) not in F.index or (ref, d) not in F.index:
                continue
            r = dict(run=run, dither=d, quad=P.loc[(run, d), "quad"])
            for q in props:
                r[f"d_{q}"] = P.loc[(run, d), q] - P.loc[(ref, d), q]
            for p in params:
                if p in F:
                    a, b = F.loc[(run, d), p], F.loc[(ref, d), p]
                    r[f"d_{p}"] = _angle_diff(a, b) if p in ANGLE_PARAMS else a - b
            rows.append(r)
    D = pd.DataFrame(rows)
    out = []
    for p in params:
        for q in props:
            if f"d_{p}" not in D or f"d_{q}" not in D:
                continue
            x, y = D[f"d_{q}"].values.astype(float), D[f"d_{p}"].values.astype(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < min_pairs or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                continue
            rp, pp = pearsonr(x[ok], y[ok])
            rs, ps = spearmanr(x[ok], y[ok])
            slope = np.polyfit(x[ok], y[ok], 1)[0]
            out.append(dict(parameter=p, psf_property=q, n=int(ok.sum()), pearson_r=rp, spearman_rho=rs,
                            p_value=ps, slope=slope))
    C = pd.DataFrame(out)
    if len(C):
        C = C.reindex(C["spearman_rho"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return C, D


def difference_regression(D, params, props, min_extra=3):
    """
    Multiple linear regression of the change of each fitted parameter on the changes of several PSF
    properties at once (run - reference, same dither, all runs pooled):
        Δparameter = b0 + sum_j b_j Δproperty_j
    Pooled single correlations mix the properties up (one PSF model may change the normalisation,
    another the width); the regression separates them as far as the data allow. The properties are
    standardised, so b_j (std_coef) is the change of the parameter for a one-standard-deviation
    change of property j, comparable between properties; t = b_j / its error (|t| > 3: a clear
    effect). Choose properties that are not near-duplicates (e.g. one width measure, not FWHM, sigma
    and EE(1) together): duplicates share the effect between them and inflate the errors.
    Returns a long DataFrame (parameter, psf_property, std_coef, err, t, r2, n).
    """
    rows = []
    X0 = np.column_stack([D[f"d_{q}"].values.astype(float) for q in props])
    for p in params:
        if f"d_{p}" not in D:
            continue
        y = D[f"d_{p}"].values.astype(float)
        ok = np.isfinite(y) & np.all(np.isfinite(X0), axis=1)
        n = ok.sum()
        if n < len(props) + min_extra:
            continue
        sd = X0[ok].std(axis=0)
        use = sd > 0
        X = (X0[ok][:, use] - X0[ok][:, use].mean(axis=0)) / sd[use]
        A = np.column_stack([np.ones(n), X])
        coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        resid = y[ok] - A @ coef
        dof = max(n - A.shape[1], 1)
        s2 = resid @ resid / dof
        cov = s2 * np.linalg.pinv(A.T @ A)
        err = np.sqrt(np.diag(cov))
        ss = ((y[ok] - y[ok].mean()) ** 2).sum()
        r2 = 1 - (resid @ resid) / ss if ss > 0 else np.nan
        for j, q in enumerate(np.array(props)[use]):
            rows.append(dict(parameter=p, psf_property=q, std_coef=coef[j + 1], err=err[j + 1],
                             t=coef[j + 1] / err[j + 1] if err[j + 1] > 0 else np.nan, r2=r2, n=int(n)))
    return pd.DataFrame(rows)


def plot_regression(G, title=""):
    """Heat map of t = coefficient / error (parameter change vs PSF-property change, all properties fitted together)."""
    params = list(dict.fromkeys(G["parameter"]))
    props = list(dict.fromkeys(G["psf_property"]))
    M = np.full((len(params), len(props)), np.nan)
    for _, r in G.iterrows():
        M[params.index(r["parameter"]), props.index(r["psf_property"])] = r["t"]
    lim = max(5.0, np.nanpercentile(np.abs(M), 95)) if np.isfinite(M).any() else 5.0
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(props), 0.9 + 0.38 * len(params)))
    im = ax.imshow(np.clip(M, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(params)):
        for j in range(len(props)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6,
                        color="w" if abs(M[i, j]) > 0.6 * lim else "k")
    r2 = G.groupby("parameter")["r2"].first()
    ax.set_xticks(range(len(props)))
    ax.set_xticklabels([PSF_PROP_LABELS.get(p, p) for p in props], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([f"{FIT_PARAMS.get(p, p)} (R²={r2[p]:.2f})" for p in params], fontsize=7)
    fig.colorbar(im, ax=ax, label="t = coefficient / error")
    ax.set_title(title or "which PSF property drives each change (multiple regression, |t| > 3: clear)", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Models, noise, residuals
# ---------------------------------------------------------------------------

def declare(lib):
    L = lib.lib
    L.Param_equations.argtypes = [ctypes.c_double] * 6 + [DoublePtr]
    L.Param_equations.restype = None
    L.Param_equations_3star.argtypes = [ctypes.c_double] * 9 + [DoublePtr]
    L.Param_equations_3star.restype = None
    L.Im_reconstruction_psf.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
    L.Im_reconstruction_psf.restype = None
    L.Im_reconstruction_psf_3star.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
    L.Im_reconstruction_psf_3star.restype = None


def _settings(dd, min_star_separation=1.0):
    c = dict(dd["config"])
    c.setdefault("min_star_separation", min_star_separation)
    for k, v in (("distance_min", 0.1), ("distance_max", 3.0), ("tf_ratio_min", 0.02), ("tf_ratio_max", 0.5)):
        c.setdefault(k, v)
    return c


def set_library(lib, dd, psf=None):
    psf = dd["psf"] if psf is None else np.ascontiguousarray(psf, dtype=np.float64)
    lib.set_globals(dd["image"], psf, _settings(dd), dd["gain"], dd["ron"])
    return psf


def rebuild_models(lib, dd, psf=None, summary=None):
    """
    The 1-, 2- and 3-star models of one dither from the fitted parameters of `summary` (default:
    this run's summary), built with `psf` (default: this run's PSF). Returns
    {1: model, 2: model, 3: model, "stars": {1: [(x, y)], 2: [...], 3: [...]}} with star positions
    in cutout pixels (origin at the lower-left pixel centre).
    """
    declare(lib)
    s = dd["summary"] if summary is None else summary
    psf = set_library(lib, dd, psf)
    L, img, h = lib.lib, dd["image"], dd["h_s"]
    out, stars = {}, {}
    sky1 = s.get("sky_1s", s.get("background"))
    sp = np.zeros(7)
    L.Param_equations(s["xcg_1s"], s["ycg_1s"], s["tf_1s"], 0.0, 0.0, 0.0, _ptr(sp))
    sp[6] = sky1
    m = np.zeros_like(img)
    L.Im_reconstruction_psf(_ptr(sp), _ptr(m), 0)
    out[1], stars[1] = m, [(h + sp[0], h + sp[1])]
    sp = np.zeros(7)
    L.Param_equations(s["xcg_2s"], s["ycg_2s"], s["tf_2s"], s["theta_2s"], s["distance_2s"], s["ratio_2s"], _ptr(sp))
    sp[6] = s["sky_2s"]
    m = np.zeros_like(img)
    L.Im_reconstruction_psf(_ptr(sp), _ptr(m), 0)
    out[2], stars[2] = m, [(h + sp[0], h + sp[1]), (h + sp[2], h + sp[3])]
    sp = np.zeros(10)
    L.Param_equations_3star(s["xcg_3s"], s["ycg_3s"], s["tf_3s"], s["theta2_3s"], s["d2_3s"], s["mu2_3s"],
                            s["theta3_3s"], s["d3_3s"], s["mu3_3s"], _ptr(sp))
    sp[9] = s["sky_3s"]
    m = np.zeros_like(img)
    L.Im_reconstruction_psf_3star(_ptr(sp), _ptr(m), 0)
    out[3], stars[3] = m, [(h + sp[0], h + sp[1]), (h + sp[2], h + sp[3]), (h + sp[4], h + sp[5])]
    out["stars"] = stars
    return out


def sigma_map(dd):
    """Noise per pixel (ADU), as in the fits: variance from the observed image, gain and read noise."""
    var = np.maximum(dd["image"] * dd["gain"] + dd["ron"] ** 2, 1.0)
    return np.sqrt(var) / dd["gain"]


def aperture_mask(dd):
    """The fitted pixels: (x, y) from the cutout centre with x^2 + y^2 < aper_rad^2 (as Chi_square_sized)."""
    w = dd["image"].shape[1]
    yy, xx = np.mgrid[0:w, 0:w] - w // 2
    return xx ** 2 + yy ** 2 < dd["aper_rad"] ** 2


def chi2(dd, model):
    r = (dd["image"] - model) / sigma_map(dd)
    return float((r[aperture_mask(dd)] ** 2).sum())


def all_models(lib, R, dithers=None, verbose=True):
    """
    Rebuilt models of every run and dither, {run: {d: rebuild_models(...)}}, with a check that the
    rebuilt chi2 reproduces notebook 1's chi2 (a mismatch means the summary and the files disagree).
    """
    M, bad = {}, []
    for run, dds in R.items():
        M[run] = {}
        for d in (dithers or sorted(dds)):
            if d not in dds:
                continue
            dd = dds[d]
            M[run][d] = mm = rebuild_models(lib, dd)
            for k in MODELS:
                c, ref = chi2(dd, mm[k]), dd["summary"].get(f"chi2_{k}s")
                if ref is not None and not np.isclose(c, ref, rtol=1e-3, atol=0.5):
                    bad.append((run, d, k, c, ref))
    if verbose:
        if bad:
            print(f"*** {len(bad)} rebuilt chi2 differ from notebook 1 (run, dither, model, rebuilt, notebook 1): ***")
            for b in bad[:12]:
                print(f"    {b[0]} dither {b[1]} {b[2]}-star: {b[3]:.2f} vs {b[4]:.2f}")
        else:
            print("Rebuilt models reproduce the chi2 of notebook 1 for every run, dither and model.")
    return M, bad


def psf_swap_models(lib, R, ref, dithers):
    """
    The reference run's fitted parameters evaluated with every run's PSF: what changing only the
    PSF does to the model, before the fit adjusts its parameters. {run: {d: rebuild_models(...)}}.
    """
    out = {}
    for run in R:
        out[run] = {d: rebuild_models(lib, R[run][d], psf=R[run][d]["psf"], summary=R[ref][d]["summary"])
                    for d in dithers if d in R[run] and d in R[ref]}
    return out


# ---------------------------------------------------------------------------
# Plots: PSFs and fit results
# ---------------------------------------------------------------------------

def _quad_background(ax, dithers, quads):
    shades = {}
    palette = ["#f2f2f2", "#ffffff"]
    for i, (d, q) in enumerate(zip(dithers, quads)):
        if q not in shades:
            shades[q] = palette[len(shades) % 2]
        ax.axvspan(i - 0.5, i + 0.5, color=shades[q], zorder=0, lw=0)


def plot_per_dither(table, columns, labels=None, title="", ncol=3, ref=None, angle_cols=ANGLE_PARAMS):
    """One panel per column: value against dither, one colour per run; quadrant under the dither number."""
    runs = list(dict.fromkeys(table["run"]))
    col = run_colors(runs)
    ds = sorted(set(table["dither"]))
    quads = [table.loc[table.dither == d, "quad"].iloc[0] for d in ds]
    xi = {d: i for i, d in enumerate(ds)}
    columns = [c for c in columns if c in table]
    nrow = int(np.ceil(len(columns) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 2.7 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, columns):
        _quad_background(ax, ds, quads)
        for k, run in enumerate(runs):
            t = table[table.run == run]
            x = np.array([xi[d] for d in t["dither"]]) + (k - (len(runs) - 1) / 2) * 0.12
            y = t[c].values.astype(float)
            if c in angle_cols and ref is not None:
                pass
            ax.plot(x, y, "o", ms=4, color=col[run], label=run, zorder=3)
        ax.set_title((labels or {}).get(c, c), fontsize=9)
        ax.set_xticks(range(len(ds)))
        ax.set_xticklabels([f"{d}\n{q}" for d, q in zip(ds, quads)], fontsize=6)
        ax.grid(alpha=0.3, axis="y")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7, ncol=min(len(runs), 4))
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_psf_differences(R, ref, dithers, stretch=0.02):
    """
    For each dither: the reference PSF (log scale) and, for each other run, its shape difference
    (each PSF normalised to unit sum, difference divided by the reference peak), with the ratio of
    the sums in the title; last column: azimuthally averaged profiles (log) of all runs.
    """
    runs = [r for r in R if r != ref]
    col = run_colors(list(R))
    fig, axes = plt.subplots(len(dithers), len(runs) + 2, figsize=(2.6 * (len(runs) + 2), 2.5 * len(dithers)),
                             squeeze=False, layout="constrained")
    for i, d in enumerate(dithers):
        p0 = R[ref][d]["psf"]
        u0 = p0 / p0.sum()
        ax = axes[i, 0]
        ax.imshow(np.log10(np.clip(u0 / u0.max(), 1e-5, None)), origin="lower", cmap="magma", vmin=-4, vmax=0)
        ax.set_title(f"dither {d} ({R[ref][d]['quad']}): {ref}\nlog10(PSF/peak)", fontsize=8)
        for j, run in enumerate(runs):
            p = R[run][d]["psf"]
            diff = (p / p.sum() - u0) / u0.max()
            ax = axes[i, j + 1]
            im = ax.imshow(diff, origin="lower", cmap="RdBu_r", vmin=-stretch, vmax=stretch)
            ax.set_title(f"{run} - {ref} (shape)\nsum ratio {p.sum() / p0.sum():.4f}", fontsize=8)
        ax = axes[i, -1]
        for run in R:
            rc, pr = radial_profile(R[run][d]["psf"] / R[run][d]["psf"].sum())
            ax.semilogy(rc, pr, "-", color=col[run], label=run)
        ax.set_xlabel("r (px)", fontsize=7)
        ax.set_title("radial profile (unit sum)", fontsize=8)
        if i == 0:
            ax.legend(fontsize=6)
        for a in axes[i, :-1]:
            a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=axes[:, 1:-1], shrink=0.6, label="Δ(PSF/sum) / peak")
    return fig


def plot_correlations(C, D, top=6):
    """Heat map of Spearman rho (parameter change vs PSF-property change) and scatter plots of the strongest pairs."""
    params = list(dict.fromkeys(C["parameter"]))
    props = list(dict.fromkeys(C["psf_property"]))
    M = np.full((len(params), len(props)), np.nan)
    for _, r in C.iterrows():
        M[params.index(r["parameter"]), props.index(r["psf_property"])] = r["spearman_rho"]
    fig1, ax = plt.subplots(figsize=(1.0 + 0.6 * len(props), 0.8 + 0.35 * len(params)))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(props)))
    ax.set_xticklabels([PSF_PROP_LABELS.get(p, p) for p in props], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([FIT_PARAMS.get(p, p) for p in params], fontsize=7)
    fig1.colorbar(im, ax=ax, label="Spearman ρ")
    ax.set_title("change of the fit vs change of the PSF (run − reference, same dither)", fontsize=9)
    fig1.tight_layout()
    top_rows = C.head(top)
    fig2, axes = plt.subplots(1, len(top_rows), figsize=(3.2 * len(top_rows), 3.0), squeeze=False)
    runs = list(dict.fromkeys(D["run"]))
    col = run_colors(["ref"] + runs)
    for ax, (_, r) in zip(axes[0], top_rows.iterrows()):
        for run in runs:
            t = D[D.run == run]
            ax.plot(t[f"d_{r['psf_property']}"], t[f"d_{r['parameter']}"], "o", ms=4, color=col[run], label=run)
        ax.set_xlabel("Δ " + PSF_PROP_LABELS.get(r["psf_property"], r["psf_property"]), fontsize=7)
        ax.set_ylabel("Δ " + FIT_PARAMS.get(r["parameter"], r["parameter"]), fontsize=7)
        ax.set_title(f"ρ = {r['spearman_rho']:+.2f} (n = {r['n']})", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=6)
    fig2.tight_layout()
    return fig1, fig2


# ---------------------------------------------------------------------------
# Residual maps
# ---------------------------------------------------------------------------

STAR_MARKERS = [dict(marker="+", color="black", markersize=10, markeredgewidth=2),
                dict(marker="x", color="darkcyan", markersize=7, markeredgewidth=2),
                dict(marker="*", color="yellow", markersize=9, markeredgewidth=1, markeredgecolor="k")]


def _decorate(ax, dd, stars=None, event=True):
    w = dd["image"].shape[1]
    ax.add_patch(Circle((w // 2, w // 2), dd["aper_rad"], fill=False, ls=":", lw=0.8, color="0.3"))
    if event:
        s = dd["summary"]
        ax.plot(dd["h_s"] + s.get("target_offset_x", 0.0), dd["h_s"] + s.get("target_offset_y", 0.0), "o", ms=7,
                mfc="none", mec="red")
    for k, (x, y) in enumerate(stars or []):
        ax.plot(x, y, ls="none", **STAR_MARKERS[k])
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(-0.5, w - 0.5)
    ax.set_xticks([]); ax.set_yticks([])


def plot_residual_grid(R, M, model, dithers, runs=None, vlim=None, show_image=True, title=""):
    """
    Normalised residuals (data - model)/sigma of `model` (1, 2 or 3 stars): one row per dither, one
    column per run (plus the observed cutout), common colour scale; fitted stars marked
    (+ star 1, x star 2, * star 3), red circle: event coordinates, dotted circle: fitted aperture.
    Column titles give the chi2 inside the aperture.
    """
    runs = runs or list(R)
    res = {(run, d): (R[run][d]["image"] - M[run][d][model]) / sigma_map(R[run][d]) for run in runs for d in dithers}
    if vlim is None:
        vlim = np.percentile(np.abs(np.concatenate([r[aperture_mask(R[runs[0]][d])] for (run, d), r in res.items()])), 98)
    nc = len(runs) + (1 if show_image else 0)
    fig, axes = plt.subplots(len(dithers), nc, figsize=(2.3 * nc + 0.8, 2.3 * len(dithers) + 0.6), squeeze=False,
                             layout="constrained")
    for i, d in enumerate(dithers):
        j0 = 0
        if show_image:
            dd = R[runs[0]][d]
            img = dd["image"]
            axes[i, 0].imshow(img, origin="lower", cmap="viridis", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
            _decorate(axes[i, 0], dd, M[runs[0]][d]["stars"][model])
            axes[i, 0].set_title(f"dither {d} ({dd['quad']}): image", fontsize=8)
            j0 = 1
        for j, run in enumerate(runs):
            ax = axes[i, j0 + j]
            dd = R[run][d]
            im = ax.imshow(res[(run, d)], origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            _decorate(ax, dd, M[run][d]["stars"][model])
            ax.set_title(f"{run}: χ² = {chi2(dd, M[run][d][model]):.0f}", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.5, label="(data − model) / σ")
    fig.suptitle(title or f"{model}-star normalised residuals")
    return fig


def plot_difference_grid(R, M, model, dithers, ref, kind="model", vlim=None, title=""):
    """
    Model differences in units of the noise, one row per dither, one column per run other than ref:
    kind="model": best-fit model of the run minus best-fit model of the reference run (what the fit
    ends up doing differently); kind="swap": M is psf_swap_models(...): the reference parameters with
    the run's PSF minus with the reference PSF (the change due to the PSF alone, before the fit reacts).
    """
    runs = [r for r in R if r != ref]
    diffs = {(run, d): (M[run][d][model] - M[ref][d][model]) / sigma_map(R[ref][d]) for run in runs for d in dithers}
    if vlim is None:
        vlim = max(np.percentile(np.abs(np.concatenate([v.ravel() for v in diffs.values()])), 99), 1e-3)
    fig, axes = plt.subplots(len(dithers), len(runs), figsize=(2.4 * len(runs) + 0.8, 2.3 * len(dithers) + 0.6),
                             squeeze=False, layout="constrained")
    for i, d in enumerate(dithers):
        for j, run in enumerate(runs):
            ax = axes[i, j]
            v = diffs[(run, d)]
            im = ax.imshow(v, origin="lower", cmap="PuOr_r", vmin=-vlim, vmax=vlim)
            _decorate(ax, R[ref][d], M[ref][d]["stars"][model], event=False)
            rms = np.sqrt(np.mean(v[aperture_mask(R[ref][d])] ** 2))
            ax.set_title(f"dither {d} ({R[ref][d]['quad']}): {run}−{ref}\nrms {rms:.2f} σ", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.5, label="Δ model / σ")
    what = "best-fit models" if kind == "model" else f"{ref} parameters, PSF changed only"
    fig.suptitle(title or f"{model}-star model differences ({what})")
    return fig


# ---------------------------------------------------------------------------
# Multipoles
# ---------------------------------------------------------------------------

def multipoles(residual, centre, mask, rbins=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0), mmax=3):
    """
    Azimuthal decomposition of a residual map around `centre` (x, y, cutout px), in radial bins,
    over the pixels in `mask`: residual(r, phi) ~ A_0(r) + sum_m A_m(r) cos(m (phi - phi_m)).
    Returns (amp[nbins, mmax+1], phase_deg[nbins, mmax+1], npix[nbins]). A_0 is the mean (signed),
    A_m (m >= 1) = 2 |<R e^{-i m phi}>|; phases from +x towards +y (detector frame).
    """
    w = residual.shape[1]
    yy, xx = np.mgrid[0:w, 0:w]
    dx, dy = xx - centre[0], yy - centre[1]
    r, phi = np.hypot(dx, dy), np.arctan2(dy, dx)
    nb = len(rbins) - 1
    amp = np.full((nb, mmax + 1), np.nan)
    ph = np.full((nb, mmax + 1), np.nan)
    npx = np.zeros(nb, int)
    for b in range(nb):
        sel = mask & (r >= rbins[b]) & (r < rbins[b + 1])
        npx[b] = sel.sum()
        if npx[b] < 2:
            continue
        v, p = residual[sel], phi[sel]
        amp[b, 0] = v.mean()
        for m in range(1, mmax + 1):
            c = np.mean(v * np.exp(-1j * m * p))
            amp[b, m] = 2 * np.abs(c)
            ph[b, m] = np.degrees(np.angle(c)) / m
    return amp, ph, npx


def multipole_table(R, M, model, dithers, rbins=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0), mmax=3, centre="photocentre"):
    """
    Multipoles of the flux-normalised residual (data - model)/F (F: the model's total flux) for every
    run and dither, around the 1-star photocentre (centre="photocentre") or the model's star 1.
    Long DataFrame: run, dither, quad, r_lo, r_hi, m, amp, phase, npix.
    """
    rows = []
    for run in R:
        for d in dithers:
            dd, mm = R[run][d], M[run][d]
            s = dd["summary"]
            F = s[{1: "tf_1s", 2: "tf_2s", 3: "tf_3s"}[model]]
            c = (dd["h_s"] + s["xcg_1s"], dd["h_s"] + s["ycg_1s"]) if centre == "photocentre" else mm["stars"][model][0]
            amp, ph, npx = multipoles((dd["image"] - mm[model]) / F, c, aperture_mask(dd), rbins, mmax)
            for b in range(len(rbins) - 1):
                for m in range(mmax + 1):
                    rows.append(dict(run=run, dither=d, quad=dd["quad"], r_lo=rbins[b], r_hi=rbins[b + 1], m=m,
                                     amp=amp[b, m], phase=ph[b, m], npix=npx[b]))
    return pd.DataFrame(rows)


def plot_multipoles(T, model, title=""):
    """Amplitude (fraction of the flux, per pixel) against radius for m = 0..3: median over dithers per run, 16-84 % band."""
    runs = list(dict.fromkeys(T["run"]))
    col = run_colors(runs)
    ms = sorted(set(T["m"]))
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.2), squeeze=False)
    names = {0: "m = 0 (ring: normalisation, width, wings)", 1: "m = 1 (shift, companion)",
             2: "m = 2 (ellipticity)", 3: "m = 3 (coma, trefoil)"}
    for ax, m in zip(axes[0], ms):
        for run in runs:
            t = T[(T.run == run) & (T.m == m)]
            g = t.groupby("r_lo")["amp"]
            rc = (np.array(g.median().index) + t.groupby("r_lo")["r_hi"].first().values) / 2
            med, lo, hi = g.median().values, g.quantile(0.16).values, g.quantile(0.84).values
            ax.plot(rc, med * 1e3, "o-", color=col[run], label=run)
            ax.fill_between(rc, lo * 1e3, hi * 1e3, color=col[run], alpha=0.15)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("r (px)")
        ax.set_title(names.get(m, f"m = {m}"), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("amplitude (10⁻³ of the flux per px)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title or f"{model}-star residual multipoles (median over dithers, band: 16-84 %)")
    fig.tight_layout()
    return fig


def multipole_power(T):
    """Sum over radial bins of npix * A_m^2 per (run, dither, m): how much of the residual is in each m."""
    t = T.assign(p=T["npix"] * T["amp"] ** 2).groupby(["run", "dither", "quad", "m"])["p"].sum().unstack("m")
    t.columns = [f"P_m{m}" for m in t.columns]
    tot = t.sum(axis=1)
    for c in list(t.columns):
        t[c.replace("P_", "frac_")] = t[c] / tot
    return t


# ---------------------------------------------------------------------------
# Stacks
# ---------------------------------------------------------------------------

def _recentre(a, centre, w):
    """Shift map a so that `centre` lands on the central pixel (bilinear); returns (shifted, weight)."""
    c0 = w // 2
    s = (c0 - centre[1], c0 - centre[0])
    return nd_shift(a, s, order=1, mode="constant", cval=0.0), nd_shift(np.ones_like(a), s, order=1, mode="constant", cval=0.0)


def stack_residuals(R, M, model, dithers, group_by="quad", centre="photocentre"):
    """
    Flux-normalised residuals (data - model)/F, re-centred on the 1-star photocentre, averaged per
    group (quadrant by default, plus "all") for every run. Returns
    {run: {group: dict(mean, err, coherence, n, dithers)}}: err = scatter of the dithers / sqrt(n),
    coherence = mean / err (a pattern repeated in every dither of the group has |coherence| >> 1).
    """
    out = {}
    for run in R:
        out[run] = {}
        groups = {"all": list(dithers)}
        if group_by:
            for d in dithers:
                groups.setdefault(R[run][d][group_by], []).append(d)
        for g, ds in groups.items():
            maps, wts = [], []
            for d in ds:
                dd, mm = R[run][d], M[run][d]
                s = dd["summary"]
                F = s[{1: "tf_1s", 2: "tf_2s", 3: "tf_3s"}[model]]
                w = dd["image"].shape[1]
                c = (dd["h_s"] + s["xcg_1s"], dd["h_s"] + s["ycg_1s"]) if centre == "photocentre" else mm["stars"][model][0]
                a, wt = _recentre((dd["image"] - mm[model]) / F, c, w)
                maps.append(np.where(wt > 0.5, a / np.maximum(wt, 1e-9), np.nan))
            A = np.array(maps)
            n = np.sum(np.isfinite(A), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(A, axis=0)
                err = np.nanstd(A, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if len(ds) > 1 else np.full_like(mean, np.nan)
            out[run][g] = dict(mean=mean, err=err, coherence=mean / err, n=len(ds), dithers=ds)
    return out


def plot_stacks(S, runs=None, groups=None, kind="mean", vlim=None, title=""):
    """Rows: runs; columns: groups (quadrants, then all). kind = "mean" (10^-3 of the flux per px) or "coherence"."""
    runs = runs or list(S)
    groups = groups or [g for g in S[runs[0]] if g != "all"] + ["all"]
    vals = [S[r][g][kind] * (1e3 if kind == "mean" else 1) for r in runs for g in groups if g in S[r]]
    if vlim is None:
        vlim = np.nanpercentile(np.abs(np.concatenate([v.ravel() for v in vals])), 99)
    fig, axes = plt.subplots(len(runs), len(groups), figsize=(2.4 * len(groups) + 0.8, 2.4 * len(runs) + 0.5), squeeze=False,
                             layout="constrained")
    for i, r in enumerate(runs):
        for j, g in enumerate(groups):
            ax = axes[i, j]
            if g not in S[r]:
                ax.set_visible(False)
                continue
            v = S[r][g][kind] * (1e3 if kind == "mean" else 1)
            im = ax.imshow(v, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            w = v.shape[0]
            ax.plot(w // 2, w // 2, "k+", ms=8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{r}: {'quadrant ' + g if g != 'all' else 'all dithers'} (n={S[r][g]['n']})", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.5,
                 label="mean residual / flux (10⁻³ per px)" if kind == "mean" else "mean / error")
    fig.suptitle(title)
    return fig


def stack_agreement(S, runs=None, mask_radius=4.0):
    """
    How alike the stacks are, inside mask_radius px of the centre: correlation coefficient between
    every pair of (run, group) mean maps. High correlation between quadrants within a run but low
    between runs: the pattern follows the PSF model; high everywhere: it is in the data (a star,
    or a PSF error shared by every model).
    """
    runs = runs or list(S)
    keys = [(r, g) for r in runs for g in S[r] if g != "all"]
    w = next(iter(S[runs[0]].values()))["mean"].shape[0]
    yy, xx = np.mgrid[0:w, 0:w] - w // 2
    m = np.hypot(xx, yy) <= mask_radius
    C = pd.DataFrame(index=[f"{r}:{g}" for r, g in keys], columns=[f"{r}:{g}" for r, g in keys], dtype=float)
    for a in keys:
        for b in keys:
            x, y = S[a[0]][a[1]]["mean"][m], S[b[0]][b[1]]["mean"][m]
            ok = np.isfinite(x) & np.isfinite(y)
            C.loc[f"{a[0]}:{a[1]}", f"{b[0]}:{b[1]}"] = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 3 else np.nan
    return C


# ---------------------------------------------------------------------------
# Field stars (control sample)
# ---------------------------------------------------------------------------

def _unused_aper_flux(img, x, y, r=3.0, ann=(5.0, 8.0)):
    n = img.shape
    iy, ix = int(round(y)), int(round(x))
    h = int(ann[1]) + 1
    y0, y1, x0, x1 = max(iy - h, 0), min(iy + h + 1, n[0]), max(ix - h, 0), min(ix + h + 1, n[1])
    sub = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - x, yy - y)
    sky = np.median(sub[(rr >= ann[0]) & (rr < ann[1])])
    return float((sub[rr < r] - sky).sum()), float(sky)


def _quick_1star(lib, dd, img):
    """1-star least-squares fit (sky free) of a stamp with the PSF, gain and read noise of dd."""
    img = np.ascontiguousarray(img, dtype=np.float64)
    lib.set_globals(img, dd["psf"], _settings(dd), dd["gain"], dd["ron"])
    w = img.shape[1]
    yy, xx = np.mgrid[0:w, 0:w] - w // 2
    aper = dd["aper_rad"]
    sky0 = np.median(img[np.hypot(xx, yy) > aper])
    a = np.clip(img - sky0, 0, None) * (np.hypot(xx, yy) < aper)
    tf0 = max(a.sum(), 1.0)
    x0, y0 = (a * xx).sum() / tf0, (a * yy).sum() / tf0
    return pc.fit_1star_free_sky(lib.lib, img, dd["psf"], dd["h_s"], aper, (x0, y0, tf0, sky0))


def find_field_stars(lib, R_ref, dithers_table, dithers, target_flux_ratio=(0.3, 3.0), iso_radius=8.0,
                     iso_frac=0.03, min_dist_target=15.0, max_peak=40000.0, match_arcsec=0.15,
                     min_dithers=3, min_used=3, n_max=12, verbose=True):
    """
    Isolated stars of similar brightness to the target, matched across dithers by sky position.

    R_ref: one run ({d: dd}), whose PSF, gain and read noise measure the candidates' fluxes.
    In each dither's science cutout, a local maximum is a candidate if: no other local maximum
    higher than iso_frac x its height (above the median level) lies within iso_radius px; no
    INVALID-flagged pixel within 3 px; its peak is below max_peak ADU (no saturation); it is at least
    min_dist_target px from the target and its (2 h_s + 1) stamp fits in the cutout. Its flux is
    measured with the same 1-star least-squares fit as the target (sky free) and must lie within
    target_flux_ratio x the target's 1-star flux in that dither (notebook 1).
    The isolation test is a sharp cut and flickers from dither to dither (sub-pixel phase, noise),
    so a star is kept if it passes in at least min_dithers dithers (default 3), and is then used in
    every dither where its stamp fits, has no INVALID pixel (cosmic ray, hot pixel, ...) within the
    fitted aperture and is not saturated; stars usable in fewer than min_used dithers are dropped.
    The n_max stars passing in the most dithers are kept (closest in flux to the target first among
    equals). Returns a DataFrame (ra, dec, n_isolated, n_dithers, flux_ratio, dithers) and
    {star: {d: (x, y)}} pixel positions.
    """
    found, n_cand = [], 0
    for d in dithers:
        if d not in R_ref:
            continue
        dd = R_ref[d]
        row = dithers_table.loc[d]
        sci = ep.load_product(row, "sci")
        flg = ep.load_product(row, "flg")
        w = WCS(fits.getheader(row["sci"]))
        ra_t, dec_t = w.all_pix2world(dd["ix"] + dd["summary"].get("target_offset_x", 0.0),
                                      dd["iy"] + dd["summary"].get("target_offset_y", 0.0), 0)
        xt, yt = (float(v) for v in w.all_world2pix(ra_t, dec_t, 0))
        f_t = dd["summary"]["tf_1s"]
        h = dd["h_s"]
        img = np.nan_to_num(sci, nan=np.nanmedian(sci))
        bg = np.median(img)
        peaks = (img == maximum_filter(img, size=3)) & (img > bg + 10 * np.sqrt(max(bg, 1.0)))
        pyx = np.argwhere(peaks)
        heights = img[peaks] - bg
        bad = ep.bad_pixel_mask(flg)
        ny, nx = img.shape
        for (py, px), hgt in zip(pyx, heights):
            if px < h + 1 or py < h + 1 or px >= nx - h - 1 or py >= ny - h - 1:
                continue
            if np.hypot(px - xt, py - yt) < min_dist_target or img[py, px] > max_peak:
                continue
            if bad[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4].any():
                continue
            near = np.hypot(pyx[:, 1] - px, pyx[:, 0] - py)
            others = (near > 0.5) & (near <= iso_radius)
            if others.any() and heights[others].max() > iso_frac * hgt:
                continue
            n_cand += 1
            stamp = ep.cut_stamp(img, int(px), int(py), h)
            f = _quick_1star(lib, dd, stamp)
            ratio = f["tf"] / f_t
            if not (target_flux_ratio[0] <= ratio <= target_flux_ratio[1]):
                continue
            ra, dec = w.all_pix2world(px + f["xcg"], py + f["ycg"], 0)
            found.append(dict(dither=d, ra=float(ra), dec=float(dec), flux_ratio=ratio))
    F = pd.DataFrame(found)
    if F.empty:
        if verbose:
            print(f"No field star passes the selection ({n_cand} isolated candidates, none within the flux range): "
                  "relax target_flux_ratio, iso_radius or iso_frac")
        return pd.DataFrame(), {}
    stars = []
    for _, r in F.iterrows():
        for s in stars:
            if np.hypot((r.ra - s["ra"]) * np.cos(np.radians(r.dec)), r.dec - s["dec"]) * 3600 < match_arcsec:
                s["members"].append(r)
                break
        else:
            stars.append(dict(ra=r.ra, dec=r.dec, members=[r]))
    rows = []
    for st in stars:
        ds = sorted({int(m.dither) for m in st["members"]})
        if len(ds) >= min_dithers:
            rows.append(dict(ra=np.mean([m.ra for m in st["members"]]), dec=np.mean([m.dec for m in st["members"]]),
                             n_isolated=len(ds), flux_ratio=np.median([m.flux_ratio for m in st["members"]])))
    S = pd.DataFrame(rows)
    if S.empty:
        if verbose:
            print(f"No field star passes the isolation test in at least {min_dithers} dithers "
                  f"({len(stars)} pass it in fewer): relax iso_radius / iso_frac or lower min_dithers")
        return S, {}
    S = S.assign(dl=np.abs(np.log(S.flux_ratio))).sort_values(["n_isolated", "dl"], ascending=[False, True])
    S = S.head(n_max).drop(columns="dl").reset_index(drop=True)
    S.index.name = "star"
    pos, used = {}, []
    cache = {}
    for d in dithers:
        if d in R_ref:
            row = dithers_table.loc[d]
            cache[d] = (WCS(fits.getheader(row["sci"])), ep.load_product(row, "sci"),
                        ep.bad_pixel_mask(ep.load_product(row, "flg")), R_ref[d]["h_s"])
    for k, r in S.iterrows():
        pos[k] = {}
        for d, (w, sci, bad, h) in cache.items():
            ra_ = int(np.ceil(R_ref[d]["aper_rad"])) + 1      # no INVALID pixel (cosmic ray, ...) in the fitted aperture
            x, y = (float(v) for v in w.all_world2pix(r["ra"], r["dec"], 0))
            ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
            ny, nx = sci.shape
            if ix - h < 0 or iy - h < 0 or ix + h >= nx or iy + h >= ny:
                continue
            if bad[max(iy - ra_, 0):iy + ra_ + 1, max(ix - ra_, 0):ix + ra_ + 1].any() or \
                    np.nanmax(sci[iy - 1:iy + 2, ix - 1:ix + 2]) > max_peak:
                continue
            pos[k][d] = (x, y)
        used.append(sorted(pos[k]))
    S["n_dithers"] = [len(u) for u in used]
    S["dithers"] = used
    keep = S["n_dithers"] >= min_used
    if verbose and (~keep).any():
        print(f"{(~keep).sum()} field stars usable in fewer than {min_used} dithers (INVALID pixels in the aperture, "
              f"edges, saturation) are dropped")
    S = S[keep].reset_index(drop=True)
    S.index.name = "star"
    pos = {k: pos[old] for k, old in enumerate(np.flatnonzero(keep.values))}
    if verbose:
        print(f"{n_cand} isolated candidates; {len(F)} within the flux range; {len(stars)} distinct stars; "
              f"{len(S)} kept (isolated in at least {min_dithers} dithers)" +
              (f", fitted in {S['n_dithers'].min()}-{S['n_dithers'].max()} dithers each" if len(S) else ""))
    return S, pos


def _residual_fn(lib, img, psf, h_s, aper):
    L = lib.lib
    L.Residuals_2star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_double, ctypes.c_double, DoublePtr]
    L.Residuals_2star_python.restype = None
    w = img.shape[1]
    out = np.zeros(w * w)

    def res(x):
        parms = np.array(x[:6], dtype=np.float64)
        L.Residuals_2star_python(_ptr(parms), _ptr(img), w, _ptr(psf), _ptr(psf), psf.shape[0], h_s,
                                 float(x[6]), float(aper), _ptr(out))
        return out.copy()
    return res


def fit_2star_lsq(lib, img, psf, h_s, aper, start1, seps=(0.4, 0.9, 1.6, 2.5), ratios=(0.1, 0.3),
                  thetas=(0.0, 120.0, 240.0), d_max=3.2):
    """
    Multi-start least-squares 2-star fit (xcg, ycg, tf, theta, d, ratio, sky) with the residuals of the
    other fits, started around the 1-star solution start1 = (xcg, ycg, tf, sky). Returns the best
    dict(chi2, xcg, ycg, tf, theta, distance, ratio, sky).
    """
    res = _residual_fn(lib, img, psf, h_s, aper)
    x1, y1, tf1, sky1 = start1
    lo = np.array([-aper, -aper, 0.0, -720.0, 0.02, 0.005, -np.inf])
    hi = np.array([aper, aper, 10 * max(tf1, 1.0), 720.0, d_max, 0.5, np.inf])
    best = None
    for s in seps:
        for q in ratios:
            for t in thetas:
                x0 = np.clip([x1, y1, tf1, t, s, q, sky1], lo + 1e-6 * np.isfinite(lo), hi - 1e-6 * np.isfinite(hi))
                try:
                    r = least_squares(res, x0, bounds=(lo, hi), method="trf",
                                      x_scale=[0.1, 0.1, 0.01 * max(tf1, 1.0), 10.0, 0.1, 0.05, 1.0], max_nfev=400)
                except Exception:
                    continue
                c = float(np.sum(r.fun ** 2))
                if best is None or c < best[0]:
                    best = (c, r.x)
    c, x = best
    return dict(chi2=c, xcg=x[0], ycg=x[1], tf=x[2], theta=x[3] % 360.0, distance=x[4], ratio=x[5], sky=x[6])


def fit_star(lib, img, psf, gain, ron, h_s, aper, settings, background=None):
    """
    The 1-star (least squares, sky free) and the multi-start 2-star least-squares fits of one stamp
    centred on a star. Returns dict(chi2_1, chi2_2, dchi2, fit1, fit2, residual_1 (data - 1-star model)).
    """
    img = np.ascontiguousarray(img, dtype=np.float64)
    psf = np.ascontiguousarray(psf, dtype=np.float64)
    lib.set_globals(img, psf, settings, gain, ron)
    w = img.shape[1]
    yy, xx = np.mgrid[0:w, 0:w] - w // 2
    sky0 = np.median(img[np.hypot(xx, yy) > aper]) if background is None else background
    a = np.clip(img - sky0, 0, None) * (np.hypot(xx, yy) < aper)
    tf0 = max(a.sum(), 1.0)
    x0, y0 = (a * xx).sum() / tf0, (a * yy).sum() / tf0
    f1 = pc.fit_1star_free_sky(lib.lib, img, psf, h_s, aper, (x0, y0, tf0, sky0))
    lib.set_globals(img, psf, settings, gain, ron)
    f2 = fit_2star_lsq(lib, img, psf, h_s, aper, (f1["xcg"], f1["ycg"], f1["tf"], f1["sky"]))
    return dict(chi2_1=f1["chi2"], chi2_2=f2["chi2"], dchi2=f1["chi2"] - f2["chi2"], fit1=f1, fit2=f2,
                residual_1=f1["residual"])


def fit_field_stars(lib, R, dithers_table, stars, pos, runs=None, verbose=True):
    """
    Fit every field star in every dither with each run's PSF for that dither (the PSF at the target;
    a 60" cutout is small compared with the PSF variation over a quadrant), with the stamp, settings,
    gain and read noise of that run. Returns a long DataFrame (run, star, dither, quad, chi2_1, chi2_2,
    dchi2, tf, sky, xcg, ycg, sep_2, ratio_2) and {(run, star, d): residual_1 / tf (re-centred)}.
    """
    runs = runs or list(R)
    rows, resid = [], {}
    for run in runs:
        for k, r in stars.iterrows():
            for d, (x, y) in pos[k].items():
                if d not in R[run]:
                    continue
                dd = R[run][d]
                h = dd["h_s"]
                sci = ep.load_product(dithers_table.loc[d], "sci")
                ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
                try:
                    img = ep.cut_stamp(sci, ix, iy, h)
                except ValueError:
                    continue
                f = fit_star(lib, img, dd["psf"], dd["gain"], dd["ron"], h, dd["aper_rad"], _settings(dd))
                f1, f2 = f["fit1"], f["fit2"]
                rows.append(dict(run=run, star=k, dither=d, quad=dd["quad"], chi2_1=f["chi2_1"], chi2_2=f["chi2_2"],
                                 dchi2=f["dchi2"], tf=f1["tf"], sky=f1["sky"], xcg=f1["xcg"], ycg=f1["ycg"],
                                 sep_2=f2["distance"], ratio_2=f2["ratio"]))
                a, wt = _recentre(f["residual_1"] / f1["tf"], (h + f1["xcg"], h + f1["ycg"]), img.shape[1])
                resid[(run, k, d)] = np.where(wt > 0.5, a / np.maximum(wt, 1e-9), np.nan)
        if verbose:
            n = sum(1 for key in resid if key[0] == run)
            print(f"{run}: {n} field-star fits")
    return pd.DataFrame(rows), resid


def target_dchi2_same_method(lib, R, dithers, runs=None):
    """The target fitted with exactly the field-star procedure (fit_star), for a like-for-like comparison."""
    rows, resid = [], {}
    for run in (runs or list(R)):
        for d in dithers:
            dd = R[run][d]
            f = fit_star(lib, dd["image"], dd["psf"], dd["gain"], dd["ron"], dd["h_s"], dd["aper_rad"], _settings(dd))
            rows.append(dict(run=run, dither=d, quad=dd["quad"], chi2_1=f["chi2_1"], chi2_2=f["chi2_2"],
                             dchi2=f["dchi2"], tf=f["fit1"]["tf"], xcg=f["fit1"]["xcg"], ycg=f["fit1"]["ycg"],
                             sep_2=f["fit2"]["distance"], ratio_2=f["fit2"]["ratio"]))
            h = dd["h_s"]
            a, wt = _recentre(f["residual_1"] / f["fit1"]["tf"], (h + f["fit1"]["xcg"], h + f["fit1"]["ycg"]),
                              dd["image"].shape[1])
            resid[(run, d)] = np.where(wt > 0.5, a / np.maximum(wt, 1e-9), np.nan)
    return pd.DataFrame(rows), resid


def field_templates(fs_resid, fs_table, runs, by="quad"):
    """
    Empirical PSF-error templates from the field stars, per run and quadrant (and "all"): each star's
    flux-normalised 1-star residual is first combined over its dithers in the group (median: robust to
    a cosmic ray or a bad fit in one dither), then the median is taken over the stars. A star's neighbours are at the same place in every dither, so they do
    not average out over dithers, only over stars: the median keeps what most field stars share (the
    PSF error) and drops what only a few have (their neighbours).
    {run: {group: (template, n_stars)}}.
    """
    out = {}
    for run in runs:
        out[run] = {}
        t = fs_table[fs_table.run == run]
        groups = {"all": t}
        for g, tg in t.groupby(by):
            groups[g] = tg
        for g, tg in groups.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                per_star = [np.nanmedian(np.array([fs_resid[(run, k, d)] for d in ts["dither"]]), axis=0)
                            for k, ts in tg.groupby("star")]
                out[run][g] = (np.nanmedian(np.array(per_star), axis=0) if per_star else None, len(per_star))
    return out


def template_correction(R, tg_resid, templates, runs, dithers, by="quad", core_radius=2.5):
    """
    The target's flux-normalised 1-star residual minus the field-star template of its quadrant (or
    "all" if the quadrant has fewer than 3 field stars). If the target's residual is mostly PSF
    error, the correction removes most of it. rms inside the aperture and inside core_radius px
    (where the PSF error is largest and neighbours matter least), before and after; reduction =
    1 - after/before (negative: the template does not describe the target's residual).
    Returns a DataFrame and {(run, d): corrected map}.
    """
    rows, maps = [], {}
    for run in runs:
        for d in dithers:
            dd = R[run][d]
            g = dd[by] if by == "quad" else "all"
            tpl, n = templates[run].get(g, (None, 0))
            if tpl is None or n < 3:
                g = "all"
                tpl, n = templates[run]["all"]
            a = tg_resid[(run, d)]
            w = a.shape[0]
            yy, xx = np.mgrid[0:w, 0:w] - w // 2
            ok = np.isfinite(a) & np.isfinite(tpl)
            m, mc = aperture_mask(dd) & ok, (np.hypot(xx, yy) <= core_radius) & ok
            b = a - tpl
            maps[(run, d)] = b
            r0, r1 = np.sqrt(np.mean(a[m] ** 2)), np.sqrt(np.mean(b[m] ** 2))
            c0, c1 = np.sqrt(np.mean(a[mc] ** 2)), np.sqrt(np.mean(b[mc] ** 2))
            rows.append(dict(run=run, dither=d, quad=dd["quad"], template=g, n_stars=n, rms_before=r0,
                             rms_after=r1, reduction=1 - r1 / r0, rms_core_before=c0, rms_core_after=c1,
                             reduction_core=1 - c1 / c0))
    return pd.DataFrame(rows), maps


def plot_dchi2_null(fs_table, tg_table, runs=None, title=""):
    """Distribution of the 1-star - 2-star Δχ² of the field stars, with the target's values, per run (log scale)."""
    runs = runs or list(dict.fromkeys(fs_table["run"]))
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.2), squeeze=False, sharey=True)
    for ax, run in zip(axes[0], runs):
        f = fs_table[fs_table.run == run]["dchi2"].clip(lower=0.1)
        t = tg_table[tg_table.run == run]["dchi2"].clip(lower=0.1)
        bins = np.logspace(-1, np.log10(max(f.max(), t.max(), 10) * 1.5), 30)
        ax.hist(f, bins=bins, color="0.6", label=f"field stars ({len(f)} fits)")
        for v in t:
            ax.axvline(v, color="r", lw=0.8, alpha=0.6)
        ax.axvline(np.nan, color="r", label="target (one line per dither)")
        ax.set_xscale("log")
        ax.set_xlabel("Δχ² = χ²(1 star) − χ²(2 stars)")
        pct = 100 * np.mean([(f < v).mean() for v in t])
        ax.set_title(f"{run}: target above {pct:.0f}% of field fits (mean)", fontsize=8)
        ax.legend(fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_templates(templates, runs, tg_resid=None, corrected=None, dither=None, vlim=None):
    """Rows: runs. Columns: the field-star templates (per quadrant, all); if given, the target's residual for one dither and after correction."""
    groups = [g for g in templates[runs[0]] if g != "all"] + ["all"]
    extra = 2 if (tg_resid is not None and dither is not None) else 0
    vals = [templates[r][g][0] for r in runs for g in groups if templates[r].get(g, (None, 0))[0] is not None]
    if vlim is None:
        vlim = np.nanpercentile(np.abs(np.concatenate([v.ravel() for v in vals])), 99) * 1e3
    nc = len(groups) + extra
    fig, axes = plt.subplots(len(runs), nc, figsize=(2.4 * nc + 0.8, 2.4 * len(runs) + 0.5), squeeze=False,
                             layout="constrained")
    for i, r in enumerate(runs):
        for j, g in enumerate(groups):
            ax = axes[i, j]
            tpl, n = templates[r].get(g, (None, 0))
            if tpl is None:
                ax.set_visible(False)
                continue
            im = ax.imshow(tpl * 1e3, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax.set_title(f"{r}: field stars, {('quadrant ' + g) if g != 'all' else 'all'} ({n} stars)", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        if extra:
            for j, (lab, m) in enumerate((("target", tg_resid[(r, dither)]), ("target − template", corrected[(r, dither)]))):
                ax = axes[i, len(groups) + j]
                im = ax.imshow(m * 1e3, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
                ax.set_title(f"{r}: {lab}, dither {dither}", fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.5, label="1-star residual / flux (10⁻³ per px)")
    return fig
