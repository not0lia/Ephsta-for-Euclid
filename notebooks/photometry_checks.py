"""
photometry_checks.py

Checks added to notebook 1:

1. snr_table: signal-to-noise of the target in every dither from the rms
   maps, and the precision and accuracy to expect for the fitted fluxes.
2. aperture_mask / aperture_diagnostics / plot_aperture_check: whether the
   aperture radius (aper_rad) used by cg() and by the chi2 is appropriate.
3. fit_1star_lsq: a least-squares 1-star fit with the sky fixed to a given
   value (e.g. the 2-star fitted sky).
4. fit_1star_free_sky: the least-squares 1-star fit with the sky free
   (photocentre, total flux and sky), as for the 1-star fits of the
   simulations; the 1-star fit of notebook 1.

Noise model. The extractor's rms maps are exactly
    rms = sqrt(sci * GAIN + RDNOISE^2) / GAIN        (ADU)
(checked to 1e-4 on MOA-2011-BLG-293 and OGLE-2013-BLG-0341): the noise of
each pixel computed from the science image itself (sky + source Poisson noise
and read noise). This is the same noise model ephsta's chi2 uses
(variance = observed * gain + ron^2, in electrons).

Aperture geometry. cg() and Chi_square_sized() both use the pixels whose
centre is at a distance < aper_rad from the CENTRAL pixel of the fitted
(2*h_s+1) cutout (strict inequality), not from the target's sub-pixel
position or from the photocentre. aperture_mask reproduces that exactly.
"""

import ctypes

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import least_squares

import euclid_products as ep

DoublePtr = ctypes.POINTER(ctypes.c_double)
MAG = 2.5 / np.log(10.0)        # 1.0857: d(mag) = MAG * dF/F


def aperture_mask(width, aper_rad):
    """Pixels used by cg() and Chi_square_sized() in a width x width cutout."""
    c = width // 2
    yy, xx = np.indices((width, width))
    return (xx - c) ** 2 + (yy - c) ** 2 < float(aper_rad) ** 2


def _psf_cut(psf, half):
    """(2*half+1) central part of the PSF stamp (zero-padded if the PSF is smaller)."""
    n = psf.shape[0]
    c = n // 2
    out = np.zeros((2 * half + 1, 2 * half + 1))
    lo, hi = max(c - half, 0), min(c + half + 1, n)
    o = lo - (c - half)
    out[o:o + hi - lo, o:o + hi - lo] = psf[lo:hi, lo:hi]
    return out


# ---------------------------------------------------------------------------
# 1. S/N and expected flux precision / accuracy
# ---------------------------------------------------------------------------

def snr_table(dithers, psfs, background_estimate, bkg, aper_rad, shifts=None, alt_sky="sci_sky"):
    """
    One row per dither, measured in the fitting aperture (radius aper_rad,
    around the central pixel of the cutout, as in the fits):

    flux_ap        sum(sci - background) in the aperture (ADU)
    snr_ap         flux_ap / sqrt(sum(rms^2))                 (aperture photometry)
    psf_ee_ap      fraction of the PSF light inside the aperture (PSF assumed to integrate to 1)
    flux_tot       flux_ap / psf_ee_ap: estimated total flux of the target (ADU)
    sigma_F_psf    1 / sqrt(sum(P^2 / rms^2)): error of a PSF-fitted flux for ONE star at a known
                   position with a known sky (the best a fit can do; Cramer-Rao bound)
    snr_psf        flux_tot / sigma_F_psf
    precision_pct  100 * sigma_F_psf / flux_tot        precision_mag = 1.0857 * that / 100
    sky_diff       background - alt_sky (the other, independent sky estimate)
    bias_psf_pct   flux bias of a PSF fit if the sky were wrong by sky_diff:
                   -sky_diff * sum(P/rms^2) / sum(P^2/rms^2) / flux_tot
    bias_ap_pct    same for aperture photometry: -sky_diff * N_ap / flux_ap
    peak_frac_sat  brightest aperture pixel / SATURATE
    rms_model_ratio  median of rms / (sqrt(sci*GAIN + RDNOISE^2)/GAIN) in the aperture (1 = the
                   rms map follows the pipeline's noise model)
    """
    shifts = shifts or {}
    rows = []
    for d, row in dithers.iterrows():
        h = fits.getheader(row["sci"])
        ix, iy, _, _ = ep.cutout_centre(row, shifts.get(d, (0, 0)))
        r = int(np.ceil(aper_rad))
        sci = ep.cut_stamp(ep.load_product(row, "sci"), ix, iy, r)
        rms = ep.cut_stamp(ep.load_product(row, "rms"), ix, iy, r)
        m = aperture_mask(2 * r + 1, aper_rad)
        b = float(background_estimate[d])
        P = _psf_cut(psfs[d], r)

        flux_ap = float(np.sum((sci - b)[m]))
        var = rms[m] ** 2
        snr_ap = flux_ap / np.sqrt(var.sum())
        ee = float(P[m].sum())
        flux_tot = flux_ap / ee
        fisher = float(np.sum(P[m] ** 2 / var))
        sigma_f = 1.0 / np.sqrt(fisher)
        sky_diff = b - float(bkg.at[d, alt_sky]) if alt_sky in bkg.columns else np.nan
        bias_psf = -sky_diff * float(np.sum(P[m] / var)) / fisher
        bias_ap = -sky_diff * m.sum()
        g, ron = float(row["GAIN"]), float(row["RDNOISE"])
        model_rms = np.sqrt(np.clip(sci[m], 0, None) * g + ron ** 2) / g
        sat = h.get("SATURATE", h.get("SATLEVEL"))
        rows.append(dict(
            dither=d, quad=row["quad"], n_ap=int(m.sum()), background=b, flux_ap=flux_ap, snr_ap=snr_ap,
            psf_ee_ap=ee, flux_tot=flux_tot, sigma_F_psf=sigma_f, snr_psf=flux_tot / sigma_f,
            precision_pct=100 * sigma_f / flux_tot, precision_mag=MAG * sigma_f / flux_tot,
            sky_diff=sky_diff, bias_psf_pct=100 * bias_psf / flux_tot, bias_ap_pct=100 * bias_ap / flux_ap,
            bias_psf_mag=MAG * abs(bias_psf) / flux_tot,
            peak_frac_sat=float(np.max(sci[m]) / sat) if sat else np.nan,
            rms_model_ratio=float(np.median(rms[m] / model_rms)),
        ))
    return pd.DataFrame(rows).set_index("dither")


def report_snr(t, sat_frac=0.8, bias_tol_pct=1.0):
    """Print the S/N summary and alerts."""
    print(f"S/N (PSF fit, 1 star): median {t['snr_psf'].median():.0f}, range {t['snr_psf'].min():.0f}-"
          f"{t['snr_psf'].max():.0f}; aperture S/N median {t['snr_ap'].median():.0f}")
    print(f"Best flux precision: median {t['precision_pct'].median():.2f}% "
          f"({1000 * t['precision_mag'].median():.1f} mmag) per dither, "
          f"{t['precision_pct'].median() / np.sqrt(len(t)):.2f}% if all {len(t)} dithers are combined")
    print(f"Sky systematics (background vs independent sky, median |difference| "
          f"{t['sky_diff'].abs().median():.1f} ADU): PSF-flux bias median {t['bias_psf_pct'].abs().median():.1f}% "
          f"({1000 * t['bias_psf_mag'].median():.0f} mmag), aperture-flux bias median "
          f"{t['bias_ap_pct'].abs().median():.1f}%")
    print(f"PSF light inside the aperture: {t['psf_ee_ap'].min():.3f}-{t['psf_ee_ap'].max():.3f}")
    print(f"rms map / pipeline noise model: {t['rms_model_ratio'].min():.4f}-{t['rms_model_ratio'].max():.4f}")
    bad = t[t["peak_frac_sat"] > sat_frac]
    if len(bad):
        print(f"*** ALERT: peak pixel above {100 * sat_frac:.0f}% of saturation in dithers {list(bad.index)} ***")
    bad = t[t["bias_psf_pct"].abs() > bias_tol_pct]
    if len(bad):
        print(f"*** ALERT: the two sky estimates differ enough to bias the PSF flux by more than {bias_tol_pct}% "
              f"in dithers {list(bad.index)}: the sky must be fitted (2-star fit) or measured better ***")


# ---------------------------------------------------------------------------
# 2. Aperture radius check
# ---------------------------------------------------------------------------

def growth_curve(img, centre, radii):
    """Sum of img over pixels with centre distance < r from centre (x, y), for each r."""
    yy, xx = np.indices(img.shape)
    dist = np.hypot(xx - centre[0], yy - centre[1])
    return np.array([img[dist < r].sum() for r in radii])


def find_neighbours(stamp, rms, sky, centre, exclude_xy, nsigma=5.0, exclude_rad=1.5, max_rad=None):
    """
    Local maxima (3x3) of stamp - sky above nsigma * rms (pass the data minus
    the fitted model + sky to look for sources the model does not include), excluding those within
    exclude_rad px of any position in exclude_xy (the fitted stars). Returns a
    DataFrame with x, y, distance from centre and peak S/N.
    """
    s = stamp - sky
    rows = []
    for j in range(1, s.shape[0] - 1):
        for i in range(1, s.shape[1] - 1):
            v = s[j, i]
            if v < nsigma * rms[j, i] or v < s[j - 1:j + 2, i - 1:i + 2].max():
                continue
            if any(np.hypot(i - x, j - y) < exclude_rad for x, y in exclude_xy):
                continue
            dist = float(np.hypot(i - centre[0], j - centre[1]))
            if max_rad is None or dist <= max_rad:
                rows.append(dict(x=i, y=j, distance=dist, peak_snr=float(v / rms[j, i]), peak_adu=float(v)))
    return pd.DataFrame(rows, columns=["x", "y", "distance", "peak_snr", "peak_adu"]).sort_values("distance")


def model_on_stamp(shape, psf, sky, stars_stamp):
    """sky + sum of flux * PSF shifted to (x, y), on a stamp of the given shape (cubic-spline shift)."""
    from scipy.ndimage import shift as nd_shift
    n = psf.shape[0]
    model = np.full(shape, float(sky))
    for x, y, f in stars_stamp:
        ix, iy = int(np.floor(x)), int(np.floor(y))
        p = nd_shift(psf, (y - iy, x - ix), order=3, mode="constant")
        y0, x0 = iy - n // 2, ix - n // 2
        ys, xs = slice(max(y0, 0), min(y0 + n, shape[0])), slice(max(x0, 0), min(x0 + n, shape[1]))
        model[ys, xs] += f * p[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return model


def aperture_diagnostics(stamp, rms_stamp, h_s, aper_rad, psf, sky, tf, star_xyf_sub, model_sub=None,
                         nsigma=5.0):
    """
    stamp, rms_stamp : the (2*stamp_half+1) science and rms stamps (target pixel at the centre)
    h_s, aper_rad    : fitted half-size and aperture radius
    psf              : PSF stamp
    sky, tf          : fitted sky and total flux (2-star fit)
    star_xyf_sub     : fitted stars (x, y, flux) in the (2*h_s+1) cutout's pixel frame
    model_sub        : 2-star model on the (2*h_s+1) cutout (for the residual inside the aperture)

    Returns a dict of numbers and the curves for plot_aperture_check.
    """
    c = stamp.shape[0] // 2
    off = c - h_s                                   # sub-cutout -> stamp pixel offset
    stars = [(x + off, y + off) for x, y, _ in star_xyf_sub]
    model_stamp = model_on_stamp(stamp.shape, psf, sky, [(x + off, y + off, f) for x, y, f in star_xyf_sub])
    radii = np.arange(0.5, c + 0.01, 0.5)
    data_gc = growth_curve(stamp - sky, (c, c), radii)
    pc = psf.shape[0] // 2
    psf_gc = growth_curve(psf, (pc, pc), radii)      # PSF light within r (PSF integrates to ~1)
    excess = data_gc - tf * psf_gc                    # light not accounted for by the fitted flux
    m_ap = aperture_mask(2 * h_s + 1, aper_rad)
    sub = stamp[off:off + 2 * h_s + 1, off:off + 2 * h_s + 1]

    out = dict(radii=radii, data_gc=data_gc, psf_gc=psf_gc, excess=excess, stars_stamp=stars, c=c, off=off)
    out["psf_ee_at_aper"] = float(np.interp(aper_rad, radii, psf_gc))
    out["n_ap"] = int(m_ap.sum())
    out["sky_in_aperture"] = float(sky * m_ap.sum())
    out["cg_tf_raw"] = float(sub[m_ap].sum())             # what cg() returns (includes the sky)
    out["cg_tf_sky_subtracted"] = float((sub - sky)[m_ap].sum())
    out["excess_at_aper_pct"] = float(100 * np.interp(aper_rad, radii, excess) / tf)
    if model_sub is not None:
        res = sub - model_sub
        out["residual_in_aperture_pct"] = float(100 * res[m_ap].sum() / tf)
        out["residual_outside_aperture_pct"] = float(100 * res[~m_ap].sum() / tf)
    # other sources: peaks of (data - fitted stars), so the target's own PSF structure is not mistaken
    # for neighbours
    out["model_stamp"] = model_stamp
    out["neighbours"] = find_neighbours(stamp - model_stamp + sky, rms_stamp, sky, (c, c), stars, nsigma=nsigma)
    near = out["neighbours"][out["neighbours"]["distance"] < aper_rad + 2.0]
    out["neighbours_near_aperture"] = near
    return out


def report_aperture(diag, aper_rad, h_s, ee_min=0.80, excess_tol_pct=3.0):
    print(f"Aperture: radius {aper_rad} px around the cutout's central pixel, {diag['n_ap']} pixels "
          f"(cutout {2 * h_s + 1} x {2 * h_s + 1} = {(2 * h_s + 1) ** 2} pixels)")
    print(f"PSF light inside the aperture: {100 * diag['psf_ee_at_aper']:.1f}%")
    print(f"cg() total flux {diag['cg_tf_raw']:.1f} ADU includes the sky: {diag['sky_in_aperture']:.1f} ADU "
          f"({diag['n_ap']} px x fitted sky); without it {diag['cg_tf_sky_subtracted']:.1f} ADU")
    print(f"Light inside the aperture not explained by the fitted flux x PSF: {diag['excess_at_aper_pct']:+.1f}% "
          f"of the fitted total flux")
    if "residual_in_aperture_pct" in diag:
        print(f"2-star residual summed inside / outside the aperture: {diag['residual_in_aperture_pct']:+.2f}% / "
              f"{diag['residual_outside_aperture_pct']:+.2f}% of the fitted flux")
    nb = diag["neighbours"]
    if len(nb):
        print(f"\nOther sources (peaks > 5 rms in data minus the 2-star model), nearest first:")
        print(nb.head(8).round(2).to_string(index=False))
    else:
        print("\nNo other source above 5 rms in the stamp.")
    alerts = []
    if aper_rad > h_s + 0.5:
        alerts.append(f"aper_rad {aper_rad} is larger than h_s = {h_s}: the aperture is clipped by the cutout "
                      f"(Chi_square_sized clips it to {(2 * h_s + 1) / 2:.1f} px)")
    if diag["psf_ee_at_aper"] < ee_min:
        alerts.append(f"only {100 * diag['psf_ee_at_aper']:.0f}% of the PSF light is inside the aperture "
                      f"(< {100 * ee_min:.0f}%): aper_rad is too small")
    if len(diag["neighbours_near_aperture"]):
        alerts.append(f"{len(diag['neighbours_near_aperture'])} other source(s) within aper_rad + 2 px: their light "
                      f"enters the aperture; consider a smaller aper_rad or including them in the model")
    if abs(diag["excess_at_aper_pct"]) > excess_tol_pct:
        alerts.append(f"{diag['excess_at_aper_pct']:+.1f}% of the fitted flux in the aperture is not explained by "
                      f"the fitted stars (neighbours, PSF mismatch or sky error)")
    for a in alerts:
        print(f"*** ALERT: {a} ***")
    if not alerts:
        print("Aperture radius looks appropriate.")
    return alerts


def plot_aperture_check(stamp, cg_table, diag, aper_rad, h_s, tf, title=""):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    c, off = diag["c"], diag["off"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    lo = np.percentile(stamp, 5)
    ax.imshow(np.log10(np.clip(stamp - lo, 1, None)), origin="lower", cmap="magma")
    ax.add_patch(Rectangle((off - 0.5, off - 0.5), 2 * h_s + 1, 2 * h_s + 1, fill=False, ec="cyan", lw=1.5,
                           label=f"fitted cutout (h_s={h_s})"))
    ax.add_patch(Circle((c, c), aper_rad, fill=False, ec="lime", lw=1.5, label=f"aperture (r={aper_rad})"))
    ax.plot(c, c, "+", color="white", ms=12, mew=1.5)
    for x, y in diag["stars_stamp"]:
        ax.plot(x, y, "x", color="cyan", ms=8, mew=1.5)
    nb = diag["neighbours"]
    if len(nb):
        ax.plot(nb["x"], nb["y"], "o", ms=12, mfc="none", mec="red", label="other sources (>5 rms after\nremoving the fitted stars)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"{title} stamp (log), centre +, fitted stars x")

    ax = axes[1]
    ax.imshow(cg_table, origin="lower", cmap="viridis")
    ax.add_patch(Circle((h_s, h_s), aper_rad, fill=False, ec="red", lw=1.2))
    ax.plot(h_s, h_s, "+", color="white", ms=12, mew=1.5)
    ax.set_title("cg_table.fits: pixels set to 0 are the ones\ncg() and the chi2 use (red: aper_rad)")

    ax = axes[2]
    r = diag["radii"]
    ax.plot(r, diag["data_gc"] / tf, "o-", ms=3, label="data − sky (fitted)")
    ax.plot(r, diag["psf_gc"], "-", label="PSF (fitted flux = 1)")
    ax.plot(r, diag["excess"] / tf, "--", color="r", label="excess: not from the fitted stars")
    ax.axvline(aper_rad, color="lime", label="aper_rad")
    ax.axvline(h_s + 0.5, color="cyan", ls=":", label="cutout edge (h_s + 0.5)")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("radius from the cutout centre (px)")
    ax.set_ylabel("enclosed flux / fitted total flux")
    ax.set_title("growth curves")
    ax.legend(fontsize=7)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. 1-star least-squares fit with a fixed sky
# ---------------------------------------------------------------------------

def fit_1star_lsq(ephsta, image, psf, h_s, aper_rad, sky, x0):
    """
    1-star least-squares fit of (xcg, ycg, tf) with the sky FIXED, same
    residuals and aperture as the 2-star fit (Residuals_2star_python with
    flux ratio 0, gain/ron from the library globals, penalty-free).
    x0 = (xcg, ycg, tf). Returns dict(chi2, xcg, ycg, tf, model, residual).
    """
    ephsta.Residuals_2star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                              DoublePtr]
    ephsta.Residuals_2star_python.restype = None
    img = np.ascontiguousarray(image, dtype=np.float64)
    p = np.ascontiguousarray(psf, dtype=np.float64)
    w = img.shape[1]
    out = np.zeros(w * w)

    def res(x):
        parms = np.array([x[0], x[1], x[2], 0.0, 0.0, 0.0])
        ephsta.Residuals_2star_python(parms.ctypes.data_as(DoublePtr), img.ctypes.data_as(DoublePtr), w,
                                      p.ctypes.data_as(DoublePtr), p.ctypes.data_as(DoublePtr), p.shape[0], h_s,
                                      float(sky), float(aper_rad), out.ctypes.data_as(DoublePtr))
        return out.copy()

    x0 = np.array(x0, float)
    r = least_squares(res, x0, x_scale=np.array([0.1, 0.1, max(abs(x0[2]), 1.0) * 0.01]), method="trf")
    xcg, ycg, tf = r.x
    # model on the cutout: sky + tf * PSF shifted to (xcg, ycg), via the residuals (obs - model) * w
    ephsta.Param_equations.argtypes = [ctypes.c_double] * 6 + [DoublePtr]
    ephsta.Im_reconstruction_psf.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
    star_par = np.zeros(7)
    ephsta.Param_equations(xcg, ycg, tf, 0.0, 0.0, 0.0, star_par.ctypes.data_as(DoublePtr))
    star_par[6] = sky
    model = np.zeros_like(img)
    ephsta.Im_reconstruction_psf(star_par.ctypes.data_as(DoublePtr), model.ctypes.data_as(DoublePtr), 0)
    return dict(chi2=float(np.sum(r.fun ** 2)), xcg=float(xcg), ycg=float(ycg), tf=float(tf), model=model,
                residual=img - model, success=bool(r.success))


# ---------------------------------------------------------------------------
# 4. 1-star least-squares fit with the sky free
# ---------------------------------------------------------------------------

def fit_1star_free_sky(ephsta, image, psf, h_s, aper_rad, x0, xy_window=None):
    """
    1-star least-squares (TRF) fit of (xcg, ycg, tf, sky): photocentre, total
    flux and sky are all free, as in the 1-star fits of the simulations. Same
    residuals, noise model (variance from the observed image) and aperture as
    the 2- and 3-star fits (Residuals_2star_python with flux ratio 0,
    gain/ron from the library globals), so its chi2 is directly comparable
    with theirs. Penalty-free.

    x0 = (xcg, ycg, tf, sky), e.g. the cg() photocentre and aperture flux of
    the sky-subtracted cutout and the background estimate.
    xy_window : the photocentre is kept within +-xy_window px of the cutout
        centre (default: aper_rad).
    Returns dict(chi2, xcg, ycg, tf, sky, model, residual, success, nfev,
    at_bound): model is the full (2*h_s+1) model including the sky.

    Note: Residuals_2star_python sets the library globals psf, psf2, psf_wh,
    h_s and sub_width_global to this call's values.
    """
    ephsta.Residuals_2star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                              DoublePtr]
    ephsta.Residuals_2star_python.restype = None
    img = np.ascontiguousarray(image, dtype=np.float64)
    p = np.ascontiguousarray(psf, dtype=np.float64)
    w = img.shape[1]
    out = np.zeros(w * w)

    def res(x):
        parms = np.array([x[0], x[1], x[2], 0.0, 0.0, 0.0])
        ephsta.Residuals_2star_python(parms.ctypes.data_as(DoublePtr), img.ctypes.data_as(DoublePtr), w,
                                      p.ctypes.data_as(DoublePtr), p.ctypes.data_as(DoublePtr), p.shape[0], h_s,
                                      float(x[3]), float(aper_rad), out.ctypes.data_as(DoublePtr))
        return out.copy()

    win = float(aper_rad if xy_window is None else xy_window)
    x0 = np.array(x0, float)
    tf_hi = max(10.0 * abs(x0[2]), 10.0 * np.abs(img - np.median(img)).sum(), 1.0)
    lower = np.array([-win, -win, 0.0, -np.inf])
    upper = np.array([win, win, tf_hi, np.inf])
    # least_squares needs the start strictly inside the bounds
    x0[0] = np.clip(x0[0], -0.999 * win, 0.999 * win)
    x0[1] = np.clip(x0[1], -0.999 * win, 0.999 * win)
    x0[2] = np.clip(x0[2], 1.0, 0.999 * tf_hi)
    r = least_squares(res, x0, bounds=(lower, upper), method="trf",
                      x_scale=np.array([0.1, 0.1, max(abs(x0[2]), 1.0) * 0.01, 1.0]))
    xcg, ycg, tf, sky = r.x
    res(r.x)                              # leave the globals set for this solution
    ephsta.Param_equations.argtypes = [ctypes.c_double] * 6 + [DoublePtr]
    ephsta.Param_equations.restype = None
    ephsta.Im_reconstruction_psf.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
    ephsta.Im_reconstruction_psf.restype = None
    star_par = np.zeros(7)
    ephsta.Param_equations(xcg, ycg, tf, 0.0, 0.0, 0.0, star_par.ctypes.data_as(DoublePtr))
    star_par[6] = sky
    model = np.zeros_like(img)
    ephsta.Im_reconstruction_psf(star_par.ctypes.data_as(DoublePtr), model.ctypes.data_as(DoublePtr), 0)
    names = ("xcg", "ycg", "tf", "sky")
    at_bound = [n for n, v, lo, hi in zip(names, r.x, lower, upper)
                if np.isfinite(lo) and (abs(v - lo) < 1e-6 * max(hi - lo, 1.0) or abs(v - hi) < 1e-6 * max(hi - lo, 1.0))]
    return dict(chi2=float(np.sum(r.fun ** 2)), xcg=float(xcg), ycg=float(ycg), tf=float(tf), sky=float(sky),
                model=model, residual=img - model, success=bool(r.success), nfev=int(r.nfev), at_bound=at_bound)
