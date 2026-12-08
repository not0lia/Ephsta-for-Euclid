"""
euclid_products.py

Reading and preparing the Euclid extractor products of one microlensing
target for the EPHSTA fits.

For each dither the extractor gives, in the target's directory:
    cutout_<...>_<dither>_sci.fits   science cutout (ADU)
    cutout_<...>_<dither>_bkg.fits   background map
    cutout_<...>_<dither>_rms.fits   noise (rms) map
    cutout_<...>_<dither>_flg.fits   flag map
    PSFs.pkl                         pandas DataFrame, one row per dither,
                                     keyed by the science file name

The dither number is the 3-digit exposure number in the file name (e.g. 128
in "..._quadH_128_sci.fits"). Results for each dither go to
    <target_dir>/<analysis_subdir>/dither<number>/

The target position in each cutout (0-based pixel coordinates) comes from
the X_CENTER / Y_CENTER / XSHIFT / YSHIFT header keywords. It is NOT always
the cutout centre: when the cutout touches the detector edge the extractor
shifts it (XSHIFT / YSHIFT are then non-zero). Two header conventions exist
(see _target_position); both are handled. All the stamps used in the
analysis are centred on the target, not on the cutout centre.

As a cross-check the position is also computed from ORIG_RA / ORIG_DEC with
the cutout's WCS (only meaningful for the older, cutout-frame convention).
If X_CENTER / Y_CENTER are missing the WCS position is used instead.
"""

import glob
import os
import pickle
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS


# ---------------------------------------------------------------------------
# Finding the dithers
# ---------------------------------------------------------------------------

_DITHER_RE = re.compile(r"_ccd(?P<ccd>[\d-]+)_quad(?P<quad>[A-Z])_(?P<dither>\d+)_sci\.fits$")

PRODUCTS = ("sci", "bkg", "rms", "flg")

HEADER_KEYS = ("CCDID", "QUADID", "GAIN", "RDNOISE", "EXPTIME", "BUNIT",
               "MJD-OBS", "DATE-OBS", "X_CENTER", "Y_CENTER", "XSHIFT", "YSHIFT",
               "SATURATE", "MAGZEROP", "ORIGFILE")


POSITION_TOL = 0.5     # px


def _target_position(h, sci_path, shape):
    """
    Target position (x, y) in the cutout, 0-based, and where it came from.

    Two extractor header conventions exist:
    - "cutout": X_CENTER / Y_CENTER are the target position in the cutout
      itself (older products, e.g. MOA-2011-BLG-293);
    - "quadrant": X_CENTER / Y_CENTER are the cutout centre in the original
      quadrant frame (comment "X center of the cutout"), and XSHIFT / YSHIFT
      the shift applied to keep the cutout inside the detector. The target is
      then at ((nx-1)/2 - XSHIFT, (ny-1)/2 - YSHIFT) in the cutout. This was
      verified on OGLE-2013-BLG-0341 with stars common to all 16 dithers
      (scatter 0.07 px, including cutouts shifted by 153 px).
    In the "cutout" convention X_CENTER / Y_CENTER also equal (n-1)/2 - SHIFT
    to within a pixel (they carry the exact sub-pixel position), so the
    convention is recognised that way: within 1 px of (n-1)/2 - SHIFT ->
    "cutout", otherwise -> "quadrant".

    Cross-check: the WCS position of ORIG_RA / ORIG_DEC. In the "quadrant"
    products the cutout WCS does NOT include XSHIFT / YSHIFT (it puts the
    target at the cutout centre even for a 153 px shift), so there the check
    is reported but never used. Only the WCS rotation and pixel scale are used
    elsewhere in the analysis, and those are unaffected.
    """
    ny, nx = shape
    x_hdr, y_hdr = h.get("X_CENTER"), h.get("Y_CENTER")
    x_wcs = y_wcs = None
    if h.get("ORIG_RA") is not None and h.get("ORIG_DEC") is not None:
        try:
            x_wcs, y_wcs = (float(v) for v in WCS(h).world_to_pixel_values(h["ORIG_RA"], h["ORIG_DEC"]))
        except Exception:
            pass
    name = os.path.basename(sci_path)
    if x_hdr is None or y_hdr is None:
        if x_wcs is None:
            raise ValueError(f"{name}: no X_CENTER/Y_CENTER and no ORIG_RA/ORIG_DEC: cannot locate the target")
        print(f"WARNING: {name} has no X_CENTER/Y_CENTER; target position taken from ORIG_RA/ORIG_DEC + WCS")
        return x_wcs, y_wcs, "WCS", np.nan
    x_hdr, y_hdr = float(x_hdr), float(y_hdr)
    xs, ys = float(h.get("XSHIFT", 0.0)), float(h.get("YSHIFT", 0.0))
    x_sh, y_sh = (nx - 1) / 2.0 - xs, (ny - 1) / 2.0 - ys
    inside = abs(x_hdr - x_sh) < 1.0 and abs(y_hdr - y_sh) < 1.0
    if inside:
        x, y, source = x_hdr, y_hdr, "header (cutout frame)"
    else:
        x, y, source = x_sh, y_sh, "header (quadrant frame: centre - shift)"
        if not (0 <= x < nx and 0 <= y < ny):
            raise ValueError(f"{name}: target position ({x:.1f}, {y:.1f}) from XSHIFT/YSHIFT is outside the cutout")
    diff = np.hypot(x - x_wcs, y - y_wcs) if x_wcs is not None else np.nan
    if inside and np.isfinite(diff) and diff > POSITION_TOL:
        print(f"WARNING: {name}: X_CENTER/Y_CENTER ({x:.2f}, {y:.2f}) and the WCS position of "
              f"ORIG_RA/ORIG_DEC ({x_wcs:.2f}, {y_wcs:.2f}) differ by {diff:.2f} px; using X_CENTER/Y_CENTER")
    return x, y, source, diff


def find_dithers(target_dir):
    """
    List every dither of a target, with its product files and the header
    values the analysis needs.

    Returns
    -------
    pandas.DataFrame, one row per dither (sorted by dither number), indexed by
    the dither number (int). Columns: dither, ccd, quad, sci, bkg, rms, flg
    (full paths, None if missing), plus the header keys in HEADER_KEYS.
    """
    if not os.path.isdir(target_dir):
        hint = " (note the leading/trailing space)" if target_dir != target_dir.strip() else ""
        raise NotADirectoryError(f"target_dir {target_dir!r} is not a directory{hint}")
    sci_files = sorted(glob.glob(os.path.join(target_dir, "*_sci.fits")))
    if not sci_files:
        raise FileNotFoundError(f"no *_sci.fits file found in {target_dir}")

    rows = []
    for sci in sci_files:
        m = _DITHER_RE.search(os.path.basename(sci))
        if m is None:
            print(f"WARNING: could not read the dither number from {os.path.basename(sci)}, skipped")
            continue
        row = {"dither": int(m.group("dither")), "ccd": m.group("ccd"), "quad": m.group("quad")}
        for p in PRODUCTS:
            path = sci[: -len("sci.fits")] + f"{p}.fits"
            row[p] = path if os.path.exists(path) else None
        h = fits.getheader(sci)
        for k in HEADER_KEYS:
            row[k] = h.get(k)
        ny, nx = h.get("NAXIS2"), h.get("NAXIS1")
        row["X_CENTER"], row["Y_CENTER"], row["pos_source"], row["pos_check_px"] = _target_position(h, sci, (ny, nx))
        row["offset_from_centre_x"] = row["X_CENTER"] - (nx - 1) / 2.0
        row["offset_from_centre_y"] = row["Y_CENTER"] - (ny - 1) / 2.0
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("dither").set_index("dither", drop=False)
    if df.index.duplicated().any():
        raise ValueError(f"duplicate dither numbers: {sorted(df.index[df.index.duplicated()])}")

    missing = [(d, p) for d in df.index for p in PRODUCTS if df.at[d, p] is None]
    for d, p in missing:
        print(f"WARNING: dither {d} has no {p} file")
    return df


def check_target_positions(dithers, search_radius=20, box=2, tol_px=0.3, verbose=True):
    """
    Image-based check of the target positions, independent of the header
    convention and of the cutout WCS: the brightest star within
    search_radius px of the target (excluding the central 3 px) is found in
    the first dither, then centroided in every dither at the same sky offset
    from the target (pixel offset through each dither's CD matrix). If the
    target positions are right, its measured offset from the target is the
    same in every dither, to within the centroiding error. Returns a
    DataFrame with each dither's deviation (px) from the median offset.
    """
    def centroid(img, x, y):
        ix, iy = int(round(x)), int(round(y))
        for _ in range(3):      # walk to the local peak
            c = img[iy - box:iy + box + 1, ix - box:ix + box + 1]
            j, i = np.unravel_index(np.nanargmax(c), c.shape)
            ix, iy = ix + i - box, iy + j - box
        c = img[iy - box:iy + box + 1, ix - box:ix + box + 1]
        c = np.clip(c - np.nanmedian(img), 0, None)
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        return ix + (c * xx).sum() / c.sum(), iy + (c * yy).sum() / c.sum()

    rows, ref = [], None
    for d, row in dithers.iterrows():
        h = fits.getheader(row["sci"])
        img = np.nan_to_num(fits.getdata(row["sci"]).astype(float), nan=np.nanmedian(fits.getdata(row["sci"])))
        cd = WCS(h).pixel_scale_matrix * 3600.0
        xt, yt = float(row["X_CENTER"]), float(row["Y_CENTER"])
        if ref is None:
            ny, nx = img.shape
            yy, xx = np.mgrid[0:ny, 0:nx]
            r = np.hypot(xx - xt, yy - yt)
            m = np.where((r <= search_radius) & (r > 3), img, -np.inf)
            jy, jx = np.unravel_index(np.argmax(m), m.shape)
            cx, cy = centroid(img, jx, jy)
            ref = cd @ np.array([cx - xt, cy - yt])      # sky offset of the reference star, arcsec
        dx, dy = np.linalg.solve(cd, ref)
        cx, cy = centroid(img, xt + dx, yt + dy)
        rows.append(dict(dither=d, star_dx=cx - xt, star_dy=cy - yt, **dict(zip(("star_dE", "star_dN"),
                                                                                  cd @ np.array([cx - xt, cy - yt])))))
    t = pd.DataFrame(rows).set_index("dither")
    scale = np.sqrt(abs(np.linalg.det(cd)))
    t["deviation_px"] = np.hypot(t["star_dE"] - t["star_dE"].median(), t["star_dN"] - t["star_dN"].median()) / scale
    if verbose:
        print(f"Reference star at ({t['star_dx'].median():.2f}, {t['star_dy'].median():.2f}) px from the target; "
              f"its offset varies by {t['deviation_px'].std():.3f} px rms between dithers (max {t['deviation_px'].max():.3f} px).")
        bad = t[t["deviation_px"] > tol_px]
        if len(bad):
            print(f"*** ALERT: target position off by more than {tol_px} px in dithers {list(bad.index)}: "
                  f"check X_CENTER/XSHIFT for these frames ***")
    return t


# ---------------------------------------------------------------------------
# PSFs
# ---------------------------------------------------------------------------

class _PandasNumpyUnpickler(pickle.Unpickler):
    """
    Unpickler that only rebuilds pandas / numpy objects. Loading a pickle can
    run arbitrary code, so anything else in the file is refused instead of
    executed.
    """

    def find_class(self, module, name):
        if module.split(".")[0] in ("pandas", "numpy") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"PSF file contains {module}.{name}, refusing to load it")


def load_psf_table(pkl_path):
    """Read the extractor's PSFs.pkl (a pandas DataFrame) safely."""
    with open(pkl_path, "rb") as f:
        table = _PandasNumpyUnpickler(f).load()
    if not isinstance(table, pd.DataFrame) or "filename" not in table.columns:
        raise ValueError(f"{pkl_path} is not the expected PSF table (DataFrame with a 'filename' column)")
    return table


def psf_columns(psf_table):
    """Names of the columns holding PSF arrays (e.g. 'psf ra/dec')."""
    return [c for c in psf_table.columns
            if c.startswith("psf") and isinstance(psf_table[c].iloc[0], np.ndarray)]


def match_psfs(dithers, psf_table, column="psf ra/dec", normalize=False):
    """
    Match each dither with its PSF, by science file name.

    Parameters
    ----------
    dithers : DataFrame from find_dithers
    psf_table : DataFrame from load_psf_table
    column : which PSF version to use (see psf_columns)
    normalize : if True, rescale each PSF to sum to 1. The extractor's PSFs
        sum to ~0.95-0.97 (21x21 stamps), so with normalize=False the fitted
        total flux is the flux inside the PSF stamp.

    Returns
    -------
    dict {dither: 2D float64 array}
    """
    if column not in psf_table.columns:
        raise KeyError(f"PSF column '{column}' not in the table; available: {psf_columns(psf_table)}")
    by_name = {os.path.basename(f): i for i, f in enumerate(psf_table["filename"])}

    psfs, missing = {}, []
    for d, row in dithers.iterrows():
        i = by_name.get(os.path.basename(row["sci"]))
        if i is None:
            missing.append(d)
            continue
        psf = np.array(psf_table[column].iloc[i], dtype=np.float64)
        if psf.ndim != 2 or psf.shape[0] != psf.shape[1]:
            raise ValueError(f"dither {d}: PSF has shape {psf.shape}, expected a square 2D array")
        if normalize:
            psf = psf / psf.sum()
        psfs[d] = np.ascontiguousarray(psf)
    if missing:
        print(f"WARNING: no PSF found in the table for dithers {missing}")
    return psfs


# ---------------------------------------------------------------------------
# Directories and stamps
# ---------------------------------------------------------------------------

def dither_name(d):
    return f"dither{d}"


def make_dither_dirs(target_dir, dithers, analysis_subdir="analysis"):
    """Create <target_dir>/<analysis_subdir>/dither<d>/ for every dither."""
    dirs = {}
    for d in dithers.index:
        path = os.path.join(target_dir, analysis_subdir, dither_name(d))
        os.makedirs(path, exist_ok=True)
        dirs[d] = path
    return dirs


def target_pixel(row):
    """
    Nearest pixel (ix, iy) to the target in a cutout, and the target's
    sub-pixel offset (dx, dy) from that pixel's centre (each in [-0.5, 0.5]).
    """
    xc, yc = float(row["X_CENTER"]), float(row["Y_CENTER"])
    ix, iy = int(np.floor(xc + 0.5)), int(np.floor(yc + 0.5))
    return ix, iy, xc - ix, yc - iy


def resolve_shift(row, shift, frame="pixel"):
    """
    Turn a requested cutout shift into whole pixels for this dither.

    frame = "pixel": shift = (dx, dy) in image pixels, as the notebook plots
                     show them (origin='lower': +dx = right, +dy = up).
    frame = "sky":   shift = (east, north) in pixels on the sky; converted to
                     image pixels with this cutout's WCS and rounded, so the
                     same request moves every dither the same way on the sky
                     whatever its orientation.
    Returns (dx, dy) as ints.
    """
    a, b = float(shift[0]), float(shift[1])
    if frame == "pixel":
        return int(round(a)), int(round(b))
    if frame != "sky":
        raise ValueError(f"cutout shift frame must be 'pixel' or 'sky', not {frame!r}")
    m = WCS(fits.getheader(row["sci"])).pixel_scale_matrix * 3600.0    # [dE, dN] = m @ [dx, dy], arcsec
    scale = np.sqrt(abs(np.linalg.det(m)))
    dx, dy = np.linalg.solve(m, np.array([a, b]) * scale)
    return int(round(dx)), int(round(dy))


def shift_on_sky(row, dx, dy):
    """(east, north) in arcsec and a compass description of an image shift (dx, dy) px."""
    if dx == 0 and dy == 0:
        return 0.0, 0.0, "none"
    m = WCS(fits.getheader(row["sci"])).pixel_scale_matrix * 3600.0
    de, dn = m @ np.array([dx, dy], dtype=float)
    pa = np.degrees(np.arctan2(de, dn)) % 360.0
    compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((pa + 22.5) % 360) // 45)]
    return de, dn, f"{np.hypot(de, dn):.3f}\" towards {compass} (PA {pa:.0f} deg)"


def cutout_centre(row, shift_px=(0, 0)):
    """
    Central pixel (ix, iy) of the analysis cutouts: the pixel nearest the
    target, moved by shift_px = (dx, dy) whole pixels. Also returns the
    target's offset (tx, ty) from that central pixel, which is what the
    plots and the sky conversions use.
    """
    ix, iy, _, _ = target_pixel(row)
    ix, iy = ix + int(shift_px[0]), iy + int(shift_px[1])
    return ix, iy, float(row["X_CENTER"]) - ix, float(row["Y_CENTER"]) - iy


def cut_stamp(image, ix, iy, half):
    """(2*half+1) square cut out of `image`, centred on pixel (ix, iy)."""
    ny, nx = image.shape
    if ix - half < 0 or iy - half < 0 or ix + half >= nx or iy + half >= ny:
        raise ValueError(f"a {2*half+1} px stamp around ({ix}, {iy}) falls outside the {nx} x {ny} cutout")
    return np.ascontiguousarray(image[iy - half: iy + half + 1, ix - half: ix + half + 1], dtype=np.float64)


def load_product(row, product):
    path = row[product]
    if path is None:
        raise FileNotFoundError(f"dither {row['dither']} has no {product} file")
    return fits.getdata(path).astype(np.float64)


# ---------------------------------------------------------------------------
# Background study
# ---------------------------------------------------------------------------

def background_table(dithers, box_half=50, sky_annulus=(15.0, 40.0)):
    """
    Background estimates for every dither.

    Columns
    -------
    bkg_local_mean / bkg_local_std : mean / std of the background map in a
        (2*box_half+1) box centred on the target. This is the estimate passed
        to the fits.
    bkg_full_mean : mean of the whole background map.
    sci_sky : sigma-clipped median of the SCIENCE image in an annulus
        (sky_annulus, in px) around the target. An independent cross-check of
        the background map; in a crowded field it is biased slightly high by
        faint stars.
    """
    rows = []
    for d, row in dithers.iterrows():
        bkg = load_product(row, "bkg")
        sci = load_product(row, "sci")
        ix, iy, _, _ = target_pixel(row)
        ny, nx = bkg.shape
        y0, y1 = max(iy - box_half, 0), min(iy + box_half + 1, ny)
        x0, x1 = max(ix - box_half, 0), min(ix + box_half + 1, nx)
        local = bkg[y0:y1, x0:x1]

        yy, xx = np.indices(sci.shape)
        r = np.hypot(xx - float(row["X_CENTER"]), yy - float(row["Y_CENTER"]))
        ann = sci[(r >= sky_annulus[0]) & (r < sky_annulus[1])]
        _, sci_sky, sci_sky_std = sigma_clipped_stats(ann, sigma=2.5, maxiters=10)

        rows.append({"dither": d, "quad": row["quad"],
                     "bkg_local_mean": local.mean(), "bkg_local_std": local.std(),
                     "bkg_full_mean": bkg.mean(),
                     "sci_sky": sci_sky, "sci_sky_std": sci_sky_std})
    return pd.DataFrame(rows).set_index("dither", drop=False)


def check_background_consistency(bkg_table, column="bkg_local_mean", rel_tol=0.05):
    """
    Flag dithers whose background differs from the median of all dithers by
    more than rel_tol (fraction, default 5%). Prints an alert for each one.

    Returns the table with two extra columns: '<column>_dev' (fractional
    deviation from the median) and 'bkg_alert' (bool).
    """
    t = bkg_table.copy()
    dev, alert, _ = consistency(t[column], "rel", rel_tol, label=f"Background ({column})", quads=t["quad"])
    t[f"{column}_dev"] = dev
    t["bkg_alert"] = alert
    return t


# ---------------------------------------------------------------------------
# Consistency of any per-dither quantity
# ---------------------------------------------------------------------------

def circular_median(deg):
    """Median of angles (deg), robust to the 360-degree wrap."""
    a = np.asarray(deg, dtype=float)
    ref = np.degrees(np.arctan2(np.sin(np.radians(a)).mean(), np.cos(np.radians(a)).mean()))
    return ref + np.median(wrap180(a - ref))


def wrap180(deg):
    return (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0


def consistency(values, kind, tol, label=None, quads=None, verbose=True):
    """
    Compare one quantity across dithers with the median of all dithers.

    kind : 'rel'   deviation as a fraction of the median, alert if |dev| > tol
           'abs'   deviation in the quantity's own units, alert if |dev| > tol
           'angle' deviation in degrees, wrapped to [-180, 180], alert if |dev| > tol
           'sign'  alert if the sign differs from the sign of the median (tol unused),
                   e.g. for a ΔBIC whose sign says which model is preferred

    Returns (deviation Series, alert Series, median). Prints an alert listing
    the dithers outside the tolerance (if verbose).
    """
    v = pd.Series(values, dtype=float)
    ok = v.notna()
    if kind == "angle":
        med = circular_median(v[ok]) if ok.any() else np.nan
        dev = pd.Series(wrap180(v - med), index=v.index)
    else:
        med = v[ok].median()
        dev = (v - med) / abs(med) if kind == "rel" else v - med
    if kind == "sign":
        alert = np.sign(v) != np.sign(med)
    else:
        alert = dev.abs() > tol
    alert[~ok] = False

    if verbose:
        unit = "%" if kind == "rel" else ("deg" if kind == "angle" else "")
        tol_txt = (f"{100*tol:.0f}%" if kind == "rel" else "the sign of" if kind == "sign"
                   else f"{tol:g}{' deg' if kind == 'angle' else ''}")
        fmt = lambda x: f"{x:.4g}"
        line = f"{label or v.name}: median {fmt(med)}, min {fmt(v.min())}, max {fmt(v.max())}"
        if kind == "rel":
            line += f", spread {100*(v.max() - v.min())/abs(med):.1f}% of the median"
        print(line)
        if alert.any():
            what = "have the opposite sign to the median" if kind == "sign" else \
                   f"differ from the median by more than {tol_txt}"
            print(f"\n*** ALERT: {int(alert.sum())} of {int(ok.sum())} dithers {what} ***")
            for d in v.index[alert]:
                q = f" (quadrant {quads[d]})" if quads is not None else ""
                dv = f"{100*dev[d]:+.1f}%" if kind == "rel" else f"{dev[d]:+.3g}{' deg' if kind == 'angle' else ''}"
                print(f"    dither {d}{q}: {fmt(v[d])} ({dv})")
        else:
            print("All dithers have the same sign as the median: consistent." if kind == "sign"
                  else f"All dithers are within {tol_txt} of the median: consistent.")
        if (~ok).any():
            print(f"    (no value for dithers {list(v.index[~ok])})")
    return dev, alert, med


def check_parameters(table, checks, verbose=True):
    """
    Run `consistency` on several columns of the all-dithers table.

    checks : dict {column: (kind, tol, label)}

    Returns (alerts DataFrame of bools, one column per check, and medians dict).
    """
    alerts, medians = {}, {}
    for col, (kind, tol, label) in checks.items():
        if verbose:
            print()
        _, alerts[col], medians[col] = consistency(table[col], kind, tol, label=f"{label} [{col}]",
                                                   quads=table.get("quad"), verbose=verbose)
    return pd.DataFrame(alerts), medians


def plot_parameters(table, checks, title, ncol=3):
    """One panel per check, in the style of the background plot: values per
    dither coloured by quadrant, the median, the tolerance band and red
    circles around the dithers with an alert."""
    import matplotlib.pyplot as plt

    n = len(checks)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    x = np.arange(len(table))
    quads = sorted(table["quad"].unique())
    colors = dict(zip(quads, ["tab:blue", "tab:orange", "tab:green", "tab:purple"]))
    for ax, (col, (kind, tol, label)) in zip(axes.ravel(), checks.items()):
        v = table[col].astype(float)
        dev, alert, med = consistency(v, kind, tol, verbose=False)
        if kind == "angle":
            v = med + dev                      # unwrap around the median for plotting
        if kind == "sign":
            ax.axhline(0, color="k", lw=1)
        elif kind == "rel":
            ax.axhspan(med - tol * abs(med), med + tol * abs(med), color="0.9")
        else:
            ax.axhspan(med - tol, med + tol, color="0.9")
        ax.axhline(med, color="0.5", lw=1)
        for q in quads:
            sel = (table["quad"] == q).values
            ax.plot(x[sel], v[sel], "o", color=colors[q], label=f"quadrant {q}")
        ax.plot(x[alert.values], v[alert.values], "o", ms=13, mfc="none", mec="red", label="alert")
        ax.set_xticks(x, [str(d) for d in table.index], fontsize=7, rotation=90)
        tol_txt = "sign vs median" if kind == "sign" else (f"median ±{100*tol:.0f}%" if kind == "rel"
                                                            else f"median ±{tol:g}")
        ax.set_title(f"{label}  ({tol_txt})", fontsize=9)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def save_json(path, obj):
    import json

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


# ---------------------------------------------------------------------------
# Configuration file
# ---------------------------------------------------------------------------

CONFIG_ORDER = ("h_s", "xi0", "yi0", "theta_min", "theta_max", "distance_min", "distance_max",
                "tf_ratio_min", "tf_ratio_max", "nb", "im_file", "sub_im_file", "psf_file",
                "psf_file2", "sol3_im_file", "final_im_file", "res_file", "result_file",
                "chi2map_file", "s_1", "s_3", "gain", "ron", "background", "aper_rad",
                "no_zone_rad", "d_min", "pix_min")


def dither_file_names(d):
    """File names used in the config and by the notebook, all named after the dither."""
    n = dither_name(d)
    return {
        "im_file": f"{n}_event.fits",          # target-centred stamp read by ephsta
        "sub_im_file": f"{n}_sub_event.fits",  # (2*h_s+1) cutout written by ephsta, fitted
        "psf_file": f"{n}_psf.fits",
        "psf_file2": f"{n}_psf.fits",          # same PSF: both stars are at the same detector position
        "sol3_im_file": f"{n}_sol3.fits",
        "final_im_file": f"{n}_sol6.fits",
        "res_file": f"{n}_residual.fits",
        "result_file": f"{n}_results.dat",
        "chi2map_file": f"{n}_chi2map.dat",
        "config": f"config_{n}",
    }


def write_config(path, params):
    """Write an ephsta configuration file with the keys in CONFIG_ORDER."""
    missing = [k for k in CONFIG_ORDER if k not in params]
    if missing:
        raise KeyError(f"missing configuration values: {missing}")
    with open(path, "w") as f:
        f.write("/*parameters for image reconstruction*/ \n")
        for k in CONFIG_ORDER:
            f.write(f"{k:<17s} {params[k]} \n")
