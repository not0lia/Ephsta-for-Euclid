"""
separation_profile.py -- chi2 profiles in the pair separation, for notebook 1.

A profile answers the question "how well does the data fix the separation of
the pair (star 1 - star 2)?".  For each separation d on a grid, the
separation is held fixed and every other parameter (photocentre, total flux,
position angle, flux ratio, the third star in the 3-star model, sky) is
refitted with scipy's TRF least squares on the penalty-free C residuals
(Residuals_2star_python / Residuals_3star_python).  The best chi2 at each d
traces the bottom of the chi2 surface along the separation:

  * one narrow, deep minimum      -> the separation is fixed by the data;
  * a long flat valley            -> the separation is degenerate with the
                                     flux ratio / total flux / sky, and any
                                     single fit (amoeba, TRF) may stop
                                     anywhere along it;
  * two or more minima            -> the fit can land in either, depending
                                     on its starting point and path.

Delta chi2 is given raw and scaled by the best fit's reduced chi2
(dchi2_scaled = dchi2 / max(1, chi2_min/dof)), i.e. with the errors inflated
so the best fit has reduced chi2 = 1.  dchi2_scaled < 1 is the usual
"1-sigma" region for one parameter; < 4 is "2-sigma".

Running the same profile for several (h_s, aper_rad) combinations shows how
the choice of fitted cutout and aperture changes the answer: how many
pixels are fitted, whether the sky and the third star stay stable along the
valley, and whether the valley narrows.

Positions (xcg, ycg) are relative to the central pixel of the fitted cutout,
as everywhere in EPHSTA, so a solution found with one h_s is a valid start
for another h_s cut from the same stamp.

The C residual functions repoint some library globals (psf, psf_wh, h_s,
sub_width_global); every function here restores them on exit, so the
notebook's own fits are unaffected.
"""

import contextlib
import ctypes

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from model_comparison import count_aperture_pixels

DoublePtr = ctypes.POINTER(ctypes.c_double)
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")      # numpy >= 2 / older

LABELS = {2: ["xcg", "ycg", "tf", "theta", "d", "ratio", "sky"],
          3: ["xcg", "ycg", "tf", "theta2", "d2", "mu2", "theta3", "d3", "mu3", "sky"]}
D_INDEX = 4          # the separation is parameter 4 in both models
THETA_INDEX = 3


def _ptr(a):
    return a.ctypes.data_as(DoublePtr)


def _lib(ephsta):
    """Accept an ef.EphstaLib or a bare ctypes.CDLL."""
    return getattr(ephsta, "lib", ephsta)


def _declare(L):
    L.Residuals_2star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, DoublePtr]
    L.Residuals_2star_python.restype = None
    L.Residuals_3star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr, DoublePtr,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, DoublePtr]
    L.Residuals_3star_python.restype = None
    L.Param_equations.argtypes = [ctypes.c_double] * 6 + [DoublePtr]
    L.Param_equations.restype = None
    L.Param_equations_3star.argtypes = [ctypes.c_double] * 9 + [DoublePtr]
    L.Param_equations_3star.restype = None


_GLOBALS = [("psf", ctypes.c_void_p), ("psf2", ctypes.c_void_p), ("psf3", ctypes.c_void_p),
            ("psf_wh", ctypes.c_int), ("h_s", ctypes.c_int), ("sub_width_global", ctypes.c_int),
            ("sub_height_global", ctypes.c_int), ("gain", ctypes.c_double), ("ron", ctypes.c_double)]


@contextlib.contextmanager
def _library_state(L, gain, ron):
    """Set gain/ron for the residuals and restore every global the residual functions touch."""
    saved = {}
    for name, ctype in _GLOBALS:
        try:
            saved[name] = (ctype, ctype.in_dll(L, name).value)
        except ValueError:
            pass
    ctypes.c_double.in_dll(L, "gain").value = float(gain)
    ctypes.c_double.in_dll(L, "ron").value = float(ron)
    try:
        yield
    finally:
        for name, (ctype, value) in saved.items():
            ctype.in_dll(L, name).value = value


def sub_image(stamp, h_s):
    """The (2*h_s+1) fitted cutout from the centre of the stamp (as ephsta cuts it)."""
    c = stamp.shape[0] // 2
    if 2 * h_s + 1 > stamp.shape[0]:
        raise ValueError(f"h_s = {h_s} needs a stamp of at least {2*h_s+1} px (stamp is {stamp.shape[0]} px)")
    return np.ascontiguousarray(stamp[c - h_s: c + h_s + 1, c - h_s: c + h_s + 1], dtype=np.float64)


class _Problem:
    """Residuals of one model on one cutout, with the separation optionally held fixed."""

    def __init__(self, L, image, psf, h_s, aper_rad, model):
        self.L, self.model, self.h_s, self.aper = L, model, int(h_s), float(aper_rad)
        self.image = np.ascontiguousarray(image, dtype=np.float64)
        self.psf = np.ascontiguousarray(psf, dtype=np.float64)
        if self.psf.shape[0] < 2 * h_s + 1:
            raise ValueError(f"the {self.psf.shape[0]} px PSF is smaller than the {2*h_s+1} px cutout (h_s = {h_s})")
        self.w = self.image.shape[1]
        self.n_pix = count_aperture_pixels(self.w, self.image.shape[0], self.aper, self.aper)
        self.k = len(LABELS[model])

    def residuals(self, x):
        out = np.zeros(self.w * self.w, dtype=np.float64)
        n = self.k - 1
        parms = np.ascontiguousarray(x[:n], dtype=np.float64)
        if self.model == 2:
            self.L.Residuals_2star_python(_ptr(parms), _ptr(self.image), self.w, _ptr(self.psf), _ptr(self.psf),
                                          self.psf.shape[0], self.h_s, float(x[n]), self.aper, _ptr(out))
        else:
            self.L.Residuals_3star_python(_ptr(parms), _ptr(self.image), self.w, _ptr(self.psf), _ptr(self.psf),
                                          _ptr(self.psf), self.psf.shape[0], self.h_s, float(x[n]), self.aper,
                                          _ptr(out))
        return out

    def star_positions(self, x):
        """(x, y) of each star relative to the cutout centre."""
        if self.model == 2:
            sp = np.zeros(7)
            self.L.Param_equations(*[float(v) for v in x[:6]], _ptr(sp))
            return [(sp[0], sp[1]), (sp[2], sp[3])]
        sp = np.zeros(10)
        self.L.Param_equations_3star(*[float(v) for v in x[:9]], _ptr(sp))
        return [(sp[0], sp[1]), (sp[2], sp[3]), (sp[4], sp[5])]

    def fit(self, x0, lower, upper, fixed_d=None):
        x0 = np.clip(np.asarray(x0, float), lower + 1e-9 * (upper - lower), upper - 1e-9 * (upper - lower))
        if fixed_d is None:
            r = least_squares(self.residuals, x0, bounds=(lower, upper), method="trf")
            return r.x, float(np.sum(r.fun ** 2))
        free = np.array([i for i in range(self.k) if i != D_INDEX])

        def res(y):
            x = np.empty(self.k)
            x[free] = y
            x[D_INDEX] = fixed_d
            return self.residuals(x)

        r = least_squares(res, x0[free], bounds=(lower[free], upper[free]), method="trf")
        x = np.empty(self.k)
        x[free] = r.x
        x[D_INDEX] = fixed_d
        return x, float(np.sum(r.fun ** 2))


def _bounds(model, x_ref, d_range, star3_range, ratio_range, xy_window, tf_range, sky_halfwidth,
            sky_mult=None, theta_halfwidth=None):
    x_ref = np.asarray(x_ref, float)
    tf0, sky0 = x_ref[2], x_ref[-1]
    t_lo, t_hi = (-1e4, 1e4) if theta_halfwidth is None else (x_ref[3] - theta_halfwidth, x_ref[3] + theta_halfwidth)
    lo = [x_ref[0] - xy_window, x_ref[1] - xy_window, tf0 * tf_range[0], t_lo, d_range[0], ratio_range[0]]
    hi = [x_ref[0] + xy_window, x_ref[1] + xy_window, tf0 * tf_range[1], t_hi, d_range[1], ratio_range[1]]
    if model == 3:
        t3 = (-1e4, 1e4) if theta_halfwidth is None else (x_ref[6] - theta_halfwidth, x_ref[6] + theta_halfwidth)
        lo += [t3[0], star3_range[0], ratio_range[0]]
        hi += [t3[1], star3_range[1], ratio_range[1]]
    if sky_mult is not None:
        lo.append(min(sky0 * sky_mult[0], sky0 * sky_mult[1]))
        hi.append(max(sky0 * sky_mult[0], sky0 * sky_mult[1]))
    else:
        sky_hw = sky_halfwidth if sky_halfwidth is not None else max(0.5 * abs(sky0), 50.0)
        lo.append(sky0 - sky_hw)
        hi.append(sky0 + sky_hw)
    return np.array(lo), np.array(hi)


def _swap_23(x):
    x = np.array(x, float)
    x[[3, 4, 5, 6, 7, 8]] = x[[6, 7, 8, 3, 4, 5]]
    return x


def _sep23(problem, x):
    p = problem.star_positions(x)
    return float(np.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]))


def profile_separation(ephsta, image, psf, gain, ron, h_s, aper_rad, x_start, grid=None, *, model=3,
                       n_theta=8, star3_range=(1.0, 6.0), ratio_range=(0.0, 0.6), xy_window=3.0,
                       tf_range=(0.3, 3.0), sky_halfwidth=None, min_star_separation=1.0, extra_starts=(),
                       label=None, verbose=False, sky_mult=None, theta_halfwidth=None, max_total_ratio=None):
    """
    chi2 profile in the pair separation for one cutout.

    ephsta    : ef.EphstaLib or the ctypes library
    image     : the (2*h_s+1) fitted cutout;  psf: the PSF stamp
    x_start   : a starting solution, [xcg, ycg, tf, theta, d, ratio, sky] (model 2) or
                [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky] (model 3), e.g. the amoeba result
    grid      : separations (px) at which the profile is computed; default 0.1 ... 3.0 by 0.1
    n_theta   : number of position angles tried for star 2 at every grid point (besides warm starts)
    star3_range, ratio_range : allowed d3 (from star 1) and flux ratios (no penalties are used)
    min_star_separation : 3-star solutions with stars 2 and 3 closer than this are rejected
    extra_starts : more starting solutions (same layout as x_start)
    To reproduce the MCMC priors of notebook 2 exactly, also give
      sky_mult        : sky range as multiples of x_start's sky (instead of +- sky_halfwidth)
      theta_halfwidth : angles limited to x_start's angles +- this (deg); the angles tried for
                        star 2 are then spread over this window
      max_total_ratio : 3-star solutions with mu2 + mu3 >= this are rejected

    Returns (profile, free) where profile is a DataFrame with one row per grid
    point and free is a dict describing the best unconstrained fit.
    """
    L = _lib(ephsta)
    _declare(L)
    grid = np.round(np.arange(0.1, 3.0001, 0.1), 4) if grid is None else np.asarray(grid, float)
    labels = LABELS[model]
    x_start = np.asarray(x_start, float)
    if len(x_start) != len(labels):
        raise ValueError(f"x_start must have {len(labels)} values for the {model}-star model")
    d_range = (min(0.01, grid.min()), grid.max())
    lo, hi = _bounds(model, x_start, d_range, star3_range, ratio_range, xy_window, tf_range, sky_halfwidth,
                     sky_mult, theta_halfwidth)

    with _library_state(L, gain, ron):
        prob = _Problem(L, image, psf, h_s, aper_rad, model)
        dof = prob.n_pix - prob.k

        def ok(x):
            if model == 2:
                return True
            if max_total_ratio is not None and x[5] + x[8] >= max_total_ratio:
                return False
            return _sep23(prob, x) >= min_star_separation

        def best_of(starts, fixed_d=None):
            best = None
            fallback = None
            for s in starts:
                x, c = prob.fit(s, lo, hi, fixed_d)
                if ok(x):
                    if best is None or c < best[1]:
                        best = (x, c)
                elif fallback is None or c < fallback[1]:
                    fallback = (x, c)
            return (best, True) if best is not None else (fallback, False)

        # 1. best unconstrained fit
        starts = [x_start] + ([_swap_23(x_start)] if model == 3 else []) + [np.asarray(s, float) for s in extra_starts]
        (x_free, chi2_free), free_ok = best_of(starts)

        # 2. profile: warm start from the previous grid point, plus the free solution and x_start
        #    with star 2 placed at n_theta position angles
        if theta_halfwidth is None:
            thetas = np.linspace(0.0, 360.0, n_theta, endpoint=False)
        else:
            thetas = x_start[THETA_INDEX] + np.linspace(-theta_halfwidth, theta_halfwidth, n_theta + 2)[1:-1]
        rows = []
        order = np.argsort(np.abs(grid - x_free[D_INDEX]))      # start next to the free solution
        sols = {}
        for gi in order:
            d = grid[gi]
            near = [sols[j] for j in (gi - 1, gi + 1) if j in sols]
            st = list(near)
            for base in (x_free, x_start):
                for th in thetas:
                    s = np.array(base, float)
                    s[THETA_INDEX] = th if theta_halfwidth is None else th - x_start[THETA_INDEX] + base[THETA_INDEX]
                    st.append(s)
                st.append(np.array(base, float))
            (x, c), _ = best_of(st, fixed_d=d)
            sols[gi] = x
        # second sweep in both directions: lets a better solution found at one d propagate to its neighbours
        for sweep in (range(len(grid)), range(len(grid) - 1, -1, -1)):
            for gi in sweep:
                st = [sols[j] for j in (gi - 1, gi + 1) if j in sols]
                (x, c), _ = best_of(st + [sols[gi]], fixed_d=grid[gi])
                sols[gi] = x

        for gi, d in enumerate(grid):
            x = sols[gi]
            c = float(np.sum(prob.residuals(x) ** 2))
            pos = prob.star_positions(x)
            row = dict(label=label, h_s=int(h_s), aper_rad=float(aper_rad), n_pix=prob.n_pix, dof=dof, sep=float(d),
                       chi2=c, **{k: float(v) for k, v in zip(labels, x)})
            row[labels[THETA_INDEX]] = float(x[THETA_INDEX] % 360.0)
            row["r_star2"] = float(np.hypot(*pos[1]))
            if model == 3:
                row["theta3"] = float(x[6] % 360.0)
                row["r_star3"] = float(np.hypot(*pos[2]))
                row["sep23"] = _sep23(prob, x)
                row["valid"] = bool(ok(x))
            else:
                row["valid"] = True
            rows.append(row)
        x_free_pos = prob.star_positions(x_free)

    prof = pd.DataFrame(rows)
    chi2_min = min(chi2_free, prof.loc[prof["valid"], "chi2"].min() if prof["valid"].any() else np.inf)
    scale = max(1.0, chi2_min / dof) if dof > 0 else 1.0
    prof["dchi2"] = prof["chi2"] - chi2_min
    prof["dchi2_scaled"] = prof["dchi2"] / scale
    prof["redchi2_min"] = chi2_min / dof if dof > 0 else np.nan
    free = dict(label=label, h_s=int(h_s), aper_rad=float(aper_rad), n_pix=prob.n_pix, dof=dof,
                chi2=chi2_free, redchi2=chi2_free / dof if dof > 0 else np.nan, valid=free_ok,
                **{k: float(v) for k, v in zip(labels, x_free)},
                r_star2=float(np.hypot(*x_free_pos[1])),
                r_star3=float(np.hypot(*x_free_pos[2])) if model == 3 else np.nan)
    if verbose:
        print(f"[{label}] h_s {h_s}, aper_rad {aper_rad}: {prob.n_pix} px, free fit sep {free['d' if model == 2 else 'd2']:.3f} px, "
              f"reduced chi2 {free['redchi2']:.1f}")
    return prof, free


def local_minima(prof, min_depth=0.5):
    """Separations of the local minima of a profile (depth in dchi2_scaled on both sides >= min_depth)."""
    p = prof[prof["valid"]].sort_values("sep")
    s, c = p["sep"].values, p["dchi2_scaled"].values
    mins = []
    for i in range(len(c)):
        left = c[:i][::-1]
        right = c[i + 1:]
        # depth: highest point needed to reach a lower point (or the edge) on each side
        def depth(side):
            peak = 0.0
            for v in side:
                if v < c[i]:
                    return peak - c[i]
                peak = max(peak, v)
            return peak - c[i]
        dl = depth(left) if len(left) else np.inf
        dr = depth(right) if len(right) else np.inf
        is_min = (len(left) == 0 or c[i] <= left[0]) and (len(right) == 0 or c[i] <= right[0])
        if is_min and min(dl, dr) >= min_depth:
            mins.append(float(s[i]))
    return mins


def summarize(prof, free, model=3, levels=(1.0, 4.0)):
    """One line describing a profile: best separation, valley width, how the other parameters move along it."""
    p = prof[prof["valid"]].sort_values("sep")
    ratio = "mu2" if model == 3 else "ratio"
    best = p.loc[p["dchi2_scaled"].idxmin()]
    out = dict(label=free["label"], h_s=free["h_s"], aper_rad=free["aper_rad"], n_pix=free["n_pix"], dof=free["dof"],
               redchi2=float(p["redchi2_min"].iloc[0]),
               sep_best=float(best["sep"]), ratio_best=float(best[ratio]),
               sep_free=free["d" if model == 2 else "d2"], minima=", ".join(f"{m:.2f}" for m in local_minima(p)))
    for lev in levels:
        v = p[p["dchi2_scaled"] < lev]
        tag = f"{lev:g}"
        if len(v):
            out[f"sep_lo_{tag}"] = float(v["sep"].min())
            out[f"sep_hi_{tag}"] = float(v["sep"].max())
            out[f"ratio_lo_{tag}"] = float(v[ratio].min())
            out[f"ratio_hi_{tag}"] = float(v[ratio].max())
            out[f"tf_spread_{tag}_pct"] = float(100 * (v['tf'].max() - v['tf'].min()) / v['tf'].median())
            out[f"sky_lo_{tag}"] = float(v["sky"].min())
            out[f"sky_hi_{tag}"] = float(v["sky"].max())
    lev = levels[0]
    v = p[p["dchi2_scaled"] < lev]
    out["valley_touches_grid_edge"] = bool(len(v) and (v["sep"].min() <= p["sep"].min() or v["sep"].max() >= p["sep"].max()))
    if model == 3:
        out["r_star3_best"] = float(best["r_star3"])
        out["star3_margin_px"] = float(free["aper_rad"] - best["r_star3"])
    out["r_star2_best"] = float(best["r_star2"])
    return out


def scan_settings(ephsta, stamp, psf, gain, ron, x_start, combos, grid=None, *, model=3, verbose=True, **kw):
    """
    Profiles of one dither for several (h_s, aper_rad) combinations.

    stamp  : the target stamp (2*stamp_half+1 px, centred like the fitted cutout)
    x_start: starting solution (positions relative to the cutout centre, so valid for any h_s)
    combos : list of (h_s, aper_rad)
    kw     : passed to profile_separation (n_theta, star3_range, ratio_range, ...)

    Returns (profiles, summary): all profile rows, and one summary line per combination.
    """
    profs, summ = [], []
    for h_s, aper in combos:
        try:
            image = sub_image(stamp, h_s)
        except ValueError as e:
            print(f"skipping h_s = {h_s}, aper_rad = {aper}: {e}")
            continue
        if aper > h_s + 0.5:
            print(f"note: aper_rad {aper} > h_s {h_s}: the aperture is clipped by the cutout edge")
        lab = f"h_s={h_s}, aper={aper:g}"
        prof, free = profile_separation(ephsta, image, psf, gain, ron, h_s, aper, x_start, grid, model=model,
                                        label=lab, verbose=verbose, **kw)
        profs.append(prof)
        summ.append(summarize(prof, free, model))
    return pd.concat(profs, ignore_index=True), pd.DataFrame(summ).set_index("label")


def profile_dithers(ephsta, stamps, psfs, gains, rons, starts, combos, grid=None, *, model=3, verbose=True, **kw):
    """
    Profiles of several dithers, for one or more (h_s, aper_rad) combinations.

    stamps, psfs, gains, rons, starts : dicts keyed by dither number (stamps are the
    target stamps written by notebook 1, dither<N>_event.fits; starts are solutions
    with positions relative to the cutout centre, e.g. the amoeba 3-star result).
    combos : list of (h_s, aper_rad).

    Returns (profiles, summary). profiles has columns 'dither' and 'setting';
    summary is indexed by (setting, dither).
    """
    profs, summ = [], []
    for h_s, aper in combos:
        setting = f"h_s={h_s}, aper={aper:g}"
        for d in stamps:
            try:
                image = sub_image(stamps[d], h_s)
            except ValueError as e:
                print(f"dither {d}, {setting}: skipped ({e})")
                continue
            prof, free = profile_separation(ephsta, image, psfs[d], gains[d], rons[d], h_s, aper, starts[d], grid,
                                            model=model, label=f"dither {d}", verbose=verbose, **kw)
            prof.insert(0, "dither", d)
            prof.insert(1, "setting", setting)
            profs.append(prof)
            summ.append(dict(setting=setting, dither=d, **summarize(prof, free, model)))
    return pd.concat(profs, ignore_index=True), pd.DataFrame(summ).set_index(["setting", "dither"])


def compare_settings(summary):
    """
    One line per (h_s, aper_rad) setting, from profile_dithers' summary: how well the
    dithers agree with each other and how narrow their valleys are.
      sep_median, sep_scatter : median and robust scatter (1.4826 * MAD) of the best separation
      valley_median           : median width (px) of the dchi2_scaled < 1 range
      n_multi_minima          : dithers whose profile has more than one local minimum
      n_at_grid_edge          : dithers whose valley reaches the end of the grid
    """
    rows = []
    for setting, g in summary.groupby(level="setting", sort=False):
        sep = g["sep_best"].astype(float)
        width = (g["sep_hi_1"] - g["sep_lo_1"]).astype(float)
        rows.append(dict(setting=setting, n_dithers=len(g), n_pix=int(g["n_pix"].iloc[0]),
                         redchi2_median=float(g["redchi2"].median()),
                         sep_median=float(sep.median()), sep_scatter=float(1.4826 * np.median(np.abs(sep - sep.median()))),
                         ratio_median=float(g["ratio_best"].median()),
                         ratio_scatter=float(1.4826 * np.median(np.abs(g["ratio_best"] - g["ratio_best"].median()))),
                         valley_median=float(width.median()),
                         n_multi_minima=int(g["minima"].str.contains(",").sum()),
                         n_at_grid_edge=int(g["valley_touches_grid_edge"].sum())))
    return pd.DataFrame(rows).set_index("setting")


def plot_profiles(profiles, model=3, title="", mark=None, by="label"):
    """
    Profile panels against the pair separation, one line per value of column `by`:
    dchi2_scaled (symlog axis: linear below 5, logarithmic above), flux ratio, total flux,
    sky, position angle of star 2 (pixel frame), and for 3 stars d3 and mu3.
    mark: optional {value: separation} drawn as a star on the dchi2 panel (e.g. the amoeba
    result). Crosses: grid points where stars 2 and 3 ended closer than min_star_separation.
    A jump in d3/mu3 means stars 2 and 3 swapped roles or star 2 moved onto another star.
    """
    ratio = "mu2" if model == 3 else "ratio"
    theta = "theta2" if model == 3 else "theta"
    panels = [("dchi2_scaled", r"$\Delta\chi^2$ (scaled)"), (ratio, ratio), ("tf", "total flux (ADU)"),
              ("sky", "sky (ADU)"), (theta, f"{theta} (deg, pixel frame, -180..180)")]
    if model == 3:
        panels += [("d3", "d3 (px, from star 1)"), ("mu3", "mu3")]
    ncol = 4 if model == 3 else 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.5 * nrow), squeeze=False)
    axes = axes.ravel()
    labels = list(dict.fromkeys(profiles[by]))
    cmap = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20")
    for i, lab in enumerate(labels):
        p = profiles[profiles[by] == lab].sort_values("sep")
        good = p[p["valid"]]
        col_i = cmap(i % cmap.N)
        for ax, (col, _) in zip(axes, panels):
            wrap = (lambda v: (v + 180.0) % 360.0 - 180.0) if col == theta else (lambda v: v)
            ax.plot(good["sep"], wrap(good[col]), "-o", ms=3, color=col_i, label=str(lab))
            if (~p["valid"]).any():
                bad = p[~p["valid"]]
                ax.plot(bad["sep"], wrap(bad[col]), "x", color=col_i, ms=5)
        if mark and lab in mark and mark[lab] is not None and len(good):
            m = float(mark[lab])
            axes[0].plot([m], [np.interp(m, good["sep"], good["dchi2_scaled"])], "*", ms=13, mec="k", color=col_i)
    for ax, (col, lab) in zip(axes, panels):
        ax.set_xlabel("pair separation (px)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("symlog", linthresh=5.0)
    axes[0].set_ylim(bottom=-0.3)
    for lev, ls in ((1.0, "--"), (4.0, ":")):
        axes[0].axhline(lev, color="k", ls=ls, lw=0.8)
    axes[0].legend(fontsize=7, ncol=1 if len(labels) <= 8 else 2)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
    return fig


def plot_dither_summary(summary, amoeba=None, model=3, title=""):
    """
    Best separation and flux ratio of every dither, from profile_dithers' summary, one colour per
    setting. Bars: the dchi2_scaled < 1 range along the profile (the flux-ratio bar is the range
    of the ratio over the same separations). amoeba: optional {dither: (separation, ratio)} drawn as
    black crosses.
    """
    ratio = "mu2" if model == 3 else "ratio"
    settings = list(dict.fromkeys(summary.index.get_level_values("setting")))
    dithers = list(dict.fromkeys(summary.index.get_level_values("dither")))
    xpos = {d: i for i, d in enumerate(dithers)}
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.7 * len(dithers) + 3), 7), sharex=True)
    width = 0.6 / max(1, len(settings))
    for k, setting in enumerate(settings):
        g = summary.xs(setting, level="setting")
        x = np.array([xpos[d] for d in g.index]) + (k - (len(settings) - 1) / 2) * width
        for ax, (best, lo, hi) in zip(axes, (("sep_best", "sep_lo_1", "sep_hi_1"),
                                              ("ratio_best", "ratio_lo_1", "ratio_hi_1"))):
            yb = g[best].values.astype(float)
            ylo = np.clip(yb - g[lo].values.astype(float), 0, None)
            yhi = np.clip(g[hi].values.astype(float) - yb, 0, None)
            ax.errorbar(x, yb, yerr=[ylo, yhi], fmt="o", ms=5, capsize=3, label=setting)
    if amoeba:
        xa = [xpos[d] for d in dithers if d in amoeba]
        axes[0].plot(xa, [amoeba[d][0] for d in dithers if d in amoeba], "kx", ms=8, label="amoeba")
        axes[1].plot(xa, [amoeba[d][1] for d in dithers if d in amoeba], "kx", ms=8, label="amoeba")
    axes[0].set_ylabel("pair separation (px)")
    axes[1].set_ylabel(ratio)
    axes[1].set_xticks(range(len(dithers)))
    axes[1].set_xticklabels([str(d) for d in dithers])
    axes[1].set_xlabel("dither")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
    return fig


def report(summary, model=3):
    """Plain-language reading of a summary table (from scan_settings or profile_dithers)."""
    ratio = "mu2" if model == 3 else "ratio"
    for lab, s in summary.iterrows():
        lab = ", ".join(str(v) for v in lab) if isinstance(lab, tuple) else lab
        msg = [f"{lab}: {s['n_pix']} px (dof {s['dof']}), reduced chi2 {s['redchi2']:.1f}; "
               f"best separation {s['sep_best']:.2f} px ({ratio} {s['ratio_best']:.3f})"]
        if "sep_lo_1" in s and pd.notna(s.get("sep_lo_1")):
            width = s["sep_hi_1"] - s["sep_lo_1"]
            msg.append(f"; dchi2_scaled < 1 for {s['sep_lo_1']:.2f}-{s['sep_hi_1']:.2f} px "
                       f"({ratio} {s['ratio_lo_1']:.3f}-{s['ratio_hi_1']:.3f}, total flux spread "
                       f"{s['tf_spread_1_pct']:.1f}%, sky {s['sky_lo_1']:.1f}-{s['sky_hi_1']:.1f})")
            if width >= 0.5:
                msg.append(" -> WIDE VALLEY: separation poorly constrained")
        if s["minima"] and "," in s["minima"]:
            msg.append(f"; several local minima at {s['minima']} px")
        if s.get("valley_touches_grid_edge"):
            msg.append("; the valley reaches the edge of the grid (extend the grid)")
        if model == 3 and pd.notna(s.get("star3_margin_px")) and s["star3_margin_px"] < 1.0:
            msg.append(f"; star 3 at {s['r_star3_best']:.1f} px from the centre, "
                       f"{'outside' if s['star3_margin_px'] < 0 else 'near the edge of'} the aperture")
        print("".join(msg))


# ---------------------------------------------------------------------------
# Profile versus MCMC
# ---------------------------------------------------------------------------
#
# The MCMC posterior of the separation integrates the likelihood over all the
# other parameters (and includes the prior); the profile takes the best chi2
# over them. Where the data constrain the fit well the two agree: the posterior
# then follows exp(-dchi2_scaled / 2) of the profile (times d for the "area"
# separation prior). Three things are compared:
#
#   1. coverage: the lowest chi2 of the chain's samples in each separation bin
#      (the "profile from the chain") against the TRF profile. Where the TRF
#      profile is within dchi2_scaled < 1 of the best fit but the chain has no
#      samples there, or its lowest chi2 is well above the profile, the walkers
#      did not explore that part of the valley (a mixing problem that the
#      autocorrelation time does not reveal).
#   2. the reverse: chain samples clearly below the profile mean the profile fits
#      missed a minimum (rerun the profile with more angles / starts).
#   3. shape: the MCMC histogram against the posterior implied by the profile.
#      A shift of the median by more than 1 sigma means that volume effects (a
#      broad minimum gets more posterior than a deeper but narrow one) or the
#      prior shape the result.

def chi2_function(ephsta, image, psf, gain, ron, h_s, aper_rad, model):
    """Plain chi2 of an array of polar samples (n, k) of the 2- or 3-star model on one cutout."""
    L = _lib(ephsta)
    _declare(L)

    def f(samples):
        samples = np.atleast_2d(samples)
        out = np.empty(len(samples))
        with _library_state(L, gain, ron):
            prob = _Problem(L, image, psf, h_s, aper_rad, model)
            for i, x in enumerate(samples):
                out[i] = float(np.sum(prob.residuals(x) ** 2))
        return out

    return f


def load_chain_samples(path, chi2_fn=None, max_recompute=20000, seed=0):
    """
    Post-burn-in samples of a per-dither chain saved by notebook 2 (<prefix>_chain.npz) and their
    plain chi2. Chains saved by this version carry log_prob = -0.5 chi2 / chi2_scale; for chains
    saved before (where log_prob could include the separation-prior term) the chi2 is recomputed
    with chi2_fn on at most max_recompute samples. Returns (samples, chi2, chi2_scale, note).
    """
    z = np.load(path, allow_pickle=False)
    chain, lp = z["chain"], z["log_prob"]
    n_burn = int(z["n_burn"])
    scale = float(z["chi2_scale"]) if "chi2_scale" in z.files else 1.0
    flat = chain[n_burn:].reshape(-1, chain.shape[-1])
    lpf = lp[n_burn:].reshape(-1)
    ok = np.isfinite(lpf)
    flat, lpf = flat[ok], lpf[ok]
    if "log_prob_kind" in z.files and str(z["log_prob_kind"]) == "likelihood":
        return flat, -2.0 * scale * lpf, scale, ""
    if chi2_fn is None:
        raise ValueError(f"{path}: chain saved by an older version; give chi2_fn to recompute the chi2")
    if len(flat) > max_recompute:
        idx = np.random.default_rng(seed).choice(len(flat), max_recompute, replace=False)
        flat = flat[idx]
    return flat, chi2_fn(flat), scale, f"chi2 recomputed on {len(flat)} samples (older chain file)"


def _edges(grid):
    g = np.asarray(grid, float)
    mid = 0.5 * (g[1:] + g[:-1])
    return np.concatenate([[g[0] - (mid[0] - g[0])], mid, [g[-1] + (g[-1] - mid[-1])]])


def _quantiles_from_density(x, w, q=(0.16, 0.5, 0.84)):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(x))])
    if c[-1] <= 0:
        return [np.nan] * len(q)
    c /= c[-1]
    return [float(np.interp(v, c, x)) for v in q]


def compare_profile_mcmc(sep_grid, prof_chi2, sample_sep, sample_chi2, scale=1.0, separation_prior="uniform",
                         valid=None, deficit=0.1, below_tol=0.5, label=None):
    """
    Compare a chi2 profile in the separation with MCMC samples.

    sep_grid, prof_chi2 : the profile (plain chi2, or already scaled with scale=1)
    sample_sep, sample_chi2 : separation and chi2 of the chain's samples (same chi2 convention)
    scale : the MCMC's chi2_scale (the errors the MCMC used): dchi2_scaled = dchi2 / scale
    separation_prior : the MCMC's separation prior ("area" multiplies the profile posterior by d)
    valid : optional boolean mask of usable profile points
    deficit : a bin where the profile is within dchi2_scaled < 1 of the best fit counts as missed by
              the chain when it holds fewer than deficit x the samples the profile posterior predicts
              there (the lowest chi2 per bin is plotted but not used for this test: with many
              parameters even the best samples lie several units above the profile)
    below_tol : chain below the profile by more than this -> the profile missed a minimum there

    Returns a dict with per-bin arrays and the summary numbers.
    """
    sep_grid = np.asarray(sep_grid, float)
    prof_chi2 = np.asarray(prof_chi2, float)
    if valid is not None:
        sep_grid, prof_chi2 = sep_grid[np.asarray(valid)], prof_chi2[np.asarray(valid)]
    good = np.isfinite(prof_chi2)
    sep_grid, prof_chi2 = sep_grid[good], prof_chi2[good]
    sample_sep = np.asarray(sample_sep, float)
    sample_chi2 = np.asarray(sample_chi2, float)
    ref = min(prof_chi2.min(), sample_chi2.min())
    d_prof = (prof_chi2 - ref) / scale
    edges = _edges(sep_grid)
    idx = np.digitize(sample_sep, edges) - 1
    inside = (idx >= 0) & (idx < len(sep_grid))
    n_bin = np.bincount(idx[inside], minlength=len(sep_grid))
    d_chain = np.full(len(sep_grid), np.nan)
    for i in range(len(sep_grid)):
        sel = idx == i
        if sel.any():
            d_chain[i] = (sample_chi2[sel].min() - ref) / scale
    # posterior implied by the profile, and the MCMC histogram, on the same bins
    w = np.exp(-0.5 * d_prof) * (sep_grid if separation_prior == "area" else 1.0)
    area = _trapz(w, sep_grid)
    w_norm = w / area if area > 0 else w
    hist = n_bin / max(1, inside.sum()) / np.diff(edges)
    q_prof = _quantiles_from_density(sep_grid, w_norm)
    q_mcmc = [float(v) for v in np.percentile(sample_sep, [16, 50, 84])]
    sigma = 0.5 * (q_mcmc[2] - q_mcmc[0])
    core = d_prof < 1.0
    expected = w_norm * np.diff(edges) * max(1, inside.sum())
    missed = core & ((n_bin == 0) | (n_bin < deficit * expected))
    below = np.isfinite(d_chain) & (d_chain < d_prof - below_tol)
    return dict(label=label, sep=sep_grid, d_prof=d_prof, d_chain=d_chain, n_bin=n_bin, n_expected=expected, hist=hist,
                prof_density=w_norm, edges=edges, scale=scale, chi2_ref=ref,
                q_prof=q_prof, q_mcmc=q_mcmc, median_shift_sigma=(q_mcmc[1] - q_prof[1]) / sigma if sigma > 0 else np.nan,
                missed_seps=sep_grid[missed], below_seps=sep_grid[below],
                n_outside_grid=int((~inside).sum()), n_samples=len(sample_sep))


def comparison_table(comps):
    """One row per comparison (dict label -> result of compare_profile_mcmc)."""
    rows = []
    for lab, c in comps.items():
        rows.append(dict(label=lab, chi2_scale=c["scale"], n_samples=c["n_samples"],
                         mcmc_median=c["q_mcmc"][1], mcmc_lo=c["q_mcmc"][0], mcmc_hi=c["q_mcmc"][2],
                         profile_median=c["q_prof"][1], profile_lo=c["q_prof"][0], profile_hi=c["q_prof"][2],
                         median_shift_sigma=c["median_shift_sigma"],
                         n_missed_bins=len(c["missed_seps"]), n_profile_above_chain=len(c["below_seps"]),
                         chain_vs_profile_best=float(np.nanmin(c["d_chain"]) - np.nanmin(c["d_prof"]))))
    return pd.DataFrame(rows).set_index("label")


def report_comparison(comps, unit="px"):
    """Plain-language alerts for each comparison."""
    n_alert = 0
    for lab, c in comps.items():
        msgs = []
        if len(c["missed_seps"]):
            s = c["missed_seps"]
            msgs.append(f"the chain (almost) did not visit separations {s.min():.3g}-{s.max():.3g} {unit} "
                        f"({len(s)} bins, < 10% of the samples the profile predicts there), where the profile "
                        f"is within dchi2_scaled < 1 of the best fit: run longer chains or start walkers there")
        if len(c["below_seps"]):
            s = c["below_seps"]
            msgs.append(f"chain samples below the profile at {s.min():.3g}-{s.max():.3g} {unit}: the profile "
                        f"missed a minimum there (more angles / starts in the profile)")
        if np.isfinite(c["median_shift_sigma"]) and abs(c["median_shift_sigma"]) > 1:
            msgs.append(f"MCMC median {c['q_mcmc'][1]:.3g} {unit} vs {c['q_prof'][1]:.3g} {unit} implied by the "
                        f"profile ({c['median_shift_sigma']:+.1f} sigma): volume or prior effect")
        if c["n_outside_grid"]:
            msgs.append(f"{c['n_outside_grid']} samples outside the profile grid")
        if msgs:
            n_alert += 1
            print(f"*** {lab}:")
            for m in msgs:
                print(f"      - {m}")
        else:
            print(f"{lab}: chain and profile agree (MCMC {c['q_mcmc'][1]:.3g} "
                  f"[{c['q_mcmc'][0]:.3g}, {c['q_mcmc'][2]:.3g}] {unit}, profile "
                  f"{c['q_prof'][1]:.3g} [{c['q_prof'][0]:.3g}, {c['q_prof'][2]:.3g}] {unit})")
    print(f"\n{n_alert} of {len(comps)} with alerts" if n_alert else "\nNo alerts.")


def plot_comparison(comps, title="", ncol=4, xlabel="separation (px)", xscale=1.0):
    """
    Two panels per comparison: (top) the profile dchi2_scaled (line) and the lowest chi2 of the chain's
    samples per separation bin (dots; red squares: bins inside the valley that the chain did not visit); (bottom) the MCMC
    histogram against the posterior implied by the profile. xscale multiplies the separations (e.g.
    1000 for arcsec -> mas).
    """
    labs = list(comps)
    ncol = min(ncol, len(labs))
    nrow = int(np.ceil(len(labs) / ncol))
    fig, axes = plt.subplots(2 * nrow, ncol, figsize=(4.4 * ncol, 5.6 * nrow), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.2, 1] * nrow))
    for k, lab in enumerate(labs):
        c = comps[lab]
        r, col = divmod(k, ncol)
        a1, a2 = axes[2 * r, col], axes[2 * r + 1, col]
        x = c["sep"] * xscale
        a1.plot(x, c["d_prof"], "-", color="k", lw=1.5, label="TRF profile")
        a1.plot(x, c["d_chain"], "o", ms=4, color="tab:blue", label="chain: lowest χ² per bin")
        if len(c["missed_seps"]):
            m = np.isin(c["sep"], c["missed_seps"])
            a1.plot(x[m], np.nan_to_num(c["d_prof"][m]), "s", ms=8, mfc="none", mec="red", mew=1.5,
                    label="missed by the chain")
        for lev, ls in ((1.0, "--"), (4.0, ":")):
            a1.axhline(lev, color="0.4", ls=ls, lw=0.8)
        a1.set_yscale("symlog", linthresh=5.0)
        a1.set_ylim(bottom=-0.3)
        a1.set_title(str(lab), fontsize=10)
        a1.set_ylabel(r"$\Delta\chi^2$ (scaled)")
        a1.grid(alpha=0.3)
        a2.stairs(c["hist"] / xscale, c["edges"] * xscale, color="tab:blue", label="MCMC")
        a2.plot(x, c["prof_density"] / xscale, "-", color="k", label="from profile")
        for q, ls in ((c["q_mcmc"][1], "-"), (c["q_prof"][1], "--")):
            a2.axvline(q * xscale, color="tab:blue" if ls == "-" else "k", ls=ls, lw=0.8)
        a2.set_xlabel(xlabel)
        a2.set_ylabel("density")
        a2.grid(alpha=0.3)
        if k == 0:
            a1.legend(fontsize=7)
            a2.legend(fontsize=7)
    for k in range(len(labs), nrow * ncol):
        r, col = divmod(k, ncol)
        axes[2 * r, col].axis("off")
        axes[2 * r + 1, col].axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
    return fig


def sample_contours(ax, e, n, levels=(0.68, 0.95), bins=60, colors=("cyan", "magenta"), lim=None):
    """Contours enclosing the given fractions of the samples (e, n), e.g. MCMC samples on a profile map."""
    lim = lim if lim is not None else np.nanmax(np.abs(np.concatenate([e, n])))
    H, xe, ye = np.histogram2d(e, n, bins=bins, range=[[-lim, lim], [-lim, lim]])
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    lv = sorted({float(h[np.searchsorted(c, f)]) for f in levels})
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    if len(lv) >= 1 and np.any(H > 0):
        ax.contour(xc, yc, H.T, levels=lv, colors=list(colors)[:len(lv)][::-1], linewidths=1.5)
    return lv
