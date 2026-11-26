"""
joint_fit.py

Joint 2-star fit of all dithers at once.

Shared by every dither (they are the same two stars on the sky):
    sep    separation star 1 -> star 2, arcsec
    pa     position angle of star 2 from star 1, deg East of North
    ratio  flux ratio (flux of star 2 / total), the same filter in every dither
Per dither (they depend on the pointing, PSF and exposure):
    xcg, ycg  photocentre in the dither's cutout, px
    tf        total flux, ADU
    sky       background, ADU

Parameter vector: [sep, pa, ratio, xcg_1, ycg_1, tf_1, sky_1, ..., xcg_n, ycg_n, tf_n, sky_n]

For each dither, (sep, pa) are turned into that dither's pixel separation and
angle with its own WCS (CD matrix), so differences in orientation and pixel
scale between dithers are taken into account. The absolute WCS of each
dither is NOT used: only its rotation and scale, which are far more accurate.

The residuals of each dither come from Residuals_2star_python (penalty-free,
gain/read-noise weighted) with that dither's gain and read noise, divided by
sqrt(s_i), where s_i is the dither's error-rescaling factor (best 2-star
chi2 / dof, >= 1), so each dither is weighted by its real scatter.

The single-star alternative is the same with ratio = 0, i.e. the sum of the
dithers' own 1-star fits (sep and pa then have no meaning).
"""

import ctypes
import logging

import emcee
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

import trf_fitting as tf

DoublePtr = ctypes.POINTER(ctypes.c_double)
logging.getLogger("emcee").setLevel(logging.ERROR)      # convergence is reported by the notebook
N_SHARED = 3
N_PER = 4


class JointModel:
    n_shared = N_SHARED
    angle_idx = (1,)

    def __init__(self, lib, dds, scales):
        """
        lib    : ephsta_fit.EphstaLib
        dds    : list of dither dicts (dither_analysis.load_dither)
        scales : list of error-rescaling factors s_i (one per dither)
        """
        self.L = lib.lib
        tf.declare_residual_functions(self.L)
        self.dds = list(dds)
        self.n = len(self.dds)
        self.scales = np.asarray(scales, dtype=float)
        self.inv_sqrt_s = 1.0 / np.sqrt(self.scales)
        self._gain = ctypes.c_double.in_dll(self.L, "gain")
        self._ron = ctypes.c_double.in_dll(self.L, "ron")
        self.cd_inv = [np.linalg.inv(dd["cd_arcsec"]) for dd in self.dds]
        self.pixscale = float(np.mean([np.sqrt(abs(np.linalg.det(dd["cd_arcsec"]))) for dd in self.dds]))
        self.n_pixels_total = int(sum(dd["n_pixels"] for dd in self.dds))
        self._buf = [np.zeros(dd["width"] ** 2) for dd in self.dds]

    # --- geometry -----------------------------------------------------------
    def sky_to_pixel(self, i, sep, pa):
        """(distance px, theta deg) in dither i for a separation (arcsec) and PA (deg E of N)."""
        de, dn = sep * np.sin(np.radians(pa)), sep * np.cos(np.radians(pa))
        vx, vy = self.cd_inv[i] @ np.array([de, dn])
        return float(np.hypot(vx, vy)), float(np.degrees(np.arctan2(vy, vx)))

    def pixel_to_sky(self, i, distance, theta):
        """(sep arcsec, pa deg E of N) of a pixel separation/angle in dither i."""
        v = np.array([distance * np.cos(np.radians(theta)), distance * np.sin(np.radians(theta))])
        de, dn = self.dds[i]["cd_arcsec"] @ v
        return float(np.hypot(de, dn)), float(np.degrees(np.arctan2(de, dn)) % 360.0)

    # --- residuals ----------------------------------------------------------
    def _dither_residuals(self, i, xcg, ycg, tfl, sky, distance, theta, ratio):
        dd = self.dds[i]
        self._gain.value, self._ron.value = dd["gain"], dd["ron"]
        parms = np.array([xcg, ycg, tfl, theta, distance, ratio], dtype=np.float64)
        out = self._buf[i]
        self.L.Residuals_2star_python(parms.ctypes.data_as(DoublePtr), dd["image"].ctypes.data_as(DoublePtr),
                                      dd["width"], dd["psf"].ctypes.data_as(DoublePtr),
                                      dd["psf"].ctypes.data_as(DoublePtr), dd["psf_w"], dd["h_s"], float(sky),
                                      float(dd["aper_rad"]), out.ctypes.data_as(DoublePtr))
        return out * self.inv_sqrt_s[i]

    def residuals(self, p):
        """Scaled residuals of all dithers for the joint 2-star parameter vector p."""
        sep, pa, ratio = p[0], p[1], p[2]
        res = []
        for i in range(self.n):
            xcg, ycg, tfl, sky = p[N_SHARED + N_PER * i: N_SHARED + N_PER * (i + 1)]
            distance, theta = self.sky_to_pixel(i, sep, pa)
            res.append(self._dither_residuals(i, xcg, ycg, tfl, sky, distance, theta, ratio))
        return np.concatenate(res)

    def chi2(self, p):
        """Scaled chi2 (sum over dithers of chi2_i / s_i)."""
        return float(np.sum(self.residuals(p) ** 2))

    def chi2_per_dither(self, p, scaled=False):
        """Plain (or scaled) chi2 of each dither for the joint parameters."""
        sep, pa, ratio = p[0], p[1], p[2]
        out = []
        for i in range(self.n):
            xcg, ycg, tfl, sky = p[N_SHARED + N_PER * i: N_SHARED + N_PER * (i + 1)]
            distance, theta = self.sky_to_pixel(i, sep, pa)
            r = self._dither_residuals(i, xcg, ycg, tfl, sky, distance, theta, ratio)
            out.append(float(np.sum(r ** 2)) * (1.0 if scaled else self.scales[i]))
        return np.array(out)

    # --- parameter vectors --------------------------------------------------
    def vector(self, sep, pa, ratio, nuisances):
        """nuisances: list of (xcg, ycg, tf, sky), one per dither."""
        return np.concatenate([[sep, pa, ratio], np.ravel(nuisances)])

    def split(self, p):
        return p[0], p[1], p[2], np.asarray(p[N_SHARED:]).reshape(self.n, N_PER)

    def labels(self):
        lab = ["sep", "pa", "ratio"]
        for dd in self.dds:
            lab += [f"{k}_{dd['dither']}" for k in ("xcg", "ycg", "tf", "sky")]
        return lab

    def bounds(self, p0, *, sep_range, ratio_range, xy_window, tf_range, sky_range):
        """Box bounds: sep_range in arcsec, ratio_range absolute; nuisance windows around p0."""
        lo = [sep_range[0], p0[1] - 360.0, ratio_range[0]]
        hi = [sep_range[1], p0[1] + 360.0, ratio_range[1]]
        _, _, _, nu = self.split(p0)
        for xcg, ycg, tfl, sky in nu:
            lo += [xcg - xy_window, ycg - xy_window, tfl * tf_range[0], sky * sky_range[0]]
            hi += [xcg + xy_window, ycg + xy_window, tfl * tf_range[1], sky * sky_range[1]]
        return np.array(lo), np.array(hi)


# ---------------------------------------------------------------------------
# Joint TRF
# ---------------------------------------------------------------------------

def fit(model, p0, bounds_kw, fixed=None):
    """
    Joint TRF from p0. fixed: optional dict {0: sep, 1: pa} to hold the
    separation and/or PA fixed (for the profile map).
    Returns dict: p (full vector), chi2 (scaled), success, nfev.
    """
    lo, hi = model.bounds(p0, **bounds_kw)
    free = np.ones(len(p0), bool)
    pf = np.array(p0, float)
    for k, v in (fixed or {}).items():
        free[k] = False
        pf[k] = v

    def res(x):
        q = pf.copy()
        q[free] = x
        return model.residuals(q)

    x0 = np.clip(pf[free], lo[free] + 1e-9 * (hi[free] - lo[free]), hi[free] - 1e-9 * (hi[free] - lo[free]))
    r = least_squares(res, x0, bounds=(lo[free], hi[free]), method="trf", x_scale="jac")
    p = pf.copy()
    p[free] = r.x
    for k in getattr(model, "angle_idx", (1,)):
        p[k] %= 360.0
    return dict(p=p, chi2=float(np.sum(r.fun ** 2)), success=bool(r.success), nfev=int(r.nfev), jac=r.jac,
                free=free)


def multistart(model, nuisances, starts, bounds_kw, verbose=True):
    """
    Joint TRF from several (sep, pa, ratio) starts, all with the same per-
    dither nuisance start values. Returns the list of results sorted by chi2.
    """
    out = []
    for k, (label, sep, pa, ratio) in enumerate(starts):
        r = fit(model, model.vector(sep, pa, ratio, nuisances), bounds_kw)
        r["start"] = label
        out.append(r)
        if verbose:
            print(f"  start {k+1:2d}/{len(starts)} ({label}): sep {1000*r['p'][0]:6.1f} mas, PA {r['p'][1]:6.1f}, "
                  f"ratio {r['p'][2]:.3f}, scaled chi2 {r['chi2']:.2f}")
    return sorted(out, key=lambda r: r["chi2"])


def errors_from_jacobian(result):
    """
    1-sigma errors of the free parameters from the TRF Jacobian (the residuals
    are already scaled, so no further rescaling). Returns a full-length array
    (NaN for fixed parameters).
    """
    J = result["jac"]
    try:
        cov = np.linalg.pinv(J.T @ J)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(J.shape[1], np.nan)
    full = np.full(len(result["p"]), np.nan)
    full[result["free"]] = err
    return full


def one_star_chi2(model, one_star_fits):
    """Scaled chi2 of the single-star alternative: sum of each dither's 1-star chi2 / s_i."""
    return float(np.sum(np.asarray(one_star_fits) / model.scales))


def significance(chi2_simple, chi2_complex, dof):
    """Likelihood-ratio test on scaled chi2 values: delta chi2, p-value, and the
    equivalent Gaussian sigma."""
    from scipy.stats import norm
    d = chi2_simple - chi2_complex
    p = float(chi2_dist.sf(max(d, 0.0), dof))
    sigma = float(norm.isf(p / 2)) if p > 0 else np.inf
    return dict(delta_chi2=d, dof=dof, p_value=p, sigma=sigma)


# ---------------------------------------------------------------------------
# Profile map
# ---------------------------------------------------------------------------

def profile_map(model, p_best, bounds_kw, seps, pas, ratio_starts=(0.05, 0.3), verbose=True):
    """
    Best scaled chi2 at each (sep, pa) with the flux ratio and every
    dither's photocentre, flux and sky refitted. Each point is fitted from the
    joint best fit, from the previous grid point's solution, and from the
    joint best fit with the ratio reset to each value of ratio_starts; the
    lowest chi2 is kept. Returns (chi2[i_sep, i_pa], ratio[i_sep, i_pa]).
    """
    chi2 = np.full((len(seps), len(pas)), np.nan)
    ratio = np.full_like(chi2, np.nan)
    lo_r, hi_r = bounds_kw["ratio_range"]
    prev = None
    for i, s in enumerate(seps):
        for j, a in enumerate(pas):
            starts = [p_best.copy()] + ([prev.copy()] if prev is not None else [])
            for r0 in ratio_starts:
                q = p_best.copy()
                q[2] = np.clip(r0, lo_r, hi_r)
                starts.append(q)
            best = None
            for q in starts:
                q[0], q[1] = s, a
                r = fit(model, q, bounds_kw, fixed={0: s, 1: a})
                if best is None or r["chi2"] < best["chi2"]:
                    best = r
            prev = best["p"]
            chi2[i, j], ratio[i, j] = best["chi2"], best["p"][2]
        if verbose:
            print(f"  sep {1000*s:6.1f} mas done (best scaled chi2 {np.nanmin(chi2[i]):.2f})")
    return chi2, ratio


# ---------------------------------------------------------------------------
# Joint MCMC
# ---------------------------------------------------------------------------

class SkyCartesianMap:
    """
    Shared (separation, PA) pairs of a joint model <-> sky offsets
    (dE, dN) = sep * (sin PA, cos PA), the parameters the MCMC walkers move
    in (no singularity at separation 0). PAs coming back are put within
    +-180 deg of the reference (the TRF best fit). Works on single vectors
    and on arrays (..., ndim).
    """

    def __init__(self, model, p_ref):
        self.pairs = [(0, 1)] if model.n_shared == N_SHARED else [(0, 1), (3, 4)]   # (sep index, PA index)
        self.ref = [float(p_ref[ia]) for _, ia in self.pairs]

    def to_cart(self, p):
        q = np.array(p, dtype=float, copy=True)
        for is_, ia in self.pairs:
            sep, a = q[..., is_].copy(), np.radians(q[..., ia])
            q[..., is_], q[..., ia] = sep * np.sin(a), sep * np.cos(a)
        return q

    def to_polar(self, q):
        p = np.array(q, dtype=float, copy=True)
        for (is_, ia), ref in zip(self.pairs, self.ref):
            de, dn = p[..., is_].copy(), p[..., ia].copy()
            p[..., is_] = np.hypot(de, dn)
            p[..., ia] = ref + (np.degrees(np.arctan2(de, dn)) - ref + 180.0) % 360.0 - 180.0
        return p

    def jacobian(self, p):
        """d(cartesian)/d(polar) at p (PA in degrees), to carry the TRF covariance over to (dE, dN)."""
        T = np.eye(len(p))
        for is_, ia in self.pairs:
            sep, a = p[is_], np.radians(p[ia])
            T[is_, is_], T[is_, ia] = np.sin(a), sep * np.cos(a) * np.pi / 180.0
            T[ia, is_], T[ia, ia] = np.cos(a), -sep * np.sin(a) * np.pi / 180.0
        return T


def make_log_posterior(model, p_ref, bounds_kw, extra_prior=None):
    """
    Uniform priors from model.bounds around p_ref (polar parameters);
    likelihood -0.5 * scaled chi2. extra_prior(p) -> bool adds conditions
    that cannot be boxes (e.g. mu2 + mu3 and the star 2 - star 3 separation
    of the 3-star model).
    """
    lo, hi = model.bounds(p_ref, **bounds_kw)

    def logp(p):
        if np.any(p < lo) or np.any(p > hi):
            return -np.inf
        if extra_prior is not None and not extra_prior(p):
            return -np.inf
        c = model.chi2(p)
        return -0.5 * c if np.isfinite(c) else -np.inf

    return logp, (lo, hi)


def run_mcmc(model, trf_result, bounds_kw, n_walkers, n_steps, seed=None, start_cov_factor=0.1, extra_prior=None,
             thin_by=1, chunk=None, verbose=False, cartesian=True, separation_prior="uniform"):
    """
    emcee on all joint parameters (2-star JointModel or 3-star JointModel3).

    - Sampling: the shared separations and PAs are sampled as sky offsets
      (dE, dN) of each companion from star 1 (SkyCartesianMap); the priors
      stay in (separation, PA) and the returned PolarSampler gives chains in
      the usual polar parameters.
    - separation_prior: "uniform" (default) = flat in separation and PA (the
      log-posterior gets -log(separation) per companion, the Jacobian of
      (dE, dN) -> (separation, PA)); "area" = flat in (dE, dN), i.e. density
      proportional to the separation (see mcmc_fitting, "Separation prior").
    - Moves: differential evolution (DEMove 80%, DESnookerMove 20%), which mix
      much faster than the stretch move in ~50-70 correlated dimensions.
    - Start: Gaussian with start_cov_factor x the TRF covariance (carried over
      to (dE, dN)) around the TRF best fit; walkers outside the prior are redrawn.
    - thin_by: store every thin_by-th step (memory for large models);
      chunk: run in chunks of this many steps, printing progress if verbose.
    cartesian=False samples (separation, PA) directly (previous behaviour).
    """
    import mcmc_fitting as mf

    p_best = np.asarray(trf_result["p"], dtype=float)
    logp, _ = make_log_posterior(model, p_best, bounds_kw, extra_prior)
    rng = np.random.default_rng(seed)
    ndim = len(p_best)
    J = trf_result["jac"]
    cov = np.linalg.pinv(J.T @ J) * start_cov_factor
    cov = 0.5 * (cov + cov.T)
    free = trf_result["free"]
    full_cov = np.diag(np.full(ndim, 1e-12))
    full_cov[np.ix_(free, free)] = cov + 1e-12 * np.eye(free.sum())

    sep_pairs = [(ia, is_) for is_, ia in SkyCartesianMap(model, p_best).pairs]     # (angle, separation) indices
    if cartesian:
        smap = SkyCartesianMap(model, p_best)
        T = smap.jacobian(p_best)
        full_cov = T @ full_cov @ T.T
        q_best = smap.to_cart(p_best)

        def logq(q):
            p = smap.to_polar(q)
            lp = logp(p)
            return lp + mf.separation_log_jacobian(p, sep_pairs, separation_prior, True) if np.isfinite(lp) else lp
    else:
        smap, q_best = None, p_best

        def logq(p):
            lp = logp(p)
            return lp + mf.separation_log_jacobian(p, sep_pairs, separation_prior, False) if np.isfinite(lp) else lp

    if not np.isfinite(logq(q_best)):
        raise ValueError("the joint TRF best fit is outside the MCMC prior; check the bounds and constraints")
    full_cov = 0.5 * (full_cov + full_cov.T)
    p0 = rng.multivariate_normal(q_best, full_cov, size=n_walkers, check_valid="ignore", method="eigh")
    for _ in range(200):
        bad = [k for k in range(n_walkers) if not np.isfinite(logq(p0[k]))]
        if not bad:
            break
        p0[bad] = rng.multivariate_normal(q_best, 0.25 * full_cov, size=len(bad), check_valid="ignore", method="eigh")
    else:
        raise RuntimeError(f"{len(bad)} walkers could not be placed inside the prior")

    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(n_walkers, ndim, logq, moves=moves)
    chunk = chunk or n_steps
    state, done = p0, 0
    import time
    t0 = time.time()
    while done < n_steps:
        n = max(thin_by, min(chunk, n_steps - done))
        state = sampler.run_mcmc(state, n // thin_by, thin_by=thin_by, progress=False)
        done += (n // thin_by) * thin_by
        if verbose:
            el = time.time() - t0
            stored = sampler.get_chain()
            tau_now = thin_by * np.nanmax(sampler.get_autocorr_time(quiet=True, discard=int(0.3 * len(stored))))
            print(f"  {done:6d} steps, {el / 60:5.1f} min (about {el / done * (n_steps - done) / 60:4.1f} min left), "
                  f"acceptance {sampler.acceptance_fraction.mean():.2f}, max tau so far ~{tau_now:.0f} steps")
    # get_log_prob() of the returned sampler: -0.5 * scaled chi2 (the separation-prior term removed)
    corr = lambda c: mf.separation_log_jacobian_batch(c, sep_pairs, separation_prior, cartesian)
    return mf.PolarSampler(sampler, smap.to_polar if cartesian else (lambda c: c), corr)


# ---------------------------------------------------------------------------
# Helpers for the notebook
# ---------------------------------------------------------------------------

def nuisances_from_trf(trf_result):
    """(xcg, ycg, tf, sky) of a dither's 2-star TRF best fit (order of trf_fitting.LABELS_2STAR)."""
    x = dict(zip(tf.LABELS_2STAR, trf_result["trf2"].x))
    return x["xcg"], x["ycg"], x["tf"], x["sky"]


def distinct_solutions(results, sep_tol=0.003, pa_tol=15.0, ratio_tol=0.03):
    """
    Merge multistart results that converged to the same place. Two solutions
    are the same if sep, PA and ratio all agree within the tolerances (an
    equal-flux pair with PAs 180 deg apart is the same pair). Returns a
    DataFrame sorted by chi2 with the number of starts that reached each one.
    """
    import pandas as pd
    rows = []
    for r in sorted(results, key=lambda r: r["chi2"]):
        sep, pa, ratio = r["p"][:3]
        for row in rows:
            dpa = abs((pa - row["pa"] + 180) % 360 - 180)
            if ratio > 0.5 - ratio_tol and row["ratio"] > 0.5 - ratio_tol:
                dpa = min(dpa, abs((pa - row["pa"]) % 360 - 180))
            if abs(sep - row["sep"]) < sep_tol and dpa < pa_tol and abs(ratio - row["ratio"]) < ratio_tol:
                row["n_starts"] += 1
                row["starts"].add(r["start"])
                break
        else:
            rows.append(dict(sep=sep, pa=pa, ratio=ratio, chi2=r["chi2"], n_starts=1, starts={r["start"]},
                             result=r))
    t = pd.DataFrame(rows)
    t["delta_chi2"] = t["chi2"] - t["chi2"].min()
    t["sep_mas"] = 1000 * t["sep"]
    t["starts"] = t["starts"].map(lambda s: ", ".join(sorted(s)))
    return t


def sky_offset(sep, pa):
    """(dE, dN) of star 2 from star 1, arcsec."""
    return sep * np.sin(np.radians(pa)), sep * np.cos(np.radians(pa))


def plot_profile(ax, seps, pas, dchi2, markers=(), vmax=25.0, title=""):
    """
    Profile delta chi2 over the companion's offset from star 1 (East to the
    left, North up, mas). markers: list of (label, sep_arcsec, pa_deg, style dict).
    The map is drawn in polar cells (separation x PA).
    """
    s_edges = np.concatenate([[seps[0] - 0.5 * (seps[1] - seps[0])], 0.5 * (seps[1:] + seps[:-1]),
                              [seps[-1] + 0.5 * (seps[-1] - seps[-2])]])
    s_edges = np.clip(s_edges, 0, None)
    dpa = pas[1] - pas[0]
    a_edges = np.concatenate([pas - dpa / 2, [pas[-1] + dpa / 2]])
    S, A = np.meshgrid(1000 * s_edges, np.radians(a_edges), indexing="ij")
    E, N = S * np.sin(A), S * np.cos(A)
    im = ax.pcolormesh(E, N, np.clip(dchi2, 0, vmax), cmap="viridis_r", vmin=0, vmax=vmax, shading="flat")
    for label, s, a, style in markers:
        e, n = sky_offset(np.atleast_1d(s), np.atleast_1d(a))
        ax.plot(1000 * e, 1000 * n, ls="none", label=label, **style)
    lim = 1000 * s_edges[-1]
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("ΔE of star 2 from star 1 (mas)")
    ax.set_ylabel("ΔN (mas)")
    ax.set_title(title)
    return im


def save_chain(path, sampler, labels, burn, thin=1, extra=None):
    """Save the joint MCMC chain (npz) with labels and burn-in."""
    np.savez_compressed(path, chain=sampler.get_chain(), log_prob=sampler.get_log_prob(), log_prob_kind="likelihood",
                        labels=np.array(labels), burn=burn, thin=thin, **(extra or {}))


# ---------------------------------------------------------------------------
# Joint 3-star model
# ---------------------------------------------------------------------------

N_SHARED3 = 6


class JointModel3(JointModel):
    """
    Joint 3-star fit. Shared by every dither (sky frame, relative to star 1,
    as in Param_equations_3star):
        sep12, pa12, mu2   star 2: separation (arcsec), PA (deg E of N), flux fraction F2/F_total
        sep13, pa13, mu3   star 3: same
    Per dither: xcg, ycg, tf, sky.
    Parameter vector: [sep12, pa12, mu2, sep13, pa13, mu3, xcg_1, ycg_1, tf_1, sky_1, ...]
    Residuals: Residuals_3star_python (penalty-free) with each dither's PSF,
    gain and read noise, divided by sqrt(s_i) (s_i: the dither's 3-star
    error-rescaling factor).
    """
    n_shared = N_SHARED3
    angle_idx = (1, 4)

    def __init__(self, lib, dds, scales):
        super().__init__(lib, dds, scales)
        self.L.Residuals_3star_python.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, DoublePtr, DoublePtr,
                                                  DoublePtr, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                                  ctypes.c_double, DoublePtr]
        self.L.Residuals_3star_python.restype = None

    def _dither_residuals3(self, i, xcg, ycg, tfl, sky, d2, t2, mu2, d3, t3, mu3):
        dd = self.dds[i]
        self._gain.value, self._ron.value = dd["gain"], dd["ron"]
        parms = np.array([xcg, ycg, tfl, t2, d2, mu2, t3, d3, mu3], dtype=np.float64)
        out = self._buf[i]
        psf = dd["psf"].ctypes.data_as(DoublePtr)
        self.L.Residuals_3star_python(parms.ctypes.data_as(DoublePtr), dd["image"].ctypes.data_as(DoublePtr),
                                      dd["width"], psf, psf, psf, dd["psf_w"], dd["h_s"], float(sky),
                                      float(dd["aper_rad"]), out.ctypes.data_as(DoublePtr))
        return out * self.inv_sqrt_s[i]

    def _per_dither(self, p, i):
        s12, a12, mu2, s13, a13, mu3 = p[:N_SHARED3]
        xcg, ycg, tfl, sky = p[N_SHARED3 + N_PER * i: N_SHARED3 + N_PER * (i + 1)]
        d2, t2 = self.sky_to_pixel(i, s12, a12)
        d3, t3 = self.sky_to_pixel(i, s13, a13)
        return self._dither_residuals3(i, xcg, ycg, tfl, sky, d2, t2, mu2, d3, t3, mu3)

    def residuals(self, p):
        return np.concatenate([self._per_dither(p, i) for i in range(self.n)])

    def chi2_per_dither(self, p, scaled=False):
        return np.array([float(np.sum(self._per_dither(p, i) ** 2)) * (1.0 if scaled else self.scales[i])
                         for i in range(self.n)])

    def vector(self, shared, nuisances):
        """shared = (sep12, pa12, mu2, sep13, pa13, mu3); nuisances: list of (xcg, ycg, tf, sky)."""
        return np.concatenate([np.asarray(shared, float), np.ravel(nuisances)])

    def split(self, p):
        return np.asarray(p[:N_SHARED3]), np.asarray(p[N_SHARED3:]).reshape(self.n, N_PER)

    def labels(self):
        lab = ["sep12", "pa12", "mu2", "sep13", "pa13", "mu3"]
        for dd in self.dds:
            lab += [f"{k}_{dd['dither']}" for k in ("xcg", "ycg", "tf", "sky")]
        return lab

    def bounds(self, p0, *, sep12_range, sep13_range, ratio_range, xy_window, tf_range, sky_range):
        lo = [sep12_range[0], p0[1] - 360.0, ratio_range[0], sep13_range[0], p0[4] - 360.0, ratio_range[0]]
        hi = [sep12_range[1], p0[1] + 360.0, ratio_range[1], sep13_range[1], p0[4] + 360.0, ratio_range[1]]
        _, nu = self.split(p0)
        for xcg, ycg, tfl, sky in nu:
            lo += [xcg - xy_window, ycg - xy_window, tfl * tf_range[0], sky * sky_range[0]]
            hi += [xcg + xy_window, ycg + xy_window, tfl * tf_range[1], sky * sky_range[1]]
        return np.array(lo), np.array(hi)

    def separation_23(self, p):
        """Sky distance between star 2 and star 3 (arcsec)."""
        e2, n2 = sky_offset(p[0], p[1])
        e3, n3 = sky_offset(p[3], p[4])
        return float(np.hypot(e3 - e2, n3 - n2))


def nuisances_from_trf3(trf_result):
    """(xcg, ycg, tf, sky) of a dither's 3-star TRF best fit."""
    x = dict(zip(tf.LABELS_3STAR, trf_result["trf3"].x))
    return x["xcg"], x["ycg"], x["tf"], x["sky"]


def shared3_from_trf(model3, i, trf_result):
    """A dither's 3-star TRF solution as the shared sky parameters (sep12, pa12, mu2, sep13, pa13, mu3)."""
    x = dict(zip(tf.LABELS_3STAR, trf_result["trf3"].x))
    s12, a12 = model3.pixel_to_sky(i, x["d2"], x["theta2"])
    s13, a13 = model3.pixel_to_sky(i, x["d3"], x["theta3"])
    return (s12, a12, x["mu2"], s13, a13, x["mu3"])


def multistart3(model3, nuisances, starts, bounds_kw, verbose=True):
    """Joint 3-star TRF from several shared starts [(label, (sep12, pa12, mu2, sep13, pa13, mu3))]."""
    out = []
    for k, (label, sh) in enumerate(starts):
        r = fit(model3, model3.vector(sh, nuisances), bounds_kw)
        r["start"] = label
        out.append(r)
        if verbose:
            p = r["p"]
            print(f"  start {k+1:2d}/{len(starts)} ({label}): sep12 {1000*p[0]:6.1f} mas, PA12 {p[1]:6.1f}, "
                  f"mu2 {p[2]:.3f} | sep13 {1000*p[3]:6.1f} mas, PA13 {p[4]:6.1f}, mu3 {p[5]:.3f} | "
                  f"chi2 {r['chi2']:.2f}")
    return sorted(out, key=lambda r: r["chi2"])
