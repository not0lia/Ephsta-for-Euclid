"""
mcmc_fitting.py

MCMC (emcee) fits of the 1-, 2- and 3-star models around a best-fit
solution (amoeba or TRF).

The likelihood is -0.5 * chi2, with chi2 from the penalty-free C functions
Residuals_2star_python / Residuals_3star_python (the same pure chi2 as TRF
and Chi_square_sized). They use the library's `gain` and `ron` globals: set
them for the dither before sampling. Bounds are enforced as uniform priors:
log_prior is 0 inside the allowed region and -inf outside.

EVERY constraint is an argument with no default value: the separation
range, the flux-ratio range, the maximum total flux fraction of the 3-star
model, the minimum separation between stars, and the windows around the
starting point. They are set per event in the notebook.

The 1-star model is the 2-star model with ratio = 0 (no C change needed).

Error rescaling
---------------
When the best fit has a reduced chi2 far above 1 (crowded fields, PSF
mismatch), the pixel errors are underestimated and a likelihood of
-0.5 * chi2 gives posteriors that are far too narrow. With chi2_scale = s,
the likelihood is -0.5 * chi2 / s; s = (best chi2) / (degrees of freedom)
rescales the errors so the best fit has reduced chi2 = 1. chi2_scale = 1
is the plain likelihood.

Parameter vectors
-----------------
1-star: [xcg, ycg, tf, sky]
2-star: [xcg, ycg, tf, theta, distance, ratio, sky]
3-star: [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky]

Cartesian sampling
------------------
The walkers of the 2- and 3-star models move in CARTESIAN offsets of each
companion from star 1, (dx, dy) = distance * (cos theta, sin theta), not in
(theta, distance). The polar form has a coordinate singularity at
distance = 0: there a change of theta barely moves the star, so in the
blended regime (distance < 1 px) polar chains mix poorly and give theta
posteriors shaped by the parametrization. (dx, dy) has no singularity.

Everything outside the sampler stays polar: the priors (distance ranges,
theta window, ratio ranges, star 2 - star 3 separation) are written in the
polar parameters and checked after converting each proposal; the C residual
functions take (theta, distance); and the sampler returned by run_mcmc is
wrapped (PolarSampler) so that get_chain() gives polar samples. Summaries,
saved chains, corner plots and the notebooks are therefore unchanged.

Separation prior
----------------
Moving the walkers in (dx, dy) does not by itself fix the prior: a prior
that is flat in (dx, dy) has, in polar terms, a density proportional to the
distance (as for a companion at a random position on the sky). When the
pair is not resolved, the data only constrain ratio x distance^2 and this
prior pushes the posterior towards wider, fainter companions.
separation_prior chooses the prior, independently of the sampling space:
  "uniform" (default): flat in distance and theta. With Cartesian sampling
                       the log-posterior gets -log(distance) per companion
                       (the Jacobian of (dx, dy) -> (theta, distance)).
  "area":              flat in (dx, dy), i.e. density proportional to distance.

The autocorrelation times (tau) are those of the sampled (Cartesian)
parameters, which is what governs convergence.
"""

import ctypes
import logging

import emcee
import numpy as np

from trf_fitting import LABELS_1STAR, LABELS_2STAR, LABELS_3STAR, declare_residual_functions

DoublePtr = ctypes.POINTER(ctypes.c_double)


# ---------------------------------------------------------------------------
# Geometry (same as Param_equations / Param_equations_3star)
# ---------------------------------------------------------------------------

def star_positions_2star_batch(samples):
    """
    Star 1 and star 2 offsets (px) from the cutout's central pixel for an
    array of 2-star parameter sets (N, 7): [xcg, ycg, tf, theta, distance, ratio, sky].
    Returns (x1, y1), (x2, y2).
    """
    samples = np.atleast_2d(samples)
    xcg, ycg, tf, theta, distance, ratio = samples[:, :6].T
    t = np.radians(theta)
    d1, d2 = ratio * distance, (1.0 - ratio) * distance
    return (xcg - d1 * np.cos(t), ycg - d1 * np.sin(t)), (xcg + d2 * np.cos(t), ycg + d2 * np.sin(t))


def star_positions_3star_batch(samples):
    """
    Star 1, 2, 3 offsets (px) from the cutout's central pixel for an array of
    3-star parameter sets (N, 9 or 10): [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, (sky)].
    Returns (x1, y1), (x2, y2), (x3, y3).
    """
    samples = np.atleast_2d(samples)
    xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3 = samples[:, :9].T
    t2, t3 = np.radians(theta2), np.radians(theta3)
    x1 = xcg - (mu2 * d2 * np.cos(t2) + mu3 * d3 * np.cos(t3))
    y1 = ycg - (mu2 * d2 * np.sin(t2) + mu3 * d3 * np.sin(t3))
    return (x1, y1), (x1 + d2 * np.cos(t2), y1 + d2 * np.sin(t2)), (x1 + d3 * np.cos(t3), y1 + d3 * np.sin(t3))


# ---------------------------------------------------------------------------
# Polar <-> Cartesian (companions of the 2- and 3-star models)
# ---------------------------------------------------------------------------

POLAR_PAIRS = {2: [(3, 4)], 3: [(3, 4), (6, 7)]}         # (theta index, distance index)
CARTESIAN_LABELS = {
    2: ["xcg", "ycg", "tf", "dx", "dy", "ratio", "sky"],
    3: ["xcg", "ycg", "tf", "dx2", "dy2", "mu2", "dx3", "dy3", "mu3", "sky"],
}


def wrap_angle(theta, ref):
    """theta (deg) moved by multiples of 360 to within +-180 of ref."""
    return ref + (np.asarray(theta) - ref + 180.0) % 360.0 - 180.0


class CartesianMap:
    """
    Converts 2- or 3-star parameter vectors between the polar form
    (theta, distance) and the Cartesian form (dx, dy) used for sampling.
    Angles coming back from Cartesian are put within +-180 deg of the
    reference angles (those of the start point), so that they fall inside
    the theta window of the prior and stay continuous in the chains.
    Works on single vectors and on arrays of any shape (..., ndim).
    """

    def __init__(self, model, x_ref):
        self.pairs = POLAR_PAIRS[model]
        self.ref = [float(x_ref[it]) for it, _ in self.pairs]

    def to_cart(self, p):
        q = np.array(p, dtype=float, copy=True)
        for (it, id_), _ in zip(self.pairs, self.ref):
            t, d = np.radians(q[..., it]), q[..., id_].copy()
            q[..., it], q[..., id_] = d * np.cos(t), d * np.sin(t)
        return q

    def to_polar(self, q):
        p = np.array(q, dtype=float, copy=True)
        for (it, id_), ref in zip(self.pairs, self.ref):
            dx, dy = p[..., it].copy(), p[..., id_].copy()
            p[..., it] = wrap_angle(np.degrees(np.arctan2(dy, dx)), ref)
            p[..., id_] = np.hypot(dx, dy)
        return p

    def scatter_to_cart(self, p0, scatter):
        """Walker spread in (dx, dy) from a spread in (theta [deg], distance)."""
        sc = np.array(scatter, dtype=float, copy=True)
        for it, id_ in self.pairs:
            s = np.hypot(sc[id_], p0[id_] * np.radians(sc[it]))
            sc[it] = sc[id_] = max(s, 1e-3)
        return sc


class PolarSampler:
    """
    Wraps an emcee sampler that ran in Cartesian (or any transformed)
    parameters, so that get_chain() returns the polar parameters. The other
    attributes used by the pipeline are passed through; `.sampler` is the
    raw emcee sampler (Cartesian chain).

    get_log_prob() returns the log-posterior *in the polar parameters*
    without the separation-prior term (log_correction), i.e.
    -0.5 * chi2 / chi2_scale for every sample inside the prior, as the
    saved files and chi2_best assume. The sampler itself used the full
    log-posterior (with the Jacobian / separation-prior term).
    """

    def __init__(self, sampler, to_polar, log_correction=None):
        self.sampler = sampler
        self._to_polar = to_polar
        self._log_correction = log_correction

    def get_chain(self, **kw):
        return self._to_polar(self.sampler.get_chain(**kw))

    def get_log_prob(self, **kw):
        lp = self.sampler.get_log_prob(**kw)
        if self._log_correction is None:
            return lp
        return lp - self._log_correction(self.get_chain(**kw))

    def get_autocorr_time(self, **kw):
        return self.sampler.get_autocorr_time(**kw)

    @property
    def acceptance_fraction(self):
        return self.sampler.acceptance_fraction

    @property
    def iteration(self):
        return self.sampler.iteration

    def __getattr__(self, name):              # anything else: the raw sampler
        return getattr(self.sampler, name)


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def _in(v, rng):
    return rng[0] <= v <= rng[1]


def prior_bounds_1star(x0, *, xy_window, tf_mult, sky_mult):
    xcg0, ycg0, tf0, sky0 = x0
    return dict(xcg=(xcg0 - xy_window, xcg0 + xy_window), ycg=(ycg0 - xy_window, ycg0 + xy_window),
                tf=(tf0 * tf_mult[0], tf0 * tf_mult[1]), sky=(sky0 * sky_mult[0], sky0 * sky_mult[1]))


def prior_bounds_2star(x0, *, xy_window, tf_mult, sky_mult, theta_halfwidth, distance_range, ratio_range):
    b = prior_bounds_1star([x0[0], x0[1], x0[2], x0[6]], xy_window=xy_window, tf_mult=tf_mult, sky_mult=sky_mult)
    b.update(theta=(x0[3] - theta_halfwidth, x0[3] + theta_halfwidth),
             distance=tuple(distance_range), ratio=tuple(ratio_range))
    return b


def prior_bounds_3star(x0, *, xy_window, tf_mult, sky_mult, theta_halfwidth, distance_range, distance_range_star3,
                       ratio_range, max_total_ratio, min_star_separation):
    """d2 (star 1 -> star 2) in distance_range, d3 (star 1 -> star 3) in distance_range_star3."""
    b = prior_bounds_1star([x0[0], x0[1], x0[2], x0[9]], xy_window=xy_window, tf_mult=tf_mult, sky_mult=sky_mult)
    b.update(theta2=(x0[3] - theta_halfwidth, x0[3] + theta_halfwidth), d2=tuple(distance_range),
             mu2=tuple(ratio_range),
             theta3=(x0[6] - theta_halfwidth, x0[6] + theta_halfwidth), d3=tuple(distance_range_star3),
             mu3=tuple(ratio_range),
             max_total_ratio=max_total_ratio, min_star_separation=min_star_separation)
    return b


def separation_23(p):
    """Distance (px) between star 2 and star 3 of 3-star parameter vector(s)."""
    (x1, y1), (x2, y2), (x3, y3) = star_positions_3star_batch(np.asarray(p))
    return np.hypot(x3 - x2, y3 - y2)


def log_prior_1star(p, b):
    xcg, ycg, tf, sky = p
    ok = _in(xcg, b["xcg"]) and _in(ycg, b["ycg"]) and _in(tf, b["tf"]) and _in(sky, b["sky"])
    return 0.0 if ok else -np.inf


def log_prior_2star(p, b):
    xcg, ycg, tf, theta, distance, ratio, sky = p
    ok = (_in(xcg, b["xcg"]) and _in(ycg, b["ycg"]) and _in(tf, b["tf"]) and _in(sky, b["sky"])
          and _in(theta, b["theta"]) and _in(distance, b["distance"]) and _in(ratio, b["ratio"]))
    return 0.0 if ok else -np.inf


def log_prior_3star(p, b):
    """Box priors (d2 and d3 measured from star 1, each with its own range),
    mu2 + mu3 < max_total_ratio, and star 2 and star 3 at least
    min_star_separation apart (star 1 is kept away from the others by the
    lower ends of the d2 and d3 ranges)."""
    xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky = p
    ok = (_in(xcg, b["xcg"]) and _in(ycg, b["ycg"]) and _in(tf, b["tf"]) and _in(sky, b["sky"])
          and _in(theta2, b["theta2"]) and _in(d2, b["d2"]) and _in(mu2, b["mu2"])
          and _in(theta3, b["theta3"]) and _in(d3, b["d3"]) and _in(mu3, b["mu3"])
          and mu2 + mu3 < b["max_total_ratio"])
    if not ok:
        return -np.inf
    return 0.0 if separation_23(p)[0] >= b["min_star_separation"] else -np.inf


# ---------------------------------------------------------------------------
# Posteriors
# ---------------------------------------------------------------------------

def _chi2_2star(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad, p6, sky):
    parms = np.ascontiguousarray(p6, dtype=np.float64)
    residual = np.zeros(width * width, dtype=np.float64)
    ephsta.Residuals_2star_python(parms.ctypes.data_as(DoublePtr), image_c, width, psf_c, psf2_c, psf_w, h_s,
                                  float(sky), float(aper_rad), residual.ctypes.data_as(DoublePtr))
    return float(np.sum(residual ** 2))


def _chi2_3star(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad, p9, sky):
    parms = np.ascontiguousarray(p9, dtype=np.float64)
    residual = np.zeros(width * width, dtype=np.float64)
    ephsta.Residuals_3star_python(parms.ctypes.data_as(DoublePtr), image_c, width, psf_c, psf2_c, psf3_c, psf_w,
                                  h_s, float(sky), float(aper_rad), residual.ctypes.data_as(DoublePtr))
    return float(np.sum(residual ** 2))


def make_log_posterior_1star(ephsta, image_c, width, psf_c, psf_w, h_s, aper_rad, x0, *,
                             xy_window, tf_mult, sky_mult, chi2_scale=1.0):
    """
    x0 = [xcg, ycg, tf, sky] (start point; sets the prior windows).
    Returns (log_posterior, bounds).
    """
    declare_residual_functions(ephsta)
    b = prior_bounds_1star(x0, xy_window=xy_window, tf_mult=tf_mult, sky_mult=sky_mult)

    def log_posterior(p):
        if not np.isfinite(log_prior_1star(p, b)):
            return -np.inf
        chi2 = _chi2_2star(ephsta, image_c, width, psf_c, psf_c, psf_w, h_s, aper_rad,
                           [p[0], p[1], p[2], 0.0, 0.0, 0.0], p[3])
        return -0.5 * chi2 / chi2_scale if np.isfinite(chi2) else -np.inf

    return log_posterior, b


def make_log_posterior_2star(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad, x0, *,
                             xy_window, tf_mult, sky_mult, theta_halfwidth, distance_range, ratio_range,
                             chi2_scale=1.0):
    """
    x0 = [xcg, ycg, tf, theta, distance, ratio, sky] (start point; sets the
    windows for xcg, ycg, tf, sky and theta).

    distance_range : (min, max) separation in px
    ratio_range : (min, max) flux ratio
    xy_window : px, +- around x0's xcg/ycg
    tf_mult, sky_mult : (min, max) multiples of x0's tf/sky
    theta_halfwidth : deg, +- around x0's theta
    chi2_scale : likelihood = -0.5 * chi2 / chi2_scale (see "Error rescaling")

    Returns (log_posterior, bounds).
    """
    declare_residual_functions(ephsta)
    b = prior_bounds_2star(x0, xy_window=xy_window, tf_mult=tf_mult, sky_mult=sky_mult,
                           theta_halfwidth=theta_halfwidth, distance_range=distance_range, ratio_range=ratio_range)

    def log_posterior(p):
        if not np.isfinite(log_prior_2star(p, b)):
            return -np.inf
        chi2 = _chi2_2star(ephsta, image_c, width, psf_c, psf2_c, psf_w, h_s, aper_rad, p[:6], p[6])
        return -0.5 * chi2 / chi2_scale if np.isfinite(chi2) else -np.inf

    return log_posterior, b


def make_log_posterior_3star(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad, x0, *,
                             xy_window, tf_mult, sky_mult, theta_halfwidth, distance_range, distance_range_star3,
                             ratio_range, max_total_ratio, min_star_separation, chi2_scale=1.0):
    """
    x0 = [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3, sky].

    distance_range : d2, star 1 -> star 2 (px)      distance_range_star3 : d3, star 1 -> star 3 (px)
    ratio_range : mu2 and mu3
    max_total_ratio : mu2 + mu3 must stay below this
    min_star_separation : px, minimum distance between star 2 and star 3
    (other arguments as in make_log_posterior_2star)

    Returns (log_posterior, bounds).
    """
    declare_residual_functions(ephsta)
    b = prior_bounds_3star(x0, xy_window=xy_window, tf_mult=tf_mult, sky_mult=sky_mult,
                           theta_halfwidth=theta_halfwidth, distance_range=distance_range,
                           distance_range_star3=distance_range_star3, ratio_range=ratio_range,
                           max_total_ratio=max_total_ratio, min_star_separation=min_star_separation)

    def log_posterior(p):
        if not np.isfinite(log_prior_3star(p, b)):
            return -np.inf
        chi2 = _chi2_3star(ephsta, image_c, width, psf_c, psf2_c, psf3_c, psf_w, h_s, aper_rad, p[:9], p[9])
        return -0.5 * chi2 / chi2_scale if np.isfinite(chi2) else -np.inf

    return log_posterior, b


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def default_scatter(model, x0):
    """Initial spread of the walkers around x0 (Gaussian sigma per parameter)."""
    x0 = np.asarray(x0, dtype=float)
    if model == 1:
        return np.array([0.05, 0.05, abs(x0[2]) * 0.02, max(abs(x0[3]) * 0.02, 0.5)])
    if model == 2:
        return np.array([0.05, 0.05, abs(x0[2]) * 0.02, 5.0, 0.05, 0.01, max(abs(x0[6]) * 0.02, 0.5)])
    return np.array([0.05, 0.05, abs(x0[2]) * 0.02, 5.0, 0.1, 0.01, 10.0, 0.2, 0.01, max(abs(x0[9]) * 0.02, 0.5)])


def initial_walkers(log_posterior, x0, scatter, n_walkers, rng, max_tries=200):
    """
    Walkers in a Gaussian ball around x0, redrawing any that fall outside the
    prior. If x0 itself is outside the prior (e.g. an amoeba solution with a
    negative flux fraction), raises ValueError so the start can be fixed.
    """
    x0 = np.asarray(x0, dtype=float)
    if not np.isfinite(log_posterior(x0)):
        raise ValueError("the MCMC start point is outside the prior; adjust the start or the constraints")
    p0 = x0 + scatter * rng.standard_normal((n_walkers, len(x0)))
    for _ in range(max_tries):
        bad = [i for i in range(n_walkers) if not np.isfinite(log_posterior(p0[i]))]
        if not bad:
            return p0
        p0[bad] = x0 + scatter * rng.standard_normal((len(bad), len(x0)))
        scatter = scatter * 0.7
    p0[bad] = x0
    return p0


SEPARATION_PRIORS = ("uniform", "area")


def separation_log_jacobian(p_polar, pairs, separation_prior, cartesian):
    """
    Term added to the log-posterior so that the prior on the separations is
    the requested one, whatever the sampling space (see "Separation prior").
    pairs: (angle index, separation index) of each companion.
    """
    if separation_prior not in SEPARATION_PRIORS:
        raise ValueError(f"separation_prior must be one of {SEPARATION_PRIORS}, not {separation_prior!r}")
    want_uniform = separation_prior == "uniform"
    if cartesian == want_uniform:          # Cartesian + uniform: -log d ; polar + area: +log d
        logd = sum(np.log(max(float(p_polar[id_]), 1e-9)) for _, id_ in pairs)   # floor: a range may start at 0
        return -logd if cartesian else logd
    return 0.0


def separation_log_jacobian_batch(chain_polar, pairs, separation_prior, cartesian):
    """separation_log_jacobian for an array of polar samples (..., ndim)."""
    chain_polar = np.asarray(chain_polar, dtype=float)
    want_uniform = separation_prior == "uniform"
    if cartesian != want_uniform:
        return np.zeros(chain_polar.shape[:-1])
    logd = sum(np.log(np.maximum(chain_polar[..., id_], 1e-9)) for _, id_ in pairs)
    return -logd if cartesian else logd


def run_mcmc(log_posterior, x0, *, n_walkers, n_steps, scatter, seed=None, model=None, cartesian=True,
             separation_prior="uniform"):
    """
    Run emcee from a ball around x0 (polar form). Returns the sampler (chain
    includes burn-in).

    For model 2 or 3 (and cartesian=True) the walkers move in Cartesian
    offsets (dx, dy) of the companions; log_posterior (written in polar
    parameters) is evaluated on each proposal converted back to polar, and
    the returned PolarSampler gives polar chains. `scatter` is given in the
    polar parameters, as before. model=None or 1, or cartesian=False:
    sampling directly in the given parameters.

    separation_prior: "uniform" (flat in distance) or "area" (flat in dx, dy);
    see "Separation prior". Ignored for the 1-star model.
    """
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, dtype=float)
    scatter = np.asarray(scatter, dtype=float)
    if model in (2, 3) and cartesian:
        cmap = CartesianMap(model, x0)

        def log_post_cart(q):
            p = cmap.to_polar(q)
            lp = log_posterior(p)
            return lp + separation_log_jacobian(p, cmap.pairs, separation_prior, True) if np.isfinite(lp) else lp

        q0 = cmap.to_cart(x0)
        p0 = initial_walkers(log_post_cart, q0, cmap.scatter_to_cart(x0, scatter), n_walkers, rng)
        sampler = emcee.EnsembleSampler(n_walkers, len(x0), log_post_cart)
        sampler.run_mcmc(p0, n_steps, progress=False)
        return PolarSampler(sampler, cmap.to_polar,
                            lambda c: separation_log_jacobian_batch(c, cmap.pairs, separation_prior, True))
    if model in (2, 3):
        pairs = POLAR_PAIRS[model]

        def log_post_polar(p):
            lp = log_posterior(p)
            return lp + separation_log_jacobian(p, pairs, separation_prior, False) if np.isfinite(lp) else lp
    else:
        log_post_polar = log_posterior
    p0 = initial_walkers(log_post_polar, x0, scatter, n_walkers, rng)
    sampler = emcee.EnsembleSampler(n_walkers, len(x0), log_post_polar)
    sampler.run_mcmc(p0, n_steps, progress=False)
    if model in (2, 3):
        return PolarSampler(sampler, lambda c: c,
                            lambda c: separation_log_jacobian_batch(c, pairs, separation_prior, False))
    return sampler


def summarize_sampler(sampler, labels, burn_factor=3, min_length_factor=50, default_burn_frac=0.25, chi2_scale=1.0):
    """
    Burn-in and convergence diagnostics.

    The burn-in is burn_factor * (max autocorrelation time); if the chain is
    too short for a reliable estimate, default_burn_frac of the chain is
    discarded and converged=False.

    Returns dict: acceptance, tau, n_burn, converged, flat (post-burn-in
    samples), flat_log_prob (= -0.5 chi2 / chi2_scale), median, lo (16th pct),
    hi (84th pct), best (lowest-chi2 sample), chi2_best.
    """
    n_steps = sampler.iteration
    log = logging.getLogger("emcee")
    level = log.level
    log.setLevel(logging.ERROR)          # convergence is reported in the returned dict instead
    try:
        tau = sampler.get_autocorr_time(quiet=True)
    finally:
        log.setLevel(level)
    reliable = np.all(np.isfinite(tau)) and n_steps > min_length_factor * np.max(tau)
    n_burn = int(burn_factor * np.max(tau)) if np.all(np.isfinite(tau)) else int(default_burn_frac * n_steps)
    n_burn = min(max(n_burn, 1), n_steps // 2)
    flat = sampler.get_chain(discard=n_burn, flat=True)
    lp = sampler.get_log_prob(discard=n_burn, flat=True)
    lo, med, hi = np.percentile(flat, [16, 50, 84], axis=0)
    return dict(acceptance=float(np.mean(sampler.acceptance_fraction)), tau=tau, n_burn=n_burn,
                converged=bool(reliable), chain_over_tau=float(n_steps / np.max(tau)),
                flat=flat, flat_log_prob=lp, median=dict(zip(labels, med)), lo=dict(zip(labels, lo)),
                hi=dict(zip(labels, hi)), best=dict(zip(labels, flat[np.argmax(lp)])),
                chi2_best=float(-2 * np.max(lp) * chi2_scale), chi2_scale=float(chi2_scale))


def save_chains(sampler, summary, labels, prefix):
    """
    Write, next to `prefix`:
      <prefix>_full_chain.dat  every step and walker (burn-in included): step walker <params> log_prob
      <prefix>_accepted.dat    post-burn-in samples: <params> log_prob
                               (log_prob = -0.5 * chi2 / chi2_scale)
      <prefix>_chain.npz       chain, log_prob, acceptance, tau, n_burn (compact, for reloading)
    """
    chain, lp = sampler.get_chain(), sampler.get_log_prob()
    n_steps, n_walk, ndim = chain.shape
    step, walker = np.meshgrid(np.arange(n_steps), np.arange(n_walk), indexing="ij")
    np.savetxt(f"{prefix}_full_chain.dat",
               np.column_stack([step.ravel(), walker.ravel(), chain.reshape(-1, ndim), lp.ravel()]),
               header=" ".join(["step", "walker", *labels, "log_prob"]), fmt="%.6f")
    np.savetxt(f"{prefix}_accepted.dat", np.column_stack([summary["flat"], summary["flat_log_prob"]]),
               header=" ".join([*labels, "log_prob"]) + f"   (burn-in {summary['n_burn']} steps discarded)",
               fmt="%.6f")
    np.savez_compressed(f"{prefix}_chain.npz", chain=chain, log_prob=lp, log_prob_kind="likelihood",
                        labels=np.array(labels),
                        acceptance=sampler.acceptance_fraction, tau=summary["tau"], n_burn=summary["n_burn"],
                        chi2_scale=summary.get("chi2_scale", 1.0))
