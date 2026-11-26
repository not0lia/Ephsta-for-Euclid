"""
results_review.py

Helpers for notebook 3: reload the MCMC chains of notebook 2, convert them to
sky quantities and magnitudes, identify source and lens, and compare with the
light-curve model (and later with HST).

Conventions (as in notebooks 1-2):
- 2-star fit: star 1 is the brighter star (flux ratio <= 0.5), PA is measured
  from star 1 to star 2, in degrees East of North.
- Magnitudes: Euclid VIS AB, m = MAGZEROP + 2.5 log10(EXPTIME) - 2.5 log10(F),
  each dither with its own header values.
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd

import dither_analysis as da
import euclid_products as ep

MAS = 1000.0


# ---------------------------------------------------------------------------
# Reloading
# ---------------------------------------------------------------------------

def find_chains(dither_dirs, model):
    """All saved chains of one model: DataFrame dither, start, path."""
    name = da.MODEL_NAME[model]
    rows = []
    for d, ddir in dither_dirs.items():
        for p in sorted(glob.glob(os.path.join(ddir, f"*_mcmc_{name}_from_*_chain.npz"))):
            start = re.search(rf"_mcmc_{name}_from_(.+)_chain\.npz$", p).group(1)
            rows.append(dict(dither=d, start=start, path=p))
    return pd.DataFrame(rows, columns=["dither", "start", "path"])


def load_chain(path):
    """Post-burn-in samples (n, ndim), labels, chi2_scale, n_burn and the autocorrelation times of a saved chain."""
    z = np.load(path, allow_pickle=False)
    chain = z["chain"]
    n_burn = int(z["n_burn"]) if "n_burn" in z.files else int(z["burn"])
    flat = chain[n_burn:].reshape(-1, chain.shape[-1])
    out = dict(flat=flat, labels=[str(x) for x in z["labels"]], n_burn=n_burn, n_steps=chain.shape[0],
               chi2_scale=float(z["chi2_scale"]) if "chi2_scale" in z.files else 1.0)
    if "tau" in z.files:
        out["tau"] = z["tau"]
    for k in ("dithers", "scales"):
        if k in z.files:
            out[k] = z[k]
    return out


def derived_frame(dd, model, flat, max_samples=None, rng=None):
    """Derived sky quantities of a dither's samples as a DataFrame (separations in mas)."""
    if max_samples and len(flat) > max_samples:
        rng = rng or np.random.default_rng(0)
        flat = flat[rng.choice(len(flat), max_samples, replace=False)]
    q = da.derived_quantities(dd, model, flat)
    df = pd.DataFrame(q)
    for k in ("sep", "sep12", "sep13"):
        if k in df:
            df[k] = MAS * df[k]
    for k in ("pa", "pa12", "pa13"):
        if k in df:
            c = ep.circular_median(df[k].values)
            df[k] = (c + ep.wrap180(df[k].values - c))      # unwrapped around the median, for plotting
    return df


def joint_derived(path, data, max_samples=None, rng=None):
    """
    Joint 2-star MCMC chain -> DataFrame with sep (mas), pa, ratio, and the
    magnitudes of star 1 and star 2: each dither's flux tf_i is converted with
    its own zero point and exposure time, and the magnitudes are averaged over
    the dithers sample by sample (per-dither columns mag1_<d>, mag2_<d> are
    kept as well).
    """
    c = load_chain(path)
    flat, labels = c["flat"], c["labels"]
    if max_samples and len(flat) > max_samples:
        rng = rng or np.random.default_rng(0)
        flat = flat[rng.choice(len(flat), max_samples, replace=False)]
    idx = {k: i for i, k in enumerate(labels)}
    df = pd.DataFrame({"sep": MAS * flat[:, idx["sep"]], "pa": flat[:, idx["pa"]] % 360.0,
                       "ratio": flat[:, idx["ratio"]]})
    cmed = ep.circular_median(df["pa"].values)
    df["pa"] = cmed + ep.wrap180(df["pa"].values - cmed)
    m1, m2 = [], []
    for d in c.get("dithers", []):
        d = int(d)
        k = f"tf_{d}"
        if k not in idx or d not in data:
            continue
        zp, texp = data[d]["zero_point"], data[d]["exptime"]
        tf = flat[:, idx[k]]
        df[f"mag1_{d}"] = da._mag(zp, tf * (1 - df["ratio"].values), texp)
        df[f"mag2_{d}"] = da._mag(zp, tf * df["ratio"].values, texp)
        m1.append(df[f"mag1_{d}"].values)
        m2.append(df[f"mag2_{d}"].values)
    if m1:
        df["mag1"] = np.nanmean(m1, axis=0)
        df["mag2"] = np.nanmean(m2, axis=0)
    return df


def pooled(frames, n_per_dither=4000, rng=None):
    """Concatenate per-dither sample frames with the same number of samples from each dither (equal weight)."""
    rng = rng or np.random.default_rng(0)
    out = []
    for d, f in frames.items():
        take = rng.choice(len(f), min(n_per_dither, len(f)), replace=len(f) < n_per_dither)
        g = f.iloc[take].copy()
        g["dither"] = d
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------------------
# Light-curve expectations
# ---------------------------------------------------------------------------

def euclid_epoch(dithers):
    """Mean MJD of the Euclid observations (MJD-OBS of the science headers) and their spread (days)."""
    from astropy.io import fits
    mjd = [fits.getheader(r["sci"]).get("MJD-OBS") for _, r in dithers.iterrows()]
    mjd = np.array([m for m in mjd if m is not None], float)
    return (float(mjd.mean()), float(mjd.max() - mjd.min())) if len(mjd) else (np.nan, np.nan)


def hjd_to_mjd(t):
    """Accepts HJD (2.45e6...), HJD' = HJD - 2450000, or MJD; returns MJD (heliocentric correction ignored: < 0.01 d)."""
    t = float(t)
    if t > 2.4e6:
        return t - 2400000.5
    if t < 2.0e4:                      # HJD - 2450000
        return t + 49999.5
    return t


def expected_separation(lc, t_mjd):
    """
    Expected source-lens separation (mas) and error at time t_mjd:
    - lc["sep_mas"] (± lc["sep_err_mas"]) if given;
    - otherwise lc["mu_rel_mas_yr"] (± lc["mu_rel_err"]) x (t - t0), with t0 = lc["t0"]
      (HJD, HJD - 2450000 or MJD). The separation at t0 is taken as zero.
    Returns (sep, err, note) or (nan, nan, reason).
    """
    if lc.get("sep_mas") is not None:
        return float(lc["sep_mas"]), float(lc.get("sep_err_mas") or 0.0), "given directly"
    if lc.get("mu_rel_mas_yr") is not None and lc.get("t0") is not None:
        dt_yr = (t_mjd - hjd_to_mjd(lc["t0"])) / 365.25
        mu, mu_err = float(lc["mu_rel_mas_yr"]), float(lc.get("mu_rel_err") or 0.0)
        return mu * dt_yr, mu_err * dt_yr, f"mu_rel x {dt_yr:.3f} yr since t0"
    return np.nan, np.nan, "no light-curve separation given"


def identify_source(mag1_med, mag2_med, lc, source_star="auto"):
    """
    Which fitted star is the source: 1, 2 or None.
    "auto": the star whose magnitude is closer to lc["source_mag"] (None if no source magnitude).
    """
    if source_star in (1, 2):
        return source_star
    sm = lc.get("source_mag")
    if sm is None:
        return None
    return 1 if abs(mag1_med - sm) <= abs(mag2_med - sm) else 2


def tension(value, err, expected, expected_err):
    """(value - expected) / sqrt(err^2 + expected_err^2)."""
    s = np.hypot(err, expected_err or 0.0)
    return (value - expected) / s if s > 0 else np.nan


def summary_stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    lo, med, hi = np.percentile(v, [16, 50, 84])
    return med, 0.5 * (hi - lo), lo, hi


# ---------------------------------------------------------------------------
# HST (or any other epoch)
# ---------------------------------------------------------------------------

def scale_separation(sep_mas, sep_err, t_from_mjd, t_to_mjd, t0):
    """
    Separation measured at t_from, moved to t_to assuming linear relative
    motion that started from coincidence at t0: sep(t) = sep(t_from) x (t - t0) / (t_from - t0).
    The PA does not change.
    """
    t0 = hjd_to_mjd(t0)
    f = (t_to_mjd - t0) / (t_from_mjd - t0)
    return sep_mas * f, sep_err * abs(f)


def load_external(path_or_list):
    """External results (e.g. HST) from a list of dicts, or a CSV/JSON file, as a DataFrame."""
    if path_or_list is None:
        return pd.DataFrame()
    if isinstance(path_or_list, (list, tuple)):
        return pd.DataFrame(list(path_or_list))
    if str(path_or_list).endswith(".json"):
        with open(path_or_list) as f:
            return pd.DataFrame(json.load(f))
    return pd.read_csv(path_or_list)
