"""
psfex_model.py -- PSF of each dither from a Euclid VIS PSFEx model file (.psf).

A Euclid VIS PSF model file holds one FITS binary-table extension per detector quadrant
(144 = 36 CCDs x 4 quadrants), named by the header keyword VISEXTNAME, e.g. '4-5.E'. Each
extension is a standard PSFEx model:

  PSF_MASK  (PSFAXIS3, PSFAXIS2, PSFAXIS1) basis images, e.g. (3, 21, 21) for a degree-1 model
  POLNAME1/2  = XWIN_IMAGE / YWIN_IMAGE  (1-based pixel position in the quadrant)
  POLZERO1/2, POLSCAL1/2                 normalisation of the position:  u = (X - POLZERO) / POLSCAL
  POLDEG1                                degree of the polynomial in (u, v)
  PSF_SAMP                               sampling step of PSF_MASK in image pixels
                                         (1 = native pixels, 0.25 = 4x oversampled)

The PSF at (X, Y) is  sum_k  P_k(u, v) * PSF_MASK[k],  with the terms ordered as in PSFEx:
1, u, u^2, ..., v, u v, ..., v^deg (u powers first, then v). This is the same sum as in the
reconstruct_psf function of the VIS team, except for the position: here u and v are computed from
the header (POLZERO, POLSCAL), so the centre of the quadrant is u = v ~ 0 and its edges +-0.5.
Plugging fractions in [0, 1] directly (u = 0.5 for the centre) would evaluate the PSF at the edge
of the quadrant; set convention="unit" only if the model was built that way.

Oversampled models (PSF_SAMP < 1) are pixel-convolved PSFs sampled on a finer grid: the PSF at
native pixels is obtained by *taking every 1/PSF_SAMP-th sample* through the centre, not by summing
the sub-pixels (summing would convolve with the pixel a second time). `to_native` does this; the
oversampled array itself is kept for the forward-model fits.

Main functions
  open_model(path)                       -> PSFModel
  PSFModel.psf(ext, x, y, ...)           -> (PSF array at the model sampling, PSF_SAMP)
  to_native(psf, samp, size)             -> native-pixel PSF stamp
  quadrant_position(row, override)       -> (x, y, how) of the target in its quadrant (0-based)
  psfs_from_models(dithers, files, ...)  -> {dither: native PSF}, {dither: model-sampled PSF}, table
  compare_psfs(a, b)                     -> table comparing two sets of PSFs (e.g. model vs PSFs.pkl)
"""
import os
import re

import numpy as np
import pandas as pd
from astropy.io import fits

QUAD_SIZE = (2048, 2066)     # nominal VIS quadrant size (x, y), only for the fallback position


# ----------------------------------------------------------------------------- model file
class PSFModel:
    """All quadrant models of one .psf file, keyed by VISEXTNAME (e.g. '4-5.E')."""

    def __init__(self, path):
        self.path = path
        self.ext = {}
        try:
            hdul = fits.open(path, memmap=False)
        except Exception as err:
            raise IOError(f"{path}: cannot be read as FITS ({err}). If the file came by e-mail or was "
                          f"downloaded as text it may be damaged: check its size and checksum against the "
                          f"original, or transfer it zipped.") from err
        with hdul:
            for i, h in enumerate(hdul[1:], start=1):
                hd = h.header
                if hd.get("EXTNAME", "").strip() != "PSF_DATA":
                    continue
                key = str(hd.get("VISEXTNAME", hd.get("HIERARCH VISEXTNAME", f"ext{i}"))).strip()
                basis = np.array(h.data["PSF_MASK"][0], dtype=np.float64)
                if basis.ndim == 2:
                    basis = basis[None]
                self.ext[key] = dict(
                    basis=basis, index=i,
                    deg=int(hd.get("POLDEG1", 0)), naxis=int(hd.get("POLNAXIS", 0)),
                    names=(hd.get("POLNAME1"), hd.get("POLNAME2")),
                    zero=(float(hd.get("POLZERO1", 0.0)), float(hd.get("POLZERO2", 0.0))),
                    scale=(float(hd.get("POLSCAL1", 1.0)), float(hd.get("POLSCAL2", 1.0))),
                    samp=float(hd.get("PSF_SAMP", 1.0)), fwhm=float(hd.get("PSF_FWHM", np.nan)),
                    accepted=hd.get("ACCEPTED"), chi2=hd.get("CHI2"))
        if not self.ext:
            raise ValueError(f"{path}: no PSF_DATA extension found")
        samps = {e["samp"] for e in self.ext.values()}
        self.samp = samps.pop() if len(samps) == 1 else None

    def __repr__(self):
        e = next(iter(self.ext.values()))
        return (f"PSFModel({os.path.basename(self.path)}: {len(self.ext)} quadrants, PSF_MASK {e['basis'].shape}, "
                f"degree {e['deg']}, PSF_SAMP {e['samp']:g})")

    def table(self):
        """one row per quadrant: stars used, reduced chi2, FWHM, sampling"""
        return pd.DataFrame([dict(quadrant=k, stars=v["accepted"], chi2=v["chi2"], fwhm_px=v["fwhm"],
                                  samp=v["samp"], basis=v["basis"].shape) for k, v in self.ext.items()]
                            ).set_index("quadrant")

    def psf(self, key, x, y, one_based=False, convention="psfex"):
        """
        PSF of quadrant `key` at pixel (x, y) of that quadrant.
        x, y : 0-based pixel position unless one_based=True (PSFEx positions are 1-based).
        convention : "psfex" (default) u = (X - POLZERO)/POLSCAL from the header;
                     "unit"  u = x, v = y taken as given (fractions, as in reconstruct_psf).
        Returns (array at the model sampling, PSF_SAMP).
        """
        if key not in self.ext:
            raise KeyError(f"quadrant {key!r} not in {os.path.basename(self.path)}")
        e = self.ext[key]
        if e["deg"] <= 0 or e["basis"].shape[0] == 1:
            return e["basis"][0].copy(), e["samp"]
        if convention == "psfex":
            X = x if one_based else x + 1.0
            Y = y if one_based else y + 1.0
            u = (X - e["zero"][0]) / e["scale"][0]
            v = (Y - e["zero"][1]) / e["scale"][1]
        elif convention == "unit":
            u, v = x, y
        else:
            raise ValueError("convention must be 'psfex' or 'unit'")
        terms = [u ** i * v ** j for j in range(e["deg"] + 1) for i in range(e["deg"] + 1 - j)]
        if len(terms) != e["basis"].shape[0]:
            raise ValueError(f"{key}: {len(terms)} polynomial terms for {e['basis'].shape[0]} basis images")
        return np.einsum("i,ijk->jk", np.array(terms), e["basis"]), e["samp"]


def open_model(path):
    return PSFModel(path)


# ----------------------------------------------------------------------------- sampling
def to_native(psf, samp, size=None):
    """
    Native-pixel PSF from a PSF sampled every `samp` pixels (samp = PSF_SAMP, e.g. 0.25).
    The samples that fall on native pixel centres are taken, through the central sample
    (index n//2, the PSFEx centre); nothing is summed. size: odd output size (cropped
    symmetrically around the centre); None keeps all the native samples.
    """
    psf = np.asarray(psf, float)
    if abs(samp - 1.0) < 1e-6:
        out = psf
    else:
        step = 1.0 / samp
        if abs(step - round(step)) > 1e-6:
            raise ValueError(f"PSF_SAMP = {samp}: 1/PSF_SAMP is not an integer")
        step = int(round(step))
        cy, cx = psf.shape[0] // 2, psf.shape[1] // 2
        out = psf[cy % step::step, cx % step::step]
        # make the centre sample the central pixel of an odd array
        ncy, ncx = cy // step, cx // step
        h = min(ncy, ncx, out.shape[0] - 1 - ncy, out.shape[1] - 1 - ncx)
        out = out[ncy - h:ncy + h + 1, ncx - h:ncx + h + 1]
    if size is not None:
        if size % 2 == 0:
            raise ValueError("size must be odd")
        c, h = out.shape[0] // 2, size // 2
        if h > c:
            pad = h - c
            out = np.pad(out, pad)
            c += pad
        out = out[c - h:c + h + 1, c - h:c + h + 1]
    return np.ascontiguousarray(out, dtype=np.float64)


# ----------------------------------------------------------------------------- target position
_POS_KEYS = (("LTV1", "LTV2", "ltv"), ("XORIGIN", "YORIGIN", "origin"), ("X_ORIG", "Y_ORIG", "origin"),
             ("XMIN", "YMIN", "origin"), ("X0", "Y0", "origin"))


def quadrant_position(row, override=None):
    """
    Pixel position (x, y), 0-based, of the target in its detector quadrant, and how it was found.

    override : (x, y) to use instead (e.g. from your own records).
    Products with ORIG_X/ORIG_Y (newer extractor versions): these are the target position in the quadrant.
    "quadrant"-frame products: X_CENTER/Y_CENTER of the header are the cutout centre in the quadrant,
        so the target is at (X_CENTER - XSHIFT, Y_CENTER - YSHIFT).
    "cutout"-frame products: the header gives the target in the cutout only; the cutout origin is
        searched in common keywords (LTV1/2, XORIGIN/YORIGIN, ...). If none is found, the quadrant
        centre is used and the PSF is that of the quadrant centre (a warning is printed).
    A few pixels of error do not matter: the model varies over the ~2000 px of the quadrant.
    """
    if override is not None:
        return float(override[0]), float(override[1]), "given"
    h = fits.getheader(row["sci"])
    ny, nx = h["NAXIS2"], h["NAXIS1"]
    tx, ty = float(row["X_CENTER"]), float(row["Y_CENTER"])          # target in the cutout (find_dithers)
    if h.get("ORIG_X") is not None and h.get("ORIG_Y") is not None:
        # newer extractor products: target position in the original quadrant, 0-based (checked on
        # OGLE-2014-BLG-1760: ORIG - X_CENTER is a whole number, and the last cutout row of a cutout
        # shifted to the quadrant edge is ORIG row 2065 of 2066)
        return float(h["ORIG_X"]), float(h["ORIG_Y"]), "header ORIG_X/ORIG_Y"
    if str(row.get("pos_source", "")).startswith("header (quadrant"):
        return float(h["X_CENTER"]) - float(h.get("XSHIFT", 0.0)), float(h["Y_CENTER"]) - float(h.get("YSHIFT", 0.0)), \
            "header X_CENTER - XSHIFT (quadrant frame)"
    for kx, ky, kind in _POS_KEYS:
        if kx in h and ky in h:
            if kind == "ltv":            # IRAF: physical = image - LTV
                return tx - float(h[kx]), ty - float(h[ky]), f"cutout position - {kx}/{ky}"
            return tx + float(h[kx]), ty + float(h[ky]), f"cutout position + {kx}/{ky}"
    return (QUAD_SIZE[0] - 1) / 2.0, (QUAD_SIZE[1] - 1) / 2.0, "QUADRANT CENTRE (target position in the quadrant unknown)"


# ----------------------------------------------------------------------------- model file of each dither
_DATES = re.compile(r"MDL-PSF_(\d{8})-(\d{8})")


def _date_range(path):
    m = _DATES.search(os.path.basename(path))
    if not m:
        return None
    return tuple(pd.Timestamp(s) for s in m.groups())


def model_for_dither(files, row):
    """The model file whose date range (MDL-PSF_YYYYMMDD-YYYYMMDD in the name) contains the dither's
    DATE-OBS; with a single file, that file (a warning is printed if the date is outside its range)."""
    files = [files] if isinstance(files, str) else list(files)
    date = pd.Timestamp(str(row.get("DATE-OBS"))[:10]) if row.get("DATE-OBS") else None
    hits = [f for f in files if date is not None and (r := _date_range(f)) and r[0] <= date <= r[1]]
    if hits:
        return hits[0], ""
    if len(files) == 1:
        r = _date_range(files[0])
        note = "" if (r is None or date is None) else f"observed {date.date()}, model covers {r[0].date()}-{r[1].date()}"
        return files[0], note
    raise ValueError(f"dither {row['dither']}: no model file covers {date}")


def psfs_from_models(dithers, files, size=21, normalize=False, convention="psfex", position_override=None,
                     verbose=True):
    """
    PSF of every dither from the PSFEx model(s), at the target position in its quadrant.

    files : one .psf path or a list (the file covering each dither's DATE-OBS is used)
    size : odd size of the native PSF stamp (21 like the PSFs.pkl stamps)
    normalize : rescale the native PSF to sum to 1 (as match_psfs(normalize=True))
    position_override : {dither: (x, y)} 0-based quadrant positions, for products whose header
                        does not give the cutout position in the quadrant
    Returns (native {dither: array}, model-sampled {dither: array}, info DataFrame).
    """
    position_override = position_override or {}
    models, native, sampled, rows = {}, {}, {}, []
    for d, row in dithers.iterrows():
        f, note = model_for_dither(files, row)
        if f not in models:
            models[f] = open_model(f)
        m = models[f]
        key = f"{row['ccd']}.{row['quad']}"
        x, y, how = quadrant_position(row, position_override.get(d))
        p, samp = m.psf(key, x, y, convention=convention)
        nat = to_native(p, samp, size)
        if normalize:
            nat = nat / nat.sum()
        native[d], sampled[d] = nat, p
        e = m.ext[key]
        rows.append(dict(dither=d, model=os.path.basename(f), quadrant=key, x_quad=x, y_quad=y,
                         u=(x + 1 - e["zero"][0]) / e["scale"][0], v=(y + 1 - e["zero"][1]) / e["scale"][1],
                         position=how, samp=samp, sampled_shape=p.shape, native_sum=nat.sum(),
                         stars_in_model=e["accepted"], model_fwhm=e["fwhm"], date_note=note))
    info = pd.DataFrame(rows).set_index("dither")
    if verbose:
        print(", ".join(repr(m) for m in models.values()))
        unk = info[info["position"].str.startswith("QUADRANT CENTRE")]
        if len(unk):
            print(f"*** WARNING: the header does not give the cutout position in the quadrant for dithers "
                  f"{list(unk.index)}: their PSF is the one at the quadrant centre. Pass position_override "
                  f"{{dither: (x, y)}} if you know the target position in the quadrant. ***")
        late = info[info["date_note"] != ""]
        if len(late):
            print(f"NOTE: model dates do not cover dithers {list(late.index)} ({late['date_note'].iloc[0]})")
    return native, sampled, info


# ----------------------------------------------------------------------------- comparisons
def _moments(p):
    p = np.clip(np.asarray(p, float), 0, None)
    y, x = np.indices(p.shape)
    s = p.sum()
    xc, yc = (p * x).sum() / s, (p * y).sum() / s
    r = np.hypot(x - xc, y - yc)
    w = np.exp(-0.5 * r ** 2 / 1.5 ** 2)          # weighted second moments (the wings are noisy)
    sw = (p * w).sum()
    mxx = (p * w * (x - xc) ** 2).sum() / sw
    myy = (p * w * (y - yc) ** 2).sum() / sw
    mxy = (p * w * (x - xc) * (y - yc)).sum() / sw
    return xc - p.shape[1] // 2, yc - p.shape[0] // 2, mxx, myy, mxy


_ORIENT = {"as is": lambda a: a, "flip x": lambda a: a[:, ::-1], "flip y": lambda a: a[::-1, :],
           "rotate 180": lambda a: a[::-1, ::-1], "transpose": lambda a: a.T,
           "rotate 90": lambda a: np.rot90(a, 1), "rotate 270": lambda a: np.rot90(a, 3),
           "anti-transpose": lambda a: np.rot90(a, 2).T}


def compare_psfs(a, b, label_a="model", label_b="pkl"):
    """
    Compare two sets of PSFs {dither: array} (same size): sums, peaks, centroid offsets, second
    moments, the largest pixel difference (after normalising both to unit sum, in % of the peak),
    and which of the 8 orientations of `a` best matches `b` (a flip or rotation would show that the
    two are not in the same frame).
    """
    rows = []
    for d in sorted(set(a) & set(b)):
        A, B = np.asarray(a[d], float), np.asarray(b[d], float)
        if A.shape != B.shape:
            rows.append(dict(dither=d, note=f"shapes differ {A.shape} vs {B.shape}"))
            continue
        if not (np.isfinite(B).all() and B.sum() > 0):
            rows.append(dict(dither=d, note=f"{label_b} PSF is empty or not finite (sum {B.sum():.3g})"))
            continue
        An, Bn = A / A.sum(), B / B.sum()
        diffs = {k: np.abs(f(An) - Bn).max() / Bn.max() for k, f in _ORIENT.items()}
        best = min(diffs, key=diffs.get)
        if diffs["as is"] <= 1.05 * diffs[best] + 1e-12:       # symmetric PSFs: keep "as is" on ties
            best = "as is"
        ma, mb = _moments(An), _moments(Bn)
        rows.append({"dither": d, f"sum_{label_a}": A.sum(), f"sum_{label_b}": B.sum(),
                     f"peak_{label_a}": An.max(), f"peak_{label_b}": Bn.max(),
                     "max_diff_pct_peak": 100 * diffs["as is"], "best_orientation": best,
                     "best_diff_pct_peak": 100 * diffs[best],
                     "dx_centroid": ma[0] - mb[0], "dy_centroid": ma[1] - mb[1],
                     "size_ratio": np.sqrt((ma[2] + ma[3]) / (mb[2] + mb[3])),
                     "note": ""})
    return pd.DataFrame(rows).set_index("dither")
