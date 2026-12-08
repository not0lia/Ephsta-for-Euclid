"""
ephsta_fit.py

The 1-star / 2-star / 3-star fits of ONE dither as functions, so the
notebook can run them on every dither with exactly the same steps as the
single-dither section:

    lib = EphstaLib(execute_path)
    result = run_dither(lib, d, row, dither_dir, psf, background, settings)

`result["summary"]` is a flat dict (one row of the all-dithers table) and
`result["arrays"]` holds the images/models/residuals for plotting.

Sky geometry: star positions are converted to sky coordinates with the
cutout's WCS, so separations (arcsec) and position angles (deg, East of
North) can be compared between dithers even if the detector orientation
differs.
"""

import contextlib
import ctypes
import io
import os
import re
import subprocess
import sys

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import euclid_products as ep
import photometry_checks as pc
from initial_guess_3star import build_3star_initial_guess
from model_comparison import count_aperture_pixels, compare_models

DoublePtr = ctypes.POINTER(ctypes.c_double)

DEFAULT_S_3STAR = (0.05, 0.05, 500.0, 2.0, 5.0, 0.1, 0.02, 10.0, 0.3, 0.02)

_SOL_RE = re.compile(r"chi_2 = ([\-\d.]+) x_cg = ([\-\d.]+) y_cg= ([\-\d.]+) tf = ([\-\d.]+) "
                     r"theta = ([\-\d.]+) distance = ([\-\d.]+) ratio = ([\-\d.]+) sky = ([\-\d.]+)")


def _ptr(a):
    return a.ctypes.data_as(DoublePtr)


class EphstaLib:
    """libephsta.so with the argument types of every function the fits use."""

    def __init__(self, execute_path):
        self.execute_path = execute_path
        self.exe = os.path.join(execute_path, "ephsta")
        L = self.lib = ctypes.CDLL(os.path.join(execute_path, "libephsta.so"))
        L.One_star_fit_python.argtypes = [DoublePtr, ctypes.c_int, DoublePtr, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_double, ctypes.c_double, ctypes.c_double, DoublePtr, DoublePtr]
        L.One_star_fit_python.restype = ctypes.c_double
        L.cg.argtypes = [DoublePtr, ctypes.c_int, ctypes.c_int, DoublePtr, DoublePtr, DoublePtr,
                         ctypes.c_double, ctypes.c_double]
        L.cg.restype = None
        L.Ten_parameter_solution.argtypes = [DoublePtr, DoublePtr, DoublePtr]
        L.Ten_parameter_solution.restype = None
        L.Im_reconstruction_psf_3star.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
        L.Im_reconstruction_psf_3star.restype = None
        L.Param_equations_3star.argtypes = [ctypes.c_double] * 9 + [DoublePtr]
        L.Param_equations_3star.restype = None
        L.Param_equations.argtypes = [ctypes.c_double] * 6 + [DoublePtr]
        L.Param_equations.restype = None
        L.Im_reconstruction_psf.argtypes = [DoublePtr, DoublePtr, ctypes.c_int]
        L.Im_reconstruction_psf.restype = None
        L.Chi_square_sized.argtypes = [DoublePtr, DoublePtr, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_double, ctypes.c_double]
        L.Chi_square_sized.restype = ctypes.c_double
        self._keep = []   # arrays the C globals point to must stay alive

    def set_double(self, name, value):
        ctypes.c_double.in_dll(self.lib, name).value = float(value)

    def set_int(self, name, value):
        ctypes.c_int.in_dll(self.lib, name).value = int(value)

    def set_array(self, name, array):
        self._keep.append(array)
        ctypes.c_void_p.in_dll(self.lib, name).value = ctypes.cast(_ptr(array), ctypes.c_void_p).value

    def set_globals(self, image, psf, settings, gain, ron):
        """Every global the library fits rely on, for one dither."""
        self._keep = [image, psf]
        self.set_double("gain", gain)
        self.set_double("ron", ron)
        self.set_array("psf", psf)
        self.set_array("psf2", psf)
        self.set_array("psf3", psf)
        self.set_int("psf_wh", psf.shape[0])
        self.set_int("h_s", settings["h_s"])
        self.set_double("aper_rad", settings["aper_rad"])
        self.set_double("distance_min", settings["distance_min"])
        self.set_double("distance_max", settings["distance_max"])
        self.set_double("tf_ratio_min", settings["tf_ratio_min"])
        self.set_double("tf_ratio_max", settings["tf_ratio_max"])
        self.set_double("min_star_separation", settings["min_star_separation"])
        self.set_array("Sub_im_global", image)
        self.set_int("sub_width_global", image.shape[1])
        self.set_int("sub_height_global", image.shape[0])


# ---------------------------------------------------------------------------
# Preparing a dither: stamp, PSF, configuration file
# ---------------------------------------------------------------------------

CONFIG_SETTINGS = ("h_s", "theta_min", "theta_max", "distance_min", "distance_max", "tf_ratio_min",
                   "tf_ratio_max", "nb", "s_1", "s_3", "aper_rad", "no_zone_rad", "d_min", "pix_min")


def prepare_dither(d, row, dither_dir, psf, background, settings, clean_previous=True, shift_px=(0, 0)):
    """
    Write the PSF, the target-centred stamp and the configuration file of one
    dither, and return what the fits need. shift_px = (dx, dy) moves the
    cutout centre by whole image pixels away from the target pixel.
    """
    h_s, stamp_half = settings["h_s"], settings["stamp_half"]
    if 2 * h_s + 1 > 2 * stamp_half + 1:
        raise ValueError(f"h_s = {h_s} needs a stamp of at least {2*h_s+1} px; increase stamp_half")
    if psf.shape[0] < 2 * h_s + 1:
        raise ValueError(f"the {psf.shape[0]} px PSF is smaller than the {2*h_s+1} px fitted cutout")

    names = ep.dither_file_names(d)
    if clean_previous:
        old = [names[k] for k in ("sub_im_file", "sol3_im_file", "final_im_file", "res_file",
                                  "result_file", "chi2map_file")]
        old += [f for f in os.listdir(dither_dir) if f.startswith(("model_solutions", "model_coordinates"))]
        for f in old:
            p = os.path.join(dither_dir, f)
            if os.path.exists(p):
                os.remove(p)

    ix, iy, dx_t, dy_t = ep.cutout_centre(row, shift_px)
    stamp = ep.cut_stamp(ep.load_product(row, "sci"), ix, iy, stamp_half)
    fits.writeto(os.path.join(dither_dir, names["im_file"]), stamp, overwrite=True)
    fits.writeto(os.path.join(dither_dir, names["psf_file"]), psf, overwrite=True)

    gain, ron = float(row["GAIN"]), float(row["RDNOISE"])
    config = {k: settings[k] for k in CONFIG_SETTINGS}
    config.update(xi0=stamp_half, yi0=stamp_half, gain=gain, ron=ron, background=round(float(background), 4))
    config.update({k: v for k, v in names.items() if k != "config"})
    config_path = os.path.join(dither_dir, names["config"])
    ep.write_config(config_path, config)

    image = np.ascontiguousarray(stamp[stamp_half - h_s: stamp_half + h_s + 1,
                                       stamp_half - h_s: stamp_half + h_s + 1])
    return dict(names=names, config=config, config_path=config_path, stamp=stamp, image=image,
                ix=ix, iy=iy, dx_t=dx_t, dy_t=dy_t, gain=gain, ron=ron, shift_px=tuple(int(v) for v in shift_px))


# ---------------------------------------------------------------------------
# The three fits
# ---------------------------------------------------------------------------

def fit_1star_cg(lib, image, psf, h_s, background, aper_rad):
    """
    cg() 1-star fit on the sky-subtracted cutout (One_star_fit_python does not
    fit or subtract the sky itself). Used as the starting point of fit_1star,
    and for the 1-star fit with the 2-star sky (section 11.1).

    The sky is subtracted from the array given to One_star_fit_python (and to
    cg), with the library's own background set to 0, so the photocentre and
    the total flux come from star light only. The chi2 is then recomputed
    against the ORIGINAL cutout with the sky added back to the model: the
    chi2 weights (variance = observed * gain + ron^2) must include the sky's
    photon noise, which the subtracted array no longer carries. The residual
    is the same either way.
    """
    L = lib.lib
    img = np.ascontiguousarray(image, dtype=np.float64)
    sub = np.ascontiguousarray(img - float(background))
    model0, res0 = np.zeros_like(img), np.zeros_like(img)
    L.One_star_fit_python(_ptr(sub), img.shape[1], _ptr(psf), psf.shape[1], h_s,
                          0.0, float(aper_rad), float(aper_rad), _ptr(model0), _ptr(res0))
    cgx, cgy, tf = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    L.cg(_ptr(sub), img.shape[1], img.shape[0], ctypes.byref(cgx), ctypes.byref(cgy), ctypes.byref(tf),
         float(aper_rad), float(aper_rad))
    model = np.ascontiguousarray(model0 + float(background))
    chi2 = pure_chi2(lib, model, img, aper_rad)
    return dict(chi2=float(chi2), xcg=cgx.value, ycg=cgy.value, tf=tf.value, model=model, residual=img - model,
                background=float(background))


def fit_1star(lib, image, psf, h_s, background, aper_rad):
    """
    The 1-star fit: least squares (TRF) on the photocentre, total flux AND
    sky (pc.fit_1star_free_sky), as for the 1-star fits of the simulations.
    It starts from the cg() photocentre and aperture flux of the cutout with
    the background estimate subtracted (fit_1star_cg) and from that background.
    Same residuals, noise model and aperture as the 2- and 3-star fits, so its
    chi2 is comparable with theirs; it counts 4 parameters in BIC/AICc.
    """
    start = fit_1star_cg(lib, image, psf, h_s, background, aper_rad)
    img = np.ascontiguousarray(image, dtype=np.float64)
    f = pc.fit_1star_free_sky(lib.lib, img, psf, h_s, aper_rad,
                              (start["xcg"], start["ycg"], start["tf"], float(background)))
    return dict(chi2=f["chi2"], xcg=f["xcg"], ycg=f["ycg"], tf=f["tf"], sky=f["sky"], model=f["model"],
                residual=f["residual"], background=float(background), success=f["success"], at_bound=f["at_bound"],
                cg_start=start)


def fit_2star(lib, dither_dir, names, name):
    """Grid search + amoeba with the ephsta executable; parses its final solution."""
    result = subprocess.run([lib.exe, names["config"]], capture_output=True, text=True, cwd=dither_dir)
    with open(os.path.join(dither_dir, f"{name}_ephsta_stdout.txt"), "w") as f:
        f.write(result.stdout)
    lines = [l for l in result.stdout.splitlines() if l.startswith("Final solution of the simplex")]
    if result.returncode != 0 or not lines:
        tail = (result.stderr.strip() or result.stdout.strip())[-500:]
        raise RuntimeError(f"ephsta failed (exit code {result.returncode}): {tail}")
    m = _SOL_RE.search(lines[-1])
    if m is None:
        raise RuntimeError(f"could not parse ephsta's final solution: {lines[-1]}")
    keys = ("chi2", "xcg", "ycg", "tf", "theta", "distance", "ratio", "sky")
    return dict(zip(keys, (float(x) for x in m.groups())))


def model_2star(lib, sol2, image):
    star_par = np.zeros(7, dtype=np.float64)
    lib.lib.Param_equations(sol2["xcg"], sol2["ycg"], sol2["tf"], sol2["theta"], sol2["distance"],
                            sol2["ratio"], _ptr(star_par))
    star_par[6] = sol2["sky"]
    model = np.zeros_like(image)
    lib.lib.Im_reconstruction_psf(_ptr(star_par), _ptr(model), 0)
    return star_par, model


def fit_3star(lib, sol2, residual_2s, image, h_s, s_3star=DEFAULT_S_3STAR):
    sol_guess, diag = build_3star_initial_guess(sol2["xcg"], sol2["ycg"], sol2["tf"], sol2["sky"],
                                                sol2["theta"], sol2["distance"], sol2["ratio"],
                                                residual_2s, cutout_half_size=h_s)
    s = np.array(s_3star, dtype=np.float64)
    pp = np.zeros(11, dtype=np.float64)
    lib.lib.Ten_parameter_solution(_ptr(sol_guess), _ptr(s), _ptr(pp))
    sol3 = dict(zip(("chi2", "xcg", "ycg", "tf", "sky", "theta2", "d2", "mu2", "theta3", "d3", "mu3"),
                    (float(v) for v in pp)))
    star_par = np.zeros(10, dtype=np.float64)
    lib.lib.Param_equations_3star(sol3["xcg"], sol3["ycg"], sol3["tf"], sol3["theta2"], sol3["d2"], sol3["mu2"],
                                  sol3["theta3"], sol3["d3"], sol3["mu3"], _ptr(star_par))
    star_par[9] = sol3["sky"]
    model = np.zeros_like(image)
    lib.lib.Im_reconstruction_psf_3star(_ptr(star_par), _ptr(model), 0)
    return sol3, star_par, model, diag


def pure_chi2(lib, model, image, aper_rad):
    w = image.shape[1]
    return float(lib.lib.Chi_square_sized(_ptr(model), _ptr(image), w, w, float(aper_rad), float(aper_rad)))


# ---------------------------------------------------------------------------
# Sky geometry
# ---------------------------------------------------------------------------

def _sky(wcs, x, y):
    return wcs.pixel_to_world(x, y)


def _offset_arcsec(ref, c):
    """(East, North) offset of c from ref, in arcsec."""
    de, dn = ref.spherical_offsets_to(c)
    return de.to_value("arcsec"), dn.to_value("arcsec")


def sky_geometry(row, prep, star_par2, star_par3, xcg_1s, ycg_1s):
    """
    Positions of the fitted stars on the sky, relative to the event
    coordinates (X_CENTER, Y_CENTER), and separations / position angles.
    Star offsets in star_par are relative to the fitted cutout's central
    pixel, which is the target pixel (ix, iy) of the full cutout.
    """
    wcs = WCS(fits.getheader(row["sci"]))
    ix, iy = prep["ix"], prep["iy"]
    event = _sky(wcs, float(row["X_CENTER"]), float(row["Y_CENTER"]))
    pix = lambda dx, dy: _sky(wcs, ix + dx, iy + dy)

    g = {}
    c1 = pix(xcg_1s, ycg_1s)
    g["phot_1s_dE"], g["phot_1s_dN"] = _offset_arcsec(event, c1)

    s1, s2 = pix(star_par2[0], star_par2[1]), pix(star_par2[2], star_par2[3])
    g["star1_2s_dE"], g["star1_2s_dN"] = _offset_arcsec(event, s1)
    g["sep_2s"] = s1.separation(s2).arcsec
    g["pa_2s"] = s1.position_angle(s2).deg

    t1, t2, t3 = (pix(star_par3[0], star_par3[1]), pix(star_par3[2], star_par3[3]),
                  pix(star_par3[4], star_par3[5]))
    g["star1_3s_dE"], g["star1_3s_dN"] = _offset_arcsec(event, t1)
    g["sep12_3s"], g["pa12_3s"] = t1.separation(t2).arcsec, t1.position_angle(t2).deg
    g["sep13_3s"], g["pa13_3s"] = t1.separation(t3).arcsec, t1.position_angle(t3).deg
    return g


# ---------------------------------------------------------------------------
# Warnings on a single fit
# ---------------------------------------------------------------------------

def fit_warnings(settings, sol2, sol3, chi2_2s_pure, chi2_3s_pure, tol=1.0, chi2_1s=None):
    w = []
    if chi2_3s_pure > chi2_2s_pure:
        w.append(f"3-star chi2 higher than 2-star ({chi2_3s_pure:.1f} > {chi2_2s_pure:.1f}): "
                 f"the 3-star fit did not converge")
    if chi2_1s is not None and chi2_2s_pure > chi2_1s:
        w.append(f"2-star chi2 higher than 1-star ({chi2_2s_pure:.1f} > {chi2_1s:.1f}): "
                 f"the 2-star fit did not converge")
    if not settings["distance_min"] <= sol2["distance"] <= settings["distance_max"]:
        w.append(f"2-star distance {sol2['distance']:.2f} px outside "
                 f"[{settings['distance_min']}, {settings['distance_max']}]")
    for name, v in (("ratio", sol2["ratio"]),):
        lo, hi = settings["tf_ratio_min"], settings["tf_ratio_max"]
        if v <= lo + 1e-3 or v >= hi - 1e-3:
            w.append(f"2-star {name} {v:.3f} at or beyond the search range [{lo}, {hi}]")
    for k in ("mu2", "mu3"):
        if sol3[k] <= 0:
            w.append(f"3-star {k} = {sol3[k]:.4f} <= 0")
    if sol3["d3"] <= settings["min_star_separation"] + 0.05:
        w.append(f"3-star d3 = {sol3['d3']:.2f} px at the minimum separation")
    if abs(sol2["chi2"] - chi2_2s_pure) > tol:
        w.append(f"2-star chi2 includes a penalty ({sol2['chi2'] - chi2_2s_pure:+.2f})")
    if abs(sol3["chi2"] - chi2_3s_pure) > tol:
        w.append(f"3-star chi2 includes a penalty ({sol3['chi2'] - chi2_3s_pure:+.2f})")
    return w


@contextlib.contextmanager
def c_stdout_to(path):
    """Send what the C library prints (its own stdout) to a file instead of
    the notebook, e.g. the 'yy after amoeba' lines of the 3-star fit."""
    sys.stdout.flush()
    libc = ctypes.CDLL(None)
    saved = os.dup(1)
    with open(path, "w") as f:
        os.dup2(f.fileno(), 1)
        try:
            yield
        finally:
            libc.fflush(None)
            os.dup2(saved, 1)
            os.close(saved)


# ---------------------------------------------------------------------------
# One dither, start to finish
# ---------------------------------------------------------------------------

def run_dither(lib, d, row, dither_dir, psf, background, settings, clean_previous=True, quiet=True,
               shift_px=(0, 0)):
    """
    Prepare the dither, run the 1-, 2- and 3-star fits and the model
    comparison. Works inside dither_dir (ephsta and the library write some
    files to the working directory) and restores the previous directory.
    With quiet=True, the library's printout goes to
    dither<N>_library_stdout.txt in the dither directory.
    """
    cwd = os.getcwd()
    os.chdir(dither_dir)
    log = os.path.join(dither_dir, f"{ep.dither_name(d)}_library_stdout.txt")
    try:
        with (c_stdout_to(log) if quiet else contextlib.nullcontext()):
            return _run_dither(lib, d, row, dither_dir, psf, background, settings, clean_previous, shift_px)
    finally:
        os.chdir(cwd)


def _run_dither(lib, d, row, dither_dir, psf, background, settings, clean_previous, shift_px):
    prep = prepare_dither(d, row, dither_dir, psf, background, settings, clean_previous, shift_px)
    image, h_s, aper = prep["image"], settings["h_s"], settings["aper_rad"]
    psf = np.ascontiguousarray(psf, dtype=np.float64)
    lib.set_globals(image, psf, settings, prep["gain"], prep["ron"])
    name = ep.dither_name(d)

    s1 = fit_1star(lib, image, psf, h_s, background, aper)
    lib.set_globals(image, psf, settings, prep["gain"], prep["ron"])
    fits.writeto(f"{name}_1star_model.fits", s1["model"].astype(np.float32), overwrite=True)
    fits.writeto(f"{name}_1star_residual.fits", s1["residual"].astype(np.float32), overwrite=True)

    sol2 = fit_2star(lib, dither_dir, prep["names"], name)
    residual_2s = fits.getdata(prep["names"]["res_file"]).astype(np.float64)
    sol3, star_par3, model_3s, diag = fit_3star(lib, sol2, residual_2s, image, h_s,
                                                settings.get("s_3star", DEFAULT_S_3STAR))
    fits.writeto(f"{name}_3star_model.fits", model_3s.astype(np.float32), overwrite=True)
    fits.writeto(f"{name}_3star_residual.fits", (image - model_3s).astype(np.float32), overwrite=True)

    star_par2, model_2s = model_2star(lib, sol2, image)
    chi2_2s_pure = pure_chi2(lib, model_2s, image, aper)
    chi2_3s_pure = pure_chi2(lib, model_3s, image, aper)

    # cg() 1-star fit with the 2-star fitted sky subtracted, and a least-squares
    # 1-star fit with the sky fixed to the same value, for reference
    s1_sky2 = fit_1star_cg(lib, image, psf, h_s, sol2["sky"], aper)
    lib.set_globals(image, psf, settings, prep["gain"], prep["ron"])
    s1_lsq = pc.fit_1star_lsq(lib.lib, image, psf, h_s, aper, sol2["sky"], (sol2["xcg"], sol2["ycg"], sol2["tf"]))
    lib.set_globals(image, psf, settings, prep["gain"], prep["ron"])
    fits.writeto(f"{name}_1star_lsq_sky2_model.fits", s1_lsq["model"].astype(np.float32), overwrite=True)
    fits.writeto(f"{name}_1star_lsq_sky2_residual.fits", s1_lsq["residual"].astype(np.float32), overwrite=True)

    n_pix = count_aperture_pixels(image.shape[1], image.shape[0], aper, aper)
    with contextlib.redirect_stdout(io.StringIO()):     # its warnings become fit warnings below
        table, lrt = compare_models({"1star": {"chi2": s1["chi2"], "k": 4},
                                     "2star": {"chi2": chi2_2s_pure, "k": 7},
                                     "3star": {"chi2": chi2_3s_pure, "k": 10}}, n_pix)
    bic = dict(zip(table["model"], table["BIC"]))

    geo = sky_geometry(row, prep, star_par2, star_par3, s1["xcg"], s1["ycg"])
    warnings = fit_warnings(settings, sol2, sol3, chi2_2s_pure, chi2_3s_pure, chi2_1s=s1["chi2"])
    if not s1["success"] or s1["at_bound"]:
        warnings.append("1-star least-squares fit " + ("did not converge" if not s1["success"] else
                                                      f"at the bound of {', '.join(s1['at_bound'])}"))

    summary = {
        "dither": d, "quad": row["quad"], "mjd": float(row["MJD-OBS"]),
        "gain": prep["gain"], "ron": prep["ron"], "background": float(background), "n_pixels": n_pix,
        "cutout_centre_x": prep["ix"], "cutout_centre_y": prep["iy"],
        "cutout_shift_x": prep["shift_px"][0], "cutout_shift_y": prep["shift_px"][1],
        "target_offset_x": prep["dx_t"], "target_offset_y": prep["dy_t"],
        "chi2_1s": s1["chi2"], "tf_1s": s1["tf"], "xcg_1s": s1["xcg"], "ycg_1s": s1["ycg"], "sky_1s": s1["sky"],
        "chi2_2s": chi2_2s_pure, "xcg_2s": sol2["xcg"], "ycg_2s": sol2["ycg"], "tf_2s": sol2["tf"],
        "theta_2s": sol2["theta"], "distance_2s": sol2["distance"], "ratio_2s": sol2["ratio"],
        "sky_2s": sol2["sky"],
        "chi2_3s": chi2_3s_pure, **{f"{k}_3s": v for k, v in sol3.items() if k != "chi2"},
        "redchi2_1s": s1["chi2"] / (n_pix - 4), "redchi2_2s": chi2_2s_pure / (n_pix - 7),
        "redchi2_3s": chi2_3s_pure / (n_pix - 10),
        "dBIC_1s_2s": bic["1star"] - bic["2star"], "dBIC_2s_3s": bic["2star"] - bic["3star"],
        "chi2_1s_sky2": s1_sky2["chi2"], "redchi2_1s_sky2": s1_sky2["chi2"] / (n_pix - 3),
        "dBIC_1ssky2_2s": (s1_sky2["chi2"] + 3 * np.log(n_pix)) - (chi2_2s_pure + 7 * np.log(n_pix)), "chi2_1s_lsq": s1_lsq["chi2"], "tf_1s_lsq": s1_lsq["tf"],
        "xcg_1s_lsq": s1_lsq["xcg"], "ycg_1s_lsq": s1_lsq["ycg"],
        "tf_1s_sky2": s1_sky2["tf"], "xcg_1s_sky2": s1_sky2["xcg"], "ycg_1s_sky2": s1_sky2["ycg"],
        "redchi2_1s_lsq": s1_lsq["chi2"] / (n_pix - 4),
        "dBIC_1slsq_2s": (s1_lsq["chi2"] + 4 * np.log(n_pix)) - (chi2_2s_pure + 7 * np.log(n_pix)),
        "best_model": table.loc[table["BIC"].idxmin(), "model"],
        **geo,
        "fit_warnings": "; ".join(warnings),
    }
    ep.save_json(os.path.join(dither_dir, f"{name}_summary.json"),
                 {**summary, "config": prep["config"], "comparison": table.to_dict(orient="records"),
                  "lrt": lrt.to_dict(orient="records"), "third_star_guess": diag["third_star"]})
    arrays = dict(image=image, model_1s=s1["model"], star_xy_1s=(s1["xcg"], s1["ycg"]), model_1s_lsq=s1_lsq["model"], model_2s=model_2s, model_3s=model_3s,
                  star_par2=star_par2, star_par3=star_par3, dx_t=prep["dx_t"], dy_t=prep["dy_t"])
    return dict(summary=summary, arrays=arrays, table=table, lrt=lrt)
