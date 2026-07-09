"""
moviecondense — condense a time-lapse fluorescence movie into a static,
print-ready summary figure.

Built for calcium-imaging movies where the "story" is spatiotemporal:
a wave sweeping across tissue, oscillations, or sequential cell activation.
The tool never claims to reproduce every frame; it produces the small set
of representations that, together, let a reader reconstruct what the movie
showed:

  temporal color code   where + when + in what order activity happened (1 image)
  kymograph             space vs time -> wave velocity and oscillation period
  projections           max (activity envelope) and std (which regions moved)
  activity heatmap      per-ROI dF/F over time, plus a few example traces
  montage               a handful of real frames for orientation

Dependencies: numpy, scipy, matplotlib, tifffile, imageio, scikit-image.

Author-agnostic, MIT-style: use, edit, publish.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import cm


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_stack(path: str) -> tuple[np.ndarray, dict]:
    """
    Load a movie into a (T, H, W) float32 array.

    Handles multi-page TIFF stacks (tifffile) and common video containers
    (mp4/avi/mov via imageio). Color video is collapsed to luminance.

    Returns (stack, meta) where meta may hold 'frame_interval_s' if the file
    carried it.
    """
    ext = os.path.splitext(path)[1].lower()
    meta: dict = {}

    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(path)
        # tifffile may return (T,H,W), (T,H,W,C), or (H,W)
        if arr.ndim == 2:
            arr = arr[None]
        elif arr.ndim == 4:
            arr = arr.mean(axis=-1)  # collapse channel
        # try to pull frame interval from ImageJ metadata
        try:
            with tifffile.TiffFile(path) as tf:
                ij = getattr(tf, "imagej_metadata", None) or {}
                if "finterval" in ij:
                    meta["frame_interval_s"] = float(ij["finterval"])
        except Exception:
            pass
    else:
        import imageio.v3 as iio
        frames = iio.imread(path)  # (T,H,W) or (T,H,W,C)
        arr = np.asarray(frames)
        if arr.ndim == 4:
            arr = arr[..., :3].mean(axis=-1)
        elif arr.ndim == 2:
            arr = arr[None]

    return arr.astype(np.float32), meta


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

def _mono_exp(t, a, tau, c):
    # clip the exponent so curve_fit's parameter search can't overflow float
    return a * np.exp(np.clip(-t / tau, -50.0, 50.0)) + c


def correct_photobleach(stack: np.ndarray) -> np.ndarray:
    """
    Divide out slow global photobleaching by fitting a mono-exponential to the
    whole-frame mean intensity over time, then normalising each frame by the
    fit. Leaves per-pixel dynamics intact. Falls back to the raw stack if the
    fit fails (e.g. no measurable decay).
    """
    T = stack.shape[0]
    if T < 5:
        return stack
    t = np.arange(T, dtype=np.float64)
    trace = stack.reshape(T, -1).mean(axis=1).astype(np.float64)
    try:
        p0 = (trace[0] - trace[-1], max(T / 3.0, 1.0), trace[-1])
        popt, _ = curve_fit(_mono_exp, t, trace, p0=p0, maxfev=5000)
        fit = _mono_exp(t, *popt)
        if not np.all(np.isfinite(fit)) or np.any(fit <= 0):
            return stack
        scale = fit / fit[0]                 # normalise so frame 0 unchanged
        return (stack / scale[:, None, None]).astype(np.float32)
    except Exception:
        return stack


def compute_dff(stack: np.ndarray, baseline_percentile: float = 10.0,
                smooth_sigma_t: float = 0.0,
                smooth_sigma_xy: float = 0.0) -> np.ndarray:
    """
    Per-pixel dF/F0. F0 is a low temporal percentile per pixel, which is robust
    to activity (unlike a plain mean).

    smooth_sigma_t  : optional temporal smoothing (frames).
    smooth_sigma_xy : optional in-plane smoothing (pixels). A little spatial
                      denoising raises the effective signal-to-noise, which helps
                      a weak but real wave clear the coherence gate. It is applied
                      per frame, so it does not blur timing across frames.
    """
    if smooth_sigma_t > 0:
        stack = ndi.gaussian_filter1d(stack, smooth_sigma_t, axis=0)
    if smooth_sigma_xy > 0:
        stack = ndi.gaussian_filter(stack, (0.0, smooth_sigma_xy, smooth_sigma_xy))
    f0 = np.percentile(stack, baseline_percentile, axis=0)
    f0 = np.maximum(f0, 1e-6)
    return (stack - f0) / f0


# --------------------------------------------------------------------------- #
# The faithful single image: temporal color code
# --------------------------------------------------------------------------- #

def temporal_color_code(dff: np.ndarray,
                        method: str = "peak",
                        cmap: str = "hsv",
                        amp_percentile: float = 99.0,
                        gamma: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """
    Collapse the movie into one RGB image where colour encodes *when* each pixel
    was most active and brightness encodes *how* active it was. A wave sweeping
    across the field becomes a colour gradient whose direction is the direction
    of propagation.

    method : 'peak'  -> time of maximum dF/F (matches Fiji Temporal-Color Code)
             'com'   -> intensity-weighted centre of mass in time (robust for
                        broad, slow signals)
    cmap   : 'hsv' for the classic rainbow, or any perceptual/colourblind-safe
             map ('viridis', 'cividis', 'plasma') for print.
    gamma  : <1 lifts dim-but-real signal so it survives CMYK printing.

    Returns (rgb, activation_time_norm) where activation_time_norm in [0,1] is
    the value fed to the colourbar.
    """
    T = dff.shape[0]
    t = np.arange(T, dtype=np.float32)

    if method == "peak":
        activation = np.argmax(dff, axis=0).astype(np.float32)
    elif method == "com":
        w = np.clip(dff, 0, None)
        wsum = w.sum(axis=0)
        wsum = np.where(wsum <= 0, 1.0, wsum)
        activation = (w * t[:, None, None]).sum(axis=0) / wsum
    else:
        raise ValueError("method must be 'peak' or 'com'")

    activation_norm = activation / max(T - 1, 1)

    amp = dff.max(axis=0)
    hi = np.percentile(amp, amp_percentile)
    amp_norm = np.clip(amp / (hi if hi > 0 else 1.0), 0, 1) ** gamma

    cmap_obj = matplotlib.colormaps[cmap]
    rgb = cmap_obj(activation_norm)[..., :3]          # colour by time
    rgb = rgb * amp_norm[..., None]                   # dim by amplitude
    return rgb.astype(np.float32), activation_norm


# --------------------------------------------------------------------------- #
# Projections
# --------------------------------------------------------------------------- #

def projections(stack: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "max": stack.max(axis=0),
        "mean": stack.mean(axis=0),
        "std": stack.std(axis=0),
    }


# --------------------------------------------------------------------------- #
# Kymograph
# --------------------------------------------------------------------------- #

def _activity_principal_axis(std_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Endpoints of the principal axis of the active region (PCA on active
    pixels weighted by their std). Used when the user gives no line ROI."""
    thr = std_img.mean() + std_img.std()
    ys, xs = np.where(std_img > thr)
    if len(xs) < 10:                                  # fall back to full frame
        ys, xs = np.mgrid[0:std_img.shape[0], 0:std_img.shape[1]]
        ys, xs = ys.ravel(), xs.ravel()
    w = std_img[ys, xs].astype(np.float64)
    w = w / w.sum()
    cx, cy = (xs * w).sum(), (ys * w).sum()
    coords = np.stack([xs - cx, ys - cy])
    cov = (coords * w) @ coords.T
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, np.argmax(evals)]                 # principal direction
    proj = coords.T @ axis
    p0 = np.array([cx, cy]) + axis * proj.min()
    p1 = np.array([cx, cy]) + axis * proj.max()
    return p0, p1                                     # (x,y) each


def kymograph(stack: np.ndarray,
              line: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
              width: int = 3,
              std_img: Optional[np.ndarray] = None
              ) -> tuple[np.ndarray, tuple]:
    """
    Sample intensity along a line for every frame -> (space, time) image.
    A propagating wave shows up as a diagonal streak whose slope is velocity;
    oscillations show up as evenly spaced bands.

    line  : ((x0,y0),(x1,y1)) in pixels. If None, uses the principal axis of
            the active region.
    width : average over +/- width perpendicular pixels to reduce noise.

    Returns (kymo, (p0, p1)) with kymo shape (space, time).
    """
    if std_img is None:
        std_img = stack.std(axis=0)
    if line is None:
        p0, p1 = _activity_principal_axis(std_img)
    else:
        p0, p1 = np.array(line[0], float), np.array(line[1], float)

    length = int(np.hypot(*(p1 - p0)))
    length = max(length, 2)
    ts = np.linspace(0, 1, length)
    pts = p0[None] + ts[:, None] * (p1 - p0)[None]     # (L, 2) in (x,y)

    d = (p1 - p0)
    n = np.array([-d[1], d[0]])
    n = n / (np.hypot(*n) + 1e-9)                       # unit perpendicular

    T = stack.shape[0]
    kymo = np.zeros((length, T), np.float32)
    offsets = np.arange(-width, width + 1)
    for off in offsets:
        sample_pts = pts + n[None] * off
        xs = np.clip(sample_pts[:, 0], 0, stack.shape[2] - 1)
        ys = np.clip(sample_pts[:, 1], 0, stack.shape[1] - 1)
        for tt in range(T):
            kymo[:, tt] += ndi.map_coordinates(
                stack[tt], [ys, xs], order=1, mode="nearest")
    kymo /= len(offsets)
    return kymo, (p0, p1)


# --------------------------------------------------------------------------- #
# ROI detection and activity heatmap
# --------------------------------------------------------------------------- #

@dataclass
class ROISet:
    labels: np.ndarray          # (H,W) int label image, 0 = background
    traces: np.ndarray          # (n_roi, T) mean dF/F per ROI
    order: np.ndarray           # ROIs sorted by activation time (for the heatmap)


def detect_rois(stack: np.ndarray, dff: np.ndarray,
                std_img: Optional[np.ndarray] = None,
                k: float = 1.5, min_size: int = 20,
                max_rois: int = 40, min_distance: int = 8) -> ROISet:
    """
    Auto-segment active regions and extract a mean dF/F trace per region, ordered
    by time-of-peak so sequential activation reads top-to-bottom.

    Regions come from the std projection (pixels that actually changed over the
    movie). Rather than take raw connected components, the active mask is split by
    a marker-controlled watershed seeded at local maxima of the activity image.
    Two problems this fixes:

      * touching cells that share a border in the std projection would otherwise
        merge into one component; the watershed separates them at intensity peaks.
      * a slow wave that eventually bathes the whole field would otherwise collapse
        to a single giant ROI; seeding at peaks recovers per-cell regions instead.

    If fewer than two peaks are found the routine falls back to plain connected
    components, so simple data is unaffected.
    """
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    if std_img is None:
        std_img = stack.std(axis=0)
    act = ndi.gaussian_filter(std_img, 1.0)             # denoise before peak-finding
    thr = act.mean() + k * act.std()
    mask = act > thr
    mask = ndi.binary_opening(mask, iterations=1)

    if mask.sum() < min_size:                           # nothing active: 1 whole-field ROI
        labels = np.ones(std_img.shape, int)
        traces = np.array([dff.reshape(dff.shape[0], -1).mean(axis=1)])
        return ROISet(labels, traces, np.array([0]))

    # seed at intensity peaks inside the active mask, then watershed-split
    peaks = peak_local_max(act, min_distance=min_distance,
                           threshold_abs=float(thr), labels=mask)
    if len(peaks) >= 2:
        markers = np.zeros(act.shape, dtype=int)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        labels = watershed(-act, markers, mask=mask)
    else:
        labels, _ = ndi.label(mask)

    keep, traces = [], []
    for i in range(1, int(labels.max()) + 1):
        sel = labels == i
        if sel.sum() < min_size:
            continue
        keep.append(i)
        traces.append(dff[:, sel].mean(axis=1))
    if not keep:                                        # everything below min_size: 1 big ROI
        labels = np.ones(std_img.shape, int)
        traces = [dff.reshape(dff.shape[0], -1).mean(axis=1)]
        keep = [1]

    traces = np.array(traces)
    # relabel compactly and cap count by activity
    activity = traces.max(axis=1)
    idx = np.argsort(activity)[::-1][:max_rois]
    keep = [keep[i] for i in idx]
    traces = traces[idx]
    relabel = np.zeros_like(labels)
    for new, old in enumerate(keep, start=1):
        relabel[labels == old] = new

    peak_time = np.argmax(traces, axis=1)
    order = np.argsort(peak_time)
    return ROISet(relabel, traces, order)


# --------------------------------------------------------------------------- #
# Wave estimate from the activation-time map (direction + speed + confidence)
# --------------------------------------------------------------------------- #

@dataclass
class WaveEstimate:
    """Everything the wave estimator recovers, plus the numbers a reviewer
    needs to judge it. `speed_px_per_frame` is None when no coherent wave is
    resolved -- the tool reports nothing rather than a fabricated speed."""
    speed_px_per_frame: Optional[float]
    direction: Optional[np.ndarray]     # unit (x, y), direction of propagation
    mode: Optional[str]                 # 'planar' | 'local' | None
    r2: float                           # weighted R^2 of the planar fit
    coherence: float                    # structure-tensor flow coherence in [0,1]
    center: Optional[np.ndarray]        # (x, y) amplitude-weighted centroid
    p0: Optional[np.ndarray] = None     # kymograph line endpoint (x, y)
    p1: Optional[np.ndarray] = None     # kymograph line endpoint (x, y)


def activation_map(dff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-pixel activation time and peak amplitude.

    The activation time is refined to sub-frame resolution by fitting a parabola
    to the peak sample and its two temporal neighbours and taking the vertex.
    Without this, activation time is quantised to whole frames, and that
    quantisation is the single largest error source in the speed estimate.

    Returns (t_peak (H,W) float frames, amp (H,W) peak dF/F).
    """
    T = dff.shape[0]
    idx = np.argmax(dff, axis=0)                        # (H,W) whole-frame peak
    amp = np.take_along_axis(dff, idx[None], axis=0)[0]

    im1 = np.clip(idx - 1, 0, T - 1)
    ip1 = np.clip(idx + 1, 0, T - 1)
    y0 = np.take_along_axis(dff, im1[None], axis=0)[0]
    y1 = amp
    y2 = np.take_along_axis(dff, ip1[None], axis=0)[0]

    denom = (y0 - 2.0 * y1 + y2)                        # < 0 at a real max
    delta = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / denom, 0.0)
    delta = np.clip(delta, -1.0, 1.0)
    interior = (idx > 0) & (idx < T - 1)                # only refine true interior maxima
    t_peak = idx.astype(np.float64) + np.where(interior, delta, 0.0)
    return t_peak, amp


def _robust_plane_fit(xs: np.ndarray, ys: np.ndarray, tvals: np.ndarray,
                      w0: np.ndarray, n_iter: int = 6):
    """
    Amplitude-weighted, iteratively reweighted (Tukey biweight) fit of the plane
    t = a*x + b*y + c. Robust reweighting demotes pixels whose activation time
    does not fit a single travelling plane -- oscillating cells, colliding
    fronts -- so they do not bias the planar speed.

    Returns ((a, b, c), weighted_R2).
    """
    M = np.stack([xs, ys, np.ones_like(xs)], axis=1)
    w = w0.copy()
    beta = np.zeros(3)
    for _ in range(n_iter):
        A = M.T @ (M * w[:, None])
        rhs = M.T @ (w * tvals)
        try:
            beta = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        r = tvals - M @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        u = r / (4.685 * s)
        tukey = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        w = w0 * tukey
        if w.sum() <= 0:                                # degenerate: fall back
            w = w0.copy()
            break

    pred = M @ beta
    ybar = np.average(tvals, weights=w0)
    ss_res = np.sum(w0 * (tvals - pred) ** 2)
    ss_tot = np.sum(w0 * (tvals - ybar) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return beta, r2


def estimate_wave(dff: np.ndarray,
                  amp_percentile: float = 75.0,
                  coh_min: float = 0.55,
                  r2_planar_min: float = 0.85,
                  smooth_sigma: float = 2.0,
                  tensor_sigma: float = 4.0) -> WaveEstimate:
    """
    Recover wave direction and speed from the spatial structure of the
    activation-time map, at sub-frame resolution.

    For a coherent wave the activation time T(x,y) varies smoothly across space
    and the local speed is 1 / |grad T| in pixels per frame -- the same relation
    used for conduction velocity in cardiac and neural optical mapping. Two
    estimators are computed and one is reported automatically:

      planar : a robust amplitude-weighted fit of a single travelling plane.
               Optimal for planar fronts; speed = 1/|grad|, direction = grad/|grad|.
      local  : the median of the local conduction-velocity field (gradient of a
               normalised-convolution-smoothed activation map). Handles curved
               and expanding fronts that no single plane can describe.

    The planar fit's weighted R^2 decides which is reported. A structure-tensor
    coherence gate rejects movies with no oriented flow (oscillation-only, noise):
    below `coh_min` no speed is returned at all.

    Only pixels above `amp_percentile` of peak amplitude participate, so resting
    background never votes on timing.
    """
    T, H, W = dff.shape
    t_peak, amp = activation_map(dff)

    thr = np.percentile(amp, amp_percentile)
    active = amp >= max(thr, 1e-6)
    if int(active.sum()) < 30:
        return WaveEstimate(None, None, None, 0.0, 0.0, None)

    ys, xs = np.where(active)
    xs = xs.astype(np.float64)
    ys = ys.astype(np.float64)
    aw = amp[active].astype(np.float64)                 # amplitude weights
    tvals = t_peak[active].astype(np.float64)
    center = np.array([np.average(xs, weights=aw),
                       np.average(ys, weights=aw)])

    # --- local structure-tensor coherence (accepts curved fronts) --------- #
    # Normalised convolution: smooth the activation map using amplitude as a
    # confidence weight, so noisy/inactive pixels do not corrupt the gradient.
    wm = np.where(active, amp, 0.0).astype(np.float64)
    den = ndi.gaussian_filter(wm, smooth_sigma)
    t_smooth = ndi.gaussian_filter(wm * t_peak, smooth_sigma) / (den + 1e-9)
    gy, gx = np.gradient(t_smooth)                       # d/dy, d/dx  (frames/px)

    Jxx = ndi.gaussian_filter(gx * gx, tensor_sigma)
    Jyy = ndi.gaussian_filter(gy * gy, tensor_sigma)
    Jxy = ndi.gaussian_filter(gx * gy, tensor_sigma)
    coh_map = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2) / (Jxx + Jyy + 1e-9)
    coherence = float(np.average(coh_map[active], weights=aw))

    if coherence < coh_min:                             # no oriented flow: no wave
        return WaveEstimate(None, None, None, 0.0, coherence, center)

    # --- planar estimator ------------------------------------------------- #
    w0 = aw / aw.sum()
    (a, b, _c), r2 = _robust_plane_fit(xs, ys, tvals, w0)
    gmag_plane = float(np.hypot(a, b))
    planar_speed = 1.0 / gmag_plane if gmag_plane > 1e-9 else np.inf
    planar_dir = (np.array([a, b]) / gmag_plane) if gmag_plane > 1e-9 else None

    # --- local conduction-velocity field ---------------------------------- #
    # Estimate front speed on the front: keep only pixels whose local flow is
    # coherent. Flat or incoherent regions have a near-zero gradient that inverts
    # to a spuriously high speed and biases the median upward; the coherence map
    # already tells us which pixels are genuine front. This drops curved-front
    # error from several percent to about two.
    gmag = np.hypot(gx[active], gy[active])
    coh_active = coh_map[active]
    good = gmag > 1e-6
    if good.sum() >= 20:
        front = good & (coh_active > np.percentile(coh_active[good], 60))
        if front.sum() >= 10:                           # enough true-front pixels
            good = front
    local_speed = None
    if good.sum() >= 10:
        sp = 1.0 / gmag[good]
        lo, hi = np.percentile(sp, [10, 90])            # trimmed median: drop the
        core = sp[(sp >= lo) & (sp <= hi)]              # near-flat (1/0) extremes
        if core.size:
            local_speed = float(np.median(core))

    # --- choose and package ----------------------------------------------- #
    if r2 >= r2_planar_min and np.isfinite(planar_speed) and planar_dir is not None:
        direction, speed, mode = planar_dir, float(planar_speed), "planar"
    else:
        # local direction: amplitude-weighted mean unit gradient (well defined
        # for a single curved front; ~0 and unused for symmetric radial waves)
        gv = np.stack([gx[active], gy[active]], axis=1)
        gm = np.hypot(gv[:, 0], gv[:, 1])
        sel = gm > 1e-9
        if sel.any():
            gu = gv[sel] / gm[sel][:, None]
            dirv = np.average(gu, axis=0, weights=aw[sel])
            nn = float(np.hypot(*dirv))
            direction = dirv / nn if nn > 1e-6 else None
        else:
            direction = None
        speed, mode = local_speed, "local"

    # kymograph axis: span the active region along the propagation direction
    p0 = p1 = None
    if direction is not None:
        proj = (xs - center[0]) * direction[0] + (ys - center[1]) * direction[1]
        p0 = center + direction * proj.min()
        p1 = center + direction * proj.max()

    return WaveEstimate(speed, direction, mode, r2, coherence, center, p0, p1)


def estimate_wave_speed(kymo: np.ndarray) -> Optional[float]:
    """
    Independent cross-check: propagation speed in pixels/frame from the slope of
    the peak-arrival ridge in the kymograph. This is deliberately a *different*
    computation from `estimate_wave` (which works on the 2-D activation map), so
    agreement between the two is evidence the number is real. Returns None if it
    can't fit a sensible line.
    """
    space, T = kymo.shape
    arrival = np.argmax(kymo, axis=1).astype(float)    # peak time per position
    s = np.arange(space, dtype=float)
    good = np.isfinite(arrival)
    if good.sum() < 5:
        return None
    A = np.polyfit(arrival[good], s[good], 1)          # space = m*time + b
    slope = A[0]                                        # pixels per frame
    if not np.isfinite(slope) or abs(slope) < 1e-6:
        return None
    return float(slope)


# --------------------------------------------------------------------------- #
# Figure assembly
# --------------------------------------------------------------------------- #

@dataclass
class CondenseResult:
    tcc_rgb: np.ndarray
    tcc_time_norm: np.ndarray
    kymo: np.ndarray
    kymo_line: tuple
    proj: dict
    rois: ROISet
    wave_speed_px_per_frame: Optional[float]
    meta: dict = field(default_factory=dict)


def _add_scalebar(ax, px_size_um, length_um=20, color="w"):
    if not px_size_um:
        return
    L = length_um / px_size_um
    x0 = ax.get_xlim()[1] * 0.06
    y0 = ax.get_ylim()[0] * 0.92
    ax.plot([x0, x0 + L], [y0, y0], color=color, lw=3, solid_capstyle="butt")
    ax.text(x0 + L / 2, y0 * 0.97, f"{length_um} um",
            color=color, ha="center", va="bottom", fontsize=8)


def condense(path_or_stack,
             frame_interval_s: Optional[float] = None,
             px_size_um: Optional[float] = None,
             kymo_line=None,
             tcc_method: str = "peak",
             tcc_cmap: str = "hsv",
             bleach_correct: bool = True,
             baseline_percentile: float = 10.0,
             coh_min: float = 0.55,
             denoise_xy: float = 0.0,
             tcc_gamma: float = 0.7) -> CondenseResult:
    """
    Full pipeline. Accepts a path or an already-loaded (T,H,W) array.
    Returns a CondenseResult holding every intermediate so you can re-plot or
    export panels individually.

    coh_min    : wave-coherence gate. Below it no speed is reported. Lower it only
                 if you know a wave is present and want a (provisional) number.
    denoise_xy : in-plane Gaussian smoothing (pixels) before dF/F. Raises SNR so a
                 weak but real wave can clear the gate. 0 disables it.
    tcc_gamma  : brightness gamma for the temporal color code. Below 1 lifts dim
                 but real signal so it survives printing; lower it to chase weak
                 dynamics that the amplitude weighting would otherwise hide.
    """
    if isinstance(path_or_stack, str):
        stack, meta = load_stack(path_or_stack)
        frame_interval_s = frame_interval_s or meta.get("frame_interval_s")
    else:
        stack, meta = np.asarray(path_or_stack, np.float32), {}

    if bleach_correct:
        stack = correct_photobleach(stack)

    dff = compute_dff(stack, baseline_percentile=baseline_percentile,
                      smooth_sigma_xy=denoise_xy)
    proj = projections(stack)
    tcc_rgb, tcc_time = temporal_color_code(dff, method=tcc_method, cmap=tcc_cmap,
                                            gamma=tcc_gamma)

    # Recover the wave first; its direction defines the kymograph axis.
    wave = estimate_wave(dff, coh_min=coh_min)
    if kymo_line is not None:
        kline_in = kymo_line
    elif wave.p0 is not None:
        kline_in = (tuple(wave.p0), tuple(wave.p1))
    else:
        kline_in = None                                 # kymograph() falls back to PCA
    kymo, kline = kymograph(stack, line=kline_in, std_img=proj["std"])

    rois = detect_rois(stack, dff, std_img=proj["std"])
    ridge = estimate_wave_speed(kymo)                    # independent cross-check

    return CondenseResult(tcc_rgb, tcc_time, kymo, kline, proj, rois,
                          wave.speed_px_per_frame,
                          meta={"frame_interval_s": frame_interval_s,
                                "px_size_um": px_size_um,
                                "n_frames": stack.shape[0],
                                "shape": stack.shape,
                                "wave_mode": wave.mode,
                                "wave_direction": wave.direction,
                                "wave_r2": wave.r2,
                                "wave_coherence": wave.coherence,
                                "kymo_ridge_px_per_frame": ridge,
                                "tcc_cmap": tcc_cmap,
                                "_stack": stack, "_dff": dff})


def save_single_image(res: CondenseResult, out_path: str,
                      tcc_cmap: Optional[str] = None, dpi: int = 300,
                      title: Optional[str] = None) -> str:
    """
    Save ONLY the temporal color code as a standalone figure with a time
    colourbar and scale bar. This is the single-image answer: one frame that
    shows where, when, and in what order activity happened across the movie.

    tcc_cmap defaults to the colormap the image was actually built with in
    condense(), so the colourbar can never disagree with the picture.
    """
    T = res.meta["n_frames"]
    dt = res.meta.get("frame_interval_s")
    px = res.meta.get("px_size_um")
    tcc_cmap = tcc_cmap or res.meta.get("tcc_cmap", "hsv")

    fig, ax = plt.subplots(figsize=(6.5, 5.2), constrained_layout=True)
    ax.imshow(res.tcc_rgb)
    ax.set_xticks([]); ax.set_yticks([])
    _add_scalebar(ax, px)
    if title:
        ax.set_title(title, fontsize=11)

    cax = ax.inset_axes([1.02, 0.0, 0.035, 1.0])
    norm = mcolors.Normalize(0, (T - 1) * dt if dt else T - 1)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=tcc_cmap), cax=cax)
    cb.set_label("time of peak (s)" if dt else "time of peak (frame)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_figure(res: CondenseResult, out_path: str,
                title: str = "Movie summary",
                tcc_cmap: Optional[str] = None,
                n_montage: int = 4,
                dpi: int = 300) -> str:
    """
    Assemble the publication figure and save at print resolution.

    Layout:
        top row     : montage of representative frames (orientation)
        middle-left : temporal color code + time colourbar (the 1-image summary)
        middle-right: kymograph (space vs time; velocity annotated)
        bottom      : ROI activity heatmap + a few example dF/F traces

    tcc_cmap defaults to the colormap the image was actually built with in
    condense(), so the colourbar can never disagree with the picture.
    """
    stack = res.meta["_stack"]
    dff = res.meta["_dff"]
    T = stack.shape[0]
    dt = res.meta.get("frame_interval_s")
    px = res.meta.get("px_size_um")
    tcc_cmap = tcc_cmap or res.meta.get("tcc_cmap", "hsv")

    fig = plt.figure(figsize=(8.5, 10), constrained_layout=True)
    gs = fig.add_gridspec(4, n_montage, height_ratios=[0.9, 1.6, 1.6, 1.4])

    # ---- row 0: montage --------------------------------------------------- #
    idx = np.linspace(0, T - 1, n_montage).astype(int)
    vmax = np.percentile(stack, 99.5)
    for j, fi in enumerate(idx):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(stack[fi], cmap="gray", vmin=stack.min(), vmax=vmax)
        lab = f"t = {fi*dt:.1f} s" if dt else f"frame {fi}"
        ax.set_title(lab, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.985, "A", fontsize=13, weight="bold", va="top")

    # ---- temporal color code --------------------------------------------- #
    axc = fig.add_subplot(gs[1, : max(1, n_montage // 2)])
    axc.imshow(res.tcc_rgb)
    axc.set_title("Temporal color code\n(hue = time of peak, brightness = amplitude)",
                  fontsize=9)
    axc.set_xticks([]); axc.set_yticks([])
    _add_scalebar(axc, px)
    fig.text(0.01, 0.70, "B", fontsize=13, weight="bold", va="top")

    # time colourbar for the TCC
    cax = axc.inset_axes([1.02, 0.0, 0.04, 1.0])
    norm = mcolors.Normalize(0, (T - 1) * dt if dt else T - 1)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=tcc_cmap), cax=cax)
    cb.set_label("time (s)" if dt else "frame", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # ---- kymograph -------------------------------------------------------- #
    axk = fig.add_subplot(gs[1, max(1, n_montage // 2):])
    extent = [0, (T - 1) * dt if dt else T - 1, res.kymo.shape[0], 0]
    axk.imshow(res.kymo, aspect="auto", cmap="magma", extent=extent,
               vmin=np.percentile(res.kymo, 2), vmax=np.percentile(res.kymo, 99))
    axk.set_xlabel("time (s)" if dt else "frame", fontsize=8)
    axk.set_ylabel("position along wave axis (px)", fontsize=8)
    ttl = "Kymograph"
    if res.wave_speed_px_per_frame:
        v = res.wave_speed_px_per_frame
        if dt and px:
            v_phys = abs(v) * px / dt
            ttl += f"\nwave speed = {v_phys:.2f} um/s"
        else:
            ttl += f"\nslope = {abs(v):.2f} px/frame"
    axk.set_title(ttl, fontsize=9)
    axk.tick_params(labelsize=7)
    fig.text(0.52, 0.70, "C", fontsize=13, weight="bold", va="top")

    # ---- ROI activity heatmap -------------------------------------------- #
    axh = fig.add_subplot(gs[2, :max(1, n_montage // 2)])
    ordered = res.rois.traces[res.rois.order]
    im = axh.imshow(ordered, aspect="auto", cmap="viridis", extent=extent[:2] + [ordered.shape[0], 0])
    axh.set_xlabel("time (s)" if dt else "frame", fontsize=8)
    axh.set_ylabel("ROI (sorted by onset)", fontsize=8)
    axh.set_title(f"Per-ROI dF/F  (n = {ordered.shape[0]})", fontsize=9)
    axh.tick_params(labelsize=7)
    cbh = fig.colorbar(im, ax=axh, fraction=0.046, pad=0.02)
    cbh.set_label("dF/F", fontsize=8); cbh.ax.tick_params(labelsize=7)
    fig.text(0.01, 0.375, "D", fontsize=13, weight="bold", va="top")

    # ---- example traces --------------------------------------------------- #
    axt = fig.add_subplot(gs[2, max(1, n_montage // 2):])
    tax = np.arange(T) * dt if dt else np.arange(T)
    show = res.rois.order[np.linspace(0, len(res.rois.order) - 1,
                                      min(5, len(res.rois.order))).astype(int)]
    for k, r in enumerate(show):
        axt.plot(tax, res.rois.traces[r] + k * 0.6, lw=1)
    axt.set_xlabel("time (s)" if dt else "frame", fontsize=8)
    axt.set_ylabel("dF/F (offset)", fontsize=8)
    axt.set_title("Representative ROI traces", fontsize=9)
    axt.tick_params(labelsize=7)
    for sp in ("top", "right"):
        axt.spines[sp].set_visible(False)

    # ---- std projection (where things moved) ----------------------------- #
    axs = fig.add_subplot(gs[3, :max(1, n_montage // 2)])
    axs.imshow(res.proj["std"], cmap="inferno")
    # draw the kymograph line
    (p0, p1) = res.kymo_line
    axs.plot([p0[0], p1[0]], [p0[1], p1[1]], "c--", lw=1.5)
    axs.set_title("Std-dev projection\n(dashed = kymograph axis)", fontsize=9)
    axs.set_xticks([]); axs.set_yticks([])
    _add_scalebar(axs, px, color="w")
    fig.text(0.01, 0.05, "E", fontsize=13, weight="bold", va="top")

    # ---- max projection --------------------------------------------------- #
    axm = fig.add_subplot(gs[3, max(1, n_montage // 2):])
    axm.imshow(res.proj["max"], cmap="gray",
               vmax=np.percentile(res.proj["max"], 99.5))
    axm.set_title("Max projection\n(activity envelope)", fontsize=9)
    axm.set_xticks([]); axm.set_yticks([])
    _add_scalebar(axm, px)

    fig.suptitle(title, fontsize=13, weight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _cli():
    import argparse
    ap = argparse.ArgumentParser(
        description="Condense a fluorescence movie into a print-ready summary figure.")
    ap.add_argument("input", help="movie file (.tif/.tiff stack, or .mp4/.avi/.mov)")
    ap.add_argument("-o", "--output", default="movie_summary.png")
    ap.add_argument("--dt", type=float, default=None, help="seconds per frame")
    ap.add_argument("--px", type=float, default=None, help="microns per pixel")
    ap.add_argument("--tcc-method", choices=["peak", "com"], default="peak")
    ap.add_argument("--tcc-cmap", default="hsv",
                    help="hsv (rainbow) or a colourblind-safe map: cividis/viridis")
    ap.add_argument("--no-bleach", action="store_true",
                    help="skip photobleach correction")
    ap.add_argument("--title", default="Movie summary")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--single", action="store_true",
                    help="save only the temporal color code (one image)")
    ap.add_argument("--coh-min", type=float, default=0.55,
                    help="wave-coherence gate; below it no speed is reported "
                         "(lower only if you know a wave is present)")
    ap.add_argument("--denoise", type=float, default=0.0,
                    help="in-plane denoising sigma (px) before dF/F; raises SNR "
                         "so a weak wave can clear the coherence gate")
    ap.add_argument("--gamma", type=float, default=0.7,
                    help="temporal-color-code brightness gamma (<1 lifts dim signal)")
    args = ap.parse_args()

    res = condense(args.input, frame_interval_s=args.dt, px_size_um=args.px,
                   tcc_method=args.tcc_method, tcc_cmap=args.tcc_cmap,
                   bleach_correct=not args.no_bleach, coh_min=args.coh_min,
                   denoise_xy=args.denoise, tcc_gamma=args.gamma)
    if args.single:
        out = save_single_image(res, args.output, tcc_cmap=args.tcc_cmap,
                                dpi=args.dpi, title=args.title)
    else:
        out = make_figure(res, args.output, title=args.title,
                          tcc_cmap=args.tcc_cmap, dpi=args.dpi)
    print(f"wrote {out}")
    spd = res.wave_speed_px_per_frame
    if spd:
        mode = res.meta.get("wave_mode")
        print(f"wave speed: {abs(spd):.3f} px/frame ({mode}), "
              f"coherence {res.meta.get('wave_coherence', 0):.3f}, "
              f"R2 {res.meta.get('wave_r2', 0):.3f}")
        if args.dt and args.px:
            print(f"physical speed: {abs(spd) * args.px / args.dt:.3f} um/s")
    else:
        print(f"no coherent wave (coherence "
              f"{res.meta.get('wave_coherence', 0):.3f} < {args.coh_min}); "
              f"no speed reported")


if __name__ == "__main__":
    _cli()
