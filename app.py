"""
Streamlit GUI for moviecondense.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

The interface is deliberately thin. Every control maps to one methodological
choice, and the verification panel lets a researcher confirm that the
automatic axis and ROI segmentation are correct before trusting the numbers.
Nothing is hidden behind "magic"; if a default is wrong for your data, you
change it and re-run.
"""

import io
import os
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st

import moviecondense as mc


st.set_page_config(page_title="Movie condenser", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False)
def _load_from_bytes(data: bytes, suffix: str):
    """Write uploaded bytes to a temp file and load a (T,H,W) stack."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    try:
        stack, meta = mc.load_stack(path)
    finally:
        os.unlink(path)
    return stack, meta


@st.cache_data(show_spinner=False)
def _demo_stack():
    """A synthetic movie with a known wave speed, for trying the tool."""
    rng = np.random.default_rng(0)
    T, H, W, dt = 120, 160, 200, 0.5
    t = np.arange(T)
    bleach = np.exp(-t / 180.0)
    mov = np.ones((T, H, W), np.float32) * 300.0 * bleach[:, None, None]
    yy, xx = np.mgrid[0:H, 0:W]
    for ti in range(T):
        front = 10 + 2.2 * ti
        d = xx - front - 0.3 * (yy - H / 2)
        mov[ti] += 900 * np.exp(-(d ** 2) / (2 * 12.0 ** 2)) * bleach[ti]
    for (cy, cx, f, ph) in [(40, 60, .10, 0), (110, 150, .07, 8),
                            (70, 30, .13, 3), (130, 90, .09, 15),
                            (30, 170, .11, 20)]:
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 7.0 ** 2))
        osc = np.clip(np.sin(2 * np.pi * f * t + ph), 0, None) ** 2
        mov += (700 * osc)[:, None, None] * blob[None] * bleach[:, None, None]
    mov += rng.normal(0, 12, mov.shape).astype(np.float32)
    return np.clip(mov, 0, None).astype(np.float32), {"frame_interval_s": dt}


def _fig_to_png(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _verification_overlay(res):
    """Std projection with the kymograph axis and ROI outlines drawn on top,
    so the user can confirm the automatic choices are sensible."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(res.proj["std"], cmap="inferno")
    p0, p1 = res.kymo_line
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "c--", lw=2, label="kymograph axis")
    ax.contour(res.rois.labels > 0, levels=[0.5], colors="w", linewidths=0.8)
    ax.set_title("Verification: std projection\ndashed = wave axis, white = detected ROIs",
                 fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=8)
    return fig


# --------------------------------------------------------------------------- #
# Sidebar: data + methodological controls
# --------------------------------------------------------------------------- #

st.sidebar.header("1. Data")
source = st.sidebar.radio("Source", ["Demo (synthetic wave)", "Upload movie"])

uploaded = None
if source == "Upload movie":
    uploaded = st.sidebar.file_uploader(
        "TIFF stack (.tif/.tiff) or video (.mp4/.avi/.mov)",
        type=["tif", "tiff", "mp4", "avi", "mov"])

st.sidebar.header("2. Calibration")
dt = st.sidebar.number_input("Frame interval (s/frame)", value=0.5,
                             min_value=0.0, step=0.1, format="%.3f")
px = st.sidebar.number_input("Pixel size (um/px)", value=0.65,
                             min_value=0.0, step=0.05, format="%.3f")
dt = dt or None
px = px or None

st.sidebar.header("3. Accuracy controls")
bleach = st.sidebar.checkbox("Photobleach correction", value=True,
                             help="Removes global exponential decay so timing is not biased toward early frames.")
baseline_pct = st.sidebar.slider("F0 baseline percentile", 1, 50, 10,
                                 help="Low percentile estimates resting fluorescence robustly even for often-active pixels.")
tcc_method = st.sidebar.selectbox("Time-encoding", ["peak", "com"],
                                  help="peak = time of max dF/F. com = intensity-weighted centre of mass in time (more robust for broad, slow signals).")
tcc_cmap = st.sidebar.selectbox("Colormap", ["hsv", "cividis", "viridis", "plasma"],
                                index=1,
                                help="cividis/viridis are colourblind-safe and survive grayscale printing. hsv is the classic rainbow.")
coh_min = st.sidebar.slider("Wave-coherence gate", 0.0, 1.0, 0.55, 0.05,
                            help="Below this the tool reports no wave speed rather than a guessed one. Lower only if you know a wave is present and want a provisional number.")
denoise_xy = st.sidebar.slider("Spatial denoise (px)", 0.0, 4.0, 0.0, 0.5,
                               help="In-plane smoothing before dF/F. Raises signal-to-noise so a weak but real wave can clear the coherence gate. 0 disables it.")
tcc_gamma = st.sidebar.slider("Brightness gamma", 0.3, 1.0, 0.7, 0.05,
                              help="Temporal color code brightness curve. Below 1 lifts dim but real signal; lower it to chase weak dynamics.")

st.sidebar.header("4. Kymograph axis")
auto_axis = st.sidebar.checkbox("Auto axis (PCA of active region)", value=True)
line = None
if not auto_axis:
    c1, c2 = st.sidebar.columns(2)
    x0 = c1.number_input("x0", value=10.0)
    y0 = c2.number_input("y0", value=80.0)
    x1 = c1.number_input("x1", value=190.0)
    y1 = c2.number_input("y1", value=80.0)
    line = ((x0, y0), (x1, y1))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

st.title("Time-lapse movie condenser")
st.caption("Condense a fluorescence movie into a faithful, print-ready summary. "
           "Built for calcium signaling, where the story is spatiotemporal.")

# resolve the stack
stack = None
if source == "Demo (synthetic wave)":
    stack, meta = _demo_stack()
    dt = dt or meta.get("frame_interval_s")
elif uploaded is not None:
    suffix = os.path.splitext(uploaded.name)[1].lower()
    stack, meta = _load_from_bytes(uploaded.getvalue(), suffix)
    dt = dt or meta.get("frame_interval_s")

if stack is None:
    st.info("Choose the demo or upload a movie to begin.")
    st.stop()

st.write(f"Loaded stack: {stack.shape[0]} frames, {stack.shape[1]} x {stack.shape[2]} px")

with st.spinner("Condensing..."):
    res = mc.condense(stack, frame_interval_s=dt, px_size_um=px,
                      kymo_line=line, tcc_method=tcc_method, tcc_cmap=tcc_cmap,
                      bleach_correct=bleach, baseline_percentile=baseline_pct,
                      coh_min=coh_min, denoise_xy=denoise_xy, tcc_gamma=tcc_gamma)

# ---- the single image ----------------------------------------------------- #
st.header("One-image summary (temporal color code)")
st.write("Hue encodes the time each pixel peaked; brightness encodes amplitude. "
         "A propagating wave appears as a directional color gradient. Read absolute "
         "timing off the colorbar.")
single_path = os.path.join(tempfile.gettempdir(), "tcc_single.png")
mc.save_single_image(res, single_path, tcc_cmap=tcc_cmap, dpi=300,
                     title="Temporal color code")
st.image(single_path, use_container_width=False)
with open(single_path, "rb") as fh:
    st.download_button("Download one-image summary (300 dpi PNG)",
                       fh.read(), file_name="movie_tcc.png", mime="image/png")

# ---- verification --------------------------------------------------------- #
st.header("Verification")
col_v, col_n = st.columns([1, 1])
with col_v:
    st.pyplot(_verification_overlay(res))
with col_n:
    st.subheader("Recovered numbers")
    if res.wave_speed_px_per_frame:
        slope = abs(res.wave_speed_px_per_frame)
        mode = res.meta.get("wave_mode")
        r2 = res.meta.get("wave_r2")
        coh = res.meta.get("wave_coherence")
        st.write(f"Wave speed: {slope:.3f} px/frame  ({mode} estimator)")
        if dt and px:
            st.write(f"Physical speed: {slope * px / dt:.3f} um/s")
        st.caption(f"planarity R2 = {r2:.3f}, flow coherence = {coh:.3f}. "
                   f"Planar fit used when R2 is high; local conduction-velocity "
                   f"field used for curved fronts.")
        ridge = res.meta.get("kymo_ridge_px_per_frame")
        if ridge:
            st.caption(f"Independent kymograph-ridge cross-check: {abs(ridge):.3f} px/frame.")
    else:
        st.write("No coherent wave detected. The movie may be oscillatory rather "
                 "than propagating, or the signal-to-noise is too low to resolve a "
                 "front. No speed is reported rather than a guessed one.")
    st.write(f"Detected ROIs: {res.rois.traces.shape[0]}")
    st.caption("Confirm the dashed axis runs along the true propagation direction "
               "and the white outlines cover the real active regions. If not, "
               "switch off auto axis and set endpoints, or adjust the baseline "
               "percentile, then re-run.")

# ---- full composite ------------------------------------------------------- #
st.header("Full publication figure")
st.write("Montage for orientation, temporal color code, kymograph with speed, "
         "per-ROI dF/F heatmap and traces, plus std and max projections.")
comp_path = os.path.join(tempfile.gettempdir(), "composite.png")
mc.make_figure(res, comp_path, title="Movie summary", tcc_cmap=tcc_cmap, dpi=300)
st.image(comp_path, use_container_width=True)
with open(comp_path, "rb") as fh:
    st.download_button("Download full figure (300 dpi PNG)",
                       fh.read(), file_name="movie_summary.png", mime="image/png")
