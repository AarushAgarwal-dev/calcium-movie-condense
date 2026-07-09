# Movie condenser

A time-lapse calcium movie carries its meaning in space and time at once: a wave
crossing the tissue, cells firing in sequence, oscillations. Print one frame and
that meaning is gone. This tool takes the movie and makes a single static figure
that keeps it, and it estimates wave speed with a method you can defend to a
reviewer.

It does not try to reproduce every frame. It builds a few complementary views
that, taken together, let a reader work out what the movie showed.

![Demo summary figure](examples/demo_summary.png)

## What it produces

- **Temporal color code.** The one-image answer. Each pixel is colored by when it
  peaked and brightened by how strong that peak was. A propagating wave shows up
  as a smooth color gradient, and the colorbar gives the actual timing. This one
  picture holds both the map of where activity happened and the order it happened in.
- **Kymograph.** Intensity along the wave axis against time. A wave is a diagonal
  streak whose slope is its speed. Oscillations are evenly spaced bands.
- **Per-ROI dF/F heatmap and traces.** Active regions found automatically and
  sorted by onset, so sequential recruitment reads top to bottom.
- **Std and max projections.** Where things moved, and the overall activity envelope.
- **Montage.** A few real frames for orientation.

![One-image temporal color code](examples/demo_single.png)

## Quick start

```bash
git clone https://github.com/AarushAgarwal-dev/calcium-movie-condense.git
cd calcium-movie-condense
pip install -r requirements.txt
```

Run the GUI:

```bash
streamlit run app.py
```

It opens in your browser. Pick the built-in demo or upload your own movie (TIFF
stack, or mp4/avi/mov), set the frame interval and pixel size, and you get the
one-image summary, a verification panel, and the full figure. Download either at
300 dpi.

For batch work, use the command line:

```bash
python moviecondense.py my_movie.tif -o summary.png --dt 0.5 --px 0.65
python moviecondense.py my_movie.tif -o tcc.png --single --tcc-cmap cividis
```

`--dt` is seconds per frame and `--px` is microns per pixel. `--single` gives just
the temporal color code. `--tcc-cmap cividis` is a colorblind-safe map that also
survives grayscale printing; `hsv` is the classic rainbow.

## How it works

Six steps, and you can inspect or override each one.

1. **Load.** TIFF stacks (via `tifffile`) or video (via `imageio`) into one
   `(T, H, W)` array. ImageJ frame-interval metadata is read automatically if present.
2. **Photobleach correction.** A single exponential is fit to the whole-frame mean
   over time and divided out, normalized so frame zero is unchanged.
3. **dF/F0.** Per pixel, with the baseline F0 taken as a low temporal percentile.
4. **Temporal color code.** Hue from the time of peak dF/F (or the intensity-weighted
   center of mass in time), brightness from amplitude.
5. **Wave estimate.** Direction and speed from the gradient of the activation-time
   map (see below). This also sets the kymograph axis.
6. **ROI detection.** Active regions from the std projection, then a mean dF/F trace
   per region, ordered by onset.

## How the wave speed is measured

Two things have to hold for the figure to be worth publishing: every panel has to
be an honest transform of the data, and any number the tool prints has to be one
you can stand behind. Here is what that means in practice.

**Photobleaching is removed before any timing is measured.** Bleaching is a slow
global decay. Leave it in and every pixel looks brighter early, which biases the
time-of-peak map toward the start of the movie. Both the color code and the wave
estimate depend on that map, so the bias would spread into everything. Fitting the
global exponential and dividing it out removes it while leaving the real per-pixel
dynamics alone. If there is no measurable decay the fit falls back to the raw data,
so it never invents a trend.

**The baseline is a percentile, not a mean.** A mean baseline gets pulled up by the
signal itself, so an often-active pixel ends up with an inflated F0 and its real
activity gets suppressed. Taking F0 from a low temporal percentile estimates
resting fluorescence even for pixels that are active much of the time. This is
standard in the calcium-imaging literature.

**Speed comes from the activation-time map.** For a real wave the activation time
varies smoothly across space, and the local speed is 1 / |grad T| in pixels per
frame. This is the same relation used for conduction velocity in cardiac and neural
optical mapping. Three details make it hold up:

- The peak time is refined below one frame by fitting a parabola to the peak sample
  and its two neighbours. Without this, timing is quantized to whole frames, which
  is the biggest error source. With it, planar-wave error drops from several percent
  to about one percent.
- Two estimators run and the tool picks one. A robust amplitude-weighted plane fit
  is best for flat fronts. A local conduction-velocity field (the gradient of a
  smoothed activation map, aggregated by a trimmed median) handles curved and
  expanding fronts that no single plane can describe. The local field is measured
  only on pixels where the flow is coherent, that is, on the front itself, because
  flat or incoherent regions have a near-zero gradient that would invert to a
  spuriously high speed. The plane fit's R-squared decides which estimator is
  reported. If a flat front is mildly contaminated the tool falls back to the local
  one, which is still good to about two percent, rather than forcing a plane that
  does not fit.
- A coherence gate keeps it from inventing a wave. The structure tensor of the
  activation map measures whether the flow actually points somewhere. Real waves
  score around 0.93, oscillations around 0.34, and pure noise around 0.29; the gate
  sits at 0.55. Below it, the tool reports no speed at all.

The numbers below come from `examples/validate.py`, which builds synthetic movies
with known parameters and recovers them (averaged over three noise seeds). You can
run it yourself; the script prints what it measures, so nothing here is hand-entered.

| Test | Injected range | Mean error |
| --- | --- | --- |
| Planar wave speed | 0.8 to 5.0 px/frame | 0.5% |
| Propagation direction | 0 to 135 deg | 0.03 deg |
| Speed under rising noise | sd 6 to 100 | 0.2% |
| Curved (expanding circular) front | 1.0 to 3.0 px/frame | 1.8% |

A couple of these are worth a note. Speed recovery barely moves as noise climbs to
a standard deviation of 100, because it rests on the shape of the activation map
rather than any single frame's brightness. On an oscillation-only movie or pure
noise, the tool returns no speed, which is the correct answer. Curved fronts are
the hardest case and sit near two percent; restricting the local estimate to
coherent front pixels is what keeps them there rather than at the several percent a
naive gradient median would give.

**The other panels are exact along their own axis.** A kymograph is a straight
resample of intensity along a line against time, so nothing is lost along that line.
A max projection is the exact per-pixel maximum. The color code keeps each pixel's
peak time and amplitude; what it drops is listed under Limitations.

**Print fidelity counts too.** A figure that misreads on paper is not accurate no
matter how good the math is. The cividis and viridis maps are colorblind-safe and
hold up in CMYK and grayscale, a gamma lift keeps dim-but-real signal visible, scale
bars and colorbars make the figure quantitative rather than suggestive, and output
is 300 dpi.

## Reproduce the accuracy numbers

```bash
python examples/validate.py
```

It generates synthetic movies with known wave speeds, runs the full pipeline, and
prints recovered versus injected values. The table above is straight from this script.

## Check the result before you trust it

The GUI's verification panel draws the recovered wave axis and the detected ROI
outlines on top of the std projection. Make sure the dashed axis runs along the real
propagation direction and the outlines land on the real active regions. If they do
not, turn off the automatic axis and set the endpoints by hand, or adjust the
baseline percentile, and re-run. Nothing important happens that you cannot see and
change.

## Limitations

- The color code keeps only the peak per pixel. A pixel that fires several times is
  represented by its largest event. For multi-event work, read the per-ROI traces
  instead.
- Colliding or self-intersecting fronts are hard. The local estimator handles smooth
  curved and expanding fronts, but where two fronts meet the local velocity is
  genuinely ambiguous, so read speed carefully for complex geometry.
- At very low signal-to-noise the tool reports no speed instead of guessing. Before
  giving up on a weak wave, try the spatial denoise control (`--denoise`, or the
  slider in the app), which raises SNR and can push a real front over the gate. If
  you still want a number below the gate, lower `coh_min`, but treat it as provisional.
- ROI detection is seeded at intensity peaks and split by a watershed, so touching
  cells separate and a field-filling slow wave still yields per-cell regions rather
  than one blob. It can still over-split a long uniform wave front into several
  strips; that does not affect the wave speed, and you can raise `min_distance` or
  set ROIs by hand if you need cleaner per-cell traces.
- Very dim or sub-threshold dynamics may not survive the amplitude weighting. Lower
  the brightness gamma (`--gamma`, or the slider) or the ROI threshold to bring weak
  signals up.

## Repository layout

```
moviecondense.py     core pipeline: load, dF/F, color code, kymograph, wave estimate, figure
app.py               Streamlit GUI
requirements.txt
README.md
LICENSE
examples/
  make_synthetic.py  generate a demo movie
  validate.py        accuracy validation against known wave speeds
  demo_summary.png   example output (full figure)
  demo_single.png    example output (one-image summary)
```

## Input and calibration

- Grayscale TIFF stacks are the intended input. Color video is collapsed to
  luminance. Split multi-channel data to the calcium channel first.
- Frame interval and pixel size are optional, but you need them for physical units
  (microns per second, microns). Without them the tool reports frames and pixels.

## License

MIT. See `LICENSE`.
