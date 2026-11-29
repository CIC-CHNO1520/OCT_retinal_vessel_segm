"""Headless retinal-layer inference with the trained ResUNet-34 checkpoint.

The GUI runs the same model behind its Auto segmentation buttons.  A PNG scan
carries no stored segmentation, so the pipeline has to segment before it can
align (alignment needs BM) and before the editor opens.  That has to happen
without a figure or a file picker, which is what this module provides.

The preprocessing mirrors the editor exactly — three neighbouring B-scans as
channels, the intensity normalisation (model_frame), resize to the checkpoint's
training size, a sub-pixel peak over depth, then a light axial fit — so a scan
segmented here and one segmented from the GUI give the same surfaces.

Input (2026-11-19): the model reads the RAW ALIGNED B-scans as PNG / 255, as it
was trained (train_retinal_layers.py reads images/, never images_denoised/).
It used to read the denoised display with a 1-99 % stretch.  On the 20
LP_PRthickness eyes (1088 B-scans) the raw input was closer to the
hand-corrected layers on all eleven boundaries (mean 0.92 vs 0.96 px, RPE 1.20
vs 1.31) and on 156 of the 224 B-scans where the two disagreed.  The stretch
is kept only where no raw aligned volume exists and for widefield scans, which
that test did not cover (model_input).
"""

from __future__ import annotations

# The pipeline scripts live in numbered folders, which cannot be Python packages
# (an identifier cannot start with a digit), so _bootstrap puts every one of them
# on sys.path and the flat module names keep working from any entry point.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402


import sys
from pathlib import Path

import numpy as np
from PIL import Image
from weights import RETINAL_LAYERS, find_weights, missing_message
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_closing, binary_opening, label as _nd_label
from scipy.signal import savgol_filter

# Order is the model's output channel order and must not be reordered.
MODEL_LAYERS = ("ilm", "rnfl", "gcl", "ipl", "inl", "opl", "elm", "pr1", "pr2", "rpe", "bm")

# Where the training project lives; ResUNet34 is imported from it.
_TRAIN_DIR = _bootstrap.TRAIN_DIR
# The folder ResUNet34 is imported from: the training project, else the copy
# in external/.
_MODEL_CODE_DIR = _bootstrap.external("3_OCT_segmentation", sibling=_TRAIN_DIR)
# Searched only after Weights/weights_retinal_segm.pt, for installs that predate
# the rename.
_CHECKPOINT_CANDIDATES = (
    _TRAIN_DIR / "runs/resunet34_retinal_layers/best.pt",
    _bootstrap.OCT_ROOT.parent / "3_OCT_segmentation/runs/resunet34_retinal_layers/best.pt",
)
_DEFAULT_SIZE = (256, 512)


def find_checkpoint(explicit: str | Path | None = None) -> Path | None:
    """Locate the checkpoint: argument, then MORPHOCT_LAYER_CHECKPOINT, then
    Weights/, then the pre-rename locations.  Returns None rather than
    prompting — this module runs without a GUI, so a missing model must be
    reported, not asked about."""
    return find_weights(RETINAL_LAYERS, env="MORPHOCT_LAYER_CHECKPOINT",
                        legacy=_CHECKPOINT_CANDIDATES, explicit=explicit)


def load_layer_model(checkpoint: str | Path | None = None, verbose: bool = True):
    """Return (model, device, (infer_h, infer_w)) or None if unavailable."""
    path = find_checkpoint(checkpoint)
    if path is None:
        if verbose:
            print("  ⚠ " + missing_message(RETINAL_LAYERS, "MORPHOCT_LAYER_CHECKPOINT"))
        return None
    if str(_MODEL_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(_MODEL_CODE_DIR))
    try:
        import torch
        from train_retinal_layers import ResUNet34
    except Exception as exc:
        if verbose:
            print(f"  ⚠ Cannot import the layer model ({exc}).")
        return None
    try:
        state = torch.load(str(path), map_location="cpu")
        is_dict = isinstance(state, dict)
        n_channels = int(state.get("channels", 3)) if is_dict else 3
        size = ((int(state.get("height", _DEFAULT_SIZE[0])),
                 int(state.get("width", _DEFAULT_SIZE[1]))) if is_dict else _DEFAULT_SIZE)
        model = ResUNet34(n_channels, len(MODEL_LAYERS), pretrained=False)
        model.load_state_dict(state.get("model", state) if is_dict else state, strict=False)
        device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu"
        )
        if verbose:
            print(f"  Retinal layer model: {path.name} on {device.type}, input {size[0]}x{size[1]}")
        return model.to(device).eval(), device, size
    except Exception as exc:
        if verbose:
            print(f"  ⚠ Could not load {path.name}: {exc}")
        return None


def _unit(frame) -> np.ndarray:
    """A raw B-scan as the model was trained on it: PNG / 255, no stretch.
    Accepts 0-1 or 0-255 input."""
    f = np.nan_to_num(np.asarray(frame, dtype=np.float32))
    if f.size and float(f.max()) > 1.5:
        f = f / 255.0
    return np.clip(f, 0.0, 1.0)


def model_frame(frame, infer_h: int, infer_w: int, raw: bool = False) -> np.ndarray:
    """One B-scan normalised and resized for the model.  *raw*: the raw aligned
    B-scan, scaled as in training; otherwise (a denoised or other display
    image) the old 1-99 percentile stretch."""
    if raw:
        f = _unit(frame)
    else:
        f = np.asarray(frame, dtype=np.float32)
        p1, p99 = np.nanpercentile(f, (1, 99))
        f = np.clip((f - p1) / (p99 - p1 + 1e-8), 0, 1)
    return np.asarray(
        Image.fromarray((f * 255).astype(np.uint8)).resize(
            (infer_w, infer_h), Image.Resampling.BILINEAR),
        dtype=np.float32) / 255.0


def _prepare_batch_frame(vol: np.ndarray, z: int, infer_h: int, infer_w: int,
                         raw: bool = False) -> np.ndarray:
    """Three-channel input for one B-scan: itself and its two neighbours."""
    return np.stack([model_frame(vol[zz], infer_h, infer_w, raw=raw)
                     for zz in (max(0, z - 1), z, min(vol.shape[0] - 1, z + 1))])


def model_input(display_vol, raw_vol, pixel_um=None):
    """(volume, raw) the layer model should read.

    The raw aligned volume when there is one of the same shape, else the
    display volume with the old stretch.  Widefield scans (> 20 mm) keep the
    display volume: their flattened-window path was tuned on it and the
    raw-input test did not include any.
    """
    if pixel_um is not None:
        from widefield_layers import is_widefield
        if is_widefield(np.shape(display_vol)[2], pixel_um[0]):
            return display_vol, False
    if raw_vol is not None and tuple(np.shape(raw_vol)) == tuple(np.shape(display_vol)):
        return raw_vol, True
    return display_vol, False


# Columns whose mean peak response falls below this carry no retina: measured
# on an optic-nerve volume the retina sits at 0.87 and the nerve head at
# 0.38-0.48, so 0.60 separates them with room on both sides.
MIN_CONFIDENCE = 0.60
# Shortest run of columns worth keeping or discarding, in A-scans.  Without it
# the mask speckles at the border of the disc.
MIN_RUN_PX = 12

# How much of a gap's own length to blank on each side of it.  The boundary
# right next to a disappearance is the least trustworthy part of the trace: the
# model has only half an A-scan of tissue to read there, and the prediction
# bends toward the void, so the columns flanking a gap are no more a
# measurement than the gap itself.  Scaling with the gap rather than using a
# fixed width keeps the trim proportionate — a 160 A-scan optic disc loses 48
# columns a side, a 15 A-scan dropout loses 4.
ABSENT_MARGIN_FRAC = 0.30
# ...but never more than this many columns, however wide the gap.  The reason
# for trimming is local — the model reads into the void from a fixed distance
# away, set by its receptive field — so it does not scale with how wide the
# void is.  Unbounded, a 110 A-scan optic disc took 33 columns a side, and on a
# scan where a serous detachment reaches the disc margin that is the
# detachment's own temporal end: measured on VALant B-scan 24, the SRD is
# annotated out to column 669, the model's raw absence starts at 682, and the
# proportional trim pulled it back to 656 — 13 columns inside the lesion.
ABSENT_MARGIN_MAX_PX = 8

# What counts as the boundary stack collapsing, rather than layers mixing
# locally: at least this many of the eleven boundaries out of order with some
# other boundary on the same column.  Over SRD/PED the outer boundaries
# (OPL..BM) swap in pairs or threes, sometimes by tens of pixels, while the
# retina is plainly there; only a whole-stack fold means there is none (user
# rule, 2026-10-22: "keep the segmentation when fewer than 6 layers mix").
MIN_MIXED_LAYERS = 6
# ...and only where the outer retina is gone too: RPE and BM both below this
# confidence (the same holds for a low mean confidence).  The optic disc is where the RPE/BM end (the RNFL runs on into
# the nerve head), so that is the test of no retina.  Over an outer-retinal
# lesion the OPL and photoreceptor boundaries can swap six deep while the
# RPE or BM is still found beneath, and the retina is plainly there.
# Measured, max(RPE, BM): VALant 20251108 OD disc 0.08-0.55 (0.18/0.36 where it
# folds); AMRANI-FU 20250710 OS B-scans 48/50 lesion 0.72-0.89 (20-26 A-scans
# were blanked); PRAand 20231120 SRD 0.70-0.90.
COLLAPSE_ANCHOR_CONF = 0.60
# The model can lose the RPE where it is plainly visible: at the DASILVACORREIA
# BL 20190103 OD fovea RPE/BM read 0.17-0.45 over a bright, intact RPE.  So the
# image itself also counts: the brightest pixel within RPE_BAND_WIN_FRAC of the
# depth the confident RPE either side predicts, relative to the B-scan's normal
# RPE (median over A-scans with RPE/BM >= RPE_REF_CONF).  Measured: fovea, cyst
# and lesion 0.99-1.00; inside the disc 0.00-0.69 (VALant 20251108 OD B-scans
# 22/25/26, AMRANI-BL 20190207 OS, BARBERIS-FU 20250522 OD).
RPE_BAND_MIN = 0.85
RPE_BAND_WIN_FRAC = 0.03
RPE_REF_CONF = 0.80
# A stretch kept on RPE/BM alone must continue retina found the ordinary way,
# over at least this fraction of the B-scan width (and 3 x MIN_RUN_PX).
RESCUE_SUPPORT_FRAC = 0.05
_ANCHOR_LAYERS = ("rpe", "bm")

# The foveola is the one place where crossed boundaries are real anatomy: the
# inner layers (RNFL, GCL, IPL, INL, OPL) thin to nothing and converge on the
# ILM, so the model's inner boundaries fold together while the outer retina
# (ELM -> BM) runs on, ordered and confident.  Such a run is kept, not blanked,
# when it is focal and sits in a pit.  Widest run accepted, as a fraction of
# the B-scan width (the merged foveola is ~0.2-0.4 mm; 15 % of even a 4.4 mm
# scan is 0.66 mm, and the pit test below rejects anything that is not a dip).
FOVEA_MAX_WIDTH_FRAC = 0.15
# ILM->ELM thickness inside the run, relative to its flanks, below which the
# run is a pit.  The foveal floor is about half the parafoveal thickness.
FOVEA_PIT_RATIO = 0.80
# How far either side of the run to look for the parafoveal rim, as a fraction
# of the B-scan width (the rim crest is ~0.5-1 mm from the foveal centre).
FOVEA_RIM_FRAC = 0.15
_INNER_LAYERS = ("ilm", "rnfl", "gcl", "ipl", "inl", "opl")
_OUTER_LAYERS = ("elm", "pr1", "pr2", "rpe", "bm")


def widen_absent(absent: np.ndarray, frac: float = ABSENT_MARGIN_FRAC) -> np.ndarray:
    """Grow every run of absent columns by *frac* of its own length, each side.

    Applied where an absence is first detected from the model, never to an
    absence read back off the surfaces: widening what is already widened
    compounds, and a layer re-segmented a few times would eat itself away.
    """
    absent = np.asarray(absent, dtype=bool)
    if frac <= 0 or not absent.any():
        return absent
    out = absent.copy()
    n = absent.size
    runs, n_runs = _nd_label(absent)
    for r in range(1, n_runs + 1):
        idx = np.flatnonzero(runs == r)
        pad = min(int(round(frac * idx.size)), ABSENT_MARGIN_MAX_PX)
        if pad:
            out[max(0, idx[0] - pad):min(n, idx[-1] + 1 + pad)] = True
    return out


# Savitzky-Golay window and order for the final trace fit, in A-scans.  A
# local quadratic rather than a Gaussian: measured on a disc-margin scan it
# keeps 27% of the curvature at the sharpest columns against a Gaussian's 19%,
# so it takes the residual jitter out without rounding off a foveal pit or the
# apex of a druse.
SAVGOL_WINDOW = 7
SAVGOL_ORDER = 2


def subpixel_peak(hm: np.ndarray) -> np.ndarray:
    """Row of each column's heatmap peak, to sub-pixel precision.

    ``argmax`` can only name a whole row of the inference grid, and that grid
    is coarser than the volume — 512 rows against 1024 — so every boundary
    lands on an even pixel and the trace comes out as a staircase: flat treads
    tens of A-scans long joined by 2 px jumps, about a third of all columns.
    The ridge it is tracking almost never peaks exactly on a grid line.
    Fitting a parabola through the peak and its two neighbours says where it
    actually is, which is both smoother and a better fit than the nearest row.

    Degenerate columns — a flat or saturated heatmap, where the parabola has
    no vertex — keep the integer peak, the old behaviour for that column
    alone.
    """
    n_rows = hm.shape[0]
    peak_row = np.clip(np.argmax(hm, axis=0), 1, n_rows - 2)
    cols = np.arange(hm.shape[1])
    above = hm[peak_row - 1, cols]
    peak = hm[peak_row, cols]
    below = hm[peak_row + 1, cols]
    denom = above - 2.0 * peak + below
    shift = np.where(np.abs(denom) > 1e-9,
                     0.5 * (above - below) / np.where(denom == 0.0, 1.0, denom),
                     0.0)
    return peak_row + np.clip(shift, -0.5, 0.5)


def resample_row(row_inf: np.ndarray, n_out: int, scale_y: float) -> np.ndarray:
    """Inference rows → volume columns, in pixels.

    PCHIP rather than linear: linear leaves a kink at every inference node,
    and an ordinary cubic spline overshoots at a drusen apex.  PCHIP is
    shape-preserving, so it adds no extremum the model did not predict.
    """
    row = np.asarray(row_inf, dtype=float) * float(scale_y)
    if row.size == 0:
        return np.full(n_out, np.nan)
    if row.size == 1:
        return np.full(n_out, row[0])
    xs = np.linspace(0, n_out - 1, row.size)
    x_out = np.arange(n_out, dtype=float)
    if row.size < 4:                       # PCHIP wants a few points
        return np.interp(x_out, xs, row)
    return PchipInterpolator(xs, row)(x_out)


def smooth_runs(y: np.ndarray, window: int = SAVGOL_WINDOW,
                order: int = SAVGOL_ORDER) -> np.ndarray:
    """Savitzky-Golay along each contiguous stretch of real values.

    Run by run, never once across the whole row: a filter that spans a gap
    reads the trace on the far side of a disappearance and drags the columns
    beside it toward tissue that is not there.
    """
    y = np.asarray(y, dtype=float)
    if window < 3 or order >= window:
        return y.copy()
    out = y.copy()
    finite = np.isfinite(y)
    i = 0
    while i < y.size:
        if not finite[i]:
            i += 1
            continue
        j = i
        while j < y.size and finite[j]:
            j += 1
        seg = y[i:j]
        # An even window is illegal, and one longer than the run is too.
        w = min(window, seg.size if seg.size % 2 else seg.size - 1)
        if w > order:
            out[i:j] = savgol_filter(seg, w, order)
        i = j
    return out


# Bruch's membrane never steps.  It follows the choroid's slow curvature and
# stays put under a PED or a serous detachment, while the RPE lifts away from
# it.  The model's BM ridge, though, can hop between that boundary and a
# neighbouring bright band over a few A-scans, leaving a staircase of 5-20 px
# jumps joined by flat treads (PRAand 20231120: up to 40 jumps per B-scan
# across the detachment).  BM is therefore refitted as a robust smooth curve:
# a Gaussian of BM_SIGMA_FRAC of the B-scan width (~11 A-scans at 512,
# ~120 um), iterated with bisquare weights so the columns that hopped are
# discounted rather than averaged in.
BM_SIGMA_FRAC = 1.0 / 48.0
BM_ROBUST_ITER = 6
BM_ROBUST_C = 4.685       # bisquare tuning constant, in robust-sigma units
BM_MIN_SCALE_PX = 1.0     # floor on the residual scale, so a clean trace is left alone
# A hop that lasts 100+ A-scans (BM following the lifted RPE across a whole
# detachment) is the local majority, so the fine fit alone keeps it.  A first
# pass over the whole run sees it for what it is: a stretch well off the
# overall BM arc.  That arc is a robust cubic, which follows the globe's
# curvature out to the scan edges (a wide Gaussian flattened them and then
# rejected the real, upturned BM there).  Errors go up onto the RPE, or down
# in dense spikes into shadow; up is held to the tighter bound.
BM_ARC_DEGREE = 3
BM_ARC_UP_PX = 10.0       # further above the arc than this is not BM
BM_ARC_DOWN_PX = 15.0     # further below the arc than this is not BM


def _gauss_weighted(y: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    h = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    num = np.convolve(w * y, k, mode="full")[h:h + y.size]
    den = np.convolve(w, k, mode="full")[h:h + y.size]
    # Columns with no kept neighbour within reach have nothing to average:
    # bridge them from the fitted columns either side instead of dividing ~0/~0.
    ok = den > 1e-3 * k.sum()
    fit = np.where(ok, num / np.where(ok, den, 1.0), np.nan)
    if ok.any() and not ok.all():
        xs = np.arange(y.size)
        fit[~ok] = np.interp(xs[~ok], xs[ok], fit[ok])
    elif not ok.any():
        fit = y.astype(float).copy()
    return fit


def _robust_fit(seg: np.ndarray, sigma: float, w0: np.ndarray) -> np.ndarray:
    """Gaussian fit iterated with bisquare weights, starting from weights w0."""
    w = w0.copy()
    fit = _gauss_weighted(seg, w, sigma)
    for _ in range(BM_ROBUST_ITER):
        r = seg - fit
        rw = r[w0 > 0]
        s = max(1.4826 * np.median(np.abs(rw - np.median(rw))), BM_MIN_SCALE_PX)
        u = r / (BM_ROBUST_C * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0) * w0
        if w.sum() < 3:
            break
        fit = _gauss_weighted(seg, w, sigma)
    return fit


def _robust_arc(seg: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    """Bisquare-weighted polynomial through *seg* at positions *x* (default:
    evenly spaced): the overall BM arc."""
    if x is None:
        x = np.linspace(-1.0, 1.0, seg.size)
    deg = min(BM_ARC_DEGREE, seg.size - 1)
    w = np.ones_like(seg)
    fit = np.polyval(np.polyfit(x, seg, deg), x)
    for _ in range(BM_ROBUST_ITER):
        r = seg - fit
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), BM_MIN_SCALE_PX)
        u = r / (BM_ROBUST_C * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if np.count_nonzero(w) <= deg + 1:
            break
        fit = np.polyval(np.polyfit(x, seg, deg, w=np.sqrt(w)), x)
    return fit


def smooth_bm(row: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """BM trace without steps: robust Gaussian fit, run by run.

    Each run of finite columns is fitted on its own, so the curve never
    bridges a column the model left empty (disc, shadow, off-scan).
    """
    y = np.asarray(row, dtype=float)
    out = y.copy()
    if sigma is None:
        sigma = max(3.0, BM_SIGMA_FRAC * y.size)
    finite = np.isfinite(y)
    if finite.sum() < 3:
        return out
    # One arc for the whole B-scan, fitted through every traced column: a short
    # run beside a gap can be mostly spike, and an arc of its own would be the
    # spike.  It is only evaluated on traced columns, so no gap is bridged.
    xs = np.linspace(-1.0, 1.0, y.size)
    arc = np.full(y.size, np.nan)
    arc[finite] = _robust_arc(y[finite], xs[finite])
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        seg = y[a:b]
        if seg.size < 3:
            continue
        # y grows downward, so "above" the arc is a negative residual.
        r = seg - arc[a:b]
        keep = (r > -BM_ARC_UP_PX) & (r < BM_ARC_DOWN_PX)
        if keep.sum() >= max(3, seg.size // 4):
            out[a:b] = _robust_fit(seg, sigma, keep.astype(float))
        else:
            # Hardly anything in this run is BM: take the arc, smoothed.
            out[a:b] = _gauss_weighted(arc[a:b], np.ones_like(seg), sigma)
    return out


def finish_row(layer: str, row: np.ndarray, window: int = SAVGOL_WINDOW) -> np.ndarray:
    """Final fit of one predicted trace: Savitzky-Golay, or the BM refit."""
    return smooth_bm(row) if layer == "bm" else smooth_runs(row, window)


# Boundaries the model is allowed to be wrong about the *order* of, and the
# separation to impose instead of discarding the column.  RNFL and GCL are
# almost coincident where the nerve fibre layer thins — over the crest of a
# serous detachment, and temporally where it is thinnest anyway — so their
# predicted order wobbles within the noise.  Two boundaries a pixel apart in
# the wrong order is not evidence that there is no retina; it is evidence that
# they are touching.  Pushing GCL just under RNFL, parallel to it, says exactly
# that and keeps the column.
MIN_SEPARATION_PX: tuple[tuple[str, str, float], ...] = (
    ("rnfl", "gcl", 2.0),
)


def enforce_min_separation(rows: dict[str, np.ndarray],
                           pairs=MIN_SEPARATION_PX) -> int:
    """Hold the named boundaries apart, in place.  Returns columns adjusted.

    The lower boundary is moved, never the upper: RNFL is the better-defined of
    the two — a bright-to-dark step — while GCL is the weaker boundary inside a
    band of similar reflectivity, so it is the one to give way.  Moving it to
    ``upper + gap`` also makes it parallel to RNFL there, which is what the
    anatomy does when the two converge.

    It is never pushed past the next boundary below.  Where all three of RNFL,
    GCL and IPL are crowded together, giving GCL its two pixels would drive it
    through IPL and simply move the crossing one layer down — measured on a
    49-B-scan detachment volume, that traded 64 rnfl/gcl inversions for 28 new
    gcl/ipl ones.  Clamping leaves GCL on IPL in those columns, which is what
    "these boundaries are touching" looks like, and creates nothing new.
    """
    n = 0
    for upper, lower, gap in pairs:
        if upper not in rows or lower not in rows:
            continue
        up, lo = rows[upper], rows[lower]
        target = up + gap
        below = _next_below(rows, lower)
        if below is not None:
            target = np.where(np.isfinite(below), np.minimum(target, below), target)
        too_close = np.isfinite(up) & np.isfinite(lo) & (lo < up + gap)
        if too_close.any():
            rows[lower] = np.where(too_close, target, lo)
            n += int(too_close.sum())
    return n


def _next_below(rows: dict[str, np.ndarray], layer: str):
    """The next boundary under *layer* that this prediction actually has."""
    try:
        i = MODEL_LAYERS.index(layer)
    except ValueError:
        return None
    for nxt in MODEL_LAYERS[i + 1:]:
        if nxt in rows:
            return rows[nxt]
    return None


def foveal_merge_columns(rows: dict[str, np.ndarray], conf: dict[str, np.ndarray],
                         min_confidence: float, crossed: np.ndarray) -> np.ndarray:
    """Columns of *crossed* that are the foveola, not a missing retina.

    Kept only where the evidence for retina is positive: the crossings are all
    among the inner boundaries, ILM stays above ELM, the outer stack is ordered
    and confident, and the run is narrow and thinner than the retina on both
    sides of it (a pit — so never at the edge of the scan, never the disc,
    where the outer retina goes too).
    """
    X = crossed.size
    inner = [l for l in _INNER_LAYERS if l in rows]
    outer = [l for l in _OUTER_LAYERS if l in rows]
    if "ilm" not in inner or len(inner) < 3 or len(outer) < 3 or not crossed.any():
        return np.zeros(X, dtype=bool)
    out_stack = np.stack([rows[l] for l in outer])
    outer_ok = (np.diff(out_stack, axis=0) >= -0.5).all(axis=0)
    outer_conf = np.mean(np.stack([conf[l] for l in outer]), axis=0) >= min_confidence
    ilm_conf = conf["ilm"] >= min_confidence
    top = rows[outer[0]]
    ilm_above = rows["ilm"] < top
    # Every inner boundary still lies between ILM-ish and the outer stack.
    inner_in_band = np.all(np.stack([rows[l] for l in inner]) <= top + 2.0, axis=0)
    cand = crossed & outer_ok & outer_conf & ilm_conf & ilm_above & inner_in_band
    if not cand.any():
        return np.zeros(X, dtype=bool)
    if MIN_RUN_PX > 1:
        cand = binary_closing(cand, np.ones(MIN_RUN_PX, dtype=bool)) & crossed
    thick = top - rows["ilm"]
    keep = np.zeros(X, dtype=bool)
    runs, n_runs = _nd_label(cand)
    max_w = max(MIN_RUN_PX, int(round(FOVEA_MAX_WIDTH_FRAC * X)))
    for r in range(1, n_runs + 1):
        idx = np.flatnonzero(runs == r)
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        w = i1 - i0
        if w > max_w or i0 == 0 or i1 >= X:
            continue
        # The flanks are the parafoveal rim, not the columns next door: the
        # merged floor is narrower than the pit, so its immediate neighbours
        # are still on the slope.  Take the thick end (90th percentile) of the
        # retina within FOVEA_RIM_FRAC of the width on each side.
        span = max(w, MIN_RUN_PX, int(round(FOVEA_RIM_FRAC * X)))
        left = thick[max(0, i0 - span):i0]
        right = thick[i1:min(X, i1 + span)]
        left, right = left[np.isfinite(left)], right[np.isfinite(right)]
        if left.size < 3 or right.size < 3:
            continue
        inside = np.nanmedian(thick[i0:i1])
        rim = min(np.percentile(left, 90), np.percentile(right, 90))
        if inside < FOVEA_PIT_RATIO * rim:
            keep[i0:i1] = True
    return keep


def close_foveal_merge(rows: dict[str, np.ndarray], fovea: np.ndarray) -> None:
    """In place: in the foveal columns, let crossed inner boundaries coincide.

    Each inner boundary is held at or below the one above it and at or above
    the outer retina, i.e. a layer the model folded over its neighbour is given
    zero thickness there — what the foveola actually looks like.
    """
    if not fovea.any():
        return
    inner = [l for l in _INNER_LAYERS if l in rows]
    outer = [l for l in _OUTER_LAYERS if l in rows]
    floor = rows[outer[0]] if outer else None
    prev = None
    for l in inner:
        row = rows[l].copy()
        if prev is not None:
            row[fovea] = np.maximum(row[fovea], prev[fovea])
        if floor is not None:
            row[fovea] = np.minimum(row[fovea], floor[fovea])
        rows[l] = row
        prev = row


def rpe_band_visible(image: np.ndarray, rows: dict[str, np.ndarray],
                     conf: dict[str, np.ndarray]) -> np.ndarray | None:
    """Columns of one B-scan where a bright RPE band is seen in *image*.

    *image* is the B-scan at the resolution of *rows*.  Looked for at the depth
    the confident RPE either side predicts (RPE_BAND_* above).  None when the
    B-scan has too little confident RPE to set the reference.
    """
    if image is None or "rpe" not in rows or "rpe" not in conf:
        return None
    img = np.asarray(image, dtype=np.float32)
    Y, X = img.shape
    if X != rows["rpe"].size:
        return None
    anchor = np.max(np.stack([conf[l] for l in _ANCHOR_LAYERS if l in conf]), axis=0)
    good = (anchor >= RPE_REF_CONF) & np.isfinite(rows["rpe"])
    if good.sum() < max(10, X // 10):
        return None
    p1, p99 = np.percentile(img, (1, 99.5))
    norm = np.clip((img - p1) / max(p99 - p1, 1e-6), 0, 1)
    x = np.arange(X)
    expected = np.interp(x, x[good], rows["rpe"][good])
    win = max(4, int(round(RPE_BAND_WIN_FRAC * Y)))
    lo = np.clip(np.round(expected).astype(int) - win, 0, Y - 1)
    hi = np.clip(np.round(expected).astype(int) + win + 1, 1, Y)
    band = np.array([norm[lo[c]:hi[c], c].max() for c in range(X)])
    ref = float(np.median(band[good]))
    if ref <= 0:
        return None
    return band / ref >= RPE_BAND_MIN


def _bridge_folded(rows: dict[str, np.ndarray], present: list,
                   inverted: np.ndarray, kept: np.ndarray) -> None:
    """Re-trace the folded boundaries where a collapse was kept (in place).

    Where the stack folds above a confident RPE or BM (COLLAPSE_ANCHOR_CONF)
    the retina is there and is kept, but the boundaries out of order are the
    model's guess: they dive into the choroid or cross the ones below.  Within
    each kept run, grown by ABSENT_MARGIN_MAX_PX a side to take in the start
    of the fold, every boundary out of order with another is replaced by a
    straight line between its in-order A-scans either side.  This bridges a
    hole over tissue that is present, not an absent layer.
    """
    if not kept.any():
        return
    n = kept.size
    span = kept.copy()
    runs, n_runs = _nd_label(kept)
    for r in range(1, n_runs + 1):
        idx = np.flatnonzero(runs == r)
        span[max(0, idx[0] - ABSENT_MARGIN_MAX_PX):min(n, idx[-1] + 1 + ABSENT_MARGIN_MAX_PX)] = True
    bad = inverted.any(axis=1) | inverted.any(axis=0)        # (layers, columns)
    x = np.arange(n, dtype=float)
    for li, layer in enumerate(present):
        row = rows[layer]
        drop = bad[li] & span
        if not drop.any():
            continue
        good = np.isfinite(row) & ~drop
        if good.sum() < 2:
            continue
        fill = np.interp(x, x[good], row[good])
        row[drop] = fill[drop]


def _valid_columns(rows: dict[str, np.ndarray], conf: dict[str, np.ndarray],
                   min_confidence: float, order: tuple,
                   return_fovea: bool = False, image: np.ndarray | None = None):
    """Columns where a retina was actually found, for one B-scan.

    Two independent signs that there is none — over the optic nerve head, in a
    deep shadow, or past the edge of the scan:

    * the model's peak response collapses, because no A-scan looks like the
      layer it is being asked for;
    * the predicted boundaries stop being ordered.  ILM through BM must run top
      to bottom; where the network is guessing they cross, which is anatomically
      impossible and so a reliable giveaway.

      A *collapse* is the giveaway, not local mixing: a column is dropped
      only when MIN_MIXED_LAYERS boundaries or more are out of order.  Where
      the network has no retina to read its whole stack folds together; over a
      serous or pigment-epithelial detachment two or three outer boundaries
      swap, sometimes by tens of pixels, and blanking those columns threw away
      ILM and BM running plainly through them (PRAand 20231120: up to 155
      columns a B-scan, with two to five layers mixed; one B-scan folded
      six or seven over a 90-column stretch and is still blanked).

    Each gap is then grown by ABSENT_MARGIN_FRAC of its own length on either
    side, because the trace approaching a disappearance is already drifting
    into it before the confidence test fires.

    The foveola is exempt (foveal_merge_columns): there the inner boundaries
    converge for real.  Those columns are kept and *rows* is updated in place
    so the folded inner layers coincide there.  With *return_fovea*, returns
    (ok, fovea_columns).
    """
    present = [l for l in order if l in rows]
    stack = np.stack([rows[l] for l in present])
    mean_conf = np.mean(np.stack([conf[l] for l in present]), axis=0)
    # Ties are fine (layers touch where they thin out); only real inversions
    # count.  A layer is mixed when it lies below any layer meant to be deeper
    # than it, or above any layer meant to be shallower.
    above = np.triu(np.ones((len(present),) * 2, dtype=bool), 1)[:, :, None]
    inverted = (stack[:, None, :] > stack[None, :, :] + 0.5) & above
    mixed = (inverted.any(axis=1) | inverted.any(axis=0)).sum(axis=0)
    collapsed = mixed >= MIN_MIXED_LAYERS
    # The foveola folds the inner boundaries together for real: keep it, and
    # give the folded layers zero thickness there (rows is updated in place).
    fovea = foveal_merge_columns(rows, conf, min_confidence, collapsed)
    close_foveal_merge(rows, fovea)
    collapsed &= ~fovea
    # The thinned inner layers can lose confidence there; the foveal test has
    # already required a confident ILM and outer retina, so it stands for them.
    st = np.ones(max(1, MIN_RUN_PX), dtype=bool)
    ok = ((mean_conf >= min_confidence) | fovea) & ~collapsed
    if MIN_RUN_PX > 1:
        ok = binary_closing(binary_opening(ok, st), st)
    # Where the RPE or BM is still found the retina is there, whatever the
    # boundaries above it do: folded over a lesion, or faded over a large cyst
    # (BARDOU-FU 20251023 OD: mean 0.42-0.58 over 83 A-scans, RPE/BM 0.75-0.90).
    # Only as a continuation of retina found the ordinary way: inside the nerve
    # head the model can still report an RPE (VALant 20251108 OD B-scan 26:
    # 0.74-0.77 at A-scans 734-758), but there it is an island cut off by the
    # disc margin, never touching segmented retina.
    anchors = [conf[l] for l in _ANCHOR_LAYERS if l in conf]
    if anchors:
        sure = np.max(np.stack(anchors), axis=0) >= COLLAPSE_ANCHOR_CONF
        seen = rpe_band_visible(image, rows, conf)
        if seen is not None:
            sure |= seen
        rescue = sure & ~ok
        n = ok.size
        # Supported only by a real stretch of retina, not a sliver the model
        # passed inside the disc (VALant B-scan 26: 7 A-scans at 736-742).
        support = ok.copy()
        ok_runs, n_ok = _nd_label(ok)
        min_support = max(3 * MIN_RUN_PX, int(round(RESCUE_SUPPORT_FRAC * n)))
        for r in range(1, n_ok + 1):
            idx = np.flatnonzero(ok_runs == r)
            if idx.size < min_support:
                support[idx] = False
        runs, n_runs = _nd_label(rescue)
        for r in range(1, n_runs + 1):
            idx = np.flatnonzero(runs == r)
            lo, hi = idx[0] - 1, idx[-1] + 1
            if not ((lo >= 0 and support[lo]) or (hi < n and support[hi])):
                rescue[idx] = False
        _bridge_folded(rows, present, inverted, rescue)
        ok |= rescue
        if MIN_RUN_PX > 1:
            ok = binary_opening(ok, st)
    ok = ~widen_absent(~ok)
    return (ok, fovea) if return_fovea else ok


# The ILM cannot spike: a run of a few A-scans where the trace shoots up into
# the vitreous or drops into the retina and comes back (a vessel's shadow, a
# floater, the edge of the segmented field) is not anatomy.  A rise into the
# vitreous narrower than ILM_SPIKE_WIDTH_UM is flattened to the trace on either
# side (a closing); a drop into the retina only when narrower than
# ILM_DIP_WIDTH_UM (an opening), since the floor of the foveal pit is itself a
# narrow drop: at 300 µm its tip lost 3.5 px on DULced (4.4 mm), at 100 µm
# nothing.  VA0010 B-scan 49: an 80 px spike 8 A-scans wide (2026-10-27).
ILM_SPIKE_WIDTH_UM = 300.0
ILM_DIP_WIDTH_UM = 100.0
ILM_SPIKE_WIDTH_FRAC = 1.0 / 20.0      # of the width, without a pixel size
ILM_SPIKE_MIN_PX = 1.0                 # smaller changes are left as traced
# An image source has no physical scale and records 1 "µm" per pixel
# (image_import.PIXEL_SCALE).  Read as micrometres it made the dip window
# 101 A-scans and flattened every foveal pit into a chord (Lausanne PNG line
# crops, 2026-10-29); at or below this the width share is used instead.
UNSCALED_LATERAL_UM = 1.0


def remove_ilm_spikes(ilm: np.ndarray, lateral_um: float | None = None) -> np.ndarray:
    """Flatten narrow up/down excursions of an (n_b, n_a) ILM, keeping NaN."""
    from scipy.ndimage import grey_closing, grey_opening
    ilm = np.asarray(ilm, dtype=float)
    out = ilm.copy()
    n_a = ilm.shape[-1]
    if lateral_um is not None and float(lateral_um) <= UNSCALED_LATERAL_UM:
        lateral_um = None
    w = (ILM_SPIKE_WIDTH_UM / float(lateral_um) if lateral_um else n_a * ILM_SPIKE_WIDTH_FRAC)
    w = max(3, int(round(w)) | 1)
    w_dip = max(3, int(round(w * ILM_DIP_WIDTH_UM / ILM_SPIKE_WIDTH_UM)) | 1)
    idx = np.arange(n_a, dtype=float)
    t = np.arange(1, w + 1, dtype=float)
    for z, row in enumerate(np.atleast_2d(ilm)):
        ok = np.isfinite(row)
        if ok.sum() < max(3, w // 2):
            continue
        f = np.interp(idx, idx[ok], row[ok])
        # Padded with the trend at each end, so the end of the trace is not
        # read as a step against a flat continuation.
        k = min(n_a, max(2, w // 2))
        sl = np.polyfit(np.arange(k), f[:k], 1)[0], np.polyfit(np.arange(k), f[-k:], 1)[0]
        g = np.concatenate([f[0] - sl[0] * t[::-1], f, f[-1] + sl[1] * t])
        g = grey_closing(grey_opening(g, size=w_dip), size=w)[w:w + n_a]
        change = ok & (np.abs(g - f) >= ILM_SPIKE_MIN_PX)
        out[z, change] = g[change]
    return out


# Any layer: a boundary cannot rise and fall back by more than
# LAYER_SPIKE_RATIO times the thickness of its own band within a few A-scans
# (VA0010 B-scan 38: ILM up 61 px over ~8 A-scans, on a 3-5 px band).  An
# excursion narrower than LAYER_SPIKE_WIDTH A-scans is flattened to the
# trace on either side only when it is that tall; drusen and PED bumps are far
# wider and a few band thicknesses high, so they are kept.
LAYER_SPIKE_WIDTH = 11          # A-scans
LAYER_SPIKE_RATIO = 10.0


def _flatten_narrow(row: np.ndarray, w: int) -> np.ndarray | None:
    """*row* with excursions narrower than *w* flattened (NaN bridged, trend-padded)."""
    from scipy.ndimage import grey_closing, grey_opening
    ok = np.isfinite(row)
    n = row.size
    if ok.sum() < max(3, w // 2):
        return None
    idx = np.arange(n, dtype=float)
    f = np.interp(idx, idx[ok], row[ok])
    k = min(n, max(2, w // 2))
    t = np.arange(1, w + 1, dtype=float)
    sl = np.polyfit(np.arange(k), f[:k], 1)[0], np.polyfit(np.arange(k), f[-k:], 1)[0]
    g = np.concatenate([f[0] - sl[0] * t[::-1], f, f[-1] + sl[1] * t])
    return grey_closing(grey_opening(g, size=w), size=w)[w:w + n]


def remove_layer_spikes(out: dict, order=None) -> int:
    """Flatten LAYER_SPIKE_RATIO-tall narrow spikes on every layer of *out*
    (in place).  The band thickness is the distance to the nearest
    neighbouring boundary, read on the flattened traces.  Returns the number
    of A-scans changed."""
    from scipy.ndimage import label as _label
    names = [l for l in (order or MODEL_LAYERS) if l in out]
    if not names:
        return 0
    w = int(LAYER_SPIKE_WIDTH) | 1
    n_changed = 0
    n_b = np.shape(out[names[0]])[0]
    for z in range(n_b):
        flat = {l: _flatten_narrow(np.asarray(out[l][z], dtype=float), w) for l in names}
        for i, l in enumerate(names):
            g = flat[l]
            if g is None:
                continue
            row = out[l][z]
            dev = np.abs(row - g)
            near = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(names) and flat[names[j]] is not None:
                    near.append(np.abs(g - flat[names[j]]))
            if not near:
                continue
            band = np.min(np.stack(near), axis=0)
            # Local band thickness, over twice the window around each column.
            from scipy.ndimage import median_filter
            thick = np.maximum(1.0, median_filter(np.nan_to_num(band, nan=1.0), size=4 * w + 1,
                                                  mode="nearest"))
            ok = np.isfinite(row)
            core, n_core = _label(ok & (dev > LAYER_SPIKE_RATIO * thick))
            if not n_core:
                continue
            # The excursion around each core: the run of >= 1 px deviation,
            # replaced by a straight line between the A-scans either side.
            runs, _ = _label(ok & (dev >= 1.0))
            for r in range(1, n_core + 1):
                c = np.flatnonzero(core == r)
                if c.size > w:
                    continue                    # wide: an elevation, not a spike
                cols = np.flatnonzero(runs == runs[c[0]])
                if cols.size > 3 * w:
                    cols = np.arange(max(0, c[0] - w), min(row.size, c[-1] + w + 1))
                a0, b0 = cols[0] - 1, cols[-1] + 1
                if a0 < 0 or b0 >= row.size or not (ok[a0] and ok[b0]):
                    row[cols] = g[cols]         # at an end: the flattened trace
                else:
                    row[cols] = np.interp(cols, [a0, b0], [row[a0], row[b0]])
                n_changed += cols.size
    return n_changed


def _finish_ilm(out: dict | None, lateral_um: float | None) -> dict | None:
    """Spikes off every layer (remove_layer_spikes), the ILM's own narrower
    rule (remove_ilm_spikes), then the ILM kept on or above the RNFL."""
    if not out:
        return out
    remove_layer_spikes(out)
    if "ilm" not in out:
        return out
    out["ilm"] = remove_ilm_spikes(out["ilm"], lateral_um)
    if "rnfl" in out:
        both = np.isfinite(out["ilm"]) & np.isfinite(out["rnfl"])
        out["ilm"][both] = np.minimum(out["ilm"][both], out["rnfl"][both])
    return out


def infer_layer_surfaces(vol: np.ndarray, layers=None, checkpoint=None,
                         batch_size: int = 8, smooth_window: int = SAVGOL_WINDOW,
                         verbose: bool = True, mask_empty: bool = True,
                         min_confidence: float = MIN_CONFIDENCE, loaded=None,
                         pixel_um: tuple[float, float] | None = None,
                         raw_input: bool = False
                         ) -> dict[str, np.ndarray] | None:
    """Segment every B-scan of *vol* and return {layer: (n_b, n_a) y-positions}.

    With *mask_empty*, columns holding no retina are left as NaN rather than
    being given a guessed boundary: a traced surface over the optic nerve head
    is not a measurement, and every thickness taken from it would be fiction.

    *loaded* is a (model, device, size) triple to use instead of the saved
    weights — a model fine-tuned on a previous visit (followup_prior).

    *pixel_um* = (lateral, axial) µm: a scan wider than 20 mm is segmented on
    flattened, cropped windows instead (widefield_layers).

    *raw_input*: *vol* is the raw aligned volume, read as in training (PNG /
    255) instead of with the 1-99 % stretch — see model_input.

    Returns None when the model is unavailable, so the caller can fall back or
    tell the user, rather than silently producing empty surfaces.
    """
    loaded = loaded or load_layer_model(checkpoint, verbose=verbose)
    if loaded is None:
        return None
    if pixel_um is not None:
        from widefield_layers import infer_layer_surfaces_widefield, is_widefield
        if is_widefield(np.shape(vol)[2], pixel_um[0]):
            return _finish_ilm(infer_layer_surfaces_widefield(
                vol, float(pixel_um[0]), float(pixel_um[1]), layers=layers,
                loaded=loaded, verbose=verbose, smooth_window=smooth_window,
                mask_empty=mask_empty),
                float(pixel_um[0]))
    model, device, (infer_h, infer_w) = loaded
    import torch

    targets = [l for l in (layers or MODEL_LAYERS) if l in MODEL_LAYERS]
    n_b, Y, X = vol.shape
    out = {l: np.full((n_b, X), np.nan, dtype=float) for l in targets}

    n_masked = 0
    n_separated = 0
    pending, pending_z = [], []
    for z in range(n_b):
        pending.append(_prepare_batch_frame(vol, z, infer_h, infer_w, raw=raw_input))
        pending_z.append(z)
        if len(pending) == batch_size or z == n_b - 1:
            with torch.no_grad():
                pred = torch.sigmoid(
                    model(torch.from_numpy(np.stack(pending)).to(device))
                ).cpu().numpy()
            for bi, bz in enumerate(pending_z):
                rows_b, conf_b = {}, {}
                for layer in targets:
                    li = MODEL_LAYERS.index(layer)
                    hm = pred[bi, li]
                    rows_b[layer] = resample_row(subpixel_peak(hm), X,
                                                 Y / float(infer_h))
                    # Peak height of the heatmap, i.e. how strongly the model
                    # believes the boundary is there at all.
                    conf_b[layer] = np.interp(np.arange(X),
                                              np.linspace(0, X - 1, infer_w),
                                              hm.max(axis=0))
                # Before the ordering test, so a pair that merely touches is
                # separated rather than counted as the stack collapsing.
                n_separated += enforce_min_separation(rows_b)
                if mask_empty and len(rows_b) > 1:
                    ok = _valid_columns(rows_b, conf_b, min_confidence, MODEL_LAYERS,
                                        image=vol[bz])
                    n_masked += int((~ok).sum())
                    for layer in rows_b:
                        rows_b[layer] = np.where(ok, rows_b[layer], np.nan)
                # Fitted after masking, so no run is ever fitted across a gap.
                # BM gets the step-free refit (smooth_bm) instead.
                for layer, row in rows_b.items():
                    out[layer][bz] = finish_row(layer, row, smooth_window)
            pending, pending_z = [], []
            if verbose and (z + 1 == n_b or z == 0 or (z + 1) % 20 == 0):
                # Whole lines, not a \r progress bar: the choroid worker runs in
                # the background and writes to the same terminal, so an
                # overwriting line ends up spliced into its output.
                print(f"  layers [{z + 1:3d}/{n_b}]", flush=True)
    if verbose:
        msg = f"  Segmented {n_b} B-scans, {len(targets)} layers."
        if n_separated:
            names = ", ".join(f"{u}/{l}" for u, l, _ in MIN_SEPARATION_PX)
            msg += f"  {n_separated} column(s) had {names} held apart."
        if mask_empty and n_masked:
            pct = 100.0 * n_masked / float(n_b * X)
            msg += (f"  {pct:.1f}% of A-scans left unsegmented "
                    f"(no retina: optic nerve, shadow or off-scan).")
        print(msg, flush=True)
    return _finish_ilm(out, float(pixel_um[0]) if pixel_um is not None else None)
