"""Layer model on widefield B-scans: flattened, cropped, in windows.

The layer model was trained on Heidelberg rasters: about 2 mm of depth and a
6-9 mm wide field, with a retina that is close to flat.  Squeezed into the
same input, a 23 mm SVision cube (1500 x 1525 px at 15.4 x 4.1 µm) shows a
thin, steeply curved band and the model finds almost nothing: 0-293 of 1500
columns on three test B-scans (2026-10-27).  Made to look like what it was
trained on, it traces 1108-1464:

* flattened: each column shifted so a smooth guide curve through the bright
  RPE band runs straight (the B-scan and its two neighbours, by the same
  curve, so the three channels stay registered);
* cropped to CROP_UM of depth around it, the flattened RPE at REF_FRAC;
* cut into WINDOW_MM wide windows overlapping by a third, blended with a
  Hann weight.

The no-retina test (_valid_columns) then runs on the whole flattened B-scan,
plus two guards for what the windows add: no retina thicker than
MAX_RETINA_UM (an ILM out in the vitreous), and no BM above the RPE (the two
crossing through the optic disc shadow) — the disc stays unsegmented rather
than bridged.  Rows are finished while still flat (finish_row: smooth_bm's
arc cannot follow the U of a widefield B-scan) and then shifted back.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import savgol_filter

from layer_model_inference import (MIN_CONFIDENCE, MODEL_LAYERS, SAVGOL_WINDOW,
                                   _valid_columns, enforce_min_separation,
                                   finish_row, load_layer_model, resample_row,
                                   subpixel_peak, widen_absent)

WIDEFIELD_MM = 20.0         # scans wider than this take this path
CROP_UM = 2000.0            # depth kept around the guide curve
REF_FRAC = 0.69             # where the flattened RPE sits in the crop
WINDOW_MM = 9.0             # window width
WINDOW_STEP = 2.0 / 3.0     # step, as a fraction of the window
MAX_RETINA_UM = 1000.0      # ILM to BM; more is an ILM in the vitreous
BM_ABOVE_RPE_UM = 8.0       # BM this far above the RPE: the two crossed


SCALES_FILE = "scan_scales.json"


def _scales_path(out_dir):
    from output_layout import od
    return od(Path(out_dir), "axial_length.json").parent / SCALES_FILE


def save_scan_pixel_um(out_dir, lateral_um: float, axial_um: float, step_um: float) -> None:
    """Record the pixel size where the editor and the denoising stitch can read
    it (they segment layers too, and need to know whether the scan is wide)."""
    import json
    path = _scales_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lateral_um": float(lateral_um), "axial_um": float(axial_um),
                                "step_um": float(step_um)}, indent=2))


def scan_pixel_um(out_dir) -> tuple[float, float] | None:
    """(lateral_um, axial_um) recorded by save_scan_pixel_um, or None."""
    import json
    try:
        d = json.loads(_scales_path(out_dir).read_text())
        return float(d["lateral_um"]), float(d["axial_um"])
    except Exception:
        return None


def is_widefield(n_a: int, lateral_um: float | None) -> bool:
    return bool(lateral_um) and n_a * float(lateral_um) / 1000.0 > WIDEFIELD_MM


def guide_curve(img: np.ndarray, lateral_um: float, axial_um: float) -> np.ndarray:
    """Smooth row of the bright RPE band, per column (float rows)."""
    g = gaussian_filter(np.asarray(img, dtype=np.float32),
                        (16.0 / axial_um, 180.0 / lateral_um))
    H, W = g.shape
    edge = max(1, int(round(160.0 / axial_um)))
    y = np.argmax(g[edge:H - edge], axis=0).astype(float) + edge
    y = median_filter(y, max(3, int(round(900.0 / lateral_um)) | 1), mode="nearest")
    win = min(W - (1 - W % 2), max(5, int(round(4600.0 / lateral_um)) | 1))
    return savgol_filter(y, win, 3, mode="interp") if win > 3 else y


def _flatten(img: np.ndarray, shift: np.ndarray, crop_h: int) -> np.ndarray:
    H, W = img.shape
    rows = np.arange(crop_h)[:, None] + shift[None, :]
    rc = np.clip(rows, 0, H - 1)
    out = np.asarray(img, dtype=np.float32)[rc, np.arange(W)[None, :]]
    return np.where((rows >= 0) & (rows < H), out, 0.0)


def _prep(frame: np.ndarray, infer_h: int, infer_w: int) -> np.ndarray:
    """The model's input normalisation (_prepare_batch_frame) on one tile."""
    p1, p99 = np.nanpercentile(frame, (1, 99))
    f = np.clip((frame - p1) / (p99 - p1 + 1e-8), 0, 1)
    return np.asarray(Image.fromarray((f * 255).astype(np.uint8)).resize(
        (infer_w, infer_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def _predict_scan(vol, z, model, device, infer_h, infer_w,
                  lateral_um, axial_um, batch_size=8, mask_empty=True):
    """All eleven boundaries of B-scan *z*, in flattened rows, the per-column
    shift back to its own rows, and the validity (True = retina found)."""
    import torch
    H, W = np.asarray(vol[z]).shape
    n_b = len(vol)
    crop_h = min(H, int(round(CROP_UM / axial_um)))
    ref = int(round(REF_FRAC * crop_h))
    shift = np.round(guide_curve(vol[z], lateral_um, axial_um)).astype(int) - ref
    flat = [_flatten(vol[zz], shift, crop_h)
            for zz in (max(0, z - 1), z, min(n_b - 1, z + 1))]

    tw = min(W, int(round(WINDOW_MM * 1000.0 / lateral_um)))
    step = max(1, int(round(tw * WINDOW_STEP)))
    starts = sorted(set(list(range(0, W - tw + 1, step)) + [W - tw]))
    wgt = np.hanning(tw + 2)[1:-1]
    acc_r = {l: np.zeros(W) for l in MODEL_LAYERS}
    acc_c = {l: np.zeros(W) for l in MODEL_LAYERS}
    acc_w = np.zeros(W)
    for b0 in range(0, len(starts), batch_size):
        chunk = starts[b0:b0 + batch_size]
        x = np.stack([np.stack([_prep(f[:, x0:x0 + tw], infer_h, infer_w) for f in flat])
                      for x0 in chunk])
        with torch.no_grad():
            pred = torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()
        for bi, x0 in enumerate(chunk):
            for li, layer in enumerate(MODEL_LAYERS):
                hm = pred[bi, li]
                row = resample_row(subpixel_peak(hm), tw, crop_h / float(infer_h))
                conf = np.interp(np.arange(tw), np.linspace(0, tw - 1, infer_w), hm.max(axis=0))
                ok = np.isfinite(row)
                acc_r[layer][x0:x0 + tw][ok] += row[ok] * wgt[ok]
                acc_c[layer][x0:x0 + tw] += conf * wgt
            acc_w[x0:x0 + tw] += wgt
    wsum = np.maximum(acc_w, 1e-9)
    rows = {l: np.where(acc_w > 0, acc_r[l] / wsum, np.nan) for l in MODEL_LAYERS}
    conf = {l: acc_c[l] / wsum for l in MODEL_LAYERS}

    enforce_min_separation(rows)
    ok = _valid_columns(rows, conf, MIN_CONFIDENCE, MODEL_LAYERS)
    with np.errstate(invalid="ignore"):
        too_thick = (rows["bm"] - rows["ilm"]) * axial_um > MAX_RETINA_UM
        crossed = (rows["rpe"] - rows["bm"]) * axial_um > BM_ABOVE_RPE_UM
    bad = ~ok | too_thick | crossed
    bad = widen_absent(bad) if mask_empty else np.zeros_like(bad)
    rows = {l: np.where(bad, np.nan, r) for l, r in rows.items()}
    return rows, shift, ~bad


def windowed_maps(vol, z, model, device, infer_h, infer_w, lateral_um, axial_um,
                  prep, ref_frac: float = REF_FRAC, crop_um: float = CROP_UM,
                  batch_size: int = 8):
    """Sigmoid maps of any Heidelberg-trained model for widefield B-scan *z*.

    The B-scan and its neighbours are flattened and cropped as for the layer
    model, cut into the same windows, and *prep(tile, infer_h, infer_w)*
    gives each tile the model's own normalisation.  Returns (C x crop_h x W
    maps in flattened rows, per-column shift); unflatten() puts a map back in
    the B-scan's rows.  Used by the DSR and choroid models, which, fed the
    whole 23 mm B-scan, found a few hundred px of a large SRD and a choroid
    floor that cut through the choroid (BUENA SVision cube, 2026-10-29).
    """
    import torch
    H, W = np.asarray(vol[z]).shape
    n_b = len(vol)
    crop_h = min(H, int(round(crop_um / axial_um)))
    ref = int(round(ref_frac * crop_h))
    shift = np.round(guide_curve(vol[z], lateral_um, axial_um)).astype(int) - ref
    flat = [_flatten(vol[zz], shift, crop_h)
            for zz in (max(0, z - 1), z, min(n_b - 1, z + 1))]

    tw = min(W, int(round(WINDOW_MM * 1000.0 / lateral_um)))
    step = max(1, int(round(tw * WINDOW_STEP)))
    starts = sorted(set(list(range(0, W - tw + 1, step)) + [W - tw]))
    wgt = np.hanning(tw + 2)[1:-1]
    acc, acc_w = None, np.zeros(W)
    for b0 in range(0, len(starts), batch_size):
        chunk = starts[b0:b0 + batch_size]
        x = np.stack([np.stack([prep(f[:, x0:x0 + tw], infer_h, infer_w) for f in flat])
                      for x0 in chunk]).astype(np.float32)
        with torch.no_grad():
            pred = torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()
        if acc is None:
            acc = np.zeros((pred.shape[1], crop_h, W), dtype=np.float32)
        for bi, x0 in enumerate(chunk):
            for c in range(pred.shape[1]):
                m = np.asarray(Image.fromarray(pred[bi, c].astype(np.float32)).resize(
                    (tw, crop_h), Image.Resampling.BILINEAR))
                acc[c, :, x0:x0 + tw] += m * wgt[None, :]
            acc_w[x0:x0 + tw] += wgt
    return acc / np.maximum(acc_w, 1e-9)[None, None, :], shift


def unflatten(flat_map: np.ndarray, shift: np.ndarray, H: int) -> np.ndarray:
    """A crop_h x W map in flattened rows → H x W in the B-scan's rows (0 outside)."""
    crop_h, W = flat_map.shape
    rows = np.arange(H)[:, None] - shift[None, :]
    ok = (rows >= 0) & (rows < crop_h)
    out = flat_map[np.clip(rows, 0, crop_h - 1), np.arange(W)[None, :]]
    return np.where(ok, out, 0.0).astype(flat_map.dtype)


def _finish_bm(row: np.ndarray, lateral_um: float) -> np.ndarray:
    """smooth_bm on a BM made flat against its own smoothed trace.

    smooth_bm fits an arc and drops points far from it: right for a Heidelberg
    B-scan, wrong across a widefield one, where even the flattened BM still
    bends wherever the guide curve jumped (a detachment, the disc).  Against
    a heavy Savitzky-Golay of itself the BM is flat, so the arc fits and only
    real outliers go; the baseline is then added back.
    """
    row = np.asarray(row, dtype=float)
    ok = np.isfinite(row)
    if ok.sum() < 8:
        return finish_row("bm", row)
    x = np.arange(row.size)
    filled = np.interp(x, x[ok], row[ok])
    win = min(row.size - (1 - row.size % 2), max(5, int(round(4600.0 / lateral_um)) | 1))
    base = savgol_filter(filled, win, 3, mode="interp") if win > 3 else filled
    return finish_row("bm", np.where(ok, row - base, np.nan)) + base


def infer_layer_surfaces_widefield(vol, lateral_um: float, axial_um: float,
                                   layers=None, scans=None, loaded=None,
                                   verbose: bool = True,
                                   smooth_window: int = SAVGOL_WINDOW,
                                   mask_empty: bool = True):
    """{layer: (n_b, n_a) rows} for *scans* (all by default), as
    infer_layer_surfaces returns them; unsegmented rows are NaN.  Without
    *mask_empty* no column is blanked as holding no retina."""
    loaded = loaded or load_layer_model(verbose=verbose)
    if loaded is None:
        return None
    model, device, (infer_h, infer_w) = loaded
    n_b, _, X = np.shape(vol)
    targets = [l for l in (layers or MODEL_LAYERS) if l in MODEL_LAYERS]
    out = {l: np.full((n_b, X), np.nan, dtype=float) for l in targets}
    z_list = list(range(n_b)) if scans is None else [int(z) for z in scans]
    n_blank = 0
    if verbose:
        print(f"  Widefield scan ({X * lateral_um / 1000.0:.1f} mm): layers on "
              f"flattened B-scans, {CROP_UM / 1000.0:.0f} mm deep, "
              f"in {WINDOW_MM:.0f} mm windows.", flush=True)
    for i, z in enumerate(z_list):
        rows, shift, ok = _predict_scan(vol, z, model, device, infer_h, infer_w,
                                        lateral_um, axial_um, mask_empty=mask_empty)
        n_blank += int((~ok).sum())
        for l in targets:
            if l == "bm":
                out[l][z] = _finish_bm(rows[l], lateral_um) + shift
            else:
                out[l][z] = finish_row(l, rows[l], smooth_window) + shift
        if verbose and (i + 1 == len(z_list) or i == 0 or (i + 1) % 20 == 0):
            print(f"  layers [{i + 1:3d}/{len(z_list)}]", flush=True)
    if verbose:
        pct = 100.0 * n_blank / float(max(1, len(z_list) * X))
        print(f"  Segmented {len(z_list)} B-scans, {len(targets)} layers.  "
              f"{pct:.1f}% of A-scans left unsegmented "
              f"(no retina: optic nerve, shadow or off-scan).", flush=True)
    return out
