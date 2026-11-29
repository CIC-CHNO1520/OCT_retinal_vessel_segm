"""Editable B-scan vessel ovals from IR labels and the retinal-layer model."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, label as connected_components
from skimage.morphology import skeletonize

AXIAL_PIXEL_UM = 3.87  # Same Spectralis axial pitch as MorphOCT3D.


def limit_oval_to_onl(bbox, onl_lower: np.ndarray, image_size, *, translate=False):
    """Keep the actual ellipse contour above the model's ELM/ONL lower edge.

    Width and height are independent. A move shifts the oval up if needed;
    drawing/resizing reduces only its height. Missing model bounds are not
    replaced with an invented depth.
    """
    width, height = image_size
    x1, y1, x2, y2 = (float(value) for value in bbox)
    x1, x2 = sorted((max(0.0, min(width - 1.0, x1)), max(0.0, min(width - 1.0, x2))))
    y1, y2 = sorted((max(0.0, min(height - 1.0, y1)), max(0.0, min(height - 1.0, y2))))
    if x2 <= x1 or y2 <= y1 or np.shape(onl_lower) != (width,):
        return None
    xs = np.unique(np.r_[x1, np.arange(np.ceil(x1), np.floor(x2) + 1), (x1+x2)/2, x2])
    lo, hi = np.floor(xs).astype(int), np.ceil(xs).astype(int)
    boundary = np.asarray(onl_lower, dtype=float)
    if not np.isfinite(boundary[np.r_[lo, hi]]).all():
        return None
    lower = np.interp(xs, np.arange(width), boundary)
    # The bottom of an ellipse at x is top + height * factor(x).
    factor = (1 + np.sqrt(np.clip(1 - ((xs - (x1+x2)/2) / ((x2-x1)/2))**2, 0, 1))) / 2
    oval_h = y2-y1
    if translate:
        y1 = max(0.0, min(y1, float(np.min(lower - oval_h * factor))))
    allowed_h = float(np.min((lower - y1) / factor))
    if allowed_h <= 0:
        return None
    return x1, y1, x2, y1 + min(oval_h, allowed_h, height - 1 - y1)


def clip_label_mask_to_onl(mask, onl_lower: np.ndarray):
    """Clip raster pixels too, including rounding along a curved boundary."""
    from PIL import Image
    values = np.array(mask, dtype=np.uint8)
    rows = np.arange(values.shape[0])[:, None]
    boundary = np.asarray(onl_lower)[None, :]
    values[~(np.isfinite(boundary) & (rows <= boundary))] = 0
    return Image.fromarray(values)


REPO_DIR = Path(__file__).resolve().parent
# Copies of the MorphOCT3D modules used here, so a clone runs on its own
# (see morphoct_vendor/README.md). The retinal layer weights are in Weights/
# (Git LFS).
VENDORED_MORPHOCT = REPO_DIR / "morphoct_vendor"
LAYER_WEIGHTS = REPO_DIR / "Weights" / "weights_retinal_segm.pt"


def morphoct_root() -> Path:
    """MorphOCT3D code to import: $MORPHOCT_ROOT, else a live sibling
    ../MorphOCT3D (so edits there apply at once), else the vendored copy."""
    env = os.environ.get("MORPHOCT_ROOT")
    if env:
        return Path(env)
    sibling = REPO_DIR.parent / "MorphOCT3D"
    if (sibling / "Master_run.py").exists():
        return sibling
    return VENDORED_MORPHOCT


def _add_morphoct_paths() -> None:
    root = morphoct_root()
    for folder in (root, root / "0_shared", root / "2_vessels", root / "3_retina_layers"):
        if not folder.is_dir():
            raise RuntimeError(f"MorphOCT3D folder not found: {folder}")
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    # The repository's own copy of the layer weights; MorphOCT3D's find_checkpoint
    # reads this variable first, so a sibling's Weights/ is only the fallback.
    if LAYER_WEIGHTS.exists() and LAYER_WEIGHTS.stat().st_size > 1_000_000:
        os.environ.setdefault("MORPHOCT_LAYER_CHECKPOINT", str(LAYER_WEIGHTS))


def filename_pixel_scale(e2e_path: str | Path, image_width: int) -> tuple[float, float]:
    """Lateral µm per stored pixel from the filename, plus the axial pitch.

    The filename's *_251um field is spacing BETWEEN B-scans, not depth pitch.
    """
    _add_morphoct_paths()
    from oct_scale_parsing import parse_filename_scale_fields

    width_mm, _between_scans_um, direct_pitch = parse_filename_scale_fields(str(e2e_path))
    lateral = direct_pitch if direct_pitch is not None else width_mm * 1000 / image_width
    if not np.isfinite(lateral) or lateral <= 0:
        raise ValueError("The filename must specify a positive scan width or pixel pitch.")
    return float(lateral), AXIAL_PIXEL_UM


# Fallback when the filename carries no scale: Heidelberg stores B-scan
# positions in visual degrees, converted with a standard emmetropic eye.
MM_PER_DEGREE = 0.29


def e2e_pixel_scale(e2e_path: str | Path, image_width: int) -> tuple[float, float]:
    """Lateral µm per stored pixel from the E2E scan geometry (degrees), plus axial pitch.

    Uses the length of the first volume B-scan line (start/end, in degrees)
    times MM_PER_DEGREE -- an assumption, so the filename is preferred when it
    has a scale.
    """
    import eyepy.io.he.e2e_reader as he

    with he.HeE2eReader(str(e2e_path)) as reader:
        series = [s for s in reader.series if s.n_bscans > 1][0]
        meta = series.get_bscan_meta()[0]
        length_deg = float(np.hypot(meta["end_x"] - meta["start_x"], meta["end_y"] - meta["start_y"]))
    lateral = length_deg * MM_PER_DEGREE * 1000.0 / max(1, int(image_width))
    if not np.isfinite(lateral) or lateral <= 0:
        raise ValueError("The E2E file has no usable B-scan length.")
    return float(lateral), AXIAL_PIXEL_UM


def pixel_scale(e2e_path: str | Path, image_width: int) -> tuple[tuple[float, float], str]:
    """(lateral, axial) µm per pixel and its source: the filename, else the E2E geometry."""
    try:
        return filename_pixel_scale(e2e_path, image_width), "filename"
    except (ValueError, ImportError, OSError):
        return e2e_pixel_scale(e2e_path, image_width), f"E2E scan length at {MM_PER_DEGREE} mm/deg"


def load_retinal_boundaries(
    e2e_path: str | Path, data: np.ndarray, volume_dir: str | Path,
    pixel_um: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Cache the user's model ILM and ELM (the lower boundary of the ONL)."""
    _add_morphoct_paths()
    from layer_model_inference import find_checkpoint, infer_layer_surfaces

    checkpoint = find_checkpoint()
    if checkpoint is None:
        raise RuntimeError("Your retinal layer segmentation checkpoint could not be found.")
    source = Path(e2e_path).stat()
    weights = Path(checkpoint).stat()
    signature = {
        "version": 2, "surfaces": ["ilm", "elm"],
        "source_size": source.st_size,
        "source_mtime_ns": source.st_mtime_ns,
        "shape": list(data.shape),
        "checkpoint": str(checkpoint),
        "checkpoint_mtime_ns": weights.st_mtime_ns,
        "pixel_um": list(pixel_um),
    }
    folder = Path(volume_dir) / "ILM"
    cache, lower_cache, meta = folder / "ilm.npy", folder / "elm.npy", folder / "metadata.json"
    if cache.exists() and lower_cache.exists() and meta.exists():
        try:
            if json.loads(meta.read_text()) == signature:
                ilm = np.load(cache, allow_pickle=False)
                lower = np.load(lower_cache, allow_pickle=False)
                if ilm.shape == lower.shape == (data.shape[0], data.shape[2]):
                    return {"ilm": ilm, "onl_lower": lower}
        except (OSError, ValueError):
            pass

    surfaces = infer_layer_surfaces(data, checkpoint=checkpoint, pixel_um=pixel_um)
    if surfaces is None or not {"ilm", "elm"}.issubset(surfaces):
        raise RuntimeError("Your retinal layer model could not produce ILM and ELM/ONL boundaries.")
    ilm = np.asarray(surfaces["ilm"], dtype=float)
    lower = np.asarray(surfaces['elm'], dtype=float)
    if ilm.shape != (data.shape[0], data.shape[2]) or lower.shape != ilm.shape:
        raise RuntimeError("The model boundary dimensions do not match this volume.")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(cache, ilm, allow_pickle=False)
    np.save(lower_cache, lower, allow_pickle=False)
    meta.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return {"ilm": ilm, "onl_lower": lower}


def load_model_ilm(e2e_path, data, volume_dir, pixel_um):
    """Compatibility entry point for callers needing only ILM."""
    return load_retinal_boundaries(e2e_path, data, volume_dir, pixel_um)['ilm']


def load_vessel_probability(bscan, volume_dir, scan_index):
    """Use the existing binary vessel U-Net at the original B-scan resolution."""
    _add_morphoct_paths()
    from unet_vessel_segm import load_model, predict_bscan_prob
    checkpoint = Path(__file__).resolve().parent / 'checkpoints' / 'best_model.pth'
    model, size, device = load_model(checkpoint)
    image = np.asarray(bscan, dtype=np.float32)
    if image.max() > 1:
        image = image / 255.0
    return predict_bscan_prob(image, model, size, device, tta=False)


def fit_vessel_at_crossing(probability, center, diameter, ilm, onl_lower, image_size):
    """Fit independent diameters to the vessel model inside a local IR ROI."""
    width, height = image_size
    half_window = max(3.0, diameter * 0.8)
    left, right = max(0, int(np.floor(center-half_window))), min(width, int(np.ceil(center+half_window))+1)
    cols = np.arange(left, right)
    rows = np.arange(height)[:, None]
    valid = np.isfinite(ilm[cols]) & np.isfinite(onl_lower[cols])
    band = valid[None, :] & (rows >= ilm[cols]) & (rows <= onl_lower[cols])
    region = (np.asarray(probability)[:, left:right] >= 0.5) & band
    components, count = connected_components(region, structure=np.ones((3, 3)))
    best, best_score = None, -1.0
    for component in range(1, count+1):
        ys, xs = np.where(components == component)
        if len(xs) < 3:
            continue
        xcenter = left + float(np.mean(xs))
        if abs(xcenter-center) > max(diameter, 3.0):
            continue
        confidence = float(np.mean(np.asarray(probability)[ys, xs+left]))
        score = confidence * np.sqrt(len(xs)) / (1 + abs(xcenter-center) / max(diameter, 1))
        if score > best_score:
            x1, x2 = max(0.0, float(left+xs.min())-0.5), min(width-1.0, float(left+xs.max())+0.5)
            anchor = float(np.interp((x1+x2)/2, np.arange(width), ilm))
            candidate = limit_oval_to_onl((x1, anchor, x2, float(ys.max())+0.5), onl_lower, image_size)
            if candidate is not None:
                best, best_score = candidate, score
    return best


def vessel_ovals(
    ir_labels: np.ndarray, line: tuple[float, float, float, float],
    ilm: np.ndarray, image_size: tuple[int, int], pixel_um: tuple[float, float],
    *, onl_lower: np.ndarray, vessel_probability: np.ndarray,
) -> list[dict]:
    """Locate IR crossings and fit each B-scan vessel with independent axes.

    Intersections locate the vessel; its local medial-axis thickness supplies
    the diameter. This keeps an oblique/parallel crossing from inflating the
    oval. The vessel model supplies the shape; ELM supplies the hard depth cap.
    """
    width, height = image_size
    if width < 2 or height < 2:
        return []
    lateral_um, axial_um = pixel_um
    if not np.isfinite([lateral_um, axial_um]).all() or min(pixel_um) <= 0:
        raise ValueError("Pixel scales must be positive and finite.")
    if np.shape(ilm) != (width,):
        raise ValueError("ILM width does not match the B-scan.")
    if np.shape(onl_lower) != (width,) or np.shape(vessel_probability) != (height,width):
        raise ValueError("ONL or vessel probability dimensions do not match the B-scan.")
    x0, y0, x1, y1 = line
    line_length = float(np.hypot(x1 - x0, y1 - y0))
    vessel = (np.asarray(ir_labels) >= 1) & (np.asarray(ir_labels) <= 3)
    if not vessel.any() or line_length <= 1e-6:
        return []
    radii = distance_transform_edt(vessel)
    skeleton = skeletonize(vessel)
    nearest = distance_transform_edt(
        ~skeleton, return_distances=False, return_indices=True,
    )
    diameter_map = 2.0 * radii[tuple(nearest)]
    ir_to_bscan = (width - 1) / line_length
    # Sample at least four times per B-scan pixel and four times per IR pixel.
    n = max((width - 1) * 4 + 1, int(np.hypot(x1 - x0, y1 - y0) * 4) + 1)
    t = np.linspace(0, 1, n)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    samples = map_coordinates(
        np.asarray(ir_labels, dtype=np.uint8), [ys, xs], order=0,
        mode="constant", cval=0, prefilter=False,
    )
    foreground = (samples >= 1) & (samples <= 3)
    edges = np.diff(np.r_[False, foreground, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    step = (width - 1) / (n - 1)
    labels = {1: "a", 2: "v", 3: "u"}
    ovals = []
    for start, stop in zip(starts, stops):
        left = max(0.0, (start - 0.5) * step)
        right = min(width - 1.0, (stop - 0.5) * step)
        center = (left + right) / 2
        lo, hi = int(np.floor(center)), int(np.ceil(center))
        if not np.isfinite(ilm[[lo, hi]]).all():
            continue  # No model ILM here: leave this vessel for manual annotation.
        top = float(np.interp(center, [lo, hi], ilm[[lo, hi]]))
        if not 0 <= top < height - 1:
            continue
        fraction = center / (width - 1)
        ir_center = [[y0 + fraction * (y1 - y0)], [x0 + fraction * (x1 - x0)]]
        diameter_ir = float(map_coordinates(diameter_map, ir_center, order=1, mode='nearest')[0])
        horizontal = max(1.0, min(right - left, diameter_ir * ir_to_bscan))
        bbox = fit_vessel_at_crossing(vessel_probability, center, horizontal,
                                     ilm, onl_lower, image_size)
        if bbox is None:
            continue
        value = int(np.bincount(samples[start:stop], minlength=4)[1:4].argmax() + 1)
        ovals.append({
            "bbox": bbox,
            "label": labels[value], "only_ir": False,
        })
    return ovals
