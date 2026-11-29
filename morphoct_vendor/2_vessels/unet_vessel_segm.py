"""
Attention U-Net inference for retinal vessel segmentation in MorphOCT3D.

Three modes, in order of preference:
  segment_volume_combined  — Pilch shadow-map guides U-Net threshold (recommended)
  segment_volume_unet      — U-Net alone at fixed threshold
  (fallback to Pilch-only in Master_run if checkpoint missing)

Combination strategy
--------------------
Pilch reliably localises the *lateral* (x-column) position of vessel shadows.
The U-Net produces a full 2D probability map.

Inside Pilch-detected columns  → moderately high U-Net threshold
Outside those columns          → high U-Net threshold
Within 200 µm of fovea and below GCC, thresholds are stricter:
  inside Pilch columns         → 0.65
  outside Pilch columns        → 0.80

The final mask is clipped to the ILM–ELM band so detections stay in the inner
retina, above the ELM.
"""

from __future__ import annotations

# The pipeline scripts live in numbered folders, which cannot be Python packages
# (an identifier cannot start with a digit), so _bootstrap puts every one of them
# on sys.path and the flat module names keep working from any entry point.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402


from pathlib import Path
import json
import re
import numpy as np

import torch
import torch.nn as nn

AL_MODEL_EYE_MM = 24.385
import torch.nn.functional as F
from PIL import Image
from output_layout import od

_DEFAULT_CKPT = (_bootstrap.local_path("vessel_repo", "MORPHOCT_VESSEL_REPO",
                                        _bootstrap.OCT_ROOT / "OCT_retinal_vessel_segm")
                 / "checkpoints" / "best_model.pth")

# =========================================================================
# Attention U-Net (must match train_unet.py exactly)
# =========================================================================

class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class _AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1),   nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.W_g(g) + self.W_x(x), inplace=True))


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 features: list[int] | None = None, dropout: float = 0.2):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]
        self.pool         = nn.MaxPool2d(2, 2)
        self.encoder      = nn.ModuleList()
        self.decoder_up   = nn.ModuleList()
        self.attn         = nn.ModuleList()
        self.decoder_conv = nn.ModuleList()

        ch = in_channels
        for f in features:
            self.encoder.append(_DoubleConv(ch, f))
            ch = f
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2, dropout=dropout)
        for f in reversed(features):
            self.decoder_up.append(nn.ConvTranspose2d(f * 2, f, 2, stride=2))
            self.attn.append(_AttentionGate(F_g=f, F_l=f, F_int=f // 2))
            self.decoder_conv.append(_DoubleConv(f * 2, f))
        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for i, (up, att, conv) in enumerate(
            zip(self.decoder_up, self.attn, self.decoder_conv)
        ):
            x = up(x)
            skip = skips[-(i + 1)]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = conv(torch.cat([att(g=x, x=skip), x], dim=1))
        return torch.sigmoid(self.final(x))


# =========================================================================
# Model loader (singleton cache)
# =========================================================================

_model_cache: dict[str, tuple[AttentionUNet, int, torch.device]] = {}


def load_model(
    ckpt_path: Path | str | None = None,
) -> tuple[AttentionUNet, int, torch.device]:
    """Load (and cache) the trained U-Net. Returns (model, img_size, device)."""
    ckpt_path = Path(ckpt_path or _DEFAULT_CKPT)
    key = str(ckpt_path)
    if key in _model_cache:
        return _model_cache[key]

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {ckpt_path}\n"
            "Train the model first with train_unet.py."
        )

    device = (
        torch.device('mps')  if torch.backends.mps.is_available()  else
        torch.device('cuda') if torch.cuda.is_available()           else
        torch.device('cpu')
    )

    ckpt      = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    img_size  = ckpt.get('args', {}).get('size', 512)

    model = AttentionUNet(in_channels=1, out_channels=1,
                          features=[32, 64, 128, 256], dropout=0.0)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    val_dice = ckpt.get('val_dice', float('nan'))
    print(f"✅ U-Net loaded  epoch={ckpt.get('epoch','?')}  "
          f"val_dice={val_dice:.3f}  device={device}  size={img_size}")

    _model_cache[key] = (model, img_size, device)
    return _model_cache[key]


# =========================================================================
# Low-level inference: probability map
# =========================================================================

def predict_bscan_prob(
    bscan_f32: np.ndarray,
    model: AttentionUNet,
    img_size: int,
    device: torch.device,
    tta: bool = True,
) -> np.ndarray:
    """
    Run U-Net on one B-scan (float32 H×W in [0,1]).
    Returns float32 probability map at **original** resolution, values in [0,1].
    """
    h_orig, w_orig = bscan_f32.shape

    img_pil = Image.fromarray((bscan_f32 * 255).astype(np.uint8), 'L')
    img_pil = img_pil.resize((img_size, img_size), Image.LANCZOS)
    tensor = torch.from_numpy(
        np.array(img_pil, dtype=np.float32) / 255.0
    ).unsqueeze(0).unsqueeze(0)                     # [1, 1, img_size, img_size]

    with torch.no_grad():
        if tta:
            preds = []
            for fh in (False, True):
                for fv in (False, True):
                    t = tensor.clone()
                    if fh: t = torch.flip(t, dims=[3])
                    if fv: t = torch.flip(t, dims=[2])
                    p = model(t.to(device))
                    if fh: p = torch.flip(p, dims=[3])
                    if fv: p = torch.flip(p, dims=[2])
                    preds.append(p)
            pred = torch.mean(torch.stack(preds), dim=0)
        else:
            pred = model(tensor.to(device))

    prob = pred.squeeze().cpu().numpy()              # [img_size, img_size]

    # Resize back to original resolution with bicubic upsampling for smooth probs
    prob_pil  = Image.fromarray((prob * 255).astype(np.uint8), 'L')
    prob_orig = np.array(
        prob_pil.resize((w_orig, h_orig), Image.BICUBIC), dtype=np.float32
    ) / 255.0
    return np.clip(prob_orig, 0.0, 1.0)


def predict_bscan(
    bscan_f32: np.ndarray,
    model: AttentionUNet,
    img_size: int,
    device: torch.device,
    threshold: float = 0.5,
    tta: bool = True,
) -> np.ndarray:
    """Probability map → binary uint8 mask at original resolution."""
    prob = predict_bscan_prob(bscan_f32, model, img_size, device, tta)
    return (prob > threshold).astype(np.uint8)


# =========================================================================
# Retinal masking — vectorised (ILM → BM/RPE band)
# =========================================================================

def _surface_row(surfaces: dict, key: str, z: int, width: int,
                 default: float) -> np.ndarray:
    arr = surfaces.get(key)
    if arr is None or arr.ndim != 2 or arr.shape[0] <= z:
        return np.full(width, default, dtype=float)
    row = np.asarray(arr[z], dtype=float)
    if row.size != width:
        row = np.interp(np.linspace(0, row.size - 1, width),
                        np.arange(row.size), row)
    nans = ~np.isfinite(row)
    if nans.any() and (~nans).any():
        row[nans] = np.interp(np.where(nans)[0], np.where(~nans)[0], row[~nans])
    return row


def _gcc_lower_row(
    surfaces: dict,
    z: int,
    width: int,
    depth: int,
) -> tuple[np.ndarray | None, str]:
    """Return the lower GCC boundary row, preferring IPL then GCL/RNFL."""
    for key in ('ipl', 'gcl', 'rnfl'):
        if key in surfaces:
            return _surface_row(surfaces, key, z, width, default=float(depth - 1)), key
    return None, "none"


def _find_fovea_from_ilm(
    surfaces: dict[str, np.ndarray],
    n_bscans: int,
    width: int,
) -> tuple[int, int]:
    """Estimate the fovea: the thinnest retina in the central region."""
    from fovea_detect import find_fovea
    return find_fovea(surfaces, n_bscans, width)


def _load_fovea_for_thresholds(
    out_dir: Path,
    surfaces: dict[str, np.ndarray],
    n_bscans: int,
    width: int,
) -> tuple[int, int]:
    """Load saved fovea (z, x), falling back to ILM-based estimate."""
    loc_path = Path(out_dir) / "fovea_location.json"
    fallback = _find_fovea_from_ilm(surfaces, n_bscans, width)
    if loc_path.exists():
        try:
            payload = json.loads(loc_path.read_text())
            z = int(np.clip(int(payload.get("bscan_index", fallback[0])), 0, n_bscans - 1))
            x = int(np.clip(int(payload.get("a_scan_index", fallback[1])), 0, width - 1))
            return z, x
        except Exception:
            pass
    return fallback


def _infer_scales_from_out_dir(out_dir: Path, width: int) -> tuple[float, float]:
    """Infer lateral A-scan spacing and inter-B-scan spacing in microns."""
    mx_um: float | None = None
    mz_um: float | None = None

    for part in Path(out_dir).name.split("_"):
        m_size = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)mm", part)
        if m_size and mx_um is None:
            mx_um = float(m_size.group(1)) * 1000.0 / float(width)
        m = re.fullmatch(r"([0-9]+)um", part)
        if m:
            try:
                mz_um = float(m.group(1))
            except ValueError:
                pass

    al_path = od(Path(out_dir), "axial_length.json")
    if al_path.exists():
        try:
            payload = json.loads(al_path.read_text())
            if str(payload.get("units", "")).lower() == "px":
                # Image scan: there is no micron scale, one unit per pixel on
                # every axis.  Without this the folder name carries no _Nmm or
                # _Num field, mz stays unknown and the U-Net falls back to the
                # Pilch method for no good reason.
                return 1.0, 1.0
            if mz_um is None and payload.get("mz_um"):
                mz_um = float(payload["mz_um"])
            if "mx_corrected_um" in payload:
                mx_um = float(payload["mx_corrected_um"])
            elif "mx_device_um" in payload:
                mx_um = float(payload["mx_device_um"])
            elif mx_um is not None and "al_mm" in payload:
                q_patient = 0.01306 * (float(payload["al_mm"]) - 1.82)
                q_model = 0.01306 * (AL_MODEL_EYE_MM - 1.82)
                if q_model >= 1e-9:
                    mx_um = mx_um * (q_patient / q_model)
        except Exception:
            pass
    if mx_um is None or mz_um is None:
        raise ValueError(f"Cannot infer OCT scales from output folder name: {Path(out_dir).name}")
    return mx_um, mz_um


def apply_retinal_mask(
    binary: np.ndarray,
    surfaces: dict,
    z: int,
    padding_px: int = 4,
) -> np.ndarray:
    """Zero predictions outside the inner retinal band (ILM → ELM). Vectorised.

    Robust to inverted surface coordinates: always uses the smaller y-value
    as the inner boundary regardless of which key has which value.
    """
    h, w = binary.shape
    ilm = _surface_row(surfaces, 'ilm', z, w, default=0.0)

    lower = None
    for key in ('elm', 'pr1', 'pr2', 'rpe', 'bm'):
        if key in surfaces:
            lower = _surface_row(surfaces, key, z, w, default=float(h - 1))
            break
    if lower is None:
        return binary

    # Use min/max so the band is always valid even with inverted coordinates.
    # ELM is preferred; PR/RPE/BM are fallbacks for older segmentations.
    inner = np.minimum(ilm, lower)
    outer = np.maximum(ilm, lower)

    rows  = np.arange(h, dtype=np.int32)[:, None]
    y_top = np.maximum(0,     np.round(inner).astype(int) - padding_px)[None, :]
    y_bot = np.minimum(h - 1, np.round(outer).astype(int) + padding_px)[None, :]
    band  = (rows >= y_top) & (rows <= y_bot)
    return (binary * band).astype(binary.dtype)


# =========================================================================
# Combined Pilch + U-Net: single B-scan
# =========================================================================

def segment_bscan_combined(
    bscan_f32: np.ndarray,
    surfaces: dict,
    z: int,
    model: AttentionUNet,
    img_size: int,
    device: torch.device,
    *,
    precomputed_prob: np.ndarray | None = None,
    threshold_base: float = 0.70,
    threshold_in_pilch: float = 0.45,
    pilch_column_margin: int = 3,
    tta: bool = True,
    mask_to_retina: bool = True,
    fovea_location: tuple[int, int] | None = None,
    mx_um: float,
    mz_um: float = 126.0,
    fovea_strict_radius_um: float = 200.0,
    threshold_fovea_below_gcc_base: float = 0.80,
    threshold_fovea_below_gcc_in_pilch: float = 0.65,
) -> np.ndarray:
    """
    Combined segmentation for one B-scan.

    Steps
    -----
    1. Pilch shadow-graph → candidate x-column intervals
    2. U-Net → full 2D probability map
    3. Spatially-varying threshold:
         • threshold_in_pilch  inside  Pilch candidate columns (±margin)
         • threshold_base      outside those columns
         • below GCC and <fovea_strict_radius_um from fovea:
           stricter thresholds, split by Pilch column membership
    4. Inner retinal band masking (ILM → ELM)

    Returns
    -------
    uint8 binary mask, same shape as bscan_f32.
    """
    from Retinal_vessel_segm import segment_bscan as _pilch_bscan

    h, w = bscan_f32.shape

    # --- Step 1: Pilch candidate columns ---
    _, intervals = _pilch_bscan(bscan_f32, surfaces, z)

    # --- Step 2: U-Net probability map ---
    prob = precomputed_prob if precomputed_prob is not None else predict_bscan_prob(bscan_f32, model, img_size, device, tta)

    # --- Step 3: Spatially-varying threshold (broadcast over rows) ---
    # Build per-column threshold: shape (w,), then broadcast to (h, w)
    thr_col = np.full(w, threshold_base, dtype=np.float32)
    in_pilch_col = np.zeros(w, dtype=bool)
    for (x0, x1) in intervals:
        lo = max(0,     x0 - pilch_column_margin)
        hi = min(w - 1, x1 + pilch_column_margin)
        thr_col[lo : hi + 1] = threshold_in_pilch
        in_pilch_col[lo : hi + 1] = True

    thr_map = np.broadcast_to(thr_col[None, :], (h, w)).copy()

    if fovea_location is not None and surfaces:
        fovea_z, fovea_x = fovea_location
        x_dist_um = (np.arange(w, dtype=np.float32) - float(fovea_x)) * float(mx_um)
        z_dist_um = (float(z) - float(fovea_z)) * float(mz_um)
        central_cols = np.sqrt(x_dist_um * x_dist_um + z_dist_um * z_dist_um) <= float(fovea_strict_radius_um)

        gcc_row, _ = _gcc_lower_row(surfaces, z, w, h)
        if gcc_row is not None and central_cols.any():
            gcc_y = np.clip(np.round(gcc_row).astype(int), 0, h - 1)
            rows = np.arange(h, dtype=np.int32)[:, None]
            below_gcc = rows >= gcc_y[None, :]
            region = below_gcc & central_cols[None, :]
            strict_col = np.where(
                in_pilch_col,
                float(threshold_fovea_below_gcc_in_pilch),
                float(threshold_fovea_below_gcc_base),
            ).astype(np.float32)
            strict_map = np.broadcast_to(strict_col[None, :], (h, w))
            thr_map = np.where(region, strict_map, thr_map)

    binary = (prob > thr_map).astype(np.uint8)   # (h, w)

    # --- Step 4: Retinal band masking ---
    if mask_to_retina and surfaces:
        binary = apply_retinal_mask(binary, surfaces, z)

    return binary


# =========================================================================
# Volume-level combined segmentation (primary public API)
# =========================================================================

def segment_volume_combined(
    vol: np.ndarray,
    surfaces: dict[str, np.ndarray],
    out_dir: Path,
    *,
    ckpt_path: Path | str | None = None,
    threshold_base: float = 0.70,
    threshold_in_pilch: float = 0.45,
    pilch_column_margin: int = 3,
    fovea_strict_radius_um: float = 200.0,
    threshold_fovea_below_gcc_base: float = 0.80,
    threshold_fovea_below_gcc_in_pilch: float = 0.65,
    tta: bool = True,
    mask_to_retina: bool = True,
    force: bool = False,
) -> dict:
    """
    Combined Pilch + U-Net retinal vessel segmentation over a full volume.

    Parameters
    ----------
    vol                   : float32 (n_bscans, depth, width) in [0, 1]
    surfaces              : layer dict ('ilm', 'bm', 'rpe', …)
    out_dir               : Output/<stem> pipeline directory
    threshold_base        : U-Net threshold outside Pilch columns (default 0.70)
    threshold_in_pilch    : U-Net threshold inside  Pilch columns (default 0.45)
    pilch_column_margin   : extra pixels added around each Pilch interval (default 3)
    fovea_strict_radius_um: stricter threshold radius around fovea in microns
    threshold_fovea_below_gcc_base
                          : threshold below GCC, near fovea, outside Pilch
    threshold_fovea_below_gcc_in_pilch
                          : threshold below GCC, near fovea, inside Pilch
    tta                   : test-time augmentation — 4 flip variants averaged
    mask_to_retina        : clip predictions to the ILM–ELM band
    force                 : recompute even if saved masks exist
    """
    import json

    out_dir = Path(out_dir)
    seg_dir = od(out_dir, "Retinal_vessel_segmentation")
    n_b, depth, width = vol.shape

    if not force and _all_masks_exist(seg_dir, n_b):
        prev = _load_summary(seg_dir, n_b)
        if (
            str(prev.get("method", "")).startswith("Combined Pilch + Attention U-Net")
            and float(prev.get("threshold_base", -1.0)) == float(threshold_base)
            and float(prev.get("threshold_in_pilch", -1.0)) == float(threshold_in_pilch)
            and float(prev.get("fovea_strict_radius_um", -1.0)) == float(fovea_strict_radius_um)
            and float(prev.get("threshold_fovea_below_gcc_base", -1.0)) == float(threshold_fovea_below_gcc_base)
            and float(prev.get("threshold_fovea_below_gcc_in_pilch", -1.0)) == float(threshold_fovea_below_gcc_in_pilch)
            and prev.get("mask_constraint") == "ILM-ELM"
        ):
            print("Use previous combined retinal vessel segmentation.\n")
            return prev
        print("Previous retinal vessel masks use older inference settings; recomputing.\n")

    seg_dir.mkdir(parents=True, exist_ok=True)
    model, img_size, device = load_model(ckpt_path)
    mx_um, mz_um = _infer_scales_from_out_dir(out_dir, width)
    fovea_location = _load_fovea_for_thresholds(out_dir, surfaces, n_b, width)
    _, gcc_key = _gcc_lower_row(surfaces, fovea_location[0], width, depth)

    print(
        f"🩸 Combined Pilch + U-Net vessel segmentation\n"
        f"   B-scans: {n_b}  |  TTA: {'on' if tta else 'off'}  |  "
        f"inner-retina mask: {'ILM→ELM' if mask_to_retina else 'off'}\n"
        f"   threshold outside Pilch = {threshold_base:.2f}  |  "
        f"inside Pilch = {threshold_in_pilch:.2f}  (margin ±{pilch_column_margin}px)\n"
        f"   <{fovea_strict_radius_um:.0f} µm from fovea and below GCC ({gcc_key}): "
        f"outside Pilch = {threshold_fovea_below_gcc_base:.2f}  |  "
        f"inside Pilch = {threshold_fovea_below_gcc_in_pilch:.2f}"
    )

    projection      = np.zeros((n_b, width), dtype=np.uint8)
    prob_projection = np.zeros((n_b, width), dtype=np.float32)
    mask_voxels = 0
    pilch_hits  = 0   # total Pilch-candidate columns across all scans

    for z in range(n_b):
        prob = predict_bscan_prob(vol[z].astype(np.float32), model, img_size, device, tta)
        prob_projection[z] = prob.max(axis=0)
        binary = segment_bscan_combined(
            vol[z].astype(np.float32), surfaces, z,
            model, img_size, device,
            precomputed_prob=prob,
            threshold_base=threshold_base,
            threshold_in_pilch=threshold_in_pilch,
            pilch_column_margin=pilch_column_margin,
            tta=False,
            mask_to_retina=mask_to_retina,
            fovea_location=fovea_location,
            mx_um=mx_um,
            mz_um=mz_um,
            fovea_strict_radius_um=fovea_strict_radius_um,
            threshold_fovea_below_gcc_base=threshold_fovea_below_gcc_base,
            threshold_fovea_below_gcc_in_pilch=threshold_fovea_below_gcc_in_pilch,
        )
        np.save(seg_dir / f"bscan_{z:04d}_retinal_vessel_mask.npy", binary)
        projection[z]  = binary.any(axis=0).astype(np.uint8)
        mask_voxels   += int(binary.sum())
        pilch_hits    += int(projection[z].sum())

        if (z + 1) % 10 == 0 or z == n_b - 1:
            print(f"  [{z+1:3d}/{n_b}]  voxels: {mask_voxels:,}")

    np.save(seg_dir / "retinal_vessel_projection.npy", projection)
    np.save(seg_dir / "retinal_vessel_probability_projection.npy", prob_projection)

    summary = {
        "method": "Combined Pilch + Attention U-Net",
        "checkpoint": str(ckpt_path or _DEFAULT_CKPT),
        "threshold_base": threshold_base,
        "threshold_in_pilch": threshold_in_pilch,
        "fovea_strict_radius_um": fovea_strict_radius_um,
        "threshold_fovea_below_gcc_base": threshold_fovea_below_gcc_base,
        "threshold_fovea_below_gcc_in_pilch": threshold_fovea_below_gcc_in_pilch,
        "pilch_column_margin": pilch_column_margin,
        "tta": tta,
        "mask_to_retina": mask_to_retina,
        "mask_constraint": "ILM-ELM" if mask_to_retina else "none",
        "gcc_constraint": "stricter threshold below IPL/GCL/RNFL near fovea",
        "fovea_location": {
            "bscan_index": int(fovea_location[0]),
            "a_scan_index": int(fovea_location[1]),
        },
        "mx_um": float(mx_um),
        "mz_um": float(mz_um),
        "n_bscans":    int(n_b),
        "height_px":   int(depth),
        "width_px":    int(width),
        "mask_voxels": int(mask_voxels),
        "pilch_candidate_columns": int(pilch_hits),
    }
    (seg_dir / "retinal_vessel_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"✅ Combined vessel segmentation saved → {seg_dir.name}/\n")
    return summary


# =========================================================================
# Volume-level U-Net only (kept for comparison / fallback)
# =========================================================================

def segment_volume_unet(
    vol: np.ndarray,
    surfaces: dict[str, np.ndarray],
    out_dir: Path,
    *,
    ckpt_path: Path | str | None = None,
    threshold: float = 0.70,
    tta: bool = True,
    mask_to_retina: bool = True,
    force: bool = False,
) -> dict:
    """U-Net only (no Pilch prior). Kept for comparison."""
    import json

    out_dir = Path(out_dir)
    seg_dir = od(out_dir, "Retinal_vessel_segmentation")
    n_b, depth, width = vol.shape

    if not force and _all_masks_exist(seg_dir, n_b):
        prev = _load_summary(seg_dir, n_b)
        if (
            prev.get("method") == "Attention U-Net (trained)"
            and float(prev.get("threshold", -1.0)) == float(threshold)
            and prev.get("mask_constraint") == "ILM-ELM"
        ):
            print("Use previous U-Net retinal vessel segmentation.\n")
            return prev
        print("Previous U-Net retinal vessel masks use older inference settings; recomputing.\n")

    seg_dir.mkdir(parents=True, exist_ok=True)
    model, img_size, device = load_model(ckpt_path)

    print(f"🩸 U-Net vessel segmentation  "
          f"({n_b} B-scans, TTA={'on' if tta else 'off'})")

    projection      = np.zeros((n_b, width), dtype=np.uint8)
    prob_projection = np.zeros((n_b, width), dtype=np.float32)
    mask_voxels = 0

    for z in range(n_b):
        prob = predict_bscan_prob(vol[z].astype(np.float32), model, img_size, device, tta)
        prob_projection[z] = prob.max(axis=0)
        binary = (prob > threshold).astype(np.uint8)
        if mask_to_retina and surfaces:
            binary = apply_retinal_mask(binary, surfaces, z)
        np.save(seg_dir / f"bscan_{z:04d}_retinal_vessel_mask.npy", binary)
        projection[z] = binary.any(axis=0).astype(np.uint8)
        mask_voxels  += int(binary.sum())
        if (z + 1) % 10 == 0 or z == n_b - 1:
            print(f"  [{z+1:3d}/{n_b}]  voxels: {mask_voxels:,}")

    np.save(seg_dir / "retinal_vessel_projection.npy", projection)
    np.save(seg_dir / "retinal_vessel_probability_projection.npy", prob_projection)

    summary = {
        "method": "Attention U-Net (trained)",
        "checkpoint": str(ckpt_path or _DEFAULT_CKPT),
        "threshold": threshold, "tta": tta, "mask_to_retina": mask_to_retina,
        "mask_constraint": "ILM-ELM" if mask_to_retina else "none",
        "n_bscans": int(n_b), "height_px": int(depth), "width_px": int(width),
        "mask_voxels": int(mask_voxels),
    }
    (seg_dir / "retinal_vessel_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"✅ U-Net vessel segmentation saved → {seg_dir.name}/\n")
    return summary


# =========================================================================
# Helpers
# =========================================================================

def _all_masks_exist(seg_dir: Path, n_bscans: int) -> bool:
    return seg_dir.exists() and all(
        (seg_dir / f"bscan_{z:04d}_retinal_vessel_mask.npy").exists()
        for z in range(n_bscans)
    )


def _load_summary(seg_dir: Path, n_bscans: int) -> dict:
    p = seg_dir / "retinal_vessel_summary.json"
    if p.exists():
        import json
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {"method": "previous retinal vessel segmentation",
            "n_bscans": int(n_bscans), "reused": True}
