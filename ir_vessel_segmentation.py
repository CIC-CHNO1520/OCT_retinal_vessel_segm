#!/usr/bin/env python3
"""
IR vessel segmentation via Frangi filter + projection to B-scan lateral map.

Pipeline
--------
1. Load IR localizer from E2E file via eyepy.
2. Apply Frangi filter → 2D vessel probability map → threshold → binary mask.
3. Use eyepy's localizer_transform to map every (bscan_z, ascan_x) to an IR pixel.
4. Produce vessel_lateral_map[Z, X]: True where the IR projects a vessel onto
   that A-scan column — the lateral prior for the subsequent axial ML model.

Outputs (saved to <out_dir>/ir_vessel_segmentation/)
------------------------------------------------------
  ir_vessel_mask.npy        (IR_H, IR_W) uint8 — binary vessel mask in IR space
  vessel_lateral_map.npy    (Z, X) uint8 — vessel presence per (bscan, ascan)
  ir_vessel_overlay.png     QC image: IR + mask overlay + B-scan grid
  vessel_lateral_map.png    QC image: lateral map as a heatmap

Usage
-----
  python ir_vessel_segmentation.py                         # uses defaults below
  python ir_vessel_segmentation.py path/to/volume.e2e     # override E2E path
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import eyepy as ep
from skimage.morphology import remove_small_objects, closing, disk, dilation
import matplotlib.pyplot as plt

# ── CONFIG ──────────────────────────────────────────────────────────────────
E2E_PATH = Path(
    "Dataset/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42.e2e"
)
OUT_DIR = Path(
    "Output/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42"
)

# Local dark-pixel detector parameters
# IR vessels are darker than their local neighbourhood.
# LOCAL_BG_SIZE: neighbourhood radius for local mean/std (IR pixels).
#   ~30 px ≈ 1.2° — wide enough to span vessels but narrow enough to track
#   background brightness variation across the image.
# DARK_SIGMA_THRESH: flag pixels more than this many std below local mean.
#   1.5 catches main vessels; raise to 2.0 for only the darkest vessels.
LOCAL_BG_SIZE     = 30              # uniform filter size for local background (px)
DARK_SIGMA_THRESH = 0.9             # z-score threshold: pixel < local_mean - thresh*std
MIN_VESSEL_AREA   = 80              # remove isolated blobs smaller than this (px²)
CLOSING_RADIUS    = 1               # morphological closing to fill thin gaps
# ────────────────────────────────────────────────────────────────────────────


def load_ir(vol: ep.EyeVolume) -> np.ndarray:
    """Return IR localizer as a (H, W) float32 normalised to [0, 1]."""
    ir = np.asarray(vol.localizer.data).astype(np.float32)
    if ir.ndim == 3:                  # RGB → gray
        ir = ir.mean(axis=-1)
    ir -= ir.min()
    if ir.max() > 0:
        ir /= ir.max()
    return ir


def build_scan_footprint(vol: ep.EyeVolume) -> np.ndarray:
    """
    Return a boolean mask (IR_H, IR_W) marking only the pixels that fall
    inside the OCT scan footprint.  Frangi is then restricted to this area,
    avoiding peripheral vessels that map outside the scan range.
    """
    Z, _Y, X = vol.data.shape
    ir_h = np.asarray(vol.localizer.data).shape[0]
    ir_w = np.asarray(vol.localizer.data).shape[1]
    T = vol.localizer_transform.params

    footprint = np.zeros((ir_h, ir_w), dtype=bool)
    ascan_idx = np.arange(X, dtype=float)
    bscan_idx = np.arange(Z, dtype=float)
    xx, zz = np.meshgrid(ascan_idx, bscan_idx)
    # localizer_transform z-axis is reversed relative to vol.data z-index
    coords = np.stack([xx.ravel(), (Z - 1 - zz).ravel(), np.ones(Z * X)], axis=0)
    ir_coords = T @ coords
    ix = np.round(ir_coords[0]).astype(int)
    iy = np.round(ir_coords[1]).astype(int)
    valid = (ix >= 0) & (ix < ir_w) & (iy >= 0) & (iy < ir_h)
    footprint[iy[valid], ix[valid]] = True

    # Dilate slightly to avoid clipping vessel edges at the boundary
    footprint = dilation(footprint, disk(4))
    return footprint


def segment_vessels_local_dark(
    ir: np.ndarray, footprint: np.ndarray | None = None
) -> np.ndarray:
    """
    Detect vessels as locally-dark pixels in the IR/SLO image.

    Vessels are darker than their neighbourhood.  We compute a local background
    using a large Gaussian blur and flag pixels where the IR is significantly
    below that background.  This is the same visual criterion a human uses and
    avoids Frangi's tendency to fire on non-tubular dark patches.

    Steps:
      1. Locally normalise: z = (ir - local_mean) / (local_std + eps)
      2. Threshold at -DARK_SIGMA_THRESH  (dark relative to neighbourhood)
      3. Restrict to scan footprint
      4. Remove small blobs
    """
    from scipy.ndimage import uniform_filter

    bg_size = LOCAL_BG_SIZE
    local_mean = uniform_filter(ir.astype(float), size=bg_size)
    local_sq   = uniform_filter((ir.astype(float))**2, size=bg_size)
    local_std  = np.sqrt(np.clip(local_sq - local_mean**2, 0, None))

    z_score = (ir.astype(float) - local_mean) / (local_std + 1e-4)

    mask = z_score < -DARK_SIGMA_THRESH

    if footprint is not None:
        mask = mask & footprint

    if CLOSING_RADIUS > 0:
        mask = closing(mask, disk(CLOSING_RADIUS))

    if MIN_VESSEL_AREA > 0:
        # skimage renamed min_size -> max_size in 0.26; on that version the
        # decorator rewrites the argument, so min_size=N and max_size=N select
        # exactly the same blobs (size <= N).  The fallback keeps older skimage
        # working, where only min_size exists.
        try:
            mask = remove_small_objects(mask.astype(bool), max_size=MIN_VESSEL_AREA)
        except TypeError:
            mask = remove_small_objects(mask.astype(bool), min_size=MIN_VESSEL_AREA)

    return mask.astype(bool)


def build_lateral_map(
    vol: ep.EyeVolume, vessel_mask: np.ndarray
) -> np.ndarray:
    """
    Map vessel_mask (IR space) → vessel_lateral_map (Z, X) using
    eyepy's localizer_transform.

    The transform maps (ascan_x, bscan_z) → (ir_x, ir_y).
    """
    Z, _Y, X = vol.data.shape
    ir_h, ir_w = vessel_mask.shape
    T = vol.localizer_transform.params  # (3, 3) affine

    # Build all (x, z) coordinate pairs at once
    ascan_idx = np.arange(X, dtype=float)
    bscan_idx = np.arange(Z, dtype=float)
    xx, zz = np.meshgrid(ascan_idx, bscan_idx)   # both (Z, X)

    coords = np.stack(
        [xx.ravel(), (Z - 1 - zz).ravel(), np.ones(Z * X)], axis=0
    )                                              # (3, Z*X)

    ir_coords = T @ coords                         # (3, Z*X)
    ix = np.round(ir_coords[0]).astype(int).reshape(Z, X)
    iy = np.round(ir_coords[1]).astype(int).reshape(Z, X)

    # Clamp to image bounds
    ix = np.clip(ix, 0, ir_w - 1)
    iy = np.clip(iy, 0, ir_h - 1)

    lateral_map = vessel_mask[iy, ix]              # (Z, X) bool
    return lateral_map


def save_qc_images(
    ir: np.ndarray,
    vessel_mask: np.ndarray,
    lateral_map: np.ndarray,
    vol: ep.EyeVolume,
    out_dir: Path,
) -> None:
    Z, _Y, X = vol.data.shape
    T = vol.localizer_transform.params

    # ── Figure 1: IR + mask overlay + B-scan lines ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.imshow(ir, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*ir.shape, 4))
    overlay[vessel_mask, 0] = 1.0   # red channel
    overlay[vessel_mask, 3] = 0.5   # alpha
    ax.imshow(overlay)

    # Draw B-scan lines (one every 4 to avoid clutter)
    for z in range(0, Z, max(1, Z // 12)):
        zt = Z - 1 - z
        pts = T @ np.array([[0, X - 1], [zt, zt], [1, 1]], dtype=float)
        ax.plot(pts[0], pts[1], color="cyan", linewidth=0.7, alpha=0.7)

    ax.set_title("IR + vessel mask (local dark) + B-scan lines")
    ax.axis("off")

    # ── Figure 2: lateral map ────────────────────────────────────────────────
    ax2 = axes[1]
    im = ax2.imshow(lateral_map.astype(float), cmap="hot", aspect="auto",
                    vmin=0, vmax=1)
    ax2.set_title("Vessel lateral map (Z × X)")
    ax2.set_xlabel("A-scan index (x)")
    ax2.set_ylabel("B-scan index (z)")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="vessel present")

    plt.tight_layout()
    fig.savefig(out_dir / "ir_vessel_overlay.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── Figure 3: lateral map full-page ─────────────────────────────────────
    fig2, ax3 = plt.subplots(figsize=(10, 4))
    ax3.imshow(lateral_map.astype(float), cmap="hot", aspect="auto",
               vmin=0, vmax=1, interpolation="nearest")
    ax3.set_title("Vessel lateral map (Z × X)")
    ax3.set_xlabel("A-scan index (x)")
    ax3.set_ylabel("B-scan index (z)")
    fig2.tight_layout()
    fig2.savefig(out_dir / "vessel_lateral_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)


def run(e2e_path: Path, out_dir: Path) -> None:
    seg_dir = out_dir / "ir_vessel_segmentation"
    seg_dir.mkdir(parents=True, exist_ok=True)

    print("Loading E2E:", e2e_path)
    vol = ep.import_heyex_e2e(str(e2e_path))
    Z, Y, X = vol.data.shape
    print(f"  Volume: Z={Z} B-scans, Y={Y} px axial, X={X} A-scans")

    ir = load_ir(vol)
    print(f"  IR localizer: {ir.shape}, range [{ir.min():.3f}, {ir.max():.3f}]")

    print("Building scan footprint …")
    footprint = build_scan_footprint(vol)
    print(f"  Footprint covers {footprint.sum()} / {footprint.size} IR pixels "
          f"({100*footprint.sum()/footprint.size:.1f}%)")

    print("Running local dark-pixel detector (within scan footprint only) …")
    vessel_mask = segment_vessels_local_dark(ir, footprint)
    vessel_px = vessel_mask.sum()
    total_px = vessel_mask.size
    print(f"  Vessel pixels: {vessel_px} / {total_px} ({100*vessel_px/total_px:.1f}%)")

    print("Building lateral map …")
    lateral_map = build_lateral_map(vol, vessel_mask)
    flagged = lateral_map.sum()
    print(f"  Flagged A-scan positions: {flagged} / {Z*X} ({100*flagged/(Z*X):.1f}%)")

    # Save arrays
    np.save(seg_dir / "ir_vessel_mask.npy",     vessel_mask.astype(np.uint8))
    np.save(seg_dir / "vessel_lateral_map.npy", lateral_map.astype(np.uint8))
    print(f"  Saved ir_vessel_mask.npy and vessel_lateral_map.npy → {seg_dir}")

    print("Saving QC images …")
    save_qc_images(ir, vessel_mask, lateral_map, vol, seg_dir)
    print(f"  Saved ir_vessel_overlay.png and vessel_lateral_map.png → {seg_dir}")

    print("Done.")


if __name__ == "__main__":
    e2e = Path(sys.argv[1]) if len(sys.argv) > 1 else E2E_PATH
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_DIR
    run(e2e, out)
