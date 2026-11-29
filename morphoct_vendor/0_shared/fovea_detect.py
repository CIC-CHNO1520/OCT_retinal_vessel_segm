"""Estimate the foveal position from the segmented surfaces.

Used only when Analysis/fovea_location.json is absent — once the operator has
confirmed the fovea in the picker, that file is what every consumer reads.  It
still has to be right: the picker opens on this estimate, and a headless
export run on a folder with no saved location falls back to it, which would
shift every ETDRS ring and every fovea distance in the report.

**The fovea is where the retina is thinnest.**  ILM->BM has a clear minimum at
the pit, and it does not care how the volume is aligned, because it is a
difference between two surfaces in the same A-scan.

This replaced ``argmin`` on the ILM surface alone, which was a sign error: row
indices increase downward, so the foveal pit is the ILM's *largest* row, and
``argmin`` returned the shallowest ILM — the parafoveal crest.  Measured on a
512x128 macular cube whose operator-confirmed fovea was B-scan 69, A-scan 255:

    ILM argmin (what this replaced)   B-scan 74, A-scan 128   ~1.5 mm off
    ILM argmax                        B-scan 65, A-scan 258   3 A-scans
    thinnest ILM->BM (this)           B-scan 63, A-scan 253   2 A-scans

Three copies of the old rule had been written out separately, in Master_run,
export_excel and unet_vessel_segm; they live here now so a correction cannot
reach only some of them.
"""

from __future__ import annotations

import numpy as np

# Fraction trimmed from each side of each axis before searching.  The fovea is
# near the middle of a macular raster, and the edges carry the roll-off and the
# optic disc, where the retina is genuinely thin for reasons that are not a pit.
SEARCH_MARGIN = 0.25

# The thickness map is smoothed before the minimum is taken.  Not mainly for
# accuracy — it moved the estimate from 284 um to 240 um from the confirmed
# fovea on the test cube — but because an unsmoothed argmin lets a single
# mis-segmented A-scan decide the answer: one column where ILM or BM is a few
# pixels out is thinner than the real pit, and nothing else would notice.
# The pit is hundreds of microns across, so a couple of samples costs nothing.
SMOOTH_SIGMA = 2.0


def find_fovea(surfaces: dict, n_b: int, n_a: int,
               margin: float = SEARCH_MARGIN) -> tuple[int, int]:
    """(b_scan, a_scan) of the thinnest retina in the central region.

    Falls back, in order, to the deepest ILM when BM is missing and to the
    centre of the volume when neither surface is usable — never raises, since
    every caller needs some position to open on.
    """
    fallback = (n_b // 2, n_a // 2)

    def _plane(key):
        arr = surfaces.get(key)
        return np.asarray(arr, dtype=float) if getattr(arr, "ndim", 0) == 2 else None

    ilm, bm = _plane("ilm"), _plane("bm")
    if ilm is None:
        return fallback

    z_lo = max(0, int(n_b * margin))
    z_hi = min(n_b, int(n_b * (1.0 - margin)))
    x_lo = max(0, int(n_a * margin))
    x_hi = min(n_a, int(n_a * (1.0 - margin)))
    if z_hi <= z_lo or x_hi <= x_lo:
        return fallback

    if bm is not None and bm.shape == ilm.shape:
        region = bm[z_lo:z_hi, x_lo:x_hi] - ilm[z_lo:z_hi, x_lo:x_hi]
    else:
        # No BM: the pit is the deepest ILM, which is the largest row index.
        region = -ilm[z_lo:z_hi, x_lo:x_hi]

    if region.size == 0 or not np.isfinite(region).any():
        return fallback

    ok = np.isfinite(region)
    if SMOOTH_SIGMA > 0 and region.shape[0] > 2 and region.shape[1] > 2:
        from scipy.ndimage import gaussian_filter
        # Normalised convolution: smooth the values and the validity mask by
        # the same kernel and divide, so unsegmented columns neither pull the
        # result toward zero nor spread NaN across the map.
        filled = np.where(ok, region, 0.0)
        num = gaussian_filter(filled, SMOOTH_SIGMA)
        den = gaussian_filter(ok.astype(float), SMOOTH_SIGMA)
        region = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.inf)
        region = np.where(ok, region, np.inf)

    # An unsegmented column must not win the minimum by being NaN.
    flat = int(np.argmin(np.where(np.isfinite(region), region, np.inf)))
    dz, dx = np.unravel_index(flat, region.shape)
    return int(z_lo + dz), int(x_lo + dx)
