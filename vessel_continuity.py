"""Continuity prior for vessel probability maps.

Vessels are continuous: a pixel lying on a line whose two sides both carry
vessel signal is likely vessel itself, even where its own response is weak
(central reflex, a crossing, a faint segment). Used by the IR labelling GUI
(ir_vessel_label_gui) and by MorphOCT3D's IR vessel threshold step
(ir_vessel_segmentation_dl.reapply_ir_threshold and the threshold GUI).

Tuned 2026-11-28 on the Sato/darkness probability of BAXmar and
ABOUBAKARIMOINA: gain 3 started drawing lines through texture.
"""
from __future__ import annotations

import numpy as np

# Continuity prior for the IR vessel probability. Vessels are continuous, so a
# pixel lying on a line whose two sides both carry vessel signal is likely
# vessel itself, even where its own response is weak (central reflex, a
# crossing, a faint segment). Support is measured along CONTINUITY_ANGLES
# directions over CONTINUITY_LENGTH px on each side; requiring *both* sides
# bridges gaps without growing isolated specks. Values below
# CONTINUITY_FLOOR (background texture) give no support. Tuned 2026-11-28 on
# BAXmar + ABOUBAKARIMOINA: gain 3 started drawing lines through texture.
CONTINUITY_GAIN = 2.0
CONTINUITY_FLOOR = 0.08
CONTINUITY_LENGTH = 16
CONTINUITY_ANGLES = 16
CONTINUITY_ITERATIONS = 3

# Preset for U-Net probability maps (MorphOCT3D's IR vessel model): these are
# saturated (~1) on vessels *and* on choroidal blobs, and the default preset
# linked the blobs into a web (mask x4-6 on three control eyes, 2026-11-29).
# Gain 1 / floor 0.5 / one pass only bridges short gaps between strong pixels,
# and even so it is opt-in in the threshold GUI.
DL_PRESET = {"gain": 1.0, "floor": 0.5, "iterations": 1}


def _shifted(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """arr sampled at (y + dy, x + dx), zero outside the image."""
    out = np.zeros_like(arr)
    h, w = arr.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = arr[ys, xs]
    return out


def continuity_support(
    prob: np.ndarray,
    length: int = CONTINUITY_LENGTH,
    n_angles: int = CONTINUITY_ANGLES,
) -> np.ndarray:
    """Per-pixel evidence that a vessel runs *through* it, on its centreline.

    For each direction, the Gaussian-weighted mean probability along a ray of
    `length` px is computed on both sides of the pixel (the pixel itself
    excluded); the weaker side is kept, so only pixels flanked by vessel on both
    sides score, and the best direction wins. The result is then thinned by
    non-maximum suppression across that direction: without it, the flanks of
    large vessels and the wedges at branchings got the same support as the
    centre and the vessels just grew wider instead of being bridged.
    """
    prob = prob.astype(np.float32)
    steps = np.arange(1, int(length) + 1)
    weights = np.exp(-0.5 * (steps / (0.6 * length)) ** 2)
    weights = (weights / weights.sum()).astype(np.float32)
    thetas = np.linspace(0.0, np.pi, int(n_angles), endpoint=False)
    best = np.zeros_like(prob)
    best_dir = np.zeros(prob.shape, dtype=np.int16)
    for i, theta in enumerate(thetas):
        dy_unit, dx_unit = np.sin(theta), np.cos(theta)
        fwd = np.zeros_like(prob)
        bwd = np.zeros_like(prob)
        for step, weight in zip(steps, weights):
            dy, dx = int(round(step * dy_unit)), int(round(step * dx_unit))
            fwd += weight * _shifted(prob, dy, dx)
            bwd += weight * _shifted(prob, -dy, -dx)
        both = np.minimum(fwd, bwd)
        better = both > best
        best[better] = both[better]
        best_dir[better] = i

    keep = np.zeros(prob.shape, dtype=bool)
    for i, theta in enumerate(thetas):
        sel = best_dir == i
        if not sel.any():
            continue
        perp_y, perp_x = np.cos(theta), -np.sin(theta)
        ridge = np.ones(prob.shape, dtype=bool)
        for dist in (1, 2):
            dy, dx = int(round(dist * perp_y)), int(round(dist * perp_x))
            ridge &= (best >= _shifted(best, dy, dx)) & (best >= _shifted(best, -dy, -dx))
        keep |= sel & ridge
    return best * keep


def continuity_boost(
    prob: np.ndarray,
    gain: float = CONTINUITY_GAIN,
    floor: float = CONTINUITY_FLOOR,
    iterations: int = CONTINUITY_ITERATIONS,
) -> np.ndarray:
    """Raise vessel probability where adjacent pixels along a line agree.

    Never lowers a pixel: p' = max(p, gain * support), the support being
    computed on the probability above `floor` and widened by one pixel so a
    bridge is 3 px wide rather than a 1 px thread. Iterating lets the boost
    close gaps longer than one ray.
    """
    from scipy.ndimage import grey_dilation

    out = np.clip(prob.astype(np.float32), 0.0, 1.0)
    for _ in range(max(0, int(iterations))):
        above = np.clip((out - float(floor)) / max(1e-6, 1.0 - float(floor)), 0.0, 1.0)
        support = grey_dilation(continuity_support(above), size=(3, 3))
        out = np.maximum(out, np.clip(float(gain) * support, 0.0, 1.0))
    return out.astype(np.float32)
