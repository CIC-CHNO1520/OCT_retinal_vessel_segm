"""
IR vessel thresholding and artery/vein labeling GUI.

This first-stage tool loads the E2E infrared localizer, creates an automatic
dark-vessel mask, and lets the user classify vessel segments by left-clicking
artery/vein/unknown points on the IR image. Right-clicking a seed removes it.

Saved labels:
  0 = background
  1 = artery
  2 = vein
  3 = unknown vessel
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageEnhance, ImageTk
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, label as ndi_label, uniform_filter
from skimage.draw import polygon as sk_polygon
from skimage.filters import apply_hysteresis_threshold, sato
from skimage.morphology import closing, dilation, disk, remove_small_objects, skeletonize

from vessel_graph_av import classify_av_graph
from annotation_paths import ir_output_paths, prepare_volume_outputs


BASE_DIR = Path(__file__).resolve().parent
# Vessel half-widths to look for, in pixels. Covers the thinnest visible
# capillaries up to the major arcades on a 768px localizer.
VESSEL_SIGMAS = np.arange(1, 7)

# Below this vessel probability there is nothing tubular under the cursor, and a
# seed click there must not conjure a vessel out of texture.
MIN_LOCAL_VESSELNESS = 0.02

# Starting position of the `Threshold` / `Min size` sliders. A reopened scan
# overrides these with whatever it was saved at.
DEFAULT_THRESHOLD = 0.15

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
DEFAULT_MIN_SIZE = 60

# Opacity of the labels drawn over the magnified IR in the `P` zoom inset. The
# same 0.45 the saved overlay uses: enough to read the class off, light enough
# that the vessel you are aiming at is still visible underneath it.
ZOOM_LABEL_ALPHA = 0.45

CANVAS_W = 980
CANVAS_H = 760
LABEL_COLORS = {
    1: (230, 40, 40),    # artery
    2: (40, 90, 240),    # vein
    # White, not grey: every surface this is drawn on -- the IR localizer, a
    # B-scan -- is itself greyscale, so a grey vessel blended over it at ~0.5
    # alpha is very nearly invisible. White is the one neutral that separates
    # from the background without claiming to be artery or vein.
    3: (255, 255, 255),  # unknown vessel
}
LABEL_NAMES = {
    0: "background",
    1: "artery",
    2: "vein",
    3: "unknown",
}
# "It is a vessel, but no class has been asserted" -- what the graph emits for
# anything it could not reach from a seed, and what an honest classifier returns
# rather than guessing.
UNKNOWN_LABEL = 3


def load_ir_from_e2e(e2e_path: str | os.PathLike[str]) -> np.ndarray:
    import eyepy as ep

    vol = ep.import_heyex_e2e(str(e2e_path))
    ir = np.asarray(vol.localizer.data).astype(np.float32)
    if ir.ndim == 3:
        ir = ir.mean(axis=-1)
    ir -= float(ir.min())
    denom = float(ir.max())
    if denom > 0:
        ir /= denom
    return ir.astype(np.float32)


def detect_local_dark_vessels(
    ir: np.ndarray,
    bg_size: int = 30,
    dark_sigma: float = 0.9,
    min_area: int = 80,
    closing_radius: int = 1,
) -> np.ndarray:
    bg_size = max(3, int(bg_size))
    local_mean = uniform_filter(ir.astype(float), size=bg_size)
    local_sq = uniform_filter((ir.astype(float)) ** 2, size=bg_size)
    local_std = np.sqrt(np.clip(local_sq - local_mean**2, 0, None))
    z_score = (ir.astype(float) - local_mean) / (local_std + 1e-4)
    mask = z_score < -float(dark_sigma)
    if closing_radius > 0:
        mask = closing(mask, disk(int(closing_radius)))
    if min_area > 0:
        try:
            mask = remove_small_objects(mask.astype(bool), max_size=int(min_area))
        except TypeError:
            mask = remove_small_objects(mask.astype(bool), min_size=int(min_area))
    return mask.astype(bool)


def dark_vessel_probability(ir: np.ndarray, bg_size: int = 30, continuity: bool = True) -> np.ndarray:
    """Vessel probability: tubular *and* darker than the local background.

    This was previously a plain local-darkness z-score. With no shape prior it
    fired on every dark speck of choroidal and nerve-fibre texture: on a real
    768x768 localizer it marked ~20% of the image as vessel at the threshold the
    A/V step uses, and once `_bridge_hollow_vessels` filled the gaps between
    those specks the mask reached 52% of the image. Everything downstream was
    then working on noise.

    A Sato tubularity filter responds to ridges and suppresses blobs, which is
    what actually distinguishes a vessel from mottled texture. Multiplying by a
    local-darkness gate discards *bright* ridges (the foveal reflex, the disc
    rim), leaving structures that are both tubular and dark.
    """
    src = ir.astype(np.float32)

    vesselness = sato(src, sigmas=VESSEL_SIGMAS, black_ridges=True)
    peak = float(vesselness.max())
    if peak > 0:
        vesselness = vesselness / peak

    # Local darkness, in units of the local standard deviation. Zero wherever the
    # pixel is brighter than its surroundings, so bright ridges score nothing.
    window = max(3, int(bg_size)) * 2 + 1
    local_mean = uniform_filter(src.astype(float), size=window)
    local_sq = uniform_filter(src.astype(float) ** 2, size=window)
    local_std = np.sqrt(np.clip(local_sq - local_mean**2, 0, None))
    darkness = np.clip((local_mean - src) / (local_std + 1e-4), 0.0, 3.0) / 3.0

    prob = vesselness * darkness
    hi = float(np.percentile(prob, 99.9))
    if hi > 0:
        prob = prob / hi
    prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
    if continuity:
        prob = continuity_boost(prob)
    return prob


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


def threshold_map(
    shape: tuple[int, int],
    general: float,
    roi_mask: np.ndarray | None = None,
    roi_thresholds: dict | None = None,
) -> np.ndarray | float:
    """Per-pixel threshold: `general` everywhere except inside local-threshold ROIs.

    `roi_mask` holds ROI ids (0 = none), `roi_thresholds` maps id -> threshold.
    Returns the scalar when there is no ROI, so the common case stays cheap.
    """
    if roi_mask is None or not roi_thresholds or not np.any(roi_mask):
        return float(general)
    thr = np.full(shape, float(general), dtype=np.float32)
    for roi, value in roi_thresholds.items():
        thr[roi_mask == int(roi)] = float(value)
    return thr


def filter_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return mask.astype(bool)
    labeled, _ = ndi_label(mask.astype(bool))
    counts = np.bincount(labeled.ravel())
    keep = counts >= int(min_size)
    if keep.size:
        keep[0] = False
    return keep[labeled].astype(bool)


def save_ir_label_outputs(
    e2e_path: str | os.PathLike[str],
    ir: np.ndarray,
    label_mask: np.ndarray,
    params: dict,
    disc_mask: np.ndarray | None = None,
    seed_mask: np.ndarray | None = None,
    roi_mask: np.ndarray | None = None,
) -> dict[str, Path]:
    prepare_volume_outputs(e2e_path, migrate_bscans=False)
    paths = ir_output_paths(e2e_path)
    label = np.clip(label_mask, 0, 3).astype(np.uint8)
    vessel = (label > 0).astype(np.uint8) * 255
    Image.fromarray(label, "L").save(paths["label_mask"])
    Image.fromarray(vessel, "L").save(paths["vessel_mask"])

    # The seeds, kept so that reopening the scan can restore what you *marked*
    # rather than trying to reconstruct it from what the classifier concluded.
    # The label mask cannot stand in for this: by the time it is written, a seed
    # and the whole tree it propagated through look identical, so loading it back
    # as seeds makes every vessel pixel authoritative and leaves `A/V apply`
    # nothing to do.
    if seed_mask is not None and seed_mask.any():
        Image.fromarray(np.clip(seed_mask, 0, 3).astype(np.uint8), "L").save(paths["seed_mask"])
    else:
        paths.pop("seed_mask")

    # The optic disc outline is its own file rather than a label value: it says
    # "no vessel call is made here", which is a different statement from any of
    # background/artery/vein/unknown, and downstream code reading the label mask
    # should not have to learn a fifth class to ignore it.
    if disc_mask is not None and disc_mask.any():
        Image.fromarray(disc_mask.astype(np.uint8) * 255, "L").save(paths["disc_mask"])
    else:
        paths.pop("disc_mask")

    # Local-threshold ROIs: pixel value = ROI id, thresholds in params
    # ("local_thresholds"). Removed when none are left so a stale file cannot
    # come back on reopen.
    if roi_mask is not None and roi_mask.any():
        Image.fromarray(np.clip(roi_mask, 0, 255).astype(np.uint8), "L").save(paths["roi_mask"])
    else:
        if paths["roi_mask"].exists():
            paths["roi_mask"].unlink()
        paths.pop("roi_mask")

    ir_rgb = Image.fromarray((np.clip(ir, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
    overlay = _make_overlay_image(ir_rgb, label)
    overlay.save(paths["overlay"])
    payload = {
        "source_e2e": os.path.abspath(e2e_path),
        "labels": {str(k): v for k, v in LABEL_NAMES.items()},
        "image_size": {"width": int(label.shape[1]), "height": int(label.shape[0])},
        "params": params,
        "files": {k: str(v) for k, v in paths.items()},
    }
    with open(paths["metadata"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return paths


def _make_overlay_image(ir_rgb: Image.Image, label_mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    label = np.asarray(label_mask, dtype=np.uint8)
    color_arr = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    for value, color in LABEL_COLORS.items():
        color_arr[label == value] = color
    color = Image.fromarray(color_arr, "RGB")
    vessel = Image.fromarray((label > 0).astype(np.uint8) * 255, "L")
    blended = Image.blend(ir_rgb, color, alpha)
    return Image.composite(blended, ir_rgb, vessel)


class IRVesselLabelGUI:
    def __init__(self, root: tk.Tk, e2e_path: str):
        self.root = root
        self.e2e_path = e2e_path
        prepare_volume_outputs(e2e_path, migrate_bscans=False)
        self.root.title("IR Vessel Threshold and Artery/Vein Labeling")

        self.ir = load_ir_from_e2e(e2e_path)
        self.label_mask = np.zeros(self.ir.shape, dtype=np.uint8)
        self.vessel_mask = np.zeros(self.ir.shape, dtype=bool)
        self.auto_mask = np.zeros(self.ir.shape, dtype=bool)
        self._junction_mask = np.zeros(self.ir.shape, dtype=bool)

        self.bg_size = tk.IntVar(value=30)
        self.dark_sigma = tk.DoubleVar(value=0.9)
        self.min_area = tk.IntVar(value=80)
        self.close_radius = tk.IntVar(value=1)
        self.brush_radius = tk.IntVar(value=5)
        self.paint_label = tk.IntVar(value=1)
        self.brush_tool = tk.StringVar(value="label")
        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)

        self.zoom = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        self._painting = False
        self._last_img_xy: tuple[int, int] | None = None
        self._done = False

        self._load_existing_labels()
        self._build_ui()
        self._run_threshold(reset=False)
        self._fit_to_canvas()
        self._redraw()

    def _load_existing_labels(self):
        path = ir_output_paths(self.e2e_path)["label_mask"]
        if path.exists():
            loaded = Image.open(path).convert("L")
            if loaded.size != (self.ir.shape[1], self.ir.shape[0]):
                loaded = loaded.resize((self.ir.shape[1], self.ir.shape[0]), Image.NEAREST)
            self.label_mask = np.clip(np.asarray(loaded, dtype=np.uint8), 0, 3)
            self.vessel_mask = self.label_mask > 0
            self._rebuild_junction_mask()

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        toolbar = tk.Frame(self.root, bd=1, relief=tk.RAISED)
        toolbar.grid(row=0, column=0, sticky="ew", padx=2, pady=2)

        ttk.Button(toolbar, text="Update threshold", command=lambda: self._run_threshold(reset=False)).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Reset from threshold", command=lambda: self._run_threshold(reset=True)).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Clear labels", command=self._clear_labels).pack(side=tk.LEFT, padx=2)
        ttk.Separator(toolbar, orient="vertical").pack(side=tk.LEFT, fill="y", padx=4)

        for text, var, frm, to, res, length in (
            ("Dark sigma", self.dark_sigma, 0.2, 3.0, 0.1, 120),
            ("BG", self.bg_size, 5, 90, 1, 90),
            ("Min area", self.min_area, 0, 500, 5, 100),
            ("Close", self.close_radius, 0, 5, 1, 80),
            ("Brush", self.brush_radius, 1, 40, 1, 90),
        ):
            tk.Label(toolbar, text=text).pack(side=tk.LEFT, padx=(4, 1))
            tk.Scale(toolbar, variable=var, from_=frm, to=to, resolution=res, orient=tk.HORIZONTAL, length=length).pack(side=tk.LEFT)

        row2 = tk.Frame(self.root, bd=1, relief=tk.FLAT)
        row2.grid(row=2, column=0, sticky="ew", padx=2)

        tk.Label(row2, text="Tool:").pack(side=tk.LEFT, padx=(4, 2))
        tk.Radiobutton(row2, text="Label existing", variable=self.brush_tool, value="label",
                       indicatoron=False).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(row2, text="Add vessel", variable=self.brush_tool, value="add",
                       indicatoron=False).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(row2, text="Erase vessel", variable=self.brush_tool, value="erase",
                       indicatoron=False).pack(side=tk.LEFT, padx=2)
        ttk.Separator(row2, orient="vertical").pack(side=tk.LEFT, fill="y", padx=6)

        tk.Label(row2, text="Paint:").pack(side=tk.LEFT, padx=(4, 2))
        tk.Radiobutton(row2, text="Artery (A)", variable=self.paint_label, value=1, indicatoron=False,
                       bg="#ffd6d6", selectcolor="#ff9f9f").pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(row2, text="Vein (V)", variable=self.paint_label, value=2, indicatoron=False,
                       bg="#dbe8ff", selectcolor="#9fc1ff").pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(row2, text="Unknown (U)", variable=self.paint_label, value=3, indicatoron=False,
                       bg="#e2e2e2", selectcolor="#bdbdbd").pack(side=tk.LEFT, padx=2)

        tk.Label(row2, text="IR Bright").pack(side=tk.LEFT, padx=(8, 1))
        tk.Scale(row2, variable=self.brightness, from_=0.3, to=3.0, resolution=0.1, orient=tk.HORIZONTAL,
                 length=110, command=lambda _: self._redraw()).pack(side=tk.LEFT)
        tk.Label(row2, text="IR Contrast").pack(side=tk.LEFT, padx=(8, 1))
        tk.Scale(row2, variable=self.contrast, from_=0.3, to=3.0, resolution=0.1, orient=tk.HORIZONTAL,
                 length=110, command=lambda _: self._redraw()).pack(side=tk.LEFT)

        ttk.Button(row2, text="Save and continue", command=self._save_and_continue).pack(side=tk.RIGHT, padx=6)
        ttk.Button(row2, text="Skip IR labeling", command=self._skip).pack(side=tk.RIGHT, padx=2)

        frame = tk.Frame(self.root, bg="#111")
        frame.grid(row=1, column=0, sticky="nsew")
        frame.rowconfigure(0, weight=1)
        self.canvases: dict[str, tk.Canvas] = {}
        self.panel_titles = {
            "ir": "1. IR localizer",
            "auto": "2. Threshold vessel mask",
            "label": "3. Corrected + artery/vein labels",
        }
        for col, key in enumerate(("ir", "auto", "label")):
            frame.columnconfigure(col, weight=1)
            panel = tk.Frame(frame, bg="#111")
            panel.grid(row=0, column=col, sticky="nsew", padx=3, pady=3)
            panel.rowconfigure(1, weight=1)
            panel.columnconfigure(0, weight=1)
            tk.Label(panel, text=self.panel_titles[key], bg="#222", fg="#ddd",
                     font=("Arial", 10, "bold")).grid(row=0, column=0, sticky="ew")
            canvas = tk.Canvas(panel, width=CANVAS_W // 3, height=CANVAS_H, bg="#111", cursor="crosshair")
            canvas.grid(row=1, column=0, sticky="nsew")
            canvas.bind("<Configure>", self._on_configure)
            canvas.bind("<ButtonPress-1>", self._on_paint_start)
            canvas.bind("<B1-Motion>", self._on_paint_drag)
            canvas.bind("<ButtonRelease-1>", self._on_paint_end)
            canvas.bind("<MouseWheel>", self._on_scroll)
            canvas.bind("<Button-4>", self._on_scroll)
            canvas.bind("<Button-5>", self._on_scroll)
            canvas.bind("<ButtonPress-2>", self._on_pan_start)
            canvas.bind("<B2-Motion>", self._on_pan)
            self.canvases[key] = canvas

        self.info_var = tk.StringVar(
            value="Threshold vessels, correct the mask, then label artery/vein/unknown. Shift+drag deliberately relabels crossings."
        )
        tk.Label(self.root, textvariable=self.info_var, bd=1, relief=tk.SUNKEN, anchor="w").grid(row=3, column=0, sticky="ew")

        self.root.bind("<a>", lambda _: self.paint_label.set(1))
        self.root.bind("<A>", lambda _: self.paint_label.set(1))
        self.root.bind("<v>", lambda _: self.paint_label.set(2))
        self.root.bind("<V>", lambda _: self.paint_label.set(2))
        self.root.bind("<u>", lambda _: self.paint_label.set(3))
        self.root.bind("<U>", lambda _: self.paint_label.set(3))
        self.root.bind("<e>", lambda _: self.brush_tool.set("erase"))
        self.root.bind("<E>", lambda _: self.brush_tool.set("erase"))
        self.root.bind("<l>", lambda _: self.brush_tool.set("label"))
        self.root.bind("<L>", lambda _: self.brush_tool.set("label"))
        self.root.bind("<plus>", lambda _: self.brush_tool.set("add"))
        self.root.bind("<minus>", lambda _: self.brush_tool.set("erase"))
        self.root.protocol("WM_DELETE_WINDOW", self._skip)

    def run(self) -> bool:
        self.root.mainloop()
        return self._done

    def _run_threshold(self, reset: bool):
        self.auto_mask = detect_local_dark_vessels(
            self.ir,
            bg_size=self.bg_size.get(),
            dark_sigma=self.dark_sigma.get(),
            min_area=self.min_area.get(),
            closing_radius=self.close_radius.get(),
        )
        if reset or not self.vessel_mask.any():
            self.vessel_mask[:, :] = self.auto_mask
            self.label_mask[:, :] = 0
            self.label_mask[self.vessel_mask] = 3
            self.label_mask[~self.vessel_mask] = 0
            self._rebuild_junction_mask()
            msg = "Corrected mask reset from threshold."
        else:
            msg = "Auto threshold updated; corrected labels were preserved."
        self.info_var.set(f"{msg} Auto mask: {int(self.auto_mask.sum())} vessel pixels.")
        self._redraw()

    def _clear_labels(self):
        if messagebox.askyesno("Clear labels", "Clear all IR vessel labels?"):
            self.label_mask[:, :] = 0
            self.vessel_mask[:, :] = False
            self._rebuild_junction_mask()
            self._redraw()

    def _display_base(self) -> Image.Image:
        img = Image.fromarray((np.clip(self.ir, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
        img = ImageEnhance.Brightness(img).enhance(self.brightness.get())
        img = ImageEnhance.Contrast(img).enhance(self.contrast.get())
        return img

    def _panel_image(self, key: str) -> Image.Image:
        img = self._display_base()
        if key == "auto":
            auto_label = np.zeros_like(self.label_mask)
            auto_label[self.auto_mask] = 3
            return _make_overlay_image(img, auto_label, alpha=0.52)
        if key == "label":
            shown = self.label_mask.copy()
            shown[(self.vessel_mask) & (shown == 0)] = 3
            return _make_overlay_image(img, shown, alpha=0.56)
        return img

    def _canvas_size(self) -> tuple[int, int]:
        canvas = next(iter(self.canvases.values()))
        return max(1, canvas.winfo_width() or CANVAS_W // 3), max(1, canvas.winfo_height() or CANVAS_H)

    def _fit_to_canvas(self):
        h, w = self.ir.shape
        cw, ch = self._canvas_size()
        self.zoom = min(cw / w, ch / h)
        self.offset_x = int((cw - w * self.zoom) / 2)
        self.offset_y = int((ch - h * self.zoom) / 2)

    def _redraw(self):
        h, w = self.ir.shape
        self._photos = {}
        for key, canvas in self.canvases.items():
            disp = self._panel_image(key).resize((max(1, int(w * self.zoom)), max(1, int(h * self.zoom))), Image.LANCZOS)
            photo = ImageTk.PhotoImage(disp)
            self._photos[key] = photo
            canvas.delete("all")
            canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=photo)

    def _on_configure(self, _event):
        self._fit_to_canvas()
        self._redraw()

    def _canvas_to_img(self, x: float, y: float) -> tuple[int, int] | None:
        ix = int(round((x - self.offset_x) / self.zoom))
        iy = int(round((y - self.offset_y) / self.zoom))
        h, w = self.ir.shape
        if 0 <= ix < w and 0 <= iy < h:
            return ix, iy
        return None

    def _paint_at(self, ix: int, iy: int):
        r = max(1, int(self.brush_radius.get()))
        h, w = self.label_mask.shape
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        brush = (xx - ix) ** 2 + (yy - iy) ** 2 <= r * r
        tool = self.brush_tool.get()
        label = np.uint8(self.paint_label.get())
        if tool == "erase":
            self.vessel_mask[y0:y1, x0:x1][brush] = False
            self.label_mask[y0:y1, x0:x1][brush] = 0
            self._rebuild_junction_mask()
            return
        if tool == "add":
            self.vessel_mask[y0:y1, x0:x1][brush] = True
            self.label_mask[y0:y1, x0:x1][brush] = label
            self._rebuild_junction_mask()
            return

        # Label-only brush: relabel existing vessel-mask pixels only. Junctions
        # are skipped unless Shift is held, so ordinary brushing along a vessel
        # does not automatically relabel crossing pixels.
        candidates = brush & self.vessel_mask[y0:y1, x0:x1]
        if not getattr(self, "_force_crossing_label", False):
            candidates &= ~self._junction_mask[y0:y1, x0:x1]
        self.label_mask[y0:y1, x0:x1][candidates] = label

    def _rebuild_junction_mask(self):
        if not self.vessel_mask.any():
            self._junction_mask = np.zeros_like(self.vessel_mask, dtype=bool)
            return
        skel = skeletonize(self.vessel_mask.astype(bool))
        padded = np.pad(skel.astype(np.uint8), 1, mode="constant")
        neigh = np.zeros_like(skel, dtype=np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neigh += padded[1 + dy:1 + dy + skel.shape[0], 1 + dx:1 + dx + skel.shape[1]]
        junction = skel & (neigh >= 3)
        radius = int(self.brush_radius.get()) if hasattr(self, "brush_radius") else 5
        self._junction_mask = dilation(junction, disk(max(2, radius // 2)))

    def _paint_line(self, a: tuple[int, int], b: tuple[int, int]):
        x0, y0 = a
        x1, y1 = b
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for t in np.linspace(0, 1, steps + 1):
            self._paint_at(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)))

    def _on_paint_start(self, event):
        pos = self._canvas_to_img(event.x, event.y)
        if pos is None:
            return
        self._painting = True
        self._force_crossing_label = bool(getattr(event, "state", 0) & 0x0001)
        self._last_img_xy = pos
        self._paint_at(*pos)
        self._redraw()

    def _on_paint_drag(self, event):
        if not self._painting:
            return
        pos = self._canvas_to_img(event.x, event.y)
        if pos is None:
            return
        self._force_crossing_label = bool(getattr(event, "state", 0) & 0x0001)
        if self._last_img_xy is not None:
            self._paint_line(self._last_img_xy, pos)
        self._last_img_xy = pos
        self._redraw()

    def _on_paint_end(self, _event):
        self._painting = False
        self._last_img_xy = None
        self._force_crossing_label = False

    def _on_scroll(self, event):
        factor = 1.1 if (getattr(event, "delta", 0) > 0 or getattr(event, "num", None) == 4) else 0.9
        mx, my = event.x, event.y
        old_zoom = self.zoom
        self.zoom = max(0.2, min(12.0, self.zoom * factor))
        self.offset_x = mx - (mx - self.offset_x) * (self.zoom / old_zoom)
        self.offset_y = my - (my - self.offset_y) * (self.zoom / old_zoom)
        self._redraw()

    def _on_pan_start(self, event):
        self._pan_start = (event.x - self.offset_x, event.y - self.offset_y)

    def _on_pan(self, event):
        if not hasattr(self, "_pan_start"):
            return
        self.offset_x = event.x - self._pan_start[0]
        self.offset_y = event.y - self._pan_start[1]
        self._redraw()

    def _save_and_continue(self):
        params = {
            "bg_size": int(self.bg_size.get()),
            "dark_sigma": float(self.dark_sigma.get()),
            "min_area": int(self.min_area.get()),
            "closing_radius": int(self.close_radius.get()),
            "junction_labeling": "protected by default; hold Shift while brushing to relabel crossings",
        }
        self.label_mask[~self.vessel_mask] = 0
        self.label_mask[(self.vessel_mask) & (self.label_mask == 0)] = 3
        paths = save_ir_label_outputs(self.e2e_path, self.ir, self.label_mask, params)
        self._done = True
        self.info_var.set(f"Saved IR labels: {paths['label_mask']}")
        self.root.after(100, self.root.destroy)

    def _skip(self):
        self._done = False
        self.root.destroy()


# Single-letter keys this GUI binds for itself. matplotlib's default keymap
# claims several of them, and its handler runs *alongside* ours rather than
# instead of it, so the default fires too:
#
#   q -> keymap.quit  closes the figure. Closing counts as skipping, so the
#                     whole labelling session is discarded -- and `q` is the
#                     zoom-inset shortcut, i.e. an ordinary thing to press.
#   r -> keymap.home  resets the pan/zoom on every `A/V apply`.
#   p -> keymap.pan   arms the pan tool, which then eats the drags the brush
#                     and the disc outline need.
#   v -> keymap.forward walks the view history while choosing "vein".
#
# Released only for the lifetime of the window: rcParams is global, and this is
# a library, not an application.
_GUI_OWNED_KEYS = {"a", "v", "u", "r", "p", "q", "z", "d", "t"}


@contextmanager
def _gui_keymap():
    import matplotlib as mpl

    saved = {}
    try:
        for name, value in list(mpl.rcParams.items()):
            if not name.startswith("keymap.") or not isinstance(value, list):
                continue
            kept = [k for k in value if not (isinstance(k, str) and k.lower() in _GUI_OWNED_KEYS)]
            if len(kept) != len(value):
                saved[name] = list(value)
                mpl.rcParams[name] = kept
        yield
    finally:
        for name, value in saved.items():
            mpl.rcParams[name] = value


def run_ir_vessel_label_gui(e2e_path: str, restart: bool = False) -> bool:
    prepare_volume_outputs(e2e_path, migrate_bscans=False)
    import matplotlib
    # The macosx backend defers *every* canvas redraw until the current mouse
    # drag ends, so a stroke and the zoom insets only appear on release -- no
    # amount of draw()/flush_events() during the drag paints intermediate
    # frames. TkAgg paints on demand and is always available here (the app
    # already uses tkinter), so force it before pyplot picks a backend.
    if matplotlib.get_backend().lower() == "macosx":
        matplotlib.use("TkAgg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, RangeSlider, Slider

    ir = load_ir_from_e2e(e2e_path)
    prob = dark_vessel_probability(ir)
    paths = ir_output_paths(e2e_path)

    def _load_u8(path: Path) -> np.ndarray | None:
        if not path.exists():
            return None
        img = Image.open(path).convert("L")
        if img.size != (ir.shape[1], ir.shape[0]):
            img = img.resize((ir.shape[1], ir.shape[0]), Image.NEAREST)
        return np.clip(np.asarray(img, dtype=np.uint8), 0, 3)

    # --- reopening a scan that was already started ---------------------------
    # Restore the pieces to the roles they actually played, rather than pouring
    # the finished label mask into every one of them. Loading it as `label_manual`
    # made all ~50k vessel pixels a manual override, which pinned the mask open so
    # `Threshold` could only ever add; loading it as `rf_seed_mask` made every one
    # of them a seed, which left `A/V apply` nothing to propagate.
    # `restart` (chosen up front for the whole E2E) opens this stage unlabelled:
    # ignore any saved seeds/labels/params/disc so it starts from scratch. The
    # files on disk are left in place and simply overwritten when you save.
    saved_params: dict = {}
    if not restart and paths["metadata"].exists():
        try:
            with open(paths["metadata"], encoding="utf-8") as f:
                saved_params = json.load(f).get("params", {}) or {}
        except (json.JSONDecodeError, OSError):
            saved_params = {}
    try:
        init_threshold = float(saved_params.get("general_threshold", DEFAULT_THRESHOLD))
        init_min_size = int(saved_params.get("general_min_size", DEFAULT_MIN_SIZE))
    except (TypeError, ValueError):
        init_threshold, init_min_size = DEFAULT_THRESHOLD, DEFAULT_MIN_SIZE

    # Local-threshold ROIs (ids in the PNG, thresholds in the metadata).
    roi_mask = np.zeros(ir.shape, dtype=np.uint8)
    roi_thresholds: dict[int, float] = {}
    if not restart and paths["roi_mask"].exists():
        try:
            loaded_roi = Image.open(paths["roi_mask"]).convert("L")
            if loaded_roi.size != (ir.shape[1], ir.shape[0]):
                loaded_roi = loaded_roi.resize((ir.shape[1], ir.shape[0]), Image.NEAREST)
            saved_thr = {int(k): float(v) for k, v in (saved_params.get("local_thresholds") or {}).items()}
            loaded = np.asarray(loaded_roi, dtype=np.uint8)
            for roi in np.unique(loaded):
                if roi and int(roi) in saved_thr:
                    roi_mask[loaded == roi] = roi
                    roi_thresholds[int(roi)] = saved_thr[int(roi)]
        except (OSError, ValueError, TypeError):
            roi_mask[:] = 0
            roi_thresholds = {}

    saved_label = None if restart else _load_u8(paths["label_mask"])
    saved_seeds = None if restart else _load_u8(paths["seed_mask"])

    label_manual = np.zeros(ir.shape, dtype=np.uint8)
    rf_seed_mask = np.zeros(ir.shape, dtype=np.uint8)
    # A/V classifier output, kept separate from the user's brush strokes so that
    # changing the threshold can discard it and rebuild the mask from scratch.
    label_graph = np.zeros(ir.shape, dtype=np.uint8)
    # Vessel the user recovered by pointing at it, where the global threshold
    # missed it. Geometry only -- the class still comes from the seed and the graph.
    mask_added = np.zeros(ir.shape, dtype=bool)

    if saved_seeds is not None:
        # The marks you made: authoritative, and small enough to leave the
        # threshold free to rebuild everything around them.
        rf_seed_mask = saved_seeds
        label_manual = saved_seeds.copy()
    if saved_label is not None:
        # The previous classification comes back as the graph result, so it is on
        # screen immediately but is still just a classification: retune the
        # threshold and it is discarded and recomputed, exactly as in a fresh
        # session.
        label_graph = np.where(saved_label > 0, saved_label, 0).astype(np.uint8)
        if saved_seeds is not None:
            # Vessel that is in the saved mask but not in the threshold's own
            # output was recovered by hand, so put it back as recovered vessel.
            # Only for saves that carry a seed file: older ones baked the seed
            # brush discs into the mask, and those bumps would come back as
            # phantom vessel.
            auto_at_save = filter_small_components(
                prob >= threshold_map(ir.shape, init_threshold, roi_mask, roi_thresholds), init_min_size
            )
            mask_added = (saved_label > 0) & ~auto_at_save
    manual_erased = np.zeros(ir.shape, dtype=bool)
    # Optic disc: a freeform region held out of the vessel mask entirely. The
    # disc rim is a bright ridge and its vessels are stacked and unresolvable, so
    # the detector fires on it no matter where the threshold sits; excluding it
    # by hand is cheaper than tuning around it. Kept separate from
    # `manual_erased` because it is a statement about anatomy, not a correction,
    # and it survives `Restore mask`.
    disc_mask = np.zeros(ir.shape, dtype=bool)
    if not restart and paths["disc_mask"].exists():
        loaded_disc = Image.open(paths["disc_mask"]).convert("L")
        if loaded_disc.size != (ir.shape[1], ir.shape[0]):
            loaded_disc = loaded_disc.resize((ir.shape[1], ir.shape[0]), Image.NEAREST)
        disc_mask = np.asarray(loaded_disc) > 127

    state = {
        "general_threshold": init_threshold,
        "general_min_size": init_min_size,
        "done": False,
        "edit_mode": "seed",  # erase_all | erase_manual | seed
        "zoom_ir": False,
        "zoom_mask": False,
        "last_mouse_xy": None,
        "paint_label": 1,
        # Manual corrections are always applied now that the toggle is gone;
        # with no manual edits the arrays are empty, so this has no effect until
        # you actually draw or mark a seed.
        "keep_manual": True,
        "brush_size": 15,
        "local_radius": 80,
        # Local-threshold ROI the `ROI thr` slider currently drives (0 = none),
        # and whether the stroke in flight erases ROI instead of painting it.
        "active_roi": 0,
        # Outline of the local-threshold ROI being drawn (None when no drag),
        # the panel it is drawn on, and whether it cuts instead of adds.
        "roi_pts": None,
        "roi_axis": None,
        "roi_subtract": False,
        "snap_radius": 14,
        "bridge_radius": 3,
        "mouse_pressed": False,
        "last_seed_xy": None,
        "force_crossing": False,
        # Vertices of the optic disc outline currently being dragged, and the
        # panel it is being drawn on. Both None whenever no drag is in flight.
        "disc_pts": None,
        "disc_axis": None,
        "disc_subtract": False,
        "updating_sliders": False,
        # A restored classification counts as applied: retuning the threshold
        # should invalidate it and prompt a re-run, same as one made this session.
        "rf_applied": bool(label_graph.any()),
        "recovered_px": 0,
        "message": (
            (f"Restored {int((rf_seed_mask > 0).sum())} px of seeds and the previous classification "
             "- edit freely, or press A/V apply (R) to re-run from the seeds.")
            if (saved_seeds is not None or saved_label is not None)
            else "Mark artery/vein/unknown seed points or segments, then press A/V apply."
        ),
    }
    undo_stack: list[tuple] = []

    def _threshold_region(region: np.ndarray, threshold: float, min_size: int) -> np.ndarray:
        return filter_small_components((prob >= float(threshold)) & region, int(min_size))

    def _auto_mask() -> np.ndarray:
        # Thresholded in one pass with a per-pixel threshold so a vessel running
        # across an ROI border stays one component for `Min size`.
        thr = threshold_map(ir.shape, state["general_threshold"], roi_mask, roi_thresholds)
        return filter_small_components(prob >= thr, int(state["general_min_size"]))

    def _combined_mask(seed_marks: bool = True) -> np.ndarray:
        """Which pixels are vessel.

        Driven by the threshold plus the user's own brush strokes only. The A/V
        result deliberately does *not* feed back in here: it lives in
        `label_graph`, so raising the threshold genuinely shrinks the mask
        instead of being pinned open by the previous classification.

        `seed_marks=False` drops the seed strokes' *geometry*. A seed is painted
        as a full brush disc (`_mark_seed_at`), so counting it as vessel bulges
        the mask into a blob wherever it overhangs the vessel it was marking.
        That is fine while working -- you need to see what you marked -- but it
        is not anatomy, so it is left out of what gets exported. Vessel the seed
        genuinely recovered is unaffected: that lives in `mask_added`, which is
        the traced vessel rather than the brush print.
        """
        auto = _auto_mask()
        if not state["keep_manual"] or not (
            label_manual.any() or manual_erased.any() or mask_added.any()
        ):
            combined = auto
        else:
            combined = auto.copy()
            combined[mask_added] = True
            if seed_marks:
                combined[label_manual > 0] = True
            combined[manual_erased] = False
        # The optic disc wins over everything, including the user's own strokes:
        # the point of drawing it is to declare the region off-limits, so it is
        # applied last and unconditionally.
        if disc_mask.any():
            combined = combined & ~disc_mask
        return combined

    def _invalidate_graph(message: str | None = None):
        """Drop the A/V result: it was computed for a different vessel mask."""
        nonlocal label_graph
        if state["rf_applied"] or label_graph.any():
            label_graph = np.zeros(ir.shape, dtype=np.uint8)
            state["rf_applied"] = False
            state["message"] = message or (
                "Mask changed - press A/V apply (R) to reclassify. Seeds are kept."
            )

    def _junction_mask(mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return np.zeros_like(mask, dtype=bool)
        skel = skeletonize(mask.astype(bool))
        padded = np.pad(skel.astype(np.uint8), 1, mode="constant")
        neigh = np.zeros_like(skel, dtype=np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neigh += padded[1 + dy:1 + dy + skel.shape[0], 1 + dx:1 + dx + skel.shape[1]]
        return dilation(skel & (neigh >= 3), disk(max(2, int(state["brush_size"]) // 4)))

    def _output_label_mask(combined: np.ndarray | None = None) -> np.ndarray:
        if combined is None:
            combined = _combined_mask()
        out = np.zeros(ir.shape, dtype=np.uint8)
        out[combined] = 3
        # A/V result first, then the user's own strokes on top: manual wins.
        graph = (label_graph > 0) & combined
        out[graph] = label_graph[graph]
        if state["keep_manual"]:
            keep = (label_manual > 0) & combined
            out[keep] = label_manual[keep]
        return out

    def _make_rgba(combined: np.ndarray) -> np.ndarray:
        """Colour the vessel mask panel.

        Erased pixels are drawn as background, i.e. they disappear. They used to
        be painted dark red [0.65, 0.05, 0.05], which is almost exactly the
        artery red [0.90, 0.08, 0.08] -- so erasing a vessel left it on screen in
        a near-artery colour and looked like the eraser had done nothing (or had
        painted an artery). The pixels really were removed from the mask; only
        the rendering disagreed.
        """
        shown = _output_label_mask(combined)
        rgba = np.zeros((*shown.shape, 4), dtype=np.float32)
        rgba[..., 3] = 1.0
        rgba[shown == 3, :3] = 1.0                    # vessel, class not decided
        rgba[shown == 1, :3] = [0.90, 0.08, 0.08]     # artery
        rgba[shown == 2, :3] = [0.08, 0.25, 0.95]     # vein
        # Held-out disc, drawn dim so it reads as "excluded" rather than as a
        # class. It cannot collide with a vessel colour: `combined` already has
        # the disc removed, so nothing is labelled inside it.
        rgba[disc_mask, :3] = [0.45, 0.40, 0.10]
        return rgba

    def _push_undo():
        undo_stack.append(
            (
                label_manual.copy(),
                manual_erased.copy(),
                rf_seed_mask.copy(),
                label_graph.copy(),
                mask_added.copy(),
                disc_mask.copy(),
                roi_mask.copy(),
                dict(roi_thresholds),
                int(state["active_roi"]),
            )
        )
        if len(undo_stack) > 50:
            undo_stack.pop(0)

    def _set_keep_manual(active: bool = True):
        state["keep_manual"] = active

    def _brush_circle(col: int, row: int, radius: int | None = None):
        h, w = ir.shape
        r = max(1, int(radius if radius is not None else state["brush_size"] // 2))
        r0 = max(0, row - r)
        r1 = min(h, row + r + 1)
        c0 = max(0, col - r)
        c1 = min(w, col + r + 1)
        yy, xx = np.ogrid[r0 - row:r1 - row, c0 - col:c1 - col]
        circle = (xx**2 + yy**2) <= r**2
        return r0, r1, c0, c1, circle

    def _nearest_true(mask: np.ndarray, col: int, row: int, max_dist: float) -> tuple[int, int] | None:
        if not mask.any():
            return None
        h, w = mask.shape
        col = int(np.clip(col, 0, w - 1))
        row = int(np.clip(row, 0, h - 1))
        if mask[row, col]:
            return col, row
        ys, xs = np.nonzero(mask)
        d2 = (xs - col) ** 2 + (ys - row) ** 2
        best = int(np.argmin(d2))
        if d2[best] <= float(max_dist) ** 2:
            return int(xs[best]), int(ys[best])
        return None

    def _bridge_hollow_vessels(mask: np.ndarray) -> np.ndarray:
        """Merge close double-edge vessel responses and fill weak vessel centers.

        Only *small* holes are filled. An unbounded `binary_fill_holes` is wrong
        here: once the vessel mask is well connected, the vasculature encloses
        large patches of retina, and filling those turned an 8% vessel mask into
        a solid blob covering the posterior pole. A hollow vessel centre is a few
        pixels across; anything bigger is retina, not vessel.
        """
        if not mask.any():
            return mask.astype(bool)
        bridged = closing(mask.astype(bool), disk(max(1, int(state["bridge_radius"]))))

        holes = binary_fill_holes(bridged) & ~bridged
        if holes.any():
            labelled, _ = ndi_label(holes)
            areas = np.bincount(labelled.ravel())
            max_hole = max(16, (2 * int(state["bridge_radius"]) + 1) ** 2 * 4)
            small = (areas <= max_hole)
            small[0] = False
            bridged |= small[labelled]

        return filter_small_components(bridged, max(3, int(state["general_min_size"]) // 10))

    def _recover_local_vessel(col: int, row: int) -> np.ndarray | None:
        """Find a vessel at (col, row) that the global threshold missed.

        The `Threshold` slider is one compromise for the whole localizer: high
        enough to reject choroidal texture, which also throws away faint or
        poorly-illuminated vessels. But when the user deliberately points at a
        vessel, that is strong evidence one is there -- much stronger than any
        global level. So re-threshold *only inside a window around the click*,
        lowering the level step by step until the clicked pixel joins a
        component, and stop before that component swells into texture.

        Returns the recovered vessel mask, or None if nothing tubular is there
        (clicking empty retina must not invent a vessel).
        """
        h, w = ir.shape
        col = int(np.clip(col, 0, w - 1))
        row = int(np.clip(row, 0, h - 1))
        radius = max(20, int(state["local_radius"]))
        r0, r1 = max(0, row - radius), min(h, row + radius + 1)
        c0, c1 = max(0, col - radius), min(w, col + radius + 1)
        window = prob[r0:r1, c0:c1]
        lrow, lcol = row - r0, col - c0

        snap = max(2, int(state["snap_radius"]))
        patch = window[max(0, lrow - snap):lrow + snap + 1, max(0, lcol - snap):lcol + snap + 1]
        peak = float(patch.max()) if patch.size else 0.0
        if peak < MIN_LOCAL_VESSELNESS:
            return None

        # A vessel crossing a window this size covers a modest fraction of it. If
        # the growing component passes that, the level has dropped into texture
        # and we keep the last level that still looked like a vessel.
        area_cap = 0.20 * window.size
        recovered = None
        for level in np.linspace(float(state["general_threshold"]), max(0.02, peak * 0.35), 12):
            local = closing(window >= level, disk(1))
            labelled, _ = ndi_label(local)
            value = int(labelled[lrow, lcol])
            if value == 0:
                # The click can land a pixel or two off the vessel ridge.
                near = _nearest_true(local, lcol, lrow, snap + 2)
                if near is None:
                    continue
                value = int(labelled[near[1], near[0]])
            if value == 0:
                continue
            component = labelled == value
            if component.sum() > area_cap:
                break
            recovered = component

        if recovered is None:
            return None
        out = np.zeros(ir.shape, dtype=bool)
        out[r0:r1, c0:c1] = recovered
        return out

    def _mark_seed_at(col: int, row: int, recover: bool = False):
        h, w = ir.shape
        col = int(np.clip(col, 0, w - 1))
        row = int(np.clip(row, 0, h - 1))
        r0, r1, c0, c1, circle = _brush_circle(col, row)
        label = np.uint8(state["paint_label"])

        # Lower the local threshold around this point and keep whatever vessel
        # that reveals. Attempted whenever `recover` is set -- including on the
        # leading point of a drag (see `_mark_seed_line`), so you can trace a
        # faint vessel by dragging along it. It is deliberately *not* gated on
        # the clicked pixel being empty: landing on a pixel the global threshold
        # already caught is exactly when you want to grow into the faint
        # continuation just past it. `_recover_local_vessel` still returns None
        # on bare retina, so this cannot invent a vessel out of texture.
        state["recovered_px"] = 0
        if recover:
            found = _recover_local_vessel(col, row)
            if found is not None:
                newly = found & ~mask_added
                mask_added[found] = True
                manual_erased[found] = False
                state["recovered_px"] = int(newly.sum())

        rf_seed_mask[r0:r1, c0:c1][circle] = label
        label_manual[r0:r1, c0:c1][circle] = label
        manual_erased[r0:r1, c0:c1][circle] = False
        _set_keep_manual(True)
        state["rf_applied"] = False
        if state["recovered_px"]:
            state["message"] = (
                f"Recovered {state['recovered_px']} px of vessel the global threshold missed. "
                "Press A/V apply to classify."
            )
        else:
            state["message"] = "Seeds updated. Press A/V apply to propagate them through the vessel graph."
        preview_dot.set_data([col], [row])

    def _mark_seed_line(a: tuple[int, int] | None, b: tuple[int, int], recover: bool = True):
        if a is None:
            _mark_seed_at(*b, recover=recover)
            return
        x0, y0 = a
        x1, y1 = b
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        step = max(1, int(state["brush_size"]) // 3)
        for i in range(0, steps + 1, step):
            t = i / steps
            _mark_seed_at(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)))
        # Re-threshold once per drag segment, at the leading point only. Running
        # the local sweep at every interpolated disc would make dragging crawl;
        # doing it at the segment's end still traces the vessel as the cursor
        # moves, because `_on_motion` only lays a segment every few pixels.
        _mark_seed_at(x1, y1, recover=recover)

    def _remove_seed_at(col: int, row: int) -> bool:
        """Remove the seed stroke under (or immediately beside) the pointer."""
        target = _nearest_true(
            rf_seed_mask > 0,
            col,
            row,
            max_dist=max(2, int(state["brush_size"]) // 4),
        )
        if target is None:
            state["message"] = "No seed under the pointer. Right-click directly on a seed to remove it."
            return False

        target_col, target_row = target
        seed_label = int(rf_seed_mask[target_row, target_col])
        components, _ = ndi_label(
            rf_seed_mask == seed_label,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        component_id = int(components[target_row, target_col])
        if component_id == 0:
            return False
        remove = components == component_id

        _push_undo()
        removed_px = int(remove.sum())
        rf_seed_mask[remove] = 0
        label_manual[remove] = 0
        _invalidate_graph()
        state["rf_applied"] = False
        remaining_px = int((rf_seed_mask > 0).sum())
        if remaining_px:
            state["message"] = (
                f"Removed a {LABEL_NAMES[seed_label]} seed ({removed_px} px). "
                "Press A/V apply to reclassify from the remaining seeds."
            )
        else:
            state["message"] = f"Removed the last seed ({removed_px} px). Add a seed before A/V apply."
        _clear_preview()
        return True

    def _rf_candidate_mask() -> np.ndarray:
        """Vessel mask the A/V graph is built on.

        Hysteresis, not a lower flat threshold: grow outward from confidently-
        detected vessel into weaker neighbouring pixels, so faint vessel ends
        reconnect without admitting free-floating texture. The previous version
        halved the threshold and then dilated by the bridge radius, which on a
        real scan inflated an 8% vessel mask into a 29% one and fed the graph a
        skeleton full of texture spurs.
        """
        high = float(state["general_threshold"])
        low = max(0.02, high * 0.60)
        candidate = apply_hysteresis_threshold(prob, low, high)
        candidate |= _combined_mask()
        candidate |= rf_seed_mask > 0
        candidate = _bridge_hollow_vessels(candidate)
        return filter_small_components(candidate, int(state["general_min_size"]))

    def _expand_skeleton_labels(candidate: np.ndarray, skel_labels: np.ndarray) -> np.ndarray:
        if not candidate.any() or not (skel_labels > 0).any():
            return np.zeros_like(skel_labels, dtype=np.uint8)
        skel = skel_labels > 0
        _, nearest = distance_transform_edt(~skel, return_indices=True)
        nearest_skel_labels = skel_labels[nearest[0], nearest[1]]
        out = np.zeros_like(skel_labels, dtype=np.uint8)
        out[candidate] = nearest_skel_labels[candidate]

        # Clean full-width labels after expansion; labels should remain vessel
        # components, not isolated edge/center pixels.
        for label_value in (1, 2, 3):
            class_mask = filter_small_components(out == label_value, max(3, int(state["general_min_size"]) // 8))
            out[out == label_value] = 0
            out[class_mask] = label_value
        return out

    def _apply_av_graph(_event=None):
        nonlocal label_graph, manual_erased

        positive_seed_count = int((rf_seed_mask > 0).sum())
        if positive_seed_count == 0:
            state["message"] = "Add artery/vein/unknown seed points or segments before A/V apply."
            _refresh_mask()
            return

        _push_undo()
        candidate = _rf_candidate_mask()

        result = classify_av_graph(candidate, ir, prob, rf_seed_mask)
        skel_labels = result["skel_labels"]
        stats = result["stats"]
        if not skel_labels.any():
            state["message"] = "Could not build a vessel graph; lower the threshold or mark more seeds."
            _refresh_mask()
            return

        pred = _expand_skeleton_labels(candidate, skel_labels)
        pred[~candidate] = 0

        seed_keep = rf_seed_mask > 0
        pred[seed_keep] = rf_seed_mask[seed_keep]
        pred[manual_erased] = 0

        # Update the classification rather than replace it.
        #
        # `pred` calls every vessel it could not reach from a seed `unknown`, so
        # a straight assignment demotes anything this run did not examine --
        # including a whole session's work reloaded from disk, where the seeds
        # only cover the trees you happened to click. Re-running to label one
        # more tree would quietly unlabel all the others.
        #
        # A tree that *does* carry a seed is recomputed in full, so re-seeding
        # still changes a class, and deliberately seeding `unknown` still clears
        # one. Only trees this run had nothing to say about keep what they had.
        previous = label_graph
        if previous.any():
            components, _n = ndi_label(candidate)
            seeded = np.unique(components[seed_keep & candidate])
            seeded = seeded[seeded != 0]
            unseeded = candidate & ~np.isin(components, seeded)
            carry_over = unseeded & (pred == UNKNOWN_LABEL) & (previous > 0)
            pred[carry_over] = previous[carry_over]
            stats["carried_over"] = int(carry_over.sum())
        else:
            stats["carried_over"] = 0

        label_graph = pred
        _set_keep_manual(True)
        state["rf_applied"] = True
        counts = {name: int((label_graph == value).sum()) for value, name in LABEL_NAMES.items() if value > 0}

        message = (
            f"Graph A/V from {positive_seed_count} seed px: {stats['segments']} segments, "
            f"{stats['bifurcations']} bifurcations, {stats['crossings']} crossings "
            f"({stats['merged_crossings']} recovered from split junctions). "
            f"artery={counts['artery']} vein={counts['vein']} unknown={counts['unknown']}."
        )
        if stats["low_confidence"]:
            message += (
                f" {stats['low_confidence']} segment(s) left unknown - not confident enough to call."
            )
        if stats["contradictions"]:
            message += f" {stats['contradictions']} topology conflicts - check those crossings."
        if stats.get("carried_over"):
            message += f" Kept {stats['carried_over']} px already classified on unseeded trees."
        if stats["unlabelled_components"]:
            message += (
                f" {stats['unlabelled_components']} vessel tree(s) had no seed and stayed unknown"
                " - drop one seed on each."
            )
        state["message"] = message
        _refresh_mask()

    fig, axes = plt.subplots(1, 3, figsize=(21, 9), gridspec_kw={"wspace": 0.06})
    ax_ir, ax_prob, ax_mask = axes
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.34, top=0.91, wspace=0.06)
    fig.canvas.manager.set_window_title("IR vessel threshold + manual correction")
    fig.suptitle(
        "IR image  ·  vessel probability  ·  vessel mask  "
        "(artery=red  ·  vein=blue  ·  unknown=white  ·  erased=dark red)\n"
        "Select artery/vein/unknown, mark seed points or short segments, then press A/V apply. Z: undo.",
        fontsize=9,
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    zoom_syncing = [False]

    def _sync_zoom(src_ax):
        if zoom_syncing[0]:
            return
        zoom_syncing[0] = True
        try:
            xlim = src_ax.get_xlim()
            ylim = src_ax.get_ylim()
            for ax in axes:
                if ax is not src_ax:
                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)
            fig.canvas.draw_idle()
        finally:
            zoom_syncing[0] = False

    for ax in axes:
        ax.callbacks.connect("xlim_changed", _sync_zoom)
        ax.callbacks.connect("ylim_changed", _sync_zoom)

    ir_im = ax_ir.imshow(ir, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal", origin="upper")
    ax_ir.set_title("IR image", fontsize=9)
    prob_im = ax_prob.imshow(prob, cmap="hot", vmin=0.0, vmax=1.0, aspect="equal", origin="upper")
    ax_prob.set_title("IR vessel probability", fontsize=9)
    plt.colorbar(prob_im, ax=ax_prob, fraction=0.046, pad=0.04)
    mask_im = ax_mask.imshow(_make_rgba(_combined_mask()), aspect="equal", origin="upper")
    ax_mask.set_title("Vessel mask", fontsize=9)
    # Local-threshold ROIs: filled on the probability map (where they are
    # drawn), outlined on the mask (where their effect shows).
    roi_prob_im = ax_prob.imshow(np.zeros((*ir.shape, 4), dtype=np.float32), aspect="equal",
                                 origin="upper", zorder=3, interpolation="nearest")
    roi_mask_im = ax_mask.imshow(np.zeros((*ir.shape, 4), dtype=np.float32), aspect="equal",
                                 origin="upper", zorder=3, interpolation="nearest")
    (preview_dot,) = ax_mask.plot([], [], "co", ms=5, alpha=0.95, zorder=5)
    # Live optic disc outline. One artist per panel because the disc can be
    # drawn on whichever panel shows it best -- the rim is clearest on the IR,
    # but its false vessels are clearest on the mask.
    disc_lines = {ax: ax.plot([], [], "-", color="#F1C40F", lw=1.4, alpha=0.95, zorder=6)[0] for ax in axes}
    roi_lines = {ax: ax.plot([], [], "-", color="#00FFE1", lw=1.8, alpha=1.0, zorder=7)[0] for ax in axes}
    ir_zoom_ax = ax_ir.inset_axes([0.70, 0.04, 0.27, 0.27])
    mask_zoom_ax = ax_mask.inset_axes([0.70, 0.04, 0.27, 0.27])
    for zax in (ir_zoom_ax, mask_zoom_ax):
        zax.set_xticks([])
        zax.set_yticks([])
        zax.set_visible(False)
        for spine in zax.spines.values():
            spine.set_edgecolor("yellow")
            spine.set_linewidth(1.5)

    # Sliders stop at 0.80 rather than running to 0.86: their value text is drawn
    # past their right edge, and at the old width it ran under the shortcut box.
    ax_sl_ir = fig.add_axes([0.18, 0.30, 0.62, 0.025])
    sl_ir = RangeSlider(ax_sl_ir, "IR contrast", 0.0, 1.0, valinit=(0.0, 1.0))
    ax_sl_thr = fig.add_axes([0.18, 0.24, 0.62, 0.025])
    sl_thr = Slider(ax_sl_thr, "Threshold", 0.03, 0.80, valinit=state["general_threshold"], valstep=0.01)
    ax_sl_size = fig.add_axes([0.18, 0.18, 0.62, 0.025])
    sl_size = Slider(ax_sl_size, "Min size (px)", 0, 300, valinit=state["general_min_size"], valstep=1)

    ax_btn_erase_all = fig.add_axes([0.16, 0.11, 0.06, 0.023])
    # "Erase manual correction" was 0.16 wide, far wider than its label needs, and
    # it pushed the buttons after it into the brush slider. Trimmed 30%, with the
    # rest of the row pulled left into the space that frees up.
    ax_btn_erase_manual = fig.add_axes([0.245, 0.11, 0.112, 0.030])
    ax_btn_seed = fig.add_axes([0.367, 0.11, 0.09, 0.030])
    ax_btn_rf = fig.add_axes([0.467, 0.11, 0.08, 0.030])
    # Second row: the gap after "A/V apply" belongs to the brush slider's label,
    # so the disc button goes under the mode row rather than crowding into it.
    ax_btn_disc = fig.add_axes([0.16, 0.068, 0.062, 0.028])
    ax_btn_roi = fig.add_axes([0.232, 0.068, 0.075, 0.028])
    ax_sl_roi = fig.add_axes([0.61, 0.035, 0.12, 0.025])
    ax_sl_brush = fig.add_axes([0.61, 0.115, 0.12, 0.025])
    ax_sl_local = fig.add_axes([0.61, 0.075, 0.12, 0.025])
    # Ends well short of the shortcut box at 0.876. It used to run flush into it,
    # so the two frames touched and the box drawn second painted over the other's
    # border. The width here is what the three labels need, not more.
    ax_labels = fig.add_axes([0.786, 0.098, 0.062, 0.058])

    btn_erase_all = Button(ax_btn_erase_all, "Eraser", color="#F2F3F4", hovercolor="#E74C3C")
    btn_erase_manual = Button(ax_btn_erase_manual, "Restore mask", color="#F2F3F4", hovercolor="#F39C12")
    btn_seed = Button(ax_btn_seed, "Mark seed", color="#1E8449", hovercolor="#27AE60")
    btn_rf = Button(ax_btn_rf, "A/V apply", color="#5D6DFF", hovercolor="#8592FF")
    btn_disc = Button(ax_btn_disc, "Optic disc", color="#F2F3F4", hovercolor="#F7DC6F")
    btn_disc.label.set_fontsize(6.5)
    btn_roi = Button(ax_btn_roi, "Local thr (T)", color="#F2F3F4", hovercolor="#76D7C4")
    btn_roi.label.set_fontsize(6.5)
    for b in (btn_erase_all, btn_erase_manual, btn_seed):
        b.label.set_fontsize(6.5)
    btn_seed.label.set_color("white")
    btn_rf.label.set_fontsize(6.5)
    btn_rf.label.set_color("white")
    btn_erase_manual.label.set_fontsize(6)
    sl_brush = Slider(ax_sl_brush, "Brush (px)", 1, 60, valinit=state["brush_size"], valstep=2)
    sl_local = Slider(ax_sl_local, "Local (px)", 20, 240, valinit=state["local_radius"], valstep=1)
    sl_roi = Slider(ax_sl_roi, "ROI thr", 0.03, 0.80, valinit=state["general_threshold"], valstep=0.01)
    sl_roi.label.set_fontsize(7)
    label_radio = RadioButtons(ax_labels, ("Artery", "Vein", "Unknown"), active=0)
    for txt in label_radio.labels:
        txt.set_fontsize(7)

    ax_btn_skip = fig.add_axes([0.31, 0.03, 0.072, 0.032])
    btn_skip = Button(ax_btn_skip, "Skip", color="#ECEFF1", hovercolor="#CFD8DC")
    ax_btn_confirm = fig.add_axes([0.40, 0.03, 0.072, 0.032])
    btn_confirm = Button(ax_btn_confirm, "Confirm", color="#2e7d32", hovercolor="#388e3c")
    btn_skip.label.set_fontsize(7)
    btn_confirm.label.set_fontsize(7)

    # Shortcut reference. It lives in the strip to the right of the sliders,
    # which is the only part of the control area nothing else claims.
    ax_help = fig.add_axes([0.876, 0.025, 0.108, 0.29])
    ax_help.set_xticks([])
    ax_help.set_yticks([])
    ax_help.set_facecolor("#FBFCFC")
    for spine in ax_help.spines.values():
        spine.set_edgecolor("#B0BEC5")
        spine.set_linewidth(0.8)
    _HELP_ROWS = [
        ("A / V / U", "artery / vein / unknown"),
        ("L-drag / R-click", "mark / remove seed"),
        ("R", "A/V apply"),
        ("D", "optic disc (freeform)"),
        ("T", "local-threshold ROI outline"),
        ("shift+T-drag", "cut ROI back"),
        ("shift+drag", "cut back the disc"),
        ("↑ / ↓", "brush + eraser size"),
        ("shift+brush", "relabel crossings"),
        ("Z", "undo"),
        ("Esc", "cancel seed"),
        ("P / Q", "zoom IR / mask inset"),
        ("Enter", "confirm"),
    ]
    ax_help.text(0.5, 0.955, "Shortcuts", fontsize=8, fontweight="bold",
                 ha="center", va="top", transform=ax_help.transAxes)
    # One line per shortcut, key and meaning in two columns. Stacking them
    # instead needs a font small enough to vanish once the 21x9in figure is
    # scaled down into a real window.
    for i, (key, meaning) in enumerate(_HELP_ROWS):
        y = 0.855 - i * (0.79 / max(1, len(_HELP_ROWS) - 1))
        ax_help.text(0.05, y, key, fontsize=6.2, fontweight="bold", family="monospace",
                     ha="left", va="center", color="#1A5276", transform=ax_help.transAxes)
        ax_help.text(0.46, y, meaning, fontsize=6.0, ha="left", va="center",
                     color="#37474F", transform=ax_help.transAxes)

    def _clear_preview():
        preview_dot.set_data([], [])

    def _clear_disc_drag():
        """Drop any half-drawn disc outline and wipe it off every panel."""
        state["disc_pts"] = None
        state["disc_axis"] = None
        state["disc_subtract"] = False
        for line in disc_lines.values():
            line.set_data([], [])

    def _update_disc_line():
        pts = state["disc_pts"]
        ax = state["disc_axis"]
        if not pts or ax is None:
            return
        # Close the loop visually while dragging so the filled region is
        # obvious before the user commits to it.
        cols = [p[0] for p in pts] + [pts[0][0]]
        rows = [p[1] for p in pts] + [pts[0][1]]
        disc_lines[ax].set_data(cols, rows)

    def _commit_disc_outline():
        """Fill the dragged outline into `disc_mask` (or cut it back out)."""
        pts = state["disc_pts"]
        subtract = state["disc_subtract"]
        if not pts or len(pts) < 3:
            # A click or a two-point flick is not a region; treat it as a miss
            # rather than filling a degenerate sliver.
            _clear_disc_drag()
            return False
        rows = np.array([p[1] for p in pts], dtype=float)
        cols = np.array([p[0] for p in pts], dtype=float)
        rr, cc = sk_polygon(rows, cols, shape=ir.shape)
        if len(rr) == 0:
            _clear_disc_drag()
            return False
        disc_mask[rr, cc] = not subtract
        _clear_disc_drag()
        return True

    def _sync_mode_buttons():
        colors = {
            "erase_all": (btn_erase_all, "#C0392B"),
            "erase_manual": (btn_erase_manual, "#D68910"),
            "seed": (btn_seed, "#1E8449"),
            "disc": (btn_disc, "#B7950B"),
            "roi": (btn_roi, "#148F77"),
        }
        for mode, (button, color) in colors.items():
            active = state["edit_mode"] == mode
            button.color = color if active else "#F2F3F4"
            button.ax.set_facecolor(color if active else "#F2F3F4")
            button.label.set_color("white" if active else "black")

    def _refresh_roi_overlay():
        fill = np.zeros((*ir.shape, 4), dtype=np.float32)
        edge = np.zeros((*ir.shape, 4), dtype=np.float32)
        if roi_mask.any():
            fill[roi_mask > 0] = [0.0, 1.0, 0.88, 0.14]
            fill[roi_mask == state["active_roi"]] = [0.0, 1.0, 0.88, 0.26]
            for roi in roi_thresholds:
                part = roi_mask == roi
                border = dilation(part & ~binary_erosion(part), disk(1))
                colour = [0.0, 1.0, 0.88, 1.0] if roi == state["active_roi"] else [0.0, 0.75, 0.66, 0.9]
                fill[border] = colour
                edge[border] = colour
        roi_prob_im.set_data(fill)
        roi_mask_im.set_data(edge)
        if roi_thresholds:
            parts = "  ".join(
                f"{'▶' if roi == state['active_roi'] else ''}#{roi}={thr:.2f}"
                for roi, thr in sorted(roi_thresholds.items())
            )
            ax_prob.set_title(f"IR vessel probability  ·  local thr {parts}", fontsize=8)
        else:
            ax_prob.set_title("IR vessel probability", fontsize=9)

    def _refresh_mask(reposition: bool = False):
        combined = _combined_mask()
        mask_im.set_data(_make_rgba(combined))
        _refresh_roi_overlay()
        manual_note = ""
        if label_manual.any() or manual_erased.any():
            manual_note = (
                f"  · manual {'ON' if state['keep_manual'] else 'OFF'}"
                f" (+{int((label_manual > 0).sum())} -{int(manual_erased.sum())} px)"
            )
        ax_mask.set_title(
            f"Vessel mask  thr={state['general_threshold']:.2f}  min={state['general_min_size']} px  "
            f"local={state['local_radius']} px  seeds={int((rf_seed_mask > 0).sum())} px  "
            f"vessels={int(combined.sum())} px{manual_note}",
            fontsize=8,
        )
        if state.get("message"):
            fig.suptitle(
                "IR image  ·  vessel probability  ·  vessel mask  "
                "(artery=red  ·  vein=blue  ·  unknown=white  ·  erased=dark red)\n"
                f"{state['message']}  A/V/U choose class. Z: undo.",
                fontsize=9,
            )
        _refresh_zoom_insets(combined=combined, reposition=reposition)
        # Ask for the repaint here rather than leaving it to each caller. This
        # is the only place that knows the mask (and therefore the insets) just
        # changed, and a stroke that is drawn but never requested for redraw is
        # a stroke you cannot see.
        # `draw_idle` paints only when the event loop next goes idle, and that
        # never happens mid-drag while motion events keep streaming in -- so the
        # stroke and zoom insets would appear only on release. During an active
        # drag, draw synchronously and flush so each segment paints live. Guarded
        # against re-entry because flushing can itself deliver another motion
        # event straight back here.
        if state.get("mouse_pressed") and not state.get("_painting"):
            state["_painting"] = True
            try:
                fig.canvas.draw()
                fig.canvas.flush_events()
            except Exception:
                fig.canvas.draw_idle()
            finally:
                state["_painting"] = False
        else:
            fig.canvas.draw_idle()

    def _zoom_crop(arr: np.ndarray, center: tuple[int, int], half_size: int = 32) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        col, row = center
        h, w = arr.shape[:2]
        r0 = max(0, row - half_size)
        r1 = min(h, row + half_size + 1)
        c0 = max(0, col - half_size)
        c1 = min(w, col + half_size + 1)
        return arr[r0:r1, c0:c1], (c0, c1, r0, r1)

    def _position_zoom_ax(zax, event_ax, event_x, event_y):
        if event_ax is None or event_x is None or event_y is None:
            return
        try:
            fx, fy = event_ax.transAxes.inverted().transform(event_ax.transData.transform((event_x, event_y)))
        except Exception:
            return
        w, h = 0.27, 0.27
        x = min(max(fx + 0.04, 0.02), 1.0 - w - 0.02)
        y = min(max(fy + 0.04, 0.02), 1.0 - h - 0.02)
        bbox = event_ax.get_position()
        zax.set_position([bbox.x0 + x * bbox.width, bbox.y0 + y * bbox.height, w * bbox.width, h * bbox.height])

    def _refresh_zoom_insets(event=None, combined=None, reposition=None):
        # `reposition` is separate from `event` because the inset has to keep
        # following the cursor while a stroke is being drawn, and the refresh
        # that runs *after* the stroke has no event to hand.
        if reposition is None:
            reposition = event is not None
        pos = state["last_mouse_xy"]
        if pos is None:
            pos = (ir.shape[1] // 2, ir.shape[0] // 2)
        col, row = pos
        col = int(np.clip(col, 0, ir.shape[1] - 1))
        row = int(np.clip(row, 0, ir.shape[0] - 1))

        if not (state["zoom_ir"] or state["zoom_mask"]):
            ir_zoom_ax.set_visible(False)
            mask_zoom_ax.set_visible(False)
            return

        # One mask for both insets, and reused from the caller when it has
        # already built one. This runs on every motion event while dragging, and
        # `_combined_mask` re-thresholds the whole localizer each time.
        if combined is None:
            combined = _combined_mask()
        shown = _output_label_mask(combined)

        if state["zoom_ir"]:
            ir_zoom_ax.clear()
            if reposition:
                _position_zoom_ax(ir_zoom_ax, ax_ir, col, row)
            crop, extent = _zoom_crop(ir, (col, row))
            c0, c1, r0, r1 = extent
            # Draw the labels onto the magnified IR rather than showing bare IR.
            # You mark seeds on the IR panel, so this is the inset that follows
            # the cursor while you draw -- without the overlay it is the one
            # place your stroke does not appear, and you are left checking the
            # far panel to see what you just did.
            lo, hi = ir_im.get_clim()
            norm = np.clip((crop - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            rgb = np.repeat(norm[:, :, None], 3, axis=2)
            label_crop, _ = _zoom_crop(shown, (col, row))
            for value, color in LABEL_COLORS.items():
                m = label_crop == value
                if m.any():
                    rgb[m] = rgb[m] * (1 - ZOOM_LABEL_ALPHA) + np.asarray(color, dtype=float) / 255.0 * ZOOM_LABEL_ALPHA
            if disc_mask.any():
                disc_crop, _ = _zoom_crop(disc_mask, (col, row))
                if disc_crop.any():
                    rgb[disc_crop] = (rgb[disc_crop] * (1 - ZOOM_LABEL_ALPHA)
                                      + np.array([0.45, 0.40, 0.10]) * ZOOM_LABEL_ALPHA)
            ir_zoom_ax.imshow(rgb, origin="upper", aspect="equal", extent=(c0, c1, r1, r0))
            ir_zoom_ax.set_title("P zoom", fontsize=7)
            ir_zoom_ax.set_xlim(c0, c1)
            ir_zoom_ax.set_ylim(r1, r0)
            ir_zoom_ax.set_xticks([])
            ir_zoom_ax.set_yticks([])
            for spine in ir_zoom_ax.spines.values():
                spine.set_edgecolor("yellow")
                spine.set_linewidth(1.5)
            ir_zoom_ax.set_visible(True)
        else:
            ir_zoom_ax.set_visible(False)

        if state["zoom_mask"]:
            mask_zoom_ax.clear()
            if reposition:
                _position_zoom_ax(mask_zoom_ax, ax_mask, col, row)
            rgba = _make_rgba(combined)
            crop, extent = _zoom_crop(rgba, (col, row))
            c0, c1, r0, r1 = extent
            mask_zoom_ax.imshow(crop, origin="upper", aspect="equal", extent=(c0, c1, r1, r0))
            mask_zoom_ax.set_title("Q zoom", fontsize=7)
            mask_zoom_ax.set_xlim(c0, c1)
            mask_zoom_ax.set_ylim(r1, r0)
            mask_zoom_ax.set_xticks([])
            mask_zoom_ax.set_yticks([])
            for spine in mask_zoom_ax.spines.values():
                spine.set_edgecolor("yellow")
                spine.set_linewidth(1.5)
            mask_zoom_ax.set_visible(True)
        else:
            mask_zoom_ax.set_visible(False)

    def _on_sliders(_val=None):
        if state["updating_sliders"]:
            return
        changed = (
            float(sl_thr.val) != state["general_threshold"]
            or int(sl_size.val) != state["general_min_size"]
        )
        state["general_threshold"] = float(sl_thr.val)
        state["general_min_size"] = int(sl_size.val)
        if changed:
            # The old classification describes a mask that no longer exists.
            _invalidate_graph()
        _refresh_mask()

    sl_thr.on_changed(_on_sliders)
    sl_size.on_changed(_on_sliders)
    sl_ir.on_changed(lambda val: (ir_im.set_clim(val[0], val[1]), fig.canvas.draw_idle()))
    sl_brush.on_changed(lambda val: state.update({"brush_size": max(1, int(val))}))
    sl_local.on_changed(lambda val: (state.update({"local_radius": max(20, int(val))}), _refresh_mask()))

    def _on_roi_slider(val):
        if state["updating_sliders"]:
            return
        roi = state["active_roi"]
        if roi and roi in roi_thresholds:
            if float(val) != roi_thresholds[roi]:
                roi_thresholds[roi] = float(val)
                _invalidate_graph("Local threshold changed - press A/V apply (R) to reclassify.")
                _refresh_mask()
        else:
            state["message"] = (
                f"No local ROI selected: press T (Local thr) and draw an outline on the probability map - "
                f"it will use ROI thr = {float(val):.2f}."
            )
            _refresh_mask()

    sl_roi.on_changed(_on_roi_slider)

    def _set_roi_slider(value: float):
        state["updating_sliders"] = True
        try:
            sl_roi.set_val(float(value))
        finally:
            state["updating_sliders"] = False

    def _select_roi(roi: int):
        state["active_roi"] = int(roi)
        if roi in roi_thresholds:
            _set_roi_slider(roi_thresholds[roi])

    def _clear_roi_drag():
        state["roi_pts"] = None
        state["roi_axis"] = None
        state["roi_subtract"] = False
        for line in roi_lines.values():
            line.set_data([], [])

    def _update_roi_line():
        pts = state["roi_pts"]
        if not pts:
            return
        cols = [p[0] for p in pts] + [pts[0][0]]
        rows = [p[1] for p in pts] + [pts[0][1]]
        # Shown on every panel, so the area is visible where its effect is.
        for line in roi_lines.values():
            line.set_data(cols, rows)

    def _commit_roi_outline() -> bool:
        """Fill the dragged outline into an ROI (or cut it out with shift).

        An outline starting inside an existing ROI grows that ROI; one starting
        outside creates a new ROI with the current `ROI thr` value. A plain click
        (no outline) inside an ROI selects it.
        """
        pts = state["roi_pts"]
        subtract = state["roi_subtract"]
        start_col, start_row = pts[0] if pts else (-1, -1)
        inside = 0 <= start_row < ir.shape[0] and 0 <= start_col < ir.shape[1]
        under = int(roi_mask[start_row, start_col]) if inside else 0
        _clear_roi_drag()
        if not pts or len(pts) < 3:
            if under:
                _select_roi(under)
                state["message"] = f"Local ROI #{under} selected - move 'ROI thr'."
                return True
            return False
        rows = np.array([p[1] for p in pts], dtype=float)
        cols = np.array([p[0] for p in pts], dtype=float)
        rr, cc = sk_polygon(rows, cols, shape=ir.shape)
        if len(rr) == 0:
            return False
        if subtract:
            roi_mask[rr, cc] = 0
            for roi in list(roi_thresholds):
                if not (roi_mask == roi).any():
                    del roi_thresholds[roi]
            if state["active_roi"] not in roi_thresholds:
                state["active_roi"] = 0
            state["message"] = "Local ROI cut back."
        else:
            target = under
            if not target:
                used = set(roi_thresholds) | {int(v) for v in np.unique(roi_mask) if v}
                target = next((i for i in range(1, 256) if i not in used), 0)
                if not target:
                    state["message"] = "255 local-threshold ROIs already - grow or cut one."
                    return False
                # A new ROI takes the slider's current value, so a threshold set
                # before drawing applies at once.
                roi_thresholds[target] = float(sl_roi.val)
            roi_mask[rr, cc] = target
            _select_roi(target)
            state["message"] = (
                f"Local ROI #{target} (thr {roi_thresholds[target]:.2f}): move 'ROI thr' to show / hide "
                "vessels inside it. Outline from inside an ROI grows it; shift+drag cuts; click selects."
            )
        _invalidate_graph("Local-threshold ROI changed - press A/V apply (R) to reclassify.")
        return True

    def _set_mode(mode: str):
        state["edit_mode"] = None if state["edit_mode"] == mode else mode
        state["last_seed_xy"] = None
        _clear_preview()
        # Leaving disc mode mid-drag must not leave a stray outline on screen.
        _clear_disc_drag()
        _clear_roi_drag()
        _sync_mode_buttons()
        fig.canvas.draw_idle()

    btn_erase_all.on_clicked(lambda _e: _set_mode("erase_all"))
    btn_erase_manual.on_clicked(lambda _e: _set_mode("erase_manual"))
    btn_seed.on_clicked(lambda _e: _set_mode("seed"))
    btn_disc.on_clicked(lambda _e: _set_mode("disc"))
    btn_roi.on_clicked(lambda _e: _set_mode("roi"))

    btn_rf.on_clicked(_apply_av_graph)

    def _on_label(label: str):
        state["paint_label"] = {"Artery": 1, "Vein": 2, "Unknown": 3}[label]

    label_radio.on_clicked(_on_label)

    def _free_brush(col: int, row: int):
        r0, r1, c0, c1, circle = _brush_circle(col, row)
        if state["edit_mode"] == "erase_all":
            manual_erased[r0:r1, c0:c1][circle] = True
            label_manual[r0:r1, c0:c1][circle] = 0
            rf_seed_mask[r0:r1, c0:c1][circle] = 0
            label_graph[r0:r1, c0:c1][circle] = 0
            mask_added[r0:r1, c0:c1][circle] = False
            _set_keep_manual(True)
        elif state["edit_mode"] == "erase_manual":
            manual_erased[r0:r1, c0:c1][circle] = False
            label_manual[r0:r1, c0:c1][circle] = 0
            rf_seed_mask[r0:r1, c0:c1][circle] = 0
            label_graph[r0:r1, c0:c1][circle] = 0
            mask_added[r0:r1, c0:c1][circle] = False

    def _on_press(event):
        if event.inaxes in axes and event.xdata is not None and event.ydata is not None:
            state["last_mouse_xy"] = (int(round(event.xdata)), int(round(event.ydata)))
            # The seed and eraser branches below refresh the insets themselves
            # once the stroke has landed. Refreshing here too would render the
            # mask as it was before the click and pay for the crop twice.
            if state["edit_mode"] in (None, "disc"):
                _refresh_zoom_insets(event)
        if event.inaxes not in axes or event.xdata is None or event.ydata is None:
            return
        col = int(round(event.xdata))
        row = int(round(event.ydata))

        # Seed removal is a direct gesture, independent of the selected editing
        # mode. Consume it before the painting branches: previously every mouse
        # button reached those branches, so a right-click could add a seed.
        if event.button == 3:
            state["mouse_pressed"] = False
            state["last_seed_xy"] = None
            state["force_crossing"] = False
            _remove_seed_at(col, row)
            _refresh_mask(reposition=True)
            return

        # Only the primary button paints, erases, or starts an optic-disc trace.
        if event.button != 1 or state["edit_mode"] is None:
            return
        state["force_crossing"] = bool("shift" in (getattr(event, "key", "") or ""))
        state["mouse_pressed"] = True
        if state["edit_mode"] == "disc":
            # Snapshot before the drag starts, so one `z` takes the whole region
            # back rather than unwinding it point by point.
            _push_undo()
            state["disc_pts"] = [(col, row)]
            state["disc_axis"] = event.inaxes
            # Shift turns the outline into a cut, so an overshoot can be pared
            # back without undoing the whole region.
            state["disc_subtract"] = bool("shift" in (getattr(event, "key", "") or ""))
            _update_disc_line()
            fig.canvas.draw_idle()
        elif state["edit_mode"] == "roi":
            _push_undo()
            state["roi_pts"] = [(col, row)]
            state["roi_axis"] = event.inaxes
            state["roi_subtract"] = bool("shift" in (getattr(event, "key", "") or ""))
            _update_roi_line()
            fig.canvas.draw_idle()
        elif state["edit_mode"] == "seed":
            _push_undo()
            _mark_seed_at(col, row, recover=True)
            state["last_seed_xy"] = (col, row)
            preview_dot.set_data([col], [row])
            _refresh_mask(reposition=True)
        else:
            _push_undo()
            _free_brush(col, row)
            _refresh_mask(reposition=True)

    def _on_motion(event):
        if event.inaxes in axes and event.xdata is not None and event.ydata is not None:
            state["last_mouse_xy"] = (int(round(event.xdata)), int(round(event.ydata)))
            # Only refresh the insets here when *not* drawing. While a stroke is
            # in flight this ran before the stroke was applied, so it rendered
            # the mask as it was a moment ago; the drawing branches below now
            # refresh through `_refresh_mask` once the stroke is in, which both
            # shows it and halves the work per motion event.
            drawing = state["mouse_pressed"] and state["edit_mode"] is not None
            if (state["zoom_ir"] or state["zoom_mask"]) and not drawing:
                _refresh_zoom_insets(event)
                fig.canvas.draw_idle()
        if not state["mouse_pressed"] or event.xdata is None or event.ydata is None:
            return
        state["force_crossing"] = bool("shift" in (getattr(event, "key", "") or ""))
        if state["edit_mode"] == "disc":
            if state["disc_pts"] is None or event.inaxes is not state["disc_axis"]:
                return
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            # Thin the trail: consecutive pixels add nothing to the polygon and
            # make the fill needlessly expensive on a long outline.
            if np.hypot(col - state["disc_pts"][-1][0], row - state["disc_pts"][-1][1]) >= 2:
                state["disc_pts"].append((col, row))
                _update_disc_line()
                fig.canvas.draw_idle()
        elif state["edit_mode"] == "seed" and event.inaxes in axes:
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            last = state.get("last_seed_xy")
            min_step = max(4, int(state["brush_size"]) // 2)
            if last is None or np.hypot(col - last[0], row - last[1]) >= min_step:
                _mark_seed_line(last, (col, row))
                state["last_seed_xy"] = (col, row)
                _refresh_mask(reposition=True)
            elif state["zoom_ir"] or state["zoom_mask"]:
                # Moved, but not far enough to lay down another seed: still let
                # the inset track the cursor.
                _refresh_zoom_insets(event)
                fig.canvas.draw_idle()
        elif state["edit_mode"] in {"erase_all", "erase_manual"} and event.inaxes in axes:
            _free_brush(int(round(event.xdata)), int(round(event.ydata)))
            _refresh_mask(reposition=True)
        elif state["edit_mode"] == "roi":
            if state["roi_pts"] is None or event.inaxes is not state["roi_axis"]:
                return
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            if np.hypot(col - state["roi_pts"][-1][0], row - state["roi_pts"][-1][1]) >= 2:
                state["roi_pts"].append((col, row))
                _update_roi_line()
                fig.canvas.draw_idle()

    def _on_release(event):
        if state["edit_mode"] == "disc" and state["disc_pts"] is not None:
            changed = _commit_disc_outline()
            if changed:
                # The A/V graph was computed over a mask that still contained the
                # disc, so it no longer describes what is on screen.
                _invalidate_graph("Optic disc updated - press A/V apply (R) to reclassify.")
                _refresh_mask()
            else:
                fig.canvas.draw_idle()
        if state["edit_mode"] == "roi" and state["roi_pts"] is not None:
            if _commit_roi_outline():
                _refresh_mask()
            else:
                if undo_stack:
                    undo_stack.pop()
                fig.canvas.draw_idle()
        state["mouse_pressed"] = False
        state["last_seed_xy"] = None
        state["force_crossing"] = False

    fig.canvas.mpl_connect("button_press_event", _on_press)
    fig.canvas.mpl_connect("button_release_event", _on_release)
    fig.canvas.mpl_connect("motion_notify_event", _on_motion)

    def _on_confirm(_event=None):
        # Hand on the vessel mask, not the marks used to build it. The seed
        # discs are an instruction to the classifier ("this tree is a vein"),
        # and once `A/V apply` has propagated them through the graph the class
        # lives along the whole segment -- the disc itself has said its piece.
        # Passing it to the B-scan GUI would just print brush-shaped bumps on
        # the vessels there.
        combined = _combined_mask(seed_marks=False)
        out = _output_label_mask(combined)
        params = {
            "general_threshold": float(state["general_threshold"]),
            "general_min_size": int(state["general_min_size"]),
            "local_radius": int(state["local_radius"]),
            "snap_radius": int(state["snap_radius"]),
            "bridge_radius": int(state["bridge_radius"]),
            "skeleton_constrained_rf": True,
            "rf_applied": bool(state["rf_applied"]),
            "rf_seed_pixels": {
                "artery": int((rf_seed_mask == 1).sum()),
                "vein": int((rf_seed_mask == 2).sum()),
                "unknown": int((rf_seed_mask == 3).sum()),
            },
            "optic_disc_masked_px": int(disc_mask.sum()),
            # ROI id -> threshold; ids are the pixel values of *_ir_roi_threshold.png.
            "local_thresholds": {str(k): float(v) for k, v in sorted(roi_thresholds.items())},
            "optic_disc": "freeform region held out of the vessel mask; saved separately as *_ir_disc_mask.png",
            "probability": "local IR darkness probability with random-forest correction from manual seeds",
            "point_labeling": "mark artery/vein/unknown seed points or segments on the IR, probability, or mask panel, then press A/V apply",
            "seed_labeling": "mark artery/vein/unknown seed points or segments, then run random-forest correction",
        }
        save_ir_label_outputs(e2e_path, ir, out, params, disc_mask=disc_mask, seed_mask=rf_seed_mask,
                              roi_mask=roi_mask)
        state["done"] = True
        plt.close(fig)

    def _on_skip(_event=None):
        state["done"] = False
        plt.close(fig)

    def _on_key(event):
        if event.key in ("enter", "return"):
            _on_confirm()
        elif event.key == "z":
            if undo_stack:
                (old_label, old_erased, old_seed, old_graph, old_added, old_disc,
                 old_roi, old_roi_thr, old_active) = undo_stack.pop()
                np.copyto(label_manual, old_label)
                np.copyto(manual_erased, old_erased)
                np.copyto(rf_seed_mask, old_seed)
                np.copyto(label_graph, old_graph)
                np.copyto(mask_added, old_added)
                np.copyto(disc_mask, old_disc)
                np.copyto(roi_mask, old_roi)
                roi_thresholds.clear()
                roi_thresholds.update(old_roi_thr)
                _select_roi(old_active if old_active in roi_thresholds else 0)
                state["last_seed_xy"] = None
                _clear_disc_drag()
                _clear_roi_drag()
                _clear_preview()
                _refresh_mask()
        elif event.key == "escape":
            state["last_seed_xy"] = None
            _clear_preview()
            fig.canvas.draw_idle()
        elif event.key in ("p", "P"):
            state["zoom_ir"] = not state["zoom_ir"]
            _refresh_zoom_insets()
            fig.canvas.draw_idle()
        elif event.key in ("q", "Q"):
            state["zoom_mask"] = not state["zoom_mask"]
            _refresh_zoom_insets()
            fig.canvas.draw_idle()
        elif event.key in ("a", "A"):
            state["paint_label"] = 1
            label_radio.set_active(0)
        elif event.key in ("v", "V"):
            state["paint_label"] = 2
            label_radio.set_active(1)
        elif event.key in ("u", "U"):
            state["paint_label"] = 3
            label_radio.set_active(2)
        elif event.key in ("r", "R"):
            _apply_av_graph()
        elif event.key in ("d", "D"):
            _set_mode("disc")
        elif event.key in ("t", "T"):
            _set_mode("roi")
        elif event.key in ("up", "down"):
            # Resize the brush/eraser from the keyboard: the slider is across the
            # figure from the cursor, and sizing is something you want to do with
            # the pointer still on the vessel you are working on.
            #
            # Drive the slider rather than `state["brush_size"]` directly -- its
            # `on_changed` owns that value, and this way the widget cannot drift
            # out of step with the brush it is supposed to describe.
            step = sl_brush.valstep or 1
            delta = step if event.key == "up" else -step
            new_size = float(np.clip(sl_brush.val + delta, sl_brush.valmin, sl_brush.valmax))
            if new_size != sl_brush.val:
                sl_brush.set_val(new_size)

    btn_confirm.on_clicked(_on_confirm)
    btn_skip.on_clicked(_on_skip)
    fig.canvas.mpl_connect("key_press_event", _on_key)
    _sync_mode_buttons()
    _refresh_mask()
    with _gui_keymap():
        plt.show()
    return bool(state["done"])
