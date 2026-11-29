"""
Manual retinal vessel annotation tool for OCT B-scans.

Controls:
  Click + drag        : Draw new ellipse
  Click ellipse+drag  : Move existing ellipse
  Move pointer        : Show B-scan x-location on IR localizer
  Scroll wheel        : Zoom in/out
  Middle drag         : Pan
  Ctrl+Z              : Undo last ellipse
  Ctrl+S              : Save mask
  ←                   : Previous B-scan (auto-saves)
  →                   : Save current B-scan & go to next
  A / V / U           : Set label to artery / vein / unknown
  I                   : Toggle Only IR
  N                   : Toggle Not on IR (seen on B-scan only; cross drawn on IR)
  M                   : Toggle modify mode
  Delete / Backspace  : Delete selected ellipse in modify mode
  H / T               : Toggle colored fills and ellipse outlines
  P                   : Toggle zoomed IR inset
  Q                   : Toggle zoomed annotation inset
  Ctrl+P              : Copy ellipses from previous scan
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageDraw, ImageTk, ImageEnhance
import argparse
import json
import os
import re
import shutil
import sys

from annotation_paths import ir_output_paths, prepare_volume_outputs

CANVAS_W = 1100
CANVAS_H = 680
THUMB_W  = 210        # width of each side panel
IR_THUMB_W = 496
IR_SPLIT_W = 496
IR_CROP_BOTTOM = 100
IR_ZOOM_INSET = 180
ANNOTATION_ZOOM_W = 260
ANNOTATION_ZOOM_H = 190
ZOOM_INSET_FACTOR = 3.0
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training')
MASK_DIR = os.path.join(TRAINING_DIR, 'masks')
ANNOTATED_BSCAN_DIR = os.path.join(TRAINING_DIR, 'Annotated_Bscan')
DATASET_DIR = os.path.join(BASE_DIR, 'Dataset')
DONE_DIR = os.path.join(BASE_DIR, 'Done')
LABELS = {
    'a': {'name': 'artery', 'color': 'red', 'rgb': (230, 40, 40), 'value': 1},
    'v': {'name': 'vein', 'color': 'blue', 'rgb': (40, 90, 240), 'value': 2},
    # White rather than grey: a grey marker on a greyscale B-scan is very hard
    # to pick out, and `unknown` is the default label, so it is the one drawn
    # most often.
    'u': {'name': 'unknown', 'color': 'white', 'rgb': (255, 255, 255), 'value': 3},
}
DEFAULT_LABEL = 'u'

# Vessels the annotator flagged as visible only in the IR/en-face view (not
# resolvable in the B-scan) are written into the single label mask with their
# class value shifted by this offset, so they stay separable from their
# B-scan-visible counterparts: artery->4, vein->5, unknown->6.
ONLY_IR_LABEL_OFFSET = 3


# Display palette for the saved label mask. The stored pixel values stay the
# class indices (0..6) so training reads them unchanged, but saving as a
# paletted PNG makes the mask visible in image viewers instead of near-black.
LABEL_MASK_PALETTE = {
    0: (0, 0, 0),          # background
    1: (230, 40, 40),      # artery
    2: (40, 90, 240),      # vein
    3: (255, 255, 255),    # unknown
    4: (150, 30, 30),      # artery, only-IR
    5: (30, 60, 150),      # vein, only-IR
    6: (150, 150, 150),    # unknown, only-IR
}


def _to_paletted_label_image(label_mask: Image.Image) -> Image.Image:
    """Reinterpret an 'L' class-index mask (values 0..6) as a paletted image.

    The index bytes are kept exactly -- np.array(Image.open(...)) still returns
    0..6 -- but a viewer now shows the palette colour for each class instead of
    a near-black pixel.
    """
    vis = Image.frombytes('P', label_mask.size, label_mask.tobytes())
    palette = [0] * (256 * 3)
    for idx, (r, g, b) in LABEL_MASK_PALETTE.items():
        palette[idx * 3:idx * 3 + 3] = [r, g, b]
    vis.putpalette(palette)
    return vis


def _labels_metadata() -> dict:
    """Class-value legend for the saved label mask, including only-IR variants."""
    meta = {k: {'name': v['name'], 'value': v['value']} for k, v in LABELS.items()}
    for k, v in LABELS.items():
        meta[f'{k}_only_ir'] = {
            'name': f"{v['name']} (only IR)",
            'value': v['value'] + ONLY_IR_LABEL_OFFSET,
        }
    return meta


def _e2e_prior_annotation_counts(e2e_path: str) -> tuple[bool, int]:
    """(ir_annotated, n_bscans_annotated) for an E2E, read from disk.

    Used before either GUI opens to decide reuse vs restart. IR is annotated if
    its label mask exists; B-scan count is the saved label masks named for this
    E2E's stem (excluding the legacy only-IR files).
    """
    volume_dir = prepare_volume_outputs(e2e_path)
    ir_annotated = ir_output_paths(e2e_path)['label_mask'].exists()
    stem = os.path.splitext(os.path.basename(e2e_path))[0]
    n_bscans = sum(
        1 for p in (volume_dir / 'masks').iterdir()
        if p.is_file() and p.name.startswith(f'{stem}_bscan_')
        and p.name.endswith('_label_mask.png') and not p.name.endswith('_only_ir_label_mask.png')
    )
    return ir_annotated, n_bscans


class VesselAnnotator:
    def __init__(self, root: tk.Tk, image_dir: str, e2e_path: str | None = None,
                 restart_all: bool = False):
        self.root = root
        self.root.title("OCT Retinal Vessel Annotator")
        self.image_dir = image_dir
        # Reuse/restart is decided once up front in main() (right after the E2E
        # is chosen), so this GUI no longer prompts; it just honours the flag.
        self._restart_all = bool(restart_all)
        self.volume_dir = str(prepare_volume_outputs(e2e_path)) if e2e_path else None
        self.mask_dir = os.path.join(self.volume_dir, 'masks') if self.volume_dir else MASK_DIR
        self.annotated_bscan_dir = (
            os.path.join(self.volume_dir, 'Annotated_Bscan') if self.volume_dir else ANNOTATED_BSCAN_DIR
        )
        os.makedirs(self.mask_dir, exist_ok=True)
        os.makedirs(self.annotated_bscan_dir, exist_ok=True)
        self._e2e_geo = self._load_e2e_geometry(e2e_path)

        if self._e2e_geo is not None:
            self.images = self._discover_e2e_images()
        else:
            self.images = self._discover_images(image_dir)
        if not self.images:
            messagebox.showerror("No images", f"No images found in {image_dir}")
            root.destroy()
            return

        first_idx = self._find_unannotated_from(-1, +1)
        if first_idx is None:
            first_idx = 0

        # Current image state
        self.idx = first_idx
        self.orig_img: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None

        # Zoom & pan
        self.zoom = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self._pan_start = None

        # B-scan brightness/contrast
        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)
        self.ir_brightness = tk.DoubleVar(value=1.0)
        self.ir_contrast = tk.DoubleVar(value=1.0)
        self.current_label = tk.StringVar(value=DEFAULT_LABEL)
        self.only_ir = tk.BooleanVar(value=False)
        # Vessel resolvable on the B-scan but not visible on the IR/en-face view.
        # Its mask value stays the normal class (1/2/3); the flag lives in the
        # JSON and its location is marked with a cross on the IR panel.
        self.not_on_ir = tk.BooleanVar(value=False)
        self._not_on_ir_cache: dict[str, list[dict]] = {}
        self.modify_mode = tk.BooleanVar(value=False)

        # Ellipses in image-space:
        # {'bbox': (x1,y1,x2,y2), 'label': 'a|v|u', 'only_ir': bool, 'not_on_ir': bool}
        self.ellipses: list[dict] = []
        self.canvas_ovals: list[int] = []
        self._selected_idx: int = -1
        self._selection_handles: list[int] = []
        self._syncing_selection_controls = False

        # Draw-new state
        self._drag_start_canvas = None
        self._drag_current_canvas = None
        self._drag_item: int | None = None

        # Move-existing state
        self._move_idx: int = -1
        self._move_offset: tuple[float, float] = (0.0, 0.0)
        self._edit_action: str | None = None
        self._resize_handle: str | None = None
        self._resize_anchor: tuple[int, int] | None = None
        self._resize_start_bbox: tuple[int, int, int, int] | None = None

        # Overlay
        self.show_overlay = True
        self.show_ir_zoom_overlay = False
        self.show_annotation_zoom_overlay = False
        self.existing_mask: Image.Image | None = None
        self._replace_existing_mask = False
        self._annotation_zoom_center_img: tuple[float, float] | None = None
        self._annotation_zoom_photo: ImageTk.PhotoImage | None = None

        # Per-image ellipse history {idx: [(x1,y1,x2,y2),...]}
        # Populated on navigation so Ctrl+P can restore from idx-1.
        self._ellipse_history: dict[int, list] = {}

        self._unsaved = False

        # Thumbnail PhotoImage refs (must be kept alive)
        self._prev_photo: ImageTk.PhotoImage | None = None
        self._next_photo: ImageTk.PhotoImage | None = None

        # IR+Bscan split state
        self._is_ir_scan = False
        self._ir_img: Image.Image | None = None
        self._ir_label_mask: Image.Image | None = None
        self._ir_photo: ImageTk.PhotoImage | None = None
        self._ir_cursor_xy: tuple[float, float] | None = None
        self._ir_scan_line: tuple[float, float, float, float] | None = None
        self._bscan_content_bounds: tuple[float, float] | None = None
        self._last_cursor_img_x: float | None = None

        self._ilm_surface = None
        self._onl_surface = None
        self._vessel_prob_cache = {}
        self._proposal_pixel_um = None
        self._pixel_scale_source = None
        self._proposal_error = None
        if self._e2e_geo is not None:
            try:
                from ir_bscan_proposals import pixel_scale
                self._proposal_pixel_um, self._pixel_scale_source = pixel_scale(e2e_path, self._e2e_geo['x_count'])
            except (ImportError, OSError, ValueError, RuntimeError):
                pass
        self._build_ui()
        self._load_image()

    # ================================================================ UI ===

    def _build_ui(self):
        self.root.columnconfigure(0, weight=0)   # left thumb
        self.root.columnconfigure(1, weight=1)   # main canvas
        self.root.rowconfigure(1, weight=1)
        self.root.rowconfigure(2, weight=0)

        # ---- Toolbar (spans both columns) ----
        toolbar = tk.Frame(self.root, bd=1, relief=tk.RAISED)
        toolbar.grid(row=0, column=0, columnspan=2, sticky='ew', padx=2, pady=2)
        stagebar = tk.Frame(toolbar)
        stagebar.pack(fill=tk.X)
        ttk.Button(
            stagebar, text="◀ Previous: IR", command=self.back_to_ir,
            state=tk.NORMAL if self._e2e_geo is not None else tk.DISABLED,
        ).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(
            stagebar, text="Add IR proposals", command=self.add_ir_proposals,
            state=tk.NORMAL if self._e2e_geo is not None else tk.DISABLED,
        ).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(
            stagebar, text="Fit current vessels", command=self.fit_current_vessels,
            state=tk.NORMAL if self._e2e_geo is not None else tk.DISABLED,
        ).pack(side=tk.LEFT, padx=2, pady=2)
        self.proposal_scale_var = tk.StringVar(value="Free vessel fit | lower limit: ONL (ELM)")
        tk.Label(stagebar, textvariable=self.proposal_scale_var).pack(side=tk.LEFT, padx=8)
        actionbar = tk.Frame(toolbar)
        actionbar.pack(fill=tk.X)
        adjustbar = tk.Frame(toolbar)
        adjustbar.pack(fill=tk.X)

        ttk.Button(actionbar, text="◀ Prev", width=9, command=self.prev_image).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Button(actionbar, text="Next ▶", width=9, command=self.next_image).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Separator(actionbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        ttk.Button(actionbar, text="Undo (Ctrl+Z)", command=self.undo).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Button(actionbar, text="Clear All", command=self.clear_all).pack(side=tk.LEFT, padx=2, pady=1)
        tk.Checkbutton(actionbar, text="Modify (M)", variable=self.modify_mode,
                       indicatoron=False, width=11, bg='#e9ddff', activebackground='#d8c6ff',
                       selectcolor='#c3a7ff', command=self._on_modify_mode_changed).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Button(actionbar, text="Delete selected", command=self.delete_selected_ellipse).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Separator(actionbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        # Toggle Overlay (H/T), IR Zoom (P) and Ann Zoom (Q) are keyboard-only now
        # to free up toolbar room; the Help box by the sliders documents them.
        ttk.Button(actionbar, text="Copy Prev (Ctrl+P)", command=self.copy_prev_annotation).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Separator(actionbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        ttk.Button(actionbar, text="Save Mask (Ctrl+S)", command=self.save_mask).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Button(actionbar, text="Save & Next [→]", command=self.save_and_next).pack(side=tk.LEFT, padx=2, pady=1)
        # Anchored to the right edge (not left) so it stays on screen even when
        # the left-packed buttons overflow a narrow window and clip.
        # macOS Tk ignores `bg`/`activebackground` on tk.Button (native Aqua),
        # so white-on-green rendered as unreadable white-on-white. Use dark bold
        # text on the native button instead; `highlightbackground` gives a green
        # tint where the platform honours it.
        tk.Button(actionbar, text="Save All & Exit (Ctrl+Q)", command=self.save_all_and_exit,
                  fg='#0b3d0b', activeforeground='#0b3d0b', font=('Arial', 10, 'bold'),
                  highlightbackground='#2e7d32').pack(side=tk.RIGHT, padx=(6, 4), pady=1)
        ttk.Separator(actionbar, orient='vertical').pack(side=tk.RIGHT, fill='y', padx=4)

        ttk.Separator(adjustbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Label(adjustbar, text="Label:").pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(adjustbar, text="Artery (A)", variable=self.current_label, value='a',
                       indicatoron=False, width=10, bg='#ffd6d6', activebackground='#ffbaba',
                       selectcolor='#ff9f9f', command=self._update_label_status).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(adjustbar, text="Vein (V)", variable=self.current_label, value='v',
                       indicatoron=False, width=9, bg='#dbe8ff', activebackground='#bfd4ff',
                       selectcolor='#9fc1ff', command=self._update_label_status).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(adjustbar, text="Unknown (U)", variable=self.current_label, value='u',
                       indicatoron=False, width=12, bg='#e2e2e2', activebackground='#d0d0d0',
                       selectcolor='#bdbdbd', command=self._update_label_status).pack(side=tk.LEFT, padx=2)
        tk.Checkbutton(adjustbar, text="Only IR (I)", variable=self.only_ir,
                       bg='#fff2bd', activebackground='#ffe58a', selectcolor='#ffe58a',
                       command=lambda: self._on_flag_checkbox('only_ir')).pack(side=tk.LEFT, padx=6)
        tk.Checkbutton(adjustbar, text="Not on IR (N)", variable=self.not_on_ir,
                       bg='#d9f5e3', activebackground='#b6ebc9', selectcolor='#b6ebc9',
                       command=lambda: self._on_flag_checkbox('not_on_ir')).pack(side=tk.LEFT, padx=2)
        ttk.Separator(adjustbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Label(adjustbar, text="B Bright:").pack(side=tk.LEFT, padx=2)
        tk.Scale(adjustbar, variable=self.brightness, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=130, command=lambda _: self._redraw()).pack(side=tk.LEFT)
        tk.Label(adjustbar, text="B Contrast:").pack(side=tk.LEFT, padx=2)
        tk.Scale(adjustbar, variable=self.contrast, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=130, command=lambda _: self._redraw()).pack(side=tk.LEFT)
        ttk.Separator(adjustbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Label(adjustbar, text="IR Bright:").pack(side=tk.LEFT, padx=2)
        tk.Scale(adjustbar, variable=self.ir_brightness, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=130, command=lambda _: self._refresh_ir_panel()).pack(side=tk.LEFT)
        tk.Label(adjustbar, text="IR Contrast:").pack(side=tk.LEFT, padx=2)
        tk.Scale(adjustbar, variable=self.ir_contrast, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=130, command=lambda _: self._refresh_ir_panel()).pack(side=tk.LEFT)
        ttk.Separator(adjustbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Button(adjustbar, text="Help (?)", command=self.show_shortcut_help,
                  bg='#e3f2fd', activebackground='#bbdefb').pack(side=tk.LEFT, padx=4, pady=1)

        self.status_var = tk.StringVar(value="Loading...")
        tk.Label(actionbar, textvariable=self.status_var, anchor='e').pack(side=tk.RIGHT, padx=8)

        # ---- Left panel: previous scan ----
        self._prev_panel = self._make_side_panel(row=1, col=0, rowspan=2, header="◀ PREV", click_cmd=self.prev_image)

        # ---- Main canvas ----
        canvas_frame = tk.Frame(self.root, bg='#1a1a1a')
        canvas_frame.grid(row=1, column=1, sticky='nsew')
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, bg='#1a1a1a', cursor='crosshair',
                                width=CANVAS_W, height=CANVAS_H)
        self.canvas.grid(row=0, column=0, sticky='nsew')

        # ---- Bottom panel: next scan ----
        self._next_panel = self._make_bottom_panel(row=2, col=1, header="NEXT ▶", click_cmd=self.next_image)

        # ---- Bottom status bar (spans both columns) ----
        self.info_var = tk.StringVar(
            value="Click inside ellipse+drag: move | Click empty+drag: draw | Scroll: zoom | P: IR zoom | Q: annotation zoom"
        )
        tk.Label(self.root, textvariable=self.info_var, bd=1, relief=tk.SUNKEN, anchor='w').grid(
            row=3, column=0, columnspan=2, sticky='ew')

        # ---- Bindings ----
        self.canvas.bind('<ButtonPress-1>',   self._on_press)
        self.canvas.bind('<B1-Motion>',        self._on_drag)
        self.canvas.bind('<ButtonRelease-1>',  self._on_release)
        self.canvas.bind('<MouseWheel>',       self._on_scroll)
        self.canvas.bind('<Button-4>',         self._on_scroll)
        self.canvas.bind('<Button-5>',         self._on_scroll)
        self.canvas.bind('<Motion>',           self._on_motion)
        self.canvas.bind('<Configure>',        self._on_canvas_configure)
        self.canvas.bind('<ButtonPress-2>',    self._on_pan_start)
        self.canvas.bind('<B2-Motion>',        self._on_pan)
        self.canvas.bind('<ButtonRelease-2>',  self._on_pan_end)

        self.root.bind('<Left>',    lambda _: self.prev_image())
        self.root.bind('<Right>',   lambda _: self.save_and_next())
        self.root.bind('<Control-z>', lambda _: self.undo())
        self.root.bind('<Control-s>', lambda _: self.save_mask())
        self.root.bind('<Control-q>', lambda _: self.save_all_and_exit())
        self.root.bind('<t>',       lambda _: self.toggle_overlay())
        self.root.bind('<T>',       lambda _: self.toggle_overlay())
        self.root.bind('<h>',       lambda _: self.toggle_overlay())
        self.root.bind('<H>',       lambda _: self.toggle_overlay())
        self.root.bind('<p>',       lambda _: self.toggle_ir_zoom_overlay())
        self.root.bind('<P>',       lambda _: self.toggle_ir_zoom_overlay())
        self.root.bind('<q>',       lambda _: self.toggle_annotation_zoom_overlay())
        self.root.bind('<Q>',       lambda _: self.toggle_annotation_zoom_overlay())
        self.root.bind('<Control-p>', lambda _: self.copy_prev_annotation())
        self.root.bind('<Control-P>', lambda _: self.copy_prev_annotation())
        self.root.bind('<question>', lambda _: self.show_shortcut_help())
        self.root.bind('<F1>',      lambda _: self.show_shortcut_help())
        self.root.bind('<Escape>',  lambda _: self.root.attributes('-fullscreen', False))
        self.root.bind('<a>',       lambda _: self._set_current_label('a'))
        self.root.bind('<A>',       lambda _: self._set_current_label('a'))
        self.root.bind('<v>',       lambda _: self._set_current_label('v'))
        self.root.bind('<V>',       lambda _: self._set_current_label('v'))
        self.root.bind('<u>',       lambda _: self._set_current_label('u'))
        self.root.bind('<U>',       lambda _: self._set_current_label('u'))
        self.root.bind('<i>',       lambda _: self._toggle_only_ir())
        self.root.bind('<I>',       lambda _: self._toggle_only_ir())
        self.root.bind('<n>',       lambda _: self._toggle_not_on_ir())
        self.root.bind('<N>',       lambda _: self._toggle_not_on_ir())
        self.root.bind('<m>',       lambda _: self.toggle_modify_mode())
        self.root.bind('<M>',       lambda _: self.toggle_modify_mode())
        self.root.bind('<Delete>',  lambda _: self.delete_selected_ellipse())
        self.root.bind('<BackSpace>', lambda _: self.delete_selected_ellipse())

    def _make_side_panel(self, row: int, col: int, header: str, click_cmd, rowspan: int = 1) -> dict:
        """Create a side thumbnail panel; return dict of widget refs."""
        frame = tk.Frame(self.root, bg='#111', width=THUMB_W)
        frame.grid(row=row, column=col, rowspan=rowspan, sticky='nsew', padx=2)
        frame.pack_propagate(False)

        hdr = tk.Label(frame, text=header, bg='#222', fg='#aaa',
                       font=('Arial', 9, 'bold'), pady=4)
        hdr.pack(fill=tk.X)

        img_lbl = tk.Label(frame, bg='#111', cursor='hand2')
        img_lbl.pack(pady=4, expand=True)
        img_lbl.bind('<Button-1>', lambda _: click_cmd())

        name_lbl = tk.Label(frame, bg='#111', fg='#888', font=('Arial', 7),
                            wraplength=THUMB_W - 10, justify=tk.CENTER)
        name_lbl.pack(fill=tk.X, padx=4)

        mask_lbl = tk.Label(frame, bg='#111', fg='#555', font=('Arial', 7), text='')
        mask_lbl.pack()

        return {'frame': frame, 'header': hdr, 'img': img_lbl, 'name': name_lbl, 'mask': mask_lbl}

    def _make_bottom_panel(self, row: int, col: int, header: str, click_cmd) -> dict:
        frame = tk.Frame(self.root, bg='#111', height=340)
        frame.grid(row=row, column=col, sticky='ew', padx=2, pady=(2, 0))
        frame.pack_propagate(False)

        hdr = tk.Label(frame, text=header, bg='#222', fg='#aaa',
                       font=('Arial', 9, 'bold'), pady=3)
        hdr.pack(fill=tk.X)

        body = tk.Frame(frame, bg='#111')
        body.pack(fill=tk.BOTH, expand=True)

        img_lbl = tk.Label(body, bg='#111', cursor='hand2')
        img_lbl.pack(side=tk.TOP, anchor=tk.CENTER, padx=8, pady=(8, 4))
        img_lbl.bind('<Button-1>', lambda _: click_cmd())

        text_frame = tk.Frame(body, bg='#111')
        text_frame.pack(side=tk.TOP, fill=tk.X, padx=4)

        name_lbl = tk.Label(text_frame, bg='#111', fg='#888', font=('Arial', 8),
                            wraplength=700, justify=tk.CENTER, anchor='center')
        name_lbl.pack(fill=tk.X, pady=(2, 2))

        mask_lbl = tk.Label(text_frame, bg='#111', fg='#555', font=('Arial', 8), text='', anchor='center')
        mask_lbl.pack(fill=tk.X)

        return {'frame': frame, 'header': hdr, 'img': img_lbl, 'name': name_lbl, 'mask': mask_lbl}

    # ============================================================== Load ===

    @staticmethod
    def _load_e2e_geometry(e2e_path: str | None) -> dict | None:
        if not e2e_path:
            return None
        if not os.path.exists(e2e_path):
            print(f"E2E file not found, using screenshot fallback: {e2e_path}")
            return None
        try:
            import numpy as np
            import eyepy as ep
            import eyepy.io.he.e2e_reader as he

            vol = ep.import_heyex_e2e(e2e_path)
            bscan_data = np.asarray(vol.data)
            z_count, _y_count, x_count = bscan_data.shape
            ir = np.asarray(vol.localizer.data).astype(float)
            ir_h, ir_w = ir.shape[:2]
            if ir.ndim == 3:
                ir_display = ir.mean(axis=2)
            else:
                ir_display = ir
            ir_display = ir_display - ir_display.min()
            ir_display = ir_display / max(ir_display.max(), 1e-6)
            ir_display = Image.fromarray((ir_display * 255).astype('uint8'), 'L').convert('RGB')

            scan_lines = []
            with he.HeE2eReader(e2e_path) as reader:
                series = [s for s in reader.series if s.n_bscans > 1][0]
                sx = reader.volume.localizer.scale_x
                sy = reader.volume.localizer.scale_y
                meta = series.get_bscan_meta()
                for m in meta:
                    scan_lines.append((
                        float(m["start_x"] / sx + ir_w / 2),
                        float(m["start_y"] / sy + ir_h / 2),
                        float(m["end_x"] / sx + ir_w / 2),
                        float(m["end_y"] / sy + ir_h / 2),
                    ))

            return {
                'path': os.path.abspath(e2e_path),
                'transform': np.asarray(vol.localizer_transform.params, dtype=float),
                'z_count': int(z_count),
                'x_count': int(x_count),
                'ir_w': int(ir_w),
                'ir_h': int(ir_h),
                'ir_image': ir_display,
                'scan_lines': scan_lines,
                'bscan_data': bscan_data,
            }
        except Exception as exc:
            print(f"Could not load E2E geometry from {e2e_path}: {exc}")
            return None

    @staticmethod
    def _is_ir_bscan_file(fname: str) -> bool:
        parts = fname.replace('\\', '/').split('/')
        return 'E2E' in parts or 'IR_Bscan' in parts or 'IR_Bscan' in os.path.basename(fname)

    def _is_e2e_image(self, fname: str) -> bool:
        return fname.replace('\\', '/').startswith('E2E/')

    def _discover_e2e_images(self) -> list[str]:
        if self._e2e_geo is None:
            return []
        stem = os.path.splitext(os.path.basename(self._e2e_geo['path']))[0]
        return [f"E2E/{stem}_bscan_{i:04d}.png" for i in range(self._e2e_geo['z_count'])]

    @staticmethod
    def _discover_images(image_dir: str) -> list[str]:
        """Return source image paths relative to image_dir, excluding generated folders."""
        images: list[str] = []
        for root, dirs, files in os.walk(image_dir):
            dirs[:] = [
                d for d in dirs
                if d not in {'masks', 'Annotated_Bscan'} and not d.startswith('.')
            ]
            rel_root = os.path.relpath(root, image_dir)
            if rel_root == '.':
                rel_root = ''
            for fname in files:
                if fname.startswith('.'):
                    continue
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                rel_path = os.path.join(rel_root, fname) if rel_root else fname
                images.append(rel_path)
        return sorted(images)

    def _image_path_for_name(self, fname: str) -> str:
        return os.path.join(self.image_dir, fname)

    def _label_mask_path_for_fname(self, fname: str) -> str:
        stem = os.path.splitext(os.path.basename(fname))[0]
        return os.path.join(self.mask_dir, f'{stem}_label_mask.png')

    def _obsolete_mask_paths_for_fname(self, fname: str) -> list[str]:
        """Files an older save wrote that we no longer keep: the binary mask and
        the separate only-IR label mask. Removed on save so the folder holds
        just the single merged label mask."""
        stem = os.path.splitext(os.path.basename(fname))[0]
        return [
            os.path.join(self.mask_dir, f'{stem}_mask.png'),
            os.path.join(self.mask_dir, f'{stem}_only_ir_label_mask.png'),
        ]

    def _annotation_path_for_fname(self, fname: str) -> str:
        stem = os.path.splitext(os.path.basename(fname))[0]
        return os.path.join(self.mask_dir, f'{stem}_annotations.json')

    def _annotated_bscan_path_for_fname(self, fname: str) -> str:
        stem = os.path.splitext(os.path.basename(fname))[0]
        return os.path.join(self.annotated_bscan_dir, f'{stem}.png')

    def _has_saved_mask(self, img_idx: int) -> bool:
        return os.path.exists(self._label_mask_path_for_fname(self.images[img_idx]))

    def _find_unannotated_from(self, start_idx: int, step: int) -> int | None:
        i = start_idx + step
        while 0 <= i < len(self.images):
            if not self._has_saved_mask(i):
                return i
            i += step
        return None

    def _scan_index_for_fname(self, fname: str) -> int | None:
        parts = self._scan_number_parts(fname)
        if parts is None:
            return None
        prefix, scan_num, suffix = parts
        nums = []
        for rel_path in self.images:
            other = self._scan_number_parts(rel_path)
            if other is None:
                continue
            other_prefix, other_num, other_suffix = other
            if other_prefix == prefix and other_suffix == suffix:
                nums.append(other_num)

        if nums:
            z = scan_num - min(nums)
        else:
            z = scan_num

        if self._e2e_geo is not None and not (0 <= z < self._e2e_geo['z_count']):
            if 0 <= scan_num < self._e2e_geo['z_count']:
                z = scan_num
            else:
                return None
        return int(z)

    def _neighbor_idx(self, step: int) -> int | None:
        i = self.idx + step
        if 0 <= i < len(self.images):
            return i
        return None

    def _split_ir_bscan(self, img: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Return (IR RGB image, B-scan grayscale image) from an IR_Bscan file."""
        w, h = img.size
        split_x = min(IR_SPLIT_W, max(1, w - 1))
        crop_h = max(1, h - IR_CROP_BOTTOM)
        ir_img = img.crop((0, 0, split_x, crop_h)).convert('RGB')
        bscan_img = img.crop((split_x, 0, w, crop_h)).convert('L')
        return ir_img, bscan_img

    def _load_training_image_parts(self, fname: str) -> tuple[Image.Image, Image.Image | None]:
        """Load an image for annotation; IR_Bscan files annotate only the B-scan half."""
        if self._is_e2e_image(fname) and self._e2e_geo is not None:
            bscan_img = self._e2e_bscan_image_for_fname(fname)
            if bscan_img is None:
                raise RuntimeError(f"Could not load E2E B-scan for {fname}")
            return bscan_img, self._e2e_geo['ir_image'].copy()

        img = Image.open(self._image_path_for_name(fname))
        if self._is_ir_bscan_file(fname):
            ir_img, bscan_img = self._split_ir_bscan(img)
            if self._e2e_geo is not None:
                ir_img = self._e2e_geo['ir_image'].copy()
                e2e_bscan = self._e2e_bscan_image_for_fname(fname)
                if e2e_bscan is not None:
                    bscan_img = e2e_bscan
            return bscan_img, ir_img
        return img.convert('L'), None

    def _e2e_bscan_image_for_fname(self, fname: str) -> Image.Image | None:
        if self._e2e_geo is None:
            return None
        z = self._scan_index_for_fname(fname)
        if z is None:
            return None
        data = self._e2e_geo.get('bscan_data')
        if data is None or not (0 <= z < data.shape[0]):
            return None

        try:
            import numpy as np
        except Exception:
            return None

        arr = np.asarray(data[z], dtype=np.float32)
        arr = arr - np.percentile(arr, 1)
        denom = max(float(np.percentile(arr, 99)), 1e-6)
        arr = np.clip(arr / denom, 0.0, 1.0)
        return Image.fromarray((arr * 255).astype('uint8'), 'L')

    def _export_current_annotated_bscan(self) -> str:
        """Write the displayed B-scan input image used by training."""
        if self.orig_img is None:
            raise RuntimeError("No current B-scan loaded.")
        out_path = self._annotated_bscan_path_for_fname(self.images[self.idx])
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self.orig_img.convert('L').save(out_path)
        return out_path

    def _load_mask_image(self, mask_path: str, target_size: tuple[int, int]) -> Image.Image | None:
        if not os.path.exists(mask_path):
            return None
        mask = Image.open(mask_path).convert('L')
        if mask.size == target_size:
            return mask
        # Backward compatibility if a mask was accidentally saved on a full IR+Bscan image.
        if mask.size[1] == target_size[1] and mask.size[0] >= target_size[0] * 2:
            return mask.crop((mask.size[0] - target_size[0], 0, mask.size[0], target_size[1]))
        return mask.resize(target_size, Image.NEAREST)

    def _load_binary_mask_for_fname(self, fname: str, target_size: tuple[int, int]) -> Image.Image | None:
        """Binary 0/255 vessel footprint for a saved scan, from its label mask.

        The label mask holds class values (1..6); callers that use it as a
        compositing mask need a plain 0/255 image, so any labelled pixel becomes
        255. This is the single source of truth now that the binary mask.png is
        no longer written.
        """
        label = self._load_mask_image(self._label_mask_path_for_fname(fname), target_size)
        if label is None:
            return None
        return label.point(lambda v: 255 if v else 0).convert('L')

    def _ellipses_for_first_load(self, fname: str) -> list[dict]:
        """Ellipses to show when a scan is opened for the first time this session.

        Saved edits take priority, including an intentionally empty annotation.
        Fresh scans (or a restart) get editable IR vessel proposals.
        """
        saved = self._load_annotation_json(fname)
        if not self._restart_all and os.path.exists(self._annotation_path_for_fname(fname)):
            return saved
        if self._restart_all:
            self._replace_existing_mask = True
            self._unsaved = True
        proposed = self._ir_proposals_for_fname(fname)
        if proposed:
            self._unsaved = True
            self.modify_mode.set(True)
            self.info_var.set(f"Proposed {len(proposed)} vessels from IR. Drag ovals or handles to adjust them.")
        return proposed

    def _ir_proposals_for_fname(self, fname: str) -> list[dict]:
        if self._e2e_geo is None or self._ir_label_mask is None or self._proposal_error:
            return []
        import numpy as np
        from ir_bscan_proposals import load_vessel_probability, vessel_ovals

        z = self._scan_index_for_fname(fname)
        if z is None:
            return []
        try:
            if not self._ensure_retinal_boundaries():
                return []
            if z not in self._vessel_prob_cache:
                bscan = self._e2e_bscan_image_for_fname(fname)
                self._vessel_prob_cache[z] = load_vessel_probability(bscan, self.volume_dir, z)
            lines = self._e2e_geo.get('scan_lines') or []
            if z < len(lines):
                x0, y0, x1, y1 = lines[z]
            else:
                transform = self._e2e_geo['transform']
                p0 = transform @ np.array([0, self._e2e_geo['z_count'] - 1 - z, 1])
                p1 = transform @ np.array([
                    self._e2e_geo['x_count'] - 1, self._e2e_geo['z_count'] - 1 - z, 1,
                ])
                x0, y0, x1, y1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
            mask_w, mask_h = self._ir_label_mask.size
            sx = (mask_w - 1) / max(1, self._e2e_geo['ir_w'] - 1)
            sy = (mask_h - 1) / max(1, self._e2e_geo['ir_h'] - 1)
            line = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
            return vessel_ovals(
                np.asarray(self._ir_label_mask), line, self._ilm_surface[z],
                self.orig_img.size, self._proposal_pixel_um,
                onl_lower=self._onl_surface[z], vessel_probability=self._vessel_prob_cache[z],
            )
        except Exception as exc:
            self._proposal_error = str(exc)
            self.info_var.set(f"IR proposals unavailable: {exc}. You can still annotate manually.")
            print(f"IR proposals unavailable: {exc}")
            return []
        finally:
            self.root.config(cursor='')

    def add_ir_proposals(self):
        """Add missing IR crossings without replacing the user's existing ovals."""
        self._proposal_error = None
        proposed = self._ir_proposals_for_fname(self.images[self.idx])
        added = 0
        for ann in proposed:
            left, _top, right, _bottom = ann['bbox']
            if any(
                max(left, self._ellipse_bbox(old)[0]) < min(right, self._ellipse_bbox(old)[2])
                for old in self.ellipses
            ):
                continue
            self.ellipses.append(ann)
            added += 1
        if added:
            self._unsaved = True
            self.modify_mode.set(True)
            self._redraw()
            self._update_status()
        if not self._proposal_error:
            self.info_var.set(f"Added {added} IR vessel proposals; existing annotations kept.")

    def _load_annotation_json(self, fname: str) -> list[dict]:
        path = self._annotation_path_for_fname(fname)
        if not os.path.exists(path):
            return []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return [self._normalize_ellipse(ann) for ann in data.get('ellipses', [])]
        except Exception as exc:
            print(f"Could not load annotations from {path}: {exc}")
            return []

    def _ensure_retinal_boundaries(self):
        if self._onl_surface is not None:
            return True
        if self._e2e_geo is None:
            self.info_var.set("An E2E volume is required to enforce the model's ONL limit.")
            return False
        try:
            from ir_bscan_proposals import load_retinal_boundaries, pixel_scale
            if self._proposal_pixel_um is None:
                self._proposal_pixel_um, self._pixel_scale_source = pixel_scale(
                    self._e2e_geo['path'], self._e2e_geo['x_count'])
            self.info_var.set("Preparing ILM and ONL boundaries with your retinal layer model…")
            self.root.config(cursor='watch')
            self.root.update_idletasks()
            bounds = load_retinal_boundaries(self._e2e_geo['path'], self._e2e_geo['bscan_data'],
                                            self.volume_dir, self._proposal_pixel_um)
            self._ilm_surface, self._onl_surface = bounds['ilm'], bounds['onl_lower']
            return True
        except Exception as exc:
            self.info_var.set(f"ONL boundary unavailable: {exc}")
            return False
        finally:
            self.root.config(cursor='')

    def _current_onl_row(self):
        if not self._ensure_retinal_boundaries():
            return None
        z = self._scan_index_for_fname(self.images[self.idx])
        return None if z is None else self._onl_surface[z]

    def _limit_edit_bbox(self, bbox, *, translate=False):
        from ir_bscan_proposals import limit_oval_to_onl
        lower = self._current_onl_row()
        bounded = None if lower is None else limit_oval_to_onl(bbox, lower, self.orig_img.size, translate=translate)
        if bounded is None:
            self.info_var.set("No oval can be placed here within the model's ONL boundary.")
        return bounded

    def fit_current_vessels(self):
        """Refit the current scan while retaining labels and earlier scans."""
        self._proposal_error = None
        candidates = self._ir_proposals_for_fname(self.images[self.idx])
        adjusted, fitted = [], 0
        used = set()
        for original in self.ellipses:
            ann = self._normalize_ellipse(original)
            x1, _y1, x2, _y2 = ann['bbox']
            eligible = [(i, p) for i, p in enumerate(candidates) if i not in used
                        and max(x1, p['bbox'][0]) < min(x2, p['bbox'][2])]
            if eligible:
                i, proposal = min(eligible, key=lambda item: abs(sum(item[1]['bbox'][::2])/2-(x1+x2)/2))
                ann['bbox'] = proposal['bbox']
                used.add(i)
                fitted += 1
            bounded = self._limit_edit_bbox(ann['bbox'])
            if bounded is None:
                self.info_var.set("A current oval has no valid ONL boundary; saved annotations were kept.")
                return
            ann['bbox'] = bounded
            adjusted.append(ann)
        self.ellipses = adjusted
        self._replace_existing_mask = True
        self._unsaved = bool(adjusted) or self._unsaved
        self._redraw()
        self._update_status()
        self.info_var.set(f"Fitted {fitted} current vessels. Resize freely; the ONL limit stays enforced.")
    def _build_label_mask_for_annotations(
        self,
        size: tuple[int, int],
        annotations: list[dict],
    ) -> Image.Image:
        """One label mask holding every vessel, B-scan-visible and only-IR alike.

        B-scan vessels keep their class value (artery=1, vein=2, unknown=3);
        only-IR vessels are shifted by ONLY_IR_LABEL_OFFSET (->4/5/6) so the two
        stay distinguishable in a single file. B-scan vessels are drawn last so
        that where the two overlap the resolvable B-scan label wins.
        """
        label_mask = Image.new('L', size, 0)
        draw = ImageDraw.Draw(label_mask)

        for only_ir_pass in (True, False):
            for ann in annotations:
                normalized = self._normalize_ellipse(ann)
                if bool(normalized['only_ir']) != only_ir_pass:
                    continue
                value = LABELS[normalized['label']]['value']
                if normalized['only_ir']:
                    value += ONLY_IR_LABEL_OFFSET
                draw.ellipse(normalized['bbox'], fill=value)

        return label_mask

    @staticmethod
    def _rle_encode_mask(mask: Image.Image) -> dict:
        data = list(mask.convert('L').tobytes())
        if not data:
            return {'size': [mask.size[1], mask.size[0]], 'runs': []}
        runs = []
        current = data[0]
        count = 1
        for value in data[1:]:
            if value == current:
                count += 1
            else:
                runs.append([int(current), count])
                current = value
                count = 1
        runs.append([int(current), count])
        return {'size': [mask.size[1], mask.size[0]], 'runs': runs}

    def _draw_dashed_ellipse(
        self,
        draw: ImageDraw.ImageDraw,
        bbox: tuple[int, int, int, int],
        color: tuple[int, int, int],
        width: int = 3,
    ):
        x1, y1, x2, y2 = bbox
        for start in range(0, 360, 24):
            draw.arc([x1, y1, x2, y2], start=start, end=start + 12, fill=color, width=width)

    def _draw_ellipse_outline(self, draw: ImageDraw.ImageDraw, ann, width: int = 3):
        """PIL outline in the ellipse's style: dashed = only IR, dotted + centre
        cross = not on IR, solid otherwise."""
        normalized = self._normalize_ellipse(ann)
        bbox = normalized['bbox']
        color = LABELS[normalized['label']]['rgb']
        if normalized['only_ir']:
            self._draw_dashed_ellipse(draw, bbox, color, width=width)
        elif normalized['not_on_ir']:
            x1, y1, x2, y2 = bbox
            for start in range(0, 360, 12):
                draw.arc([x1, y1, x2, y2], start=start, end=start + 5, fill=color, width=width)
            self._draw_cross(draw, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), color,
                             r=max(2.0, min(x2 - x1, y2 - y1) / 4.0), width=max(1, width - 1))
        else:
            draw.ellipse(bbox, outline=color, width=width)

    @staticmethod
    def _draw_cross(draw: ImageDraw.ImageDraw, center, color, r: float = 5.0, width: int = 2):
        cx, cy = center
        draw.line([(cx - r, cy - r), (cx + r, cy + r)], fill=color, width=width)
        draw.line([(cx - r, cy + r), (cx + r, cy - r)], fill=color, width=width)

    def _make_annotation_overlay(
        self,
        bscan_img: Image.Image,
        annotations: list[dict],
    ) -> Image.Image:
        overlay_img = bscan_img.convert('RGB')
        outline = ImageDraw.Draw(overlay_img)
        for ann in annotations:
            normalized = self._normalize_ellipse(ann)
            color = LABELS[normalized['label']]['rgb']
            mask = Image.new('L', overlay_img.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.ellipse(normalized['bbox'], fill=255)
            color_layer = Image.new('RGB', overlay_img.size, color)
            overlay_img = Image.composite(Image.blend(overlay_img, color_layer, 0.35), overlay_img, mask)
            outline = ImageDraw.Draw(overlay_img)
            self._draw_ellipse_outline(outline, normalized, width=3)
        return overlay_img

    @staticmethod
    def _detect_bscan_content_bounds(img: Image.Image) -> tuple[float, float]:
        """Return x-bounds of the real OCT raster inside a screenshot B-scan crop."""
        try:
            import numpy as np
        except Exception:
            return 0.0, float(img.size[0] - 1)

        arr = np.asarray(img.convert('L'), dtype=np.float32)
        h, w = arr.shape
        if w <= 1:
            return 0.0, 0.0

        y0 = max(0, int(h * 0.05))
        y1 = max(y0 + 1, int(h * 0.92))
        band = arr[y0:y1]
        col95 = np.percentile(band, 95, axis=0)
        col_mean = band.mean(axis=0)
        active = (col95 > 25) | (col_mean > 8)

        if not active.any():
            return 0.0, float(w - 1)

        active = active.astype(bool)
        for _ in range(3):
            active[1:-1] |= active[:-2] & active[2:]

        xs = np.flatnonzero(active)
        gaps = np.where(np.diff(xs) > 1)[0]
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(xs) - 1]
        run_lengths = xs[ends] - xs[starts] + 1
        best = int(np.argmax(run_lengths))
        left = int(xs[starts[best]])
        right = int(xs[ends[best]])

        if right - left < w * 0.5:
            return 0.0, float(w - 1)
        return float(left), float(right)

    def _load_image(self):
        fname = self.images[self.idx]
        self.orig_img, self._ir_img = self._load_training_image_parts(fname)
        self._is_ir_scan = self._ir_img is not None
        self._ir_label_mask = self._load_ir_label_mask()
        self._ir_photo = None
        self._ir_cursor_xy = None
        self._last_cursor_img_x = None
        self._annotation_zoom_center_img = None
        self._annotation_zoom_photo = None
        if self._e2e_geo is not None and self._is_ir_scan:
            self._bscan_content_bounds = (0.0, float(self.orig_img.size[0] - 1))
        else:
            self._bscan_content_bounds = self._detect_bscan_content_bounds(self.orig_img)
        self._ir_scan_line = (
            self._e2e_scan_line_for_fname(fname)
            or self._detect_ir_scan_line(self._ir_img, fname)
        )

        self.ellipses = []
        self.canvas_ovals = []
        self._selected_idx = -1
        self._selection_handles = []
        self.show_overlay = True
        self._unsaved = False

        self.existing_mask = self._load_binary_mask_for_fname(fname, self.orig_img.size)
        self._replace_existing_mask = False
        if self.idx in self._ellipse_history:
            self.ellipses = [self._normalize_ellipse(ann) for ann in self._ellipse_history[self.idx]]
        else:
            self.ellipses = self._ellipses_for_first_load(fname)

        self._fit_to_canvas()
        self._redraw()
        self._update_status()
        self._update_thumbnails()

    def _load_ir_label_mask(self) -> Image.Image | None:
        if self._ir_img is None or self._e2e_geo is None:
            return None
        try:
            path = ir_output_paths(self._e2e_geo['path'])['label_mask']
        except Exception:
            return None
        if not path.exists():
            return None
        try:
            label = Image.open(path).convert('L')
            if label.size != self._ir_img.size:
                label = label.resize(self._ir_img.size, Image.NEAREST)
            return label
        except Exception as exc:
            print(f"Could not load IR label mask from {path}: {exc}")
            return None

    def _fit_to_canvas(self):
        w, h = self.orig_img.size
        canvas_w, canvas_h = self._canvas_size()
        self.zoom = min(canvas_w / w, canvas_h / h)
        self.offset_x = (canvas_w - int(w * self.zoom)) // 2
        self.offset_y = (canvas_h - int(h * self.zoom)) // 2

    def _canvas_size(self) -> tuple[int, int]:
        return (
            max(1, self.canvas.winfo_width() or CANVAS_W),
            max(1, self.canvas.winfo_height() or CANVAS_H),
        )

    def _on_canvas_configure(self, _event):
        if self.orig_img is None:
            return
        self._fit_to_canvas()
        self._redraw()

    def _update_status(self):
        fname = self.images[self.idx]
        mask_tag = " [MASK ✓]" if self.existing_mask else " [no mask]"
        unsaved_tag = " ● UNSAVED" if self._unsaved else ""
        geo_tag = " | E2E geometry" if self._e2e_geo is not None else " | screenshot geometry"
        label = LABELS[self.current_label.get()]['name']
        only_ir = " only IR" if self.only_ir.get() else (" not on IR" if self.not_on_ir.get() else "")
        mode_tag = " | MODIFY" if self.modify_mode.get() else ""
        selected_tag = f" | selected #{self._selected_idx + 1}" if self._selected_idx >= 0 else ""
        self.status_var.set(
            f"[{self.idx+1}/{len(self.images)}] {fname}{mask_tag}{unsaved_tag} | "
            f"{len(self.ellipses)} ellipse(s) | {label}{only_ir}{mode_tag}{selected_tag}{geo_tag}"
        )
        self.root.title(f"{'* ' if self._unsaved else ''}OCT Retinal Vessel Annotator")

    def _set_current_label(self, label: str):
        if label in LABELS:
            self.current_label.set(label)
            if self.modify_mode.get() and self._valid_selected_idx():
                ann = self._normalize_ellipse(self.ellipses[self._selected_idx])
                ann['label'] = label
                self.ellipses[self._selected_idx] = ann
                self._unsaved = True
                self._redraw()
            self._update_label_status()

    def _flag_vars(self) -> dict[str, tk.BooleanVar]:
        return {'only_ir': self.only_ir, 'not_on_ir': self.not_on_ir}

    def _toggle_flag(self, name: str):
        """Toggle 'only_ir' or 'not_on_ir'; the two are mutually exclusive."""
        other = 'not_on_ir' if name == 'only_ir' else 'only_ir'
        flags = self._flag_vars()
        if self.modify_mode.get() and self._valid_selected_idx():
            ann = self._normalize_ellipse(self.ellipses[self._selected_idx])
            ann[name] = not ann[name]
            if ann[name]:
                ann[other] = False
            self.ellipses[self._selected_idx] = ann
            self._syncing_selection_controls = True
            try:
                flags[name].set(ann[name])
                flags[other].set(ann[other])
            finally:
                self._syncing_selection_controls = False
            self._unsaved = True
            self._redraw()
        else:
            flags[name].set(not flags[name].get())
            if flags[name].get():
                flags[other].set(False)
        self._update_label_status()

    def _on_flag_checkbox(self, name: str):
        other = 'not_on_ir' if name == 'only_ir' else 'only_ir'
        flags = self._flag_vars()
        if flags[name].get():
            flags[other].set(False)
        self._update_label_status()

    def _toggle_only_ir(self):
        self._toggle_flag('only_ir')

    def _toggle_not_on_ir(self):
        self._toggle_flag('not_on_ir')

    def _flag_text(self, only_ir: bool, not_on_ir: bool) -> str:
        if only_ir:
            return " | only IR"
        if not_on_ir:
            return " | not on IR"
        return ""

    def _update_label_status(self):
        if (
            self.modify_mode.get()
            and self._valid_selected_idx()
            and not self._syncing_selection_controls
        ):
            ann = self._normalize_ellipse(self.ellipses[self._selected_idx])
            ann['label'] = self.current_label.get()
            ann['only_ir'] = bool(self.only_ir.get())
            ann['not_on_ir'] = bool(self.not_on_ir.get()) and not ann['only_ir']
            self.ellipses[self._selected_idx] = ann
            self._unsaved = True
            self._redraw()
        label = LABELS[self.current_label.get()]['name']
        only_ir = self._flag_text(self.only_ir.get(), self.not_on_ir.get())
        if self.modify_mode.get() and self._valid_selected_idx():
            self.info_var.set(f"Selected ellipse #{self._selected_idx + 1}: {label}{only_ir}")
        else:
            self.info_var.set(f"Current label: {label}{only_ir}")
        self._update_status()

    @staticmethod
    def _normalize_ellipse(ann) -> dict:
        if isinstance(ann, dict):
            bbox = ann.get('bbox', (0, 0, 0, 0))
            label = ann.get('label', DEFAULT_LABEL)
            only_ir = bool(ann.get('only_ir', False))
            not_on_ir = bool(ann.get('not_on_ir', False)) and not only_ir
        else:
            bbox = ann
            label = DEFAULT_LABEL
            only_ir = False
            not_on_ir = False
        if label not in LABELS:
            label = DEFAULT_LABEL
        x1, y1, x2, y2 = bbox
        return {
            'bbox': (float(x1), float(y1), float(x2), float(y2)),
            'label': label,
            'only_ir': only_ir,
            'not_on_ir': not_on_ir,
        }

    def _ellipse_bbox(self, ann) -> tuple[float, float, float, float]:
        return self._normalize_ellipse(ann)['bbox']

    def _ellipse_label(self, ann) -> str:
        return self._normalize_ellipse(ann)['label']

    def _ellipse_only_ir(self, ann) -> bool:
        return self._normalize_ellipse(ann)['only_ir']

    def _ellipse_not_on_ir(self, ann) -> bool:
        return self._normalize_ellipse(ann)['not_on_ir']

    def _ellipse_color(self, ann) -> str:
        return LABELS[self._ellipse_label(ann)]['color']

    def _ellipse_rgb(self, ann) -> tuple[int, int, int]:
        return LABELS[self._ellipse_label(ann)]['rgb']

    def _ellipse_dash(self, ann):
        if self._ellipse_only_ir(ann):
            return (5, 4)
        if self._ellipse_not_on_ir(ann):
            return (2, 3)
        return None

    # ======================================================== Thumbnails ===

    @staticmethod
    def _zoom_crop(
        img: Image.Image,
        center_xy: tuple[float, float],
        output_size: tuple[int, int],
        zoom_factor: float = ZOOM_INSET_FACTOR,
    ) -> tuple[Image.Image, tuple[int, int, int, int]]:
        """Return a magnified crop and the source crop box in image coordinates."""
        rgb = img.convert('RGB')
        out_w, out_h = output_size
        crop_w = max(1, int(out_w / max(zoom_factor, 1.0)))
        crop_h = max(1, int(out_h / max(zoom_factor, 1.0)))
        cx, cy = center_xy
        x0 = int(round(cx - crop_w / 2))
        y0 = int(round(cy - crop_h / 2))
        x1 = x0 + crop_w
        y1 = y0 + crop_h

        src_x0 = max(0, x0)
        src_y0 = max(0, y0)
        src_x1 = min(rgb.size[0], x1)
        src_y1 = min(rgb.size[1], y1)

        crop = Image.new('RGB', (crop_w, crop_h), (0, 0, 0))
        if src_x1 > src_x0 and src_y1 > src_y0:
            crop.paste(rgb.crop((src_x0, src_y0, src_x1, src_y1)), (src_x0 - x0, src_y0 - y0))

        inset = crop.resize(output_size, Image.NEAREST)
        draw = ImageDraw.Draw(inset)
        mid_x, mid_y = out_w // 2, out_h // 2
        draw.line([(mid_x, 0), (mid_x, out_h)], fill=(255, 230, 0), width=1)
        draw.line([(0, mid_y), (out_w, mid_y)], fill=(255, 230, 0), width=1)
        draw.rectangle((0, 0, out_w - 1, out_h - 1), outline=(255, 230, 0), width=2)
        return inset, (x0, y0, x1, y1)

    def _make_thumb(self, img_idx: int, width: int = THUMB_W) -> ImageTk.PhotoImage:
        """Render image at img_idx as a THUMB_W-wide thumbnail with mask overlay."""
        fname = self.images[img_idx]
        gray, _ir = self._load_training_image_parts(fname)
        img = gray.convert('RGB')

        mask = self._load_binary_mask_for_fname(fname, img.size)
        if mask is not None:
            red = Image.new('RGB', img.size, (220, 60, 60))
            img = Image.composite(red, img, mask)

        # Also draw in-memory ellipses if this idx is in history
        if img_idx in self._ellipse_history and self._ellipse_history[img_idx]:
            draw = ImageDraw.Draw(img)
            for ann in self._ellipse_history[img_idx]:
                x1, y1, x2, y2 = self._ellipse_bbox(ann)
                draw.ellipse([x1, y1, x2, y2], outline=(255, 80, 80), width=3)

        w, h = img.size
        scale = width / w
        thumb = img.resize((width, max(1, int(h * scale))), Image.LANCZOS)
        return ImageTk.PhotoImage(thumb)

    def _make_ir_thumb(self) -> ImageTk.PhotoImage | None:
        if self._ir_img is None:
            return None
        img = self._clean_ir_display_image(self._ir_img)
        img = ImageEnhance.Brightness(img).enhance(self.ir_brightness.get())
        img = ImageEnhance.Contrast(img).enhance(self.ir_contrast.get())
        if self._ir_label_mask is not None:
            img = self._apply_ir_label_overlay(img, self._ir_label_mask)
        w, h = img.size
        scale = IR_THUMB_W / max(1, w)
        thumb = img.resize((IR_THUMB_W, max(1, int(h * scale))), Image.LANCZOS)
        draw = ImageDraw.Draw(thumb)

        if self._ir_scan_line is not None:
            m, b, x0, x1 = self._ir_scan_line
            y0 = m * x0 + b
            y1 = m * x1 + b
            draw.line(
                [(x0 * scale, y0 * scale), (x1 * scale, y1 * scale)],
                fill=(255, 230, 0),
                width=2,
            )

        for ix, iy, label, is_current in self._not_on_ir_ir_points():
            color = LABELS[label]['rgb']
            r = 6 if is_current else 4
            # dark halo so the cross reads on bright and dark IR alike
            self._draw_cross(draw, (ix * scale, iy * scale), (0, 0, 0), r=r + 1, width=4 if is_current else 3)
            self._draw_cross(draw, (ix * scale, iy * scale), color, r=r, width=2 if is_current else 1)

        if self._ir_cursor_xy is not None:
            ix, iy = self._ir_cursor_xy
            tx, ty = ix * scale, iy * scale
            tw, th = thumb.size
            draw.line([(0, ty), (tw, ty)], fill=(255, 230, 0), width=1)
            draw.line([(tx, 0), (tx, th)], fill=(255, 230, 0), width=1)
            r = 5
            draw.ellipse((tx - r, ty - r, tx + r, ty + r), outline=(255, 230, 0), width=2)

        if self.show_ir_zoom_overlay:
            center = self._ir_cursor_xy or (w / 2.0, h / 2.0)
            inset_size = min(IR_ZOOM_INSET, max(80, thumb.size[0] - 24), max(80, thumb.size[1] - 24))
            inset, crop_box = self._zoom_crop(img, center, (inset_size, inset_size))
            x0 = thumb.size[0] - inset_size - 10
            y0 = 10
            draw.rectangle((x0 - 3, y0 - 3, x0 + inset_size + 3, y0 + inset_size + 3), fill=(0, 0, 0))
            thumb.paste(inset, (x0, y0))
            draw = ImageDraw.Draw(thumb)
            draw.rectangle((x0, y0, x0 + inset_size - 1, y0 + inset_size - 1), outline=(255, 230, 0), width=2)

            cx0, cy0, cx1, cy1 = crop_box
            draw.rectangle(
                (cx0 * scale, cy0 * scale, cx1 * scale, cy1 * scale),
                outline=(255, 230, 0),
                width=1,
            )
        return ImageTk.PhotoImage(thumb)

    def _not_on_ir_for_fname(self, fname: str) -> list[dict]:
        """Saved 'not on IR' ellipses of another scan (cached; cleared on save)."""
        if fname not in self._not_on_ir_cache:
            self._not_on_ir_cache[fname] = [
                ann for ann in self._load_annotation_json(fname) if ann['not_on_ir']
            ]
        return self._not_on_ir_cache[fname]

    def _not_on_ir_ir_points(self) -> list[tuple[float, float, str, bool]]:
        """IR positions (ix, iy, label, is_current_scan) of every 'not on IR' vessel.

        The current scan uses the live ellipses; with E2E geometry the other
        scans of the volume are shown too (in-session edits first, else saved).
        """
        points = []
        if self._ir_img is None or self.orig_img is None or not self.images:
            return points
        for ann in self.ellipses:
            ann = self._normalize_ellipse(ann)
            if not ann['not_on_ir']:
                continue
            x1, _y1, x2, _y2 = ann['bbox']
            xy = self._bscan_x_to_ir_xy((x1 + x2) / 2.0)
            if xy is not None:
                points.append((xy[0], xy[1], ann['label'], True))
        if self._e2e_geo is None:
            return points
        for img_idx, fname in enumerate(self.images):
            if img_idx == self.idx:
                continue
            if img_idx in self._ellipse_history:
                anns = [self._normalize_ellipse(a) for a in self._ellipse_history[img_idx]]
                anns = [a for a in anns if a['not_on_ir']]
            else:
                anns = self._not_on_ir_for_fname(fname)
            for ann in anns:
                x1, _y1, x2, _y2 = ann['bbox']
                xy = self._e2e_ir_xy_for_fname(fname, (x1 + x2) / 2.0)
                if xy is not None:
                    points.append((xy[0], xy[1], ann['label'], False))
        return points

    @staticmethod
    def _apply_ir_label_overlay(img: Image.Image, label_mask: Image.Image, alpha: float = 0.48) -> Image.Image:
        try:
            import numpy as np
        except Exception:
            return img
        base = img.convert('RGB')
        label = np.asarray(label_mask.convert('L'), dtype=np.uint8)
        color = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
        color[label == 1] = (230, 40, 40)
        color[label == 2] = (40, 90, 240)
        # Grey blended over the greyscale IR at alpha 0.48 came out as very
        # nearly the IR itself, so unclassified vessels were invisible here.
        color[label == 3] = (255, 255, 255)
        color_img = Image.fromarray(color, 'RGB')
        vessel = Image.fromarray((label > 0).astype(np.uint8) * 255, 'L')
        blended = Image.blend(base, color_img, alpha)
        return Image.composite(blended, base, vessel)

    @staticmethod
    def _clean_ir_display_image(img: Image.Image) -> Image.Image:
        """Remove Heidelberg green scan overlays from the displayed IR copy."""
        try:
            import numpy as np
        except Exception:
            return img.convert('RGB')

        arr = np.asarray(img.convert('RGB')).astype(np.float32)
        red = arr[..., 0]
        green = arr[..., 1]
        blue = arr[..., 2]
        mask = (green > 100) & (green > red * 1.25) & (green > blue * 1.25)
        if not mask.any():
            return Image.fromarray(arr.astype('uint8'), 'RGB')

        cleaned = arr.copy()
        remaining = mask.copy()
        for _ in range(20):
            if not remaining.any():
                break
            sums = np.zeros_like(cleaned)
            counts = np.zeros(remaining.shape, dtype=np.float32)
            known = ~remaining
            for dy, dx in (
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            ):
                src_y0 = max(0, -dy)
                src_y1 = remaining.shape[0] - max(0, dy)
                src_x0 = max(0, -dx)
                src_x1 = remaining.shape[1] - max(0, dx)
                dst_y0 = max(0, dy)
                dst_y1 = remaining.shape[0] - max(0, -dy)
                dst_x0 = max(0, dx)
                dst_x1 = remaining.shape[1] - max(0, -dx)
                neighbor_known = known[src_y0:src_y1, src_x0:src_x1]
                sums[dst_y0:dst_y1, dst_x0:dst_x1] += (
                    cleaned[src_y0:src_y1, src_x0:src_x1] * neighbor_known[..., None]
                )
                counts[dst_y0:dst_y1, dst_x0:dst_x1] += neighbor_known

            fillable = remaining & (counts > 0)
            cleaned[fillable] = sums[fillable] / counts[fillable, None]
            remaining[fillable] = False

        if remaining.any():
            gray = np.mean(cleaned, axis=2, keepdims=True)
            cleaned[remaining] = gray[remaining]

        return Image.fromarray(np.clip(cleaned, 0, 255).astype('uint8'), 'RGB')

    @staticmethod
    def _scan_number_parts(rel_path: str) -> tuple[str, int, str] | None:
        dirname = os.path.dirname(rel_path)
        base = os.path.basename(rel_path)
        match = re.search(r'(\d+)(?=\.[^.]+$)', base)
        if not match:
            return None
        prefix = os.path.join(dirname, base[:match.start(1)])
        suffix = base[match.end(1):]
        return prefix, int(match.group(1)), suffix

    def _series_fraction_for_fname(self, fname: str) -> float | None:
        parts = self._scan_number_parts(fname)
        if parts is None:
            return None
        prefix, scan_num, suffix = parts
        nums = []
        for rel_path in self.images:
            other = self._scan_number_parts(rel_path)
            if other is None:
                continue
            other_prefix, other_num, other_suffix = other
            if other_prefix == prefix and other_suffix == suffix:
                nums.append(other_num)
        if not nums:
            return None
        lo, hi = min(nums), max(nums)
        if hi == lo:
            return 0.5
        return max(0.0, min(1.0, (scan_num - lo) / (hi - lo)))

    def _e2e_ir_xy_for_fname(self, fname: str, bscan_x: float) -> tuple[float, float] | None:
        if self._e2e_geo is None or self._ir_img is None or self.orig_img is None:
            return None

        z = self._scan_index_for_fname(fname)
        if z is None:
            return None

        bscan_w, _ = self.orig_img.size
        if self._bscan_content_bounds is None:
            x0, x1 = 0.0, float(bscan_w - 1)
        else:
            x0, x1 = self._bscan_content_bounds
        frac = max(0.0, min(1.0, (bscan_x - x0) / max(1.0, x1 - x0)))
        scan_lines = self._e2e_geo.get('scan_lines') or []
        if 0 <= z < len(scan_lines):
            sx0, sy0, sx1, sy1 = scan_lines[z]
            ir_x = sx0 + frac * (sx1 - sx0)
            ir_y = sy0 + frac * (sy1 - sy0)
        else:
            ascan_x = frac * (self._e2e_geo['x_count'] - 1)

            # Fallback: eyepy's localizer_transform maps (ascan_x, reversed_bscan_z) to IR pixels.
            import numpy as np
            coords = np.array([
                ascan_x,
                self._e2e_geo['z_count'] - 1 - z,
                1.0,
            ], dtype=float)
            ir_coords = self._e2e_geo['transform'] @ coords
            ir_x = float(ir_coords[0])
            ir_y = float(ir_coords[1])

        disp_w, disp_h = self._ir_img.size
        if self._e2e_geo['ir_w'] > 1:
            ir_x *= (disp_w - 1) / (self._e2e_geo['ir_w'] - 1)
        if self._e2e_geo['ir_h'] > 1:
            ir_y *= (disp_h - 1) / (self._e2e_geo['ir_h'] - 1)

        return (
            max(0.0, min(disp_w - 1, ir_x)),
            max(0.0, min(disp_h - 1, ir_y)),
        )

    def _e2e_scan_line_for_fname(self, fname: str) -> tuple[float, float, float, float] | None:
        if self.orig_img is None:
            return None
        if self._bscan_content_bounds is None:
            x0, x1 = 0.0, float(self.orig_img.size[0] - 1)
        else:
            x0, x1 = self._bscan_content_bounds
        p0 = self._e2e_ir_xy_for_fname(fname, x0)
        p1 = self._e2e_ir_xy_for_fname(fname, x1)
        if p0 is None or p1 is None:
            return None
        x0, y0 = p0
        x1, y1 = p1
        if abs(x1 - x0) < 1e-6:
            return None
        m = (y1 - y0) / (x1 - x0)
        b = y0 - m * x0
        return m, b, x0, x1

    def _detect_ir_scan_line(
        self,
        img: Image.Image | None,
        fname: str,
    ) -> tuple[float, float, float, float] | None:
        """Fit the current green B-scan line in the IR localizer.

        Returns y = m*x + b plus the x-range used for cursor projection.
        """
        if img is None:
            return None
        try:
            import numpy as np
        except Exception:
            return None

        arr = np.asarray(img.convert('RGB'))
        h, w = arr.shape[:2]
        red = arr[..., 0].astype(np.float32)
        green = arr[..., 1].astype(np.float32)
        blue = arr[..., 2].astype(np.float32)
        mask = (green > 120) & (green > red * 1.25) & (green > blue * 1.25)
        ys, xs = np.nonzero(mask)
        if len(xs) < max(30, w // 3):
            return None

        lines: list[tuple[float, float, float, int, float, float]] = []
        min_count = max(35, int(w * 0.35))
        for slope in np.linspace(-0.35, 0.35, 141):
            intercepts = ys - slope * xs
            b_min = float(intercepts.min())
            bins = np.floor((intercepts - b_min) / 2.0).astype(np.int32)
            counts = np.bincount(bins)
            if len(counts) == 0:
                continue
            top_bins = np.argpartition(counts, -min(4, len(counts)))[-min(4, len(counts)):]
            for bin_idx in top_bins:
                if counts[bin_idx] < min_count:
                    continue
                intercept = b_min + (float(bin_idx) + 0.5) * 2.0
                inliers = np.abs(ys - (slope * xs + intercept)) <= 2.0
                if int(inliers.sum()) < min_count:
                    continue
                x_vals = xs[inliers].astype(np.float32)
                y_vals = ys[inliers].astype(np.float32)
                if float(x_vals.max() - x_vals.min()) < w * 0.35:
                    continue
                refined_m, refined_b = np.polyfit(x_vals, y_vals, 1)
                y_mid = float(refined_m * (w - 1) / 2.0 + refined_b)
                if y_mid < 0 or y_mid >= h:
                    continue
                if any(abs(y_mid - existing[2]) < 8 for existing in lines):
                    continue
                lines.append((
                    float(refined_m),
                    float(refined_b),
                    y_mid,
                    int(inliers.sum()),
                    float(x_vals.min()),
                    float(x_vals.max()),
                ))

        if not lines:
            return None

        frac = self._series_fraction_for_fname(fname)
        if frac is not None and len(lines) >= 2:
            y_min = min(line[2] for line in lines)
            y_max = max(line[2] for line in lines)
            expected_y = y_max - frac * (y_max - y_min)
            chosen = min(lines, key=lambda line: abs(line[2] - expected_y))
        else:
            chosen = min(lines, key=lambda line: abs(line[2] - h / 2.0))

        m, b, _y_mid, _count, _x0, _x1 = chosen
        return m, b, 0.0, float(w - 1)

    def _refresh_ir_panel(self):
        if not (self._is_ir_scan and self._ir_img is not None):
            return
        self._ir_photo = self._make_ir_thumb()
        self._prev_panel['img'].config(image=self._ir_photo)

    def _update_thumbnails(self):
        # Previous
        if self._is_ir_scan and self._ir_img is not None:
            self._prev_photo = None
            self._prev_panel['frame'].config(width=IR_THUMB_W)
            self._prev_panel['header'].config(text='IR', fg='#d6eaf8')
            self._refresh_ir_panel()
            self._prev_panel['img'].bind('<Button-1>', lambda _: None)
            self._prev_panel['name'].config(text=f"IR view\n{self.images[self.idx]}")
            ir_labels = " | IR artery/vein labels shown" if self._ir_label_mask is not None else ""
            self._prev_panel['mask'].config(text=f'yellow marker follows B-scan pointer{ir_labels}', fg='#777')
        elif (prev_idx := self._neighbor_idx(-1)) is not None:
            self._ir_photo = None
            self._prev_panel['frame'].config(width=THUMB_W)
            self._prev_photo = self._make_thumb(prev_idx)
            prev_name = self.images[prev_idx]
            has_mask = self._has_saved_mask(prev_idx)
            self._prev_panel['header'].config(text='◀ PREV', fg='#aaa')
            self._prev_panel['img'].config(image=self._prev_photo)
            self._prev_panel['img'].bind('<Button-1>', lambda _: self.prev_image())
            self._prev_panel['name'].config(text=prev_name)
            self._prev_panel['mask'].config(
                text='[MASK ✓]' if has_mask else '[no mask]',
                fg='#4caf50' if has_mask else '#555'
            )
        else:
            self._ir_photo = None
            self._prev_photo = None
            self._prev_panel['frame'].config(width=THUMB_W)
            self._prev_panel['header'].config(text='◀ PREV', fg='#aaa')
            self._prev_panel['img'].config(image='')
            self._prev_panel['img'].bind('<Button-1>', lambda _: self.prev_image())
            self._prev_panel['name'].config(text='— start —')
            self._prev_panel['mask'].config(text='')

        # Next
        if (next_idx := self._neighbor_idx(+1)) is not None:
            self._next_photo = self._make_thumb(next_idx, width=470)
            next_name = self.images[next_idx]
            has_mask = self._has_saved_mask(next_idx)
            self._next_panel['img'].config(image=self._next_photo)
            self._next_panel['name'].config(text=next_name)
            self._next_panel['mask'].config(
                text='[MASK ✓]' if has_mask else '[no mask]',
                fg='#4caf50' if has_mask else '#555'
            )
        else:
            self._next_photo = None
            self._next_panel['img'].config(image='')
            self._next_panel['name'].config(text='— end —')
            self._next_panel['mask'].config(text='')

    # =========================================================== Redraw ===

    def _get_display_image(self) -> Image.Image:
        img = self.orig_img.copy().convert('RGB')
        img = ImageEnhance.Brightness(img).enhance(self.brightness.get())
        img = ImageEnhance.Contrast(img).enhance(self.contrast.get())
        if (
            self.show_overlay
            and self.existing_mask is not None
            and not self._replace_existing_mask
            and not self.ellipses
        ):
            overlay = Image.new('RGB', img.size, (0, 80, 255))
            img = Image.composite(Image.blend(img, overlay, 0.30), img, self.existing_mask)
        if self.show_overlay and self.ellipses:
            for ann in self.ellipses:
                mask = Image.new('L', img.size, 0)
                draw = ImageDraw.Draw(mask)
                draw.ellipse(self._ellipse_bbox(ann), fill=255)
                overlay = Image.new('RGB', img.size, self._ellipse_rgb(ann))
                img = Image.composite(Image.blend(img, overlay, 0.35), img, mask)
        return img

    def _overlay_mask_for_display(self) -> Image.Image | None:
        if self.orig_img is None:
            return None
        mask = None
        if self.existing_mask is not None and not self._replace_existing_mask:
            mask = self.existing_mask.copy()
        elif self.ellipses:
            mask = Image.new('L', self.orig_img.size, 0)

        if mask is not None and self.ellipses:
            draw = ImageDraw.Draw(mask)
            for ann in self.ellipses:
                draw.ellipse(self._ellipse_bbox(ann), fill=255)
        return mask

    def _redraw(self):
        if self.orig_img is None:
            return
        w, h = self.orig_img.size
        disp_w = max(1, int(w * self.zoom))
        disp_h = max(1, int(h * self.zoom))

        display_img = self._get_display_image().resize((disp_w, disp_h), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(display_img)

        self.canvas.delete('all')
        self.canvas_ovals = []
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.photo)

        if not self.show_overlay:
            self._draw_annotation_zoom_overlay()
            return

        for ann in self.ellipses:
            ix1, iy1, ix2, iy2 = self._ellipse_bbox(ann)
            cx1, cy1 = self._img_to_canvas(ix1, iy1)
            cx2, cy2 = self._img_to_canvas(ix2, iy2)
            oid = self.canvas.create_oval(
                cx1, cy1, cx2, cy2,
                outline=self._ellipse_color(ann),
                width=2,
                dash=self._ellipse_dash(ann),
            )
            self.canvas_ovals.append(oid)
        self._draw_selection_handles()
        self._draw_onl_limit()
        self._draw_annotation_zoom_overlay()
        # Keeps the IR 'not on IR' crosses in step with moves, deletes and undo.
        self._refresh_ir_panel()

    def _draw_onl_limit(self):
        if self._onl_surface is None or not self.show_overlay:
            return
        import numpy as np
        z = self._scan_index_for_fname(self.images[self.idx])
        if z is None:
            return
        row = self._onl_surface[z]
        valid = np.isfinite(row)
        changes = np.diff(np.r_[False, valid, False].astype(int))
        for start, stop in zip(np.flatnonzero(changes==1), np.flatnonzero(changes==-1)):
            if stop-start < 2:
                continue
            coords = [coord for x in range(start,stop) for coord in self._img_to_canvas(x,float(row[x]))]
            self.canvas.create_line(*coords,fill='#e8ad42',width=1,dash=(4,3),tags='onl_limit')

    def _annotation_zoom_source_image(self) -> Image.Image:
        img = self._get_display_image()
        draw = ImageDraw.Draw(img)
        if self.show_overlay and self.ellipses:
            for ann in self.ellipses:
                self._draw_ellipse_outline(draw, ann, width=3)
        # The ellipse currently being dragged out lives only as a temporary
        # canvas item and has not entered `self.ellipses` yet, so without this
        # the zoom inset shows every committed vessel except the one you are
        # drawing right now -- exactly the vessel you are looking at the inset to
        # place. Draw it from the live drag box, in the same class colour and
        # dash style the committed ellipse will take.
        if self._drag_item and self._drag_start_canvas and self._drag_current_canvas:
            x0, y0 = self._canvas_to_img(*self._drag_start_canvas)
            x1, y1 = self._canvas_to_img(*self._drag_current_canvas)
            bbox = (int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
            if bbox[2] - bbox[0] >= 1 and bbox[3] - bbox[1] >= 1:
                self._draw_ellipse_outline(draw, {
                    'bbox': bbox,
                    'label': self.current_label.get(),
                    'only_ir': bool(self.only_ir.get()),
                    'not_on_ir': bool(self.not_on_ir.get()),
                }, width=3)
        return img

    def _draw_annotation_zoom_overlay(self):
        self.canvas.delete('annotation_zoom')
        self._annotation_zoom_photo = None
        if not (self.show_annotation_zoom_overlay and self.orig_img is not None):
            return

        if self._annotation_zoom_center_img is None:
            w, h = self.orig_img.size
            self._annotation_zoom_center_img = (w / 2.0, h / 2.0)

        inset, _crop_box = self._zoom_crop(
            self._annotation_zoom_source_image(),
            self._annotation_zoom_center_img,
            (ANNOTATION_ZOOM_W, ANNOTATION_ZOOM_H),
        )
        self._annotation_zoom_photo = ImageTk.PhotoImage(inset)
        canvas_w, _canvas_h = self._canvas_size()
        x = max(12, canvas_w - ANNOTATION_ZOOM_W - 14)
        y = 12
        self.canvas.create_rectangle(
            x - 4, y - 4, x + ANNOTATION_ZOOM_W + 4, y + ANNOTATION_ZOOM_H + 4,
            fill='#050505',
            outline='#ffdf00',
            width=2,
            tags='annotation_zoom',
        )
        self.canvas.create_image(x, y, anchor=tk.NW, image=self._annotation_zoom_photo, tags='annotation_zoom')
        self.canvas.create_text(
            x + 8, y + 8,
            anchor=tk.NW,
            text='Q zoom',
            fill='#ffdf00',
            font=('Arial', 9, 'bold'),
            tags='annotation_zoom',
        )
        self.canvas.tag_raise('annotation_zoom')

    def _update_annotation_zoom_from_canvas(self, canvas_x: float, canvas_y: float):
        if self.orig_img is None:
            return
        img_x, img_y = self._canvas_to_img(canvas_x, canvas_y)
        iw, ih = self.orig_img.size
        if not (0 <= img_x <= iw and 0 <= img_y <= ih):
            return
        self._annotation_zoom_center_img = (img_x, img_y)
        if self.show_annotation_zoom_overlay:
            self._draw_annotation_zoom_overlay()

    # ================================================== Coord conversions ===

    def _canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx - self.offset_x) / self.zoom, (cy - self.offset_y) / self.zoom

    def _img_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        return ix * self.zoom + self.offset_x, iy * self.zoom + self.offset_y

    # ===================================================== Drawing tool ====

    def _valid_selected_idx(self) -> bool:
        return 0 <= self._selected_idx < len(self.ellipses)

    def toggle_modify_mode(self):
        self.modify_mode.set(not self.modify_mode.get())
        self._on_modify_mode_changed()

    def _on_modify_mode_changed(self):
        self.modify_mode.set(bool(self.modify_mode.get()))
        if self.modify_mode.get():
            self.canvas.config(cursor='tcross')
            self.info_var.set(
                "Modify mode: click an ellipse to select, drag inside to move, drag square handles to resize, "
                "A/V/U/I to relabel, Delete to remove."
            )
        else:
            self._selected_idx = -1
            self._edit_action = None
            self._resize_handle = None
            self.canvas.config(cursor='crosshair')
            self.info_var.set("Draw mode: click empty area and drag to create a new ellipse.")
        self._redraw()
        self._update_status()

    def _select_ellipse(self, idx: int):
        self._selected_idx = idx if 0 <= idx < len(self.ellipses) else -1
        if self._valid_selected_idx():
            ann = self._normalize_ellipse(self.ellipses[self._selected_idx])
            self._syncing_selection_controls = True
            try:
                self.current_label.set(ann['label'])
                self.only_ir.set(ann['only_ir'])
                self.not_on_ir.set(ann['not_on_ir'])
            finally:
                self._syncing_selection_controls = False
            label = LABELS[ann['label']]['name']
            only_ir = self._flag_text(ann['only_ir'], ann['not_on_ir'])
            self.info_var.set(f"Selected ellipse #{self._selected_idx + 1}: {label}{only_ir}")
        else:
            self.info_var.set("Modify mode: no ellipse selected.")
        self._redraw()
        self._update_status()

    def _selection_handle_points(self, ann) -> dict[str, tuple[float, float]]:
        x1, y1, x2, y2 = self._ellipse_bbox(ann)
        return {
            'nw': self._img_to_canvas(x1, y1),
            'n': self._img_to_canvas((x1 + x2) / 2, y1),
            'ne': self._img_to_canvas(x2, y1),
            'e': self._img_to_canvas(x2, (y1 + y2) / 2),
            'se': self._img_to_canvas(x2, y2),
            's': self._img_to_canvas((x1 + x2) / 2, y2),
            'sw': self._img_to_canvas(x1, y2),
            'w': self._img_to_canvas(x1, (y1 + y2) / 2),
        }

    def _draw_selection_handles(self):
        self._selection_handles = []
        if not (self.show_overlay and self.modify_mode.get() and self._valid_selected_idx()):
            return
        ann = self.ellipses[self._selected_idx]
        x1, y1, x2, y2 = self._ellipse_bbox(ann)
        cx1, cy1 = self._img_to_canvas(x1, y1)
        cx2, cy2 = self._img_to_canvas(x2, y2)
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline='#ffb000', width=1, dash=(3, 3))
        if self._selected_idx < len(self.canvas_ovals):
            self.canvas.itemconfig(self.canvas_ovals[self._selected_idx], outline='#ffb000', width=3)

        half = 5
        for handle, (cx, cy) in self._selection_handle_points(ann).items():
            hid = self.canvas.create_rectangle(
                cx - half, cy - half, cx + half, cy + half,
                fill='#ffb000',
                outline='black',
                tags=('resize_handle', handle),
            )
            self._selection_handles.append(hid)

    def _hit_resize_handle(self, cx: float, cy: float) -> str | None:
        if not (self.show_overlay and self.modify_mode.get() and self._valid_selected_idx()):
            return None
        half = 8
        for handle, (hx, hy) in self._selection_handle_points(self.ellipses[self._selected_idx]).items():
            if abs(cx - hx) <= half and abs(cy - hy) <= half:
                return handle
        return None

    def _hit_ellipse(self, cx: float, cy: float) -> int:
        """Topmost ellipse containing canvas point, or -1."""
        ix, iy = self._canvas_to_img(cx, cy)
        for i in range(len(self.ellipses) - 1, -1, -1):
            x1, y1, x2, y2 = self._ellipse_bbox(self.ellipses[i])
            ecx, ecy = (x1 + x2) / 2, (y1 + y2) / 2
            a, b = (x2 - x1) / 2, (y2 - y1) / 2
            if a > 0 and b > 0 and ((ix - ecx) / a) ** 2 + ((iy - ecy) / b) ** 2 <= 1.0:
                return i
        return -1

    def _resize_selected_to(self, canvas_x: float, canvas_y: float):
        if not (
            self._valid_selected_idx()
            and self._resize_handle
            and self._resize_start_bbox
            and self.orig_img is not None
        ):
            return

        ix, iy = self._canvas_to_img(canvas_x, canvas_y)
        iw, ih = self.orig_img.size
        ix = max(0, min(iw, ix))
        iy = max(0, min(ih, iy))
        x1, y1, x2, y2 = self._resize_start_bbox
        handle = self._resize_handle

        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        if 'w' in handle:
            nx1 = int(ix)
        if 'e' in handle:
            nx2 = int(ix)
        if 'n' in handle:
            ny1 = int(iy)
        if 's' in handle:
            ny2 = int(iy)

        if handle == 'n':
            ny1 = int(iy)
        elif handle == 's':
            ny2 = int(iy)
        elif handle == 'w':
            nx1 = int(ix)
        elif handle == 'e':
            nx2 = int(ix)

        min_size = 1
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        if nx2 - nx1 < min_size or ny2 - ny1 < min_size:
            return

        ann = self._normalize_ellipse(self.ellipses[self._selected_idx])
        bbox = self._limit_edit_bbox((nx1, ny1, nx2, ny2))
        if bbox is None:
            return
        ann['bbox'] = bbox
        self.ellipses[self._selected_idx] = ann
        self._replace_existing_mask = True
        self._redraw()

    def _on_press(self, event):
        if self.modify_mode.get():
            handle = self._hit_resize_handle(event.x, event.y)
            if handle is not None:
                self._edit_action = 'resize'
                self._resize_handle = handle
                self._resize_start_bbox = self._ellipse_bbox(self.ellipses[self._selected_idx])
                return

            hit = self._hit_ellipse(event.x, event.y)
            self._select_ellipse(hit)
            if hit >= 0:
                self._edit_action = 'move'
                self._move_idx = hit
                x1, y1, x2, y2 = self._ellipse_bbox(self.ellipses[hit])
                click_ix, click_iy = self._canvas_to_img(event.x, event.y)
                self._move_offset = (click_ix - (x1 + x2) / 2, click_iy - (y1 + y2) / 2)
                return
            # Empty space: deselect and draw a new ellipse. Scans with IR
            # proposals open in modify mode, and without this there was no way
            # to add a vessel the proposals missed short of leaving the mode.
            self._edit_action = None
            self._move_idx = -1
            self._drag_start_canvas = (event.x, event.y)
            self._drag_item = self.canvas.create_oval(
                event.x, event.y, event.x, event.y,
                outline=LABELS[self.current_label.get()]['color'],
                width=2,
                dash=self._ellipse_dash({'only_ir': self.only_ir.get(), 'not_on_ir': self.not_on_ir.get()}) or (6, 3),
            )
            return

        hit = self._hit_ellipse(event.x, event.y)
        if hit >= 0:
            self._move_idx = hit
            x1, y1, x2, y2 = self._ellipse_bbox(self.ellipses[hit])
            click_ix, click_iy = self._canvas_to_img(event.x, event.y)
            self._move_offset = (click_ix - (x1 + x2) / 2, click_iy - (y1 + y2) / 2)
            if hit < len(self.canvas_ovals):
                self.canvas.itemconfig(self.canvas_ovals[hit], outline='orange', width=3)
        else:
            self._move_idx = -1
            self._drag_start_canvas = (event.x, event.y)
            self._drag_item = self.canvas.create_oval(
                event.x, event.y, event.x, event.y,
                outline=LABELS[self.current_label.get()]['color'],
                width=2,
                dash=(5, 4) if self.only_ir.get() else (6, 3),
            )

    def _on_drag(self, event):
        if self._edit_action == 'resize':
            self._resize_selected_to(event.x, event.y)
        elif self._move_idx >= 0:
            ix, iy = self._canvas_to_img(event.x, event.y)
            ox, oy = self._move_offset
            ann = self._normalize_ellipse(self.ellipses[self._move_idx])
            x1, y1, x2, y2 = ann['bbox']
            hw, hh = (x2 - x1) / 2, (y2 - y1) / 2
            iw, ih = self.orig_img.size
            ncx = max(hw, min(iw - hw, ix - ox))
            ncy = max(hh, min(ih - hh, iy - oy))
            bbox = self._limit_edit_bbox((ncx-hw, ncy-hh, ncx+hw, ncy+hh), translate=True)
            if bbox is None:
                return
            ann['bbox'] = bbox
            self.ellipses[self._move_idx] = ann
            self._replace_existing_mask = True
            cx1, cy1 = self._img_to_canvas(bbox[0], bbox[1])
            cx2, cy2 = self._img_to_canvas(bbox[2], bbox[3])
            if self._move_idx < len(self.canvas_ovals):
                self.canvas.coords(self.canvas_ovals[self._move_idx], cx1, cy1, cx2, cy2)
            if self.modify_mode.get():
                self._redraw()
        elif self._drag_item and self._drag_start_canvas:
            x0, y0 = self._drag_start_canvas
            bbox = self._new_oval_bbox(x0, y0, event.x, event.y)
            if bbox is None:
                return
            cx1, cy1 = self._img_to_canvas(bbox[0], bbox[1])
            cx2, cy2 = self._img_to_canvas(bbox[2], bbox[3])
            self.canvas.coords(self._drag_item, cx1, cy1, cx2, cy2)
            self._drag_current_canvas = (event.x, event.y)
        self._update_annotation_zoom_from_canvas(event.x, event.y)
        self._update_ir_cursor_from_canvas(event.x, event.y)

    def _on_release(self, event):
        if self._edit_action == 'resize':
            self._edit_action = None
            self._resize_handle = None
            self._resize_start_bbox = None
            self._unsaved = True
            self._redraw()
            self._update_status()
            return

        if self._move_idx >= 0:
            if self._move_idx < len(self.canvas_ovals):
                ann = self.ellipses[self._move_idx]
                self.canvas.itemconfig(
                    self.canvas_ovals[self._move_idx],
                    outline=self._ellipse_color(ann),
                    width=2,
                    dash=self._ellipse_dash(ann),
                )
            self._move_idx = -1
            self._edit_action = None
            self._unsaved = True
            self._redraw()
            self._update_status()
            return

        if self._drag_item:
            self.canvas.delete(self._drag_item)
            self._drag_item = None
        self._drag_current_canvas = None

        if not self._drag_start_canvas:
            return

        x0, y0 = self._drag_start_canvas
        x1, y1 = event.x, event.y
        self._drag_start_canvas = None

        if abs(x1 - x0) < 4 and abs(y1 - y0) < 4:
            return

        bbox = self._new_oval_bbox(x0, y0, x1, y1)
        if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return
        ann = {
            'bbox': bbox,
            'label': self.current_label.get(),
            'only_ir': bool(self.only_ir.get()),
            'not_on_ir': bool(self.not_on_ir.get()) and not bool(self.only_ir.get()),
        }
        self.ellipses.append(ann)
        self._unsaved = True

        cx0, cy0 = self._img_to_canvas(bbox[0], bbox[1])
        cx1, cy1 = self._img_to_canvas(bbox[2], bbox[3])
        if self.show_overlay:
            oid = self.canvas.create_oval(
                cx0, cy0, cx1, cy1,
                outline=self._ellipse_color(ann),
                width=2,
                dash=self._ellipse_dash(ann),
            )
            self.canvas_ovals.append(oid)
        if ann['not_on_ir']:
            self._refresh_ir_panel()
        self._update_status()

    def _new_oval_bbox(self, cx0, cy0, cx1, cy1):
        x0, y0 = self._canvas_to_img(min(cx0, cx1), min(cy0, cy1))
        x1, y1 = self._canvas_to_img(max(cx0, cx1), max(cy0, cy1))
        iw, ih = self.orig_img.size
        return self._limit_edit_bbox((max(0.0, x0), max(0.0, y0), min(iw - 1.0, x1), min(ih - 1.0, y1)))

    # ===================================================== IR localizer ===

    def _bscan_x_to_ir_xy(self, img_x: float) -> tuple[float, float] | None:
        if self._ir_img is None or self.orig_img is None:
            return None
        e2e_xy = self._e2e_ir_xy_for_fname(self.images[self.idx], img_x)
        if e2e_xy is not None:
            return e2e_xy

        bscan_w, _ = self.orig_img.size
        ir_w, ir_h = self._ir_img.size
        if self._bscan_content_bounds is None:
            bx0, bx1 = 0.0, float(bscan_w - 1)
        else:
            bx0, bx1 = self._bscan_content_bounds
        frac = max(0.0, min(1.0, (img_x - bx0) / max(1.0, bx1 - bx0)))
        if self._ir_scan_line is None:
            ix = frac * (ir_w - 1)
            iy = ir_h / 2.0
            return max(0.0, min(ir_w - 1, ix)), max(0.0, min(ir_h - 1, iy))
        m, b, x0, x1 = self._ir_scan_line
        ix = x0 + frac * (x1 - x0)
        iy = m * ix + b
        return max(0.0, min(ir_w - 1, ix)), max(0.0, min(ir_h - 1, iy))

    def _update_ir_cursor_from_canvas(self, canvas_x: float, canvas_y: float):
        if not self._is_ir_scan or self.orig_img is None:
            return
        img_x, img_y = self._canvas_to_img(canvas_x, canvas_y)
        iw, ih = self.orig_img.size
        if not (0 <= img_x <= iw and 0 <= img_y <= ih):
            return
        cursor_xy = self._bscan_x_to_ir_xy(img_x)
        if cursor_xy is None:
            return
        self._last_cursor_img_x = img_x
        self._ir_cursor_xy = cursor_xy
        self._refresh_ir_panel()

    def _on_motion(self, event):
        self._update_annotation_zoom_from_canvas(event.x, event.y)
        self._update_ir_cursor_from_canvas(event.x, event.y)

    # ======================================================= Zoom / Pan ===

    def _on_scroll(self, event):
        factor = 1.1 if (getattr(event, 'delta', 0) > 0 or event.num == 4) else 0.9
        mx, my = event.x, event.y
        ix, iy = self._canvas_to_img(mx, my)
        self.zoom = max(0.1, min(10.0, self.zoom * factor))
        ncx, ncy = self._img_to_canvas(ix, iy)
        self.offset_x += mx - ncx
        self.offset_y += my - ncy
        self._redraw()

    def _on_pan_start(self, event):
        self._pan_start = (event.x - self.offset_x, event.y - self.offset_y)

    def _on_pan(self, event):
        if self._pan_start:
            self.offset_x = event.x - self._pan_start[0]
            self.offset_y = event.y - self._pan_start[1]
            self._redraw()

    def _on_pan_end(self, _event):
        self._pan_start = None

    # ========================================================== Actions ===

    def undo(self):
        if not self.ellipses:
            return
        self.ellipses.pop()
        if self._selected_idx >= len(self.ellipses):
            self._selected_idx = -1
        if self.canvas_ovals:
            self.canvas.delete(self.canvas_ovals.pop())
        self._unsaved = True
        self._redraw()
        self._update_status()

    def clear_all(self):
        for oid in self.canvas_ovals:
            self.canvas.delete(oid)
        self.canvas_ovals = []
        self.ellipses = []
        self._selected_idx = -1
        self.show_overlay = True
        self._replace_existing_mask = True
        self._unsaved = True
        self._redraw()
        self._update_status()

    def delete_selected_ellipse(self):
        if not self.modify_mode.get():
            self.info_var.set("Press M to enter Modify mode, then select an ellipse to delete.")
            return
        if not self._valid_selected_idx():
            self.info_var.set("No selected ellipse to delete.")
            return
        removed_idx = self._selected_idx
        self.ellipses.pop(removed_idx)
        self._selected_idx = -1
        self._move_idx = -1
        self._edit_action = None
        self._resize_handle = None
        self._resize_start_bbox = None
        self._unsaved = True
        self._redraw()
        self._update_status()
        self.info_var.set(f"Deleted ellipse #{removed_idx + 1}.")

    def show_shortcut_help(self):
        messagebox.showinfo(
            "View shortcuts",
            "These three views are toggled from the keyboard:\n\n"
            "H / T  —  Hide/show the vessel overlay on the B-scan.\n\n"
            "P  —  Toggle the zoomed IR inset. When on, it follows the\n"
            "        cursor and magnifies the IR/en-face view.\n\n"
            "Q  —  Toggle the zoomed annotation inset. When on, it follows\n"
            "        the cursor and magnifies the B-scan with your\n"
            "        annotations, including the ellipse you are drawing.\n\n"
            "Vessel flags (apply to the next ellipse, or to the selected\n"
            "one in modify mode):\n"
            "I  —  Only IR: seen on IR, not resolvable on the B-scan\n"
            "        (dashed outline).\n"
            "N  —  Not on IR: seen on the B-scan but not on IR (dotted\n"
            "        outline); a cross marks its position on the IR view.",
        )

    def toggle_overlay(self):
        if self._overlay_mask_for_display() is None:
            self.info_var.set("No saved mask or current ellipse to overlay yet.")
            return
        self.show_overlay = not self.show_overlay
        self._redraw()
        self.info_var.set("Overlay on." if self.show_overlay else "Overlay off.")

    def toggle_ir_zoom_overlay(self):
        if not (self._is_ir_scan and self._ir_img is not None):
            self.info_var.set("No IR panel available for this image.")
            return
        self.show_ir_zoom_overlay = not self.show_ir_zoom_overlay
        self._refresh_ir_panel()
        self.info_var.set(
            "IR zoom overlay on. Move over the B-scan to update it."
            if self.show_ir_zoom_overlay else
            "IR zoom overlay off."
        )

    def toggle_annotation_zoom_overlay(self):
        if self.orig_img is None:
            return
        self.show_annotation_zoom_overlay = not self.show_annotation_zoom_overlay
        if self.show_annotation_zoom_overlay and self._annotation_zoom_center_img is None:
            iw, ih = self.orig_img.size
            self._annotation_zoom_center_img = (iw / 2.0, ih / 2.0)
        if self.show_annotation_zoom_overlay:
            self._draw_annotation_zoom_overlay()
            self.info_var.set("Annotation zoom overlay on. Move over the B-scan to update it.")
        else:
            self.canvas.delete('annotation_zoom')
            self._annotation_zoom_photo = None
            self.info_var.set("Annotation zoom overlay off.")

    def copy_prev_annotation(self):
        """Copy ellipses from the previous scan (idx-1) onto the current scan."""
        if self.idx == 0:
            self.info_var.set("No previous scan to copy from.")
            return

        prev_idx = self.idx - 1
        prev_ellipses = self._ellipse_history.get(prev_idx)

        if not prev_ellipses:
            self.info_var.set(
                "Previous scan has no in-session ellipses. "
                "Navigate there first, draw ellipses, then come back and press Ctrl+P."
            )
            return

        self.ellipses = list(prev_ellipses)
        self._unsaved = True
        self._redraw()
        self._update_status()
        self.info_var.set(f"Copied {len(self.ellipses)} ellipse(s) from previous scan — adjust and save.")

    def save_mask(self) -> str:
        fname = self.images[self.idx]
        iw, ih = self.orig_img.size

        normalized = [self._normalize_ellipse(ann) for ann in self.ellipses]
        lower = self._current_onl_row()
        if lower is None:
            messagebox.showerror("ONL boundary unavailable", "The scan was not saved because its ONL depth limit is unavailable.")
            return ''
        for ann in normalized:
            bbox = self._limit_edit_bbox(ann['bbox'])
            if bbox is None:
                messagebox.showerror("Oval outside ONL", "Move the oval above the ONL boundary before saving.")
                return ''
            ann['bbox'] = bbox
        label_mask = self._build_label_mask_for_annotations((iw, ih), normalized)
        from ir_bscan_proposals import clip_label_mask_to_onl
        label_mask = clip_label_mask_to_onl(label_mask, lower)

        label_mask_path = self._label_mask_path_for_fname(fname)
        annotation_path = self._annotation_path_for_fname(fname)
        # Saved paletted so it is visible when opened; the stored indices (0..6)
        # are unchanged, so training and the binary-footprint loader still work.
        _to_paletted_label_image(label_mask).save(label_mask_path)
        # Only the merged label mask is kept now; drop any binary/only-IR files a
        # previous save left behind so the folder does not carry stale masks.
        for stale in self._obsolete_mask_paths_for_fname(fname):
            try:
                if os.path.exists(stale):
                    os.remove(stale)
            except OSError:
                pass
        with open(annotation_path, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'labels': _labels_metadata(),
                    'ellipses': normalized,
                },
                f,
                indent=2,
            )
        bscan_path = self._export_current_annotated_bscan()
        self.existing_mask = label_mask.point(lambda v: 255 if v else 0).convert('L')
        self.ellipses = normalized
        self._not_on_ir_cache.pop(fname, None)
        self._replace_existing_mask = False
        self._unsaved = False
        self.info_var.set(f"Saved labels → {label_mask_path} | B-scan → {bscan_path}")
        self._update_status()
        self._move_e2e_to_done_if_complete()
        return label_mask_path

    def _autosave_if_needed(self):
        if self._unsaved:
            return bool(self.save_mask())
        return True

    def _leave_current(self):
        """Save current edits, then remember their constrained coordinates."""
        if not self._autosave_if_needed():
            return False
        self._ellipse_history[self.idx] = [self._normalize_ellipse(ann) for ann in self.ellipses]
        return True

    def _e2e_is_complete(self) -> bool:
        return self._e2e_geo is not None and bool(self.images) and all(
            self._has_saved_mask(i) for i in range(len(self.images))
        )

    def _export_completed_e2e_annotations(self) -> str | None:
        if self._e2e_geo is None:
            return None
        e2e_path = self._e2e_geo.get('path')
        if not e2e_path:
            return None

        out_dir = self.volume_dir
        os.makedirs(out_dir, exist_ok=True)

        manifest = {
            'source_e2e': os.path.abspath(e2e_path),
            'labels': _labels_metadata(),
            'scans': [],
        }

        for img_idx, fname in enumerate(self.images):
            bscan_img, _ir_img = self._load_training_image_parts(fname)
            annotations = self._load_annotation_json(fname)
            annotations = [self._normalize_ellipse(ann) for ann in annotations]
            label_mask = self._build_label_mask_for_annotations(
                bscan_img.size,
                annotations,
            )
            if self._onl_surface is not None:
                from ir_bscan_proposals import clip_label_mask_to_onl
                label_mask = clip_label_mask_to_onl(label_mask, self._onl_surface[img_idx])

            scan_name = f"bscan_{img_idx:04d}"
            overlay_path = os.path.join(out_dir, f"{scan_name}_overlay.jpg")
            mask_json_path = os.path.join(out_dir, f"{scan_name}_mask.json")

            self._make_annotation_overlay(bscan_img, annotations).save(
                overlay_path,
                quality=95,
                subsampling=0,
            )

            mask_payload = {
                'source_e2e': os.path.abspath(e2e_path),
                'source_image': fname,
                'scan_index': img_idx,
                'image_size': {'width': bscan_img.size[0], 'height': bscan_img.size[1]},
                'labels': _labels_metadata(),
                'ellipses': annotations,
                'label_mask_rle': self._rle_encode_mask(label_mask),
            }
            with open(mask_json_path, 'w', encoding='utf-8') as f:
                json.dump(mask_payload, f, indent=2)

            manifest['scans'].append({
                'scan_index': img_idx,
                'source_image': fname,
                'overlay_jpeg': os.path.basename(overlay_path),
                'mask_json': os.path.basename(mask_json_path),
            })

        manifest_path = os.path.join(out_dir, 'manifest.json')
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2)
        return out_dir

    def _move_e2e_to_done_if_complete(self):
        if not self._e2e_is_complete():
            return
        src = self._e2e_geo.get('path') if self._e2e_geo else None
        if not src or not os.path.exists(src):
            return

        export_dir = self._export_completed_e2e_annotations()

        os.makedirs(DONE_DIR, exist_ok=True)
        done_abs = os.path.abspath(DONE_DIR)
        src_abs = os.path.abspath(src)
        if os.path.dirname(src_abs) == done_abs:
            return

        base = os.path.basename(src_abs)
        dest = os.path.join(DONE_DIR, base)
        if os.path.exists(dest):
            stem, ext = os.path.splitext(base)
            counter = 1
            while True:
                candidate = os.path.join(DONE_DIR, f"{stem}_{counter}{ext}")
                if not os.path.exists(candidate):
                    dest = candidate
                    break
                counter += 1

        try:
            moved_to = shutil.move(src_abs, dest)
            self._e2e_geo['path'] = os.path.abspath(moved_to)
            export_msg = f" Exported annotations to {export_dir}." if export_dir else ""
            self.info_var.set(f"E2E complete.{export_msg} Moved scan to {moved_to}")
        except Exception as exc:
            self.info_var.set(f"E2E complete, but could not move scan to Done: {exc}")

    def back_to_ir(self):
        """Edit the IR labels, keeping the current B-scan and its annotations."""
        if self._e2e_geo is None:
            return
        if not self._leave_current():
            return
        self.root.withdraw()
        try:
            from ir_vessel_label_gui import run_ir_vessel_label_gui
            confirmed = run_ir_vessel_label_gui(self._e2e_geo['path'])
        except Exception as exc:
            self.root.deiconify()
            messagebox.showerror("Could not open IR editor", str(exc), parent=self.root)
        else:
            self.info_var.set(
                "IR labels updated. Returned to the same B-scan." if confirmed
                else "Returned to B-scan annotation; saved IR labels kept."
            )
        finally:
            self.root.deiconify()
            self.root.lift()
            self._ir_label_mask = self._load_ir_label_mask()
            self._update_thumbnails()
            self._redraw()
            self._update_status()

    def save_and_next(self):
        if self.save_mask():
            self.next_image()

    def save_all_and_exit(self):
        """Save everything and close the annotator.

        Scans you already navigated away from were autosaved when you left them
        (`_leave_current`), so the only annotations still in memory are the scan
        on screen. Flush that one, run the completion export/move if this e2e is
        now fully annotated, then destroy the window -- which ends the Tk main
        loop and returns from `main`.
        """
        n = len(getattr(self, "images", []) or [])
        if not messagebox.askokcancel(
            "Save all and exit",
            f"Save the current scan and close the annotator?\n\n"
            f"Scan {self.idx + 1} of {n} will be written; earlier scans were "
            f"already saved when you moved past them.",
        ):
            return
        if not self._leave_current():
            return
        self._move_e2e_to_done_if_complete()
        self.root.destroy()

    def next_image(self):
        if not self._leave_current():
            return
        next_idx = self._neighbor_idx(+1)
        if next_idx is not None:
            self.idx = next_idx
            self._unsaved = False
            self._load_image()
        else:
            self.info_var.set("No more unannotated scans after this one.")
            self._move_e2e_to_done_if_complete()

    def prev_image(self):
        if not self._leave_current():
            return
        prev_idx = self._neighbor_idx(-1)
        if prev_idx is not None:
            self.idx = prev_idx
            self._unsaved = False
            self._load_image()
        else:
            self.info_var.set("No previous unannotated scan.")


def main():
    parser = argparse.ArgumentParser(description="Manual OCT B-scan vessel annotation GUI")
    parser.add_argument(
        'paths',
        nargs='*',
        help="Optional image directory and/or .e2e file. Existing positional image_dir usage is preserved.",
    )
    parser.add_argument(
        '--e2e',
        default=None,
        help="Original Heidelberg .e2e file used for exact IR/B-scan localization.",
    )
    parser.add_argument(
        '--skip-ir-label',
        action='store_true',
        help="Skip the first-stage IR threshold/artery-vein labeling GUI.",
    )
    args = parser.parse_args()

    image_dir = TRAINING_DIR
    e2e_path = args.e2e
    for path in args.paths:
        if path.lower().endswith('.e2e'):
            e2e_path = path
        else:
            image_dir = path

    root = tk.Tk()
    root.withdraw()
    if e2e_path is None:
        selected = filedialog.askopenfilename(
            title="Select OCT scan to annotate",
            initialdir=DATASET_DIR if os.path.isdir(DATASET_DIR) else BASE_DIR,
            filetypes=[
                ("Heidelberg E2E scans", "*.e2e *.E2E"),
                ("All files", "*"),
            ],
        )
        if not selected:
            root.destroy()
            return
        e2e_path = selected

    # Decide reuse vs restart once, right after the E2E is chosen, so the choice
    # governs both stages (IR labeling and B-scan annotation) instead of a dialog
    # appearing between the two GUIs.
    restart = False
    if e2e_path is not None:
        ir_prior, n_bscans = _e2e_prior_annotation_counts(e2e_path)
        if ir_prior or n_bscans:
            parts = []
            if ir_prior:
                parts.append("the IR/en-face view")
            if n_bscans:
                parts.append(f"{n_bscans} B-scan(s)")
            what = " and ".join(parts)
            root.deiconify()
            root.lift()
            root.attributes('-topmost', True)
            root.update()
            reuse = messagebox.askyesno(
                "Previous annotations found",
                f"This scan set was already annotated ({what}).\n\n"
                "Reuse the existing annotations?\n\n"
                "Yes = keep them and edit as needed.\n"
                "No = restart from scratch: the IR stage opens unlabelled and "
                "B-scans start with fresh IR vessel proposals (old masks are replaced as you re-save).",
                default=messagebox.YES,
                parent=root,
            )
            root.attributes('-topmost', False)
            restart = not reuse
    root.destroy()

    if e2e_path is not None and not args.skip_ir_label:
        try:
            from ir_vessel_label_gui import run_ir_vessel_label_gui
            run_ir_vessel_label_gui(e2e_path, restart=restart)
        except Exception as exc:
            warn_root = tk.Tk()
            warn_root.withdraw()
            messagebox.showwarning(
                "IR labeling skipped",
                f"Could not open the IR vessel labeling GUI.\n\n{exc}\n\n"
                "Continuing to B-scan annotation.",
            )
            warn_root.destroy()

    root = tk.Tk()
    total_w = CANVAS_W + IR_THUMB_W + THUMB_W + 30
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.geometry(f"{max(total_w, screen_w)}x{max(CANVAS_H + 120, screen_h)}+0+0")
    root.resizable(True, True)
    root.attributes('-fullscreen', True)
    VesselAnnotator(root, image_dir, e2e_path=e2e_path, restart_all=restart)
    root.mainloop()


if __name__ == '__main__':
    main()
