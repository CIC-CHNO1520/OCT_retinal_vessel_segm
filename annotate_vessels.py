"""
Manual retinal vessel annotation tool for OCT B-scans.

Controls:
  Click + drag        : Draw new ellipse
  Click ellipse+drag  : Move existing ellipse
  Scroll wheel        : Zoom in/out
  Middle drag         : Pan
  Ctrl+Z              : Undo last ellipse
  Ctrl+S              : Save mask
  ← / →               : Previous / next image (auto-saves)
  Space               : Save & next
  T                   : Toggle mask overlay (blue)
  P                   : Copy ellipses from previous scan
"""

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk, ImageEnhance
import os
import sys

CANVAS_W = 1100
CANVAS_H = 680
THUMB_W  = 210        # width of each side panel
IR_THUMB_W = THUMB_W * 2
IR_SPLIT_W = 496
IR_CROP_BOTTOM = 100
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training')
MASK_DIR = os.path.join(TRAINING_DIR, 'masks')
ANNOTATED_BSCAN_DIR = os.path.join(TRAINING_DIR, 'Annotated_Bscan')


class VesselAnnotator:
    def __init__(self, root: tk.Tk, image_dir: str):
        self.root = root
        self.root.title("OCT Retinal Vessel Annotator")
        self.image_dir = image_dir
        self.mask_dir = MASK_DIR
        os.makedirs(self.mask_dir, exist_ok=True)
        os.makedirs(ANNOTATED_BSCAN_DIR, exist_ok=True)

        self.images = self._discover_images(image_dir)
        if not self.images:
            messagebox.showerror("No images", f"No images found in {image_dir}")
            root.destroy()
            return

        first_idx = self._find_unannotated_from(-1, +1)
        if first_idx is None:
            messagebox.showinfo(
                "All annotated",
                f"All {len(self.images)} training image(s) already have saved masks."
            )
            root.destroy()
            return

        # Current image state
        self.idx = first_idx
        self.orig_img: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None

        # Zoom & pan
        self.zoom = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self._pan_start = None

        # Brightness/contrast
        self.brightness = tk.DoubleVar(value=1.0)
        self.contrast = tk.DoubleVar(value=1.0)

        # Ellipses in image-space [(x1,y1,x2,y2), ...]
        self.ellipses: list[tuple[int, int, int, int]] = []
        self.canvas_ovals: list[int] = []

        # Draw-new state
        self._drag_start_canvas = None
        self._drag_item: int | None = None

        # Move-existing state
        self._move_idx: int = -1
        self._move_offset: tuple[float, float] = (0.0, 0.0)

        # Overlay
        self.show_overlay = False
        self.existing_mask: Image.Image | None = None

        # Per-image ellipse history {idx: [(x1,y1,x2,y2),...]}
        # Populated on navigation so 'P' can restore from idx-1
        self._ellipse_history: dict[int, list] = {}

        self._unsaved = False

        # Thumbnail PhotoImage refs (must be kept alive)
        self._prev_photo: ImageTk.PhotoImage | None = None
        self._next_photo: ImageTk.PhotoImage | None = None

        # IR+Bscan split state
        self._is_ir_scan = False
        self._ir_img: Image.Image | None = None
        self._ir_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._load_image()

    # ================================================================ UI ===

    def _build_ui(self):
        self.root.columnconfigure(0, weight=0)   # left thumb
        self.root.columnconfigure(1, weight=1)   # main canvas
        self.root.columnconfigure(2, weight=0)   # right thumb
        self.root.rowconfigure(1, weight=1)

        # ---- Toolbar (spans all 3 columns) ----
        toolbar = tk.Frame(self.root, bd=1, relief=tk.RAISED)
        toolbar.grid(row=0, column=0, columnspan=3, sticky='ew', padx=2, pady=2)

        tk.Button(toolbar, text="◀ Prev", width=8, command=self.prev_image).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Next ▶", width=8, command=self.next_image).pack(side=tk.LEFT, padx=2)
        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Button(toolbar, text="Undo (Ctrl+Z)", command=self.undo).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Clear All", command=self.clear_all).pack(side=tk.LEFT, padx=2)
        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Button(toolbar, text="Toggle Overlay (T)", command=self.toggle_overlay).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Copy Prev (P)", bg='#8e44ad', fg='white',
                  command=self.copy_prev_annotation).pack(side=tk.LEFT, padx=2)
        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Button(toolbar, text="Save Mask (Ctrl+S)", bg='#2ecc71', fg='white',
                  font=('Arial', 10, 'bold'), command=self.save_mask).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Save & Next [Space]", bg='#27ae60', fg='white',
                  command=self.save_and_next).pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill='y', padx=4)
        tk.Label(toolbar, text="Brightness:").pack(side=tk.LEFT, padx=2)
        tk.Scale(toolbar, variable=self.brightness, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=90, command=lambda _: self._redraw()).pack(side=tk.LEFT)
        tk.Label(toolbar, text="Contrast:").pack(side=tk.LEFT, padx=2)
        tk.Scale(toolbar, variable=self.contrast, from_=0.3, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, length=90, command=lambda _: self._redraw()).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Loading...")
        tk.Label(toolbar, textvariable=self.status_var, anchor='e').pack(side=tk.RIGHT, padx=8)

        # ---- Left panel: previous scan ----
        self._prev_panel = self._make_side_panel(col=0, header="◀ PREV", click_cmd=self.prev_image)

        # ---- Main canvas ----
        canvas_frame = tk.Frame(self.root, bg='#1a1a1a')
        canvas_frame.grid(row=1, column=1, sticky='nsew')
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, bg='#1a1a1a', cursor='crosshair',
                                width=CANVAS_W, height=CANVAS_H)
        self.canvas.grid(row=0, column=0, sticky='nsew')

        # ---- Right panel: next scan ----
        self._next_panel = self._make_side_panel(col=2, header="NEXT ▶", click_cmd=self.next_image)

        # ---- Bottom status bar (spans all columns) ----
        self.info_var = tk.StringVar(
            value="Click inside ellipse+drag: move | Click empty+drag: draw | Scroll: zoom | Middle: pan | P: copy prev"
        )
        tk.Label(self.root, textvariable=self.info_var, bd=1, relief=tk.SUNKEN, anchor='w').grid(
            row=2, column=0, columnspan=3, sticky='ew')

        # ---- Bindings ----
        self.canvas.bind('<ButtonPress-1>',   self._on_press)
        self.canvas.bind('<B1-Motion>',        self._on_drag)
        self.canvas.bind('<ButtonRelease-1>',  self._on_release)
        self.canvas.bind('<MouseWheel>',       self._on_scroll)
        self.canvas.bind('<Button-4>',         self._on_scroll)
        self.canvas.bind('<Button-5>',         self._on_scroll)
        self.canvas.bind('<ButtonPress-2>',    self._on_pan_start)
        self.canvas.bind('<B2-Motion>',        self._on_pan)
        self.canvas.bind('<ButtonRelease-2>',  self._on_pan_end)

        self.root.bind('<Left>',    lambda _: self.prev_image())
        self.root.bind('<Right>',   lambda _: self.next_image())
        self.root.bind('<Control-z>', lambda _: self.undo())
        self.root.bind('<Control-s>', lambda _: self.save_mask())
        self.root.bind('<space>',   lambda _: self.save_and_next())
        self.root.bind('<t>',       lambda _: self.toggle_overlay())
        self.root.bind('<T>',       lambda _: self.toggle_overlay())
        self.root.bind('<p>',       lambda _: self.copy_prev_annotation())
        self.root.bind('<P>',       lambda _: self.copy_prev_annotation())

    def _make_side_panel(self, col: int, header: str, click_cmd) -> dict:
        """Create a side thumbnail panel; return dict of widget refs."""
        frame = tk.Frame(self.root, bg='#111', width=THUMB_W)
        frame.grid(row=1, column=col, sticky='nsew', padx=2)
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

    # ============================================================== Load ===

    @staticmethod
    def _is_ir_bscan_file(fname: str) -> bool:
        parts = fname.replace('\\', '/').split('/')
        return 'IR_Bscan' in parts or 'IR_Bscan' in os.path.basename(fname)

    @staticmethod
    def _discover_images(image_dir: str) -> list[str]:
        """Return image paths relative to image_dir, excluding the masks folder."""
        images: list[str] = []
        for root, dirs, files in os.walk(image_dir):
            dirs[:] = [d for d in dirs if d != 'masks' and not d.startswith('.')]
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

    def _mask_path_for_fname(self, fname: str) -> str:
        stem = os.path.splitext(os.path.basename(fname))[0]
        return os.path.join(self.mask_dir, f'{stem}_mask.png')

    def _annotated_bscan_path_for_fname(self, fname: str) -> str:
        stem = os.path.splitext(os.path.basename(fname))[0]
        return os.path.join(ANNOTATED_BSCAN_DIR, f'{stem}.png')

    def _has_saved_mask(self, img_idx: int) -> bool:
        return os.path.exists(self._mask_path_for_fname(self.images[img_idx]))

    def _find_unannotated_from(self, start_idx: int, step: int) -> int | None:
        i = start_idx + step
        while 0 <= i < len(self.images):
            if not self._has_saved_mask(i):
                return i
            i += step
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
        img = Image.open(self._image_path_for_name(fname))
        if self._is_ir_bscan_file(fname):
            ir_img, bscan_img = self._split_ir_bscan(img)
            return bscan_img, ir_img
        return img.convert('L'), None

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

    def _load_image(self):
        fname = self.images[self.idx]
        self.orig_img, self._ir_img = self._load_training_image_parts(fname)
        self._is_ir_scan = self._ir_img is not None
        self._ir_photo = None

        self.ellipses = []
        self.canvas_ovals = []
        self.show_overlay = False
        self._unsaved = False

        mask_path = self._mask_path_for_fname(fname)
        self.existing_mask = self._load_mask_image(mask_path, self.orig_img.size)

        self._fit_to_canvas()
        self._redraw()
        self._update_status()
        self._update_thumbnails()

    def _fit_to_canvas(self):
        w, h = self.orig_img.size
        self.zoom = min(CANVAS_W / w, CANVAS_H / h)
        self.offset_x = (CANVAS_W - int(w * self.zoom)) // 2
        self.offset_y = (CANVAS_H - int(h * self.zoom)) // 2

    def _update_status(self):
        fname = self.images[self.idx]
        mask_tag = " [MASK ✓]" if self.existing_mask else " [no mask]"
        unsaved_tag = " ● UNSAVED" if self._unsaved else ""
        self.status_var.set(
            f"[{self.idx+1}/{len(self.images)}] {fname}{mask_tag}{unsaved_tag} | {len(self.ellipses)} ellipse(s)"
        )
        self.root.title(f"{'* ' if self._unsaved else ''}OCT Retinal Vessel Annotator")

    # ======================================================== Thumbnails ===

    def _make_thumb(self, img_idx: int) -> ImageTk.PhotoImage:
        """Render image at img_idx as a THUMB_W-wide thumbnail with mask overlay."""
        fname = self.images[img_idx]
        gray, _ir = self._load_training_image_parts(fname)
        img = gray.convert('RGB')

        mask_path = self._mask_path_for_fname(fname)
        mask = self._load_mask_image(mask_path, img.size)
        if mask is not None:
            red = Image.new('RGB', img.size, (220, 60, 60))
            img = Image.composite(red, img, mask)

        # Also draw in-memory ellipses if this idx is in history
        if img_idx in self._ellipse_history and self._ellipse_history[img_idx]:
            draw = ImageDraw.Draw(img)
            for (x1, y1, x2, y2) in self._ellipse_history[img_idx]:
                draw.ellipse([x1, y1, x2, y2], outline=(255, 80, 80), width=3)

        w, h = img.size
        scale = THUMB_W / w
        thumb = img.resize((THUMB_W, max(1, int(h * scale))), Image.LANCZOS)
        return ImageTk.PhotoImage(thumb)

    def _make_ir_thumb(self) -> ImageTk.PhotoImage | None:
        if self._ir_img is None:
            return None
        img = self._ir_img.convert('RGB')
        w, h = img.size
        scale = IR_THUMB_W / max(1, w)
        thumb = img.resize((IR_THUMB_W, max(1, int(h * scale))), Image.LANCZOS)
        return ImageTk.PhotoImage(thumb)

    def _update_thumbnails(self):
        # Previous
        if self._is_ir_scan and self._ir_img is not None:
            self._prev_photo = None
            self._ir_photo = self._make_ir_thumb()
            self._prev_panel['frame'].config(width=IR_THUMB_W)
            self._prev_panel['header'].config(text='IR', fg='#d6eaf8')
            self._prev_panel['img'].config(image=self._ir_photo)
            self._prev_panel['img'].bind('<Button-1>', lambda _: None)
            self._prev_panel['name'].config(text=f"IR view\n{self.images[self.idx]}")
            self._prev_panel['mask'].config(text='reference only', fg='#777')
        elif (prev_idx := self._find_unannotated_from(self.idx, -1)) is not None:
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
        if (next_idx := self._find_unannotated_from(self.idx, +1)) is not None:
            self._next_photo = self._make_thumb(next_idx)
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
        if self.show_overlay and self.existing_mask is not None:
            overlay = Image.new('RGB', img.size, (0, 80, 255))
            img = Image.composite(overlay, img, self.existing_mask)
        return img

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

        for (ix1, iy1, ix2, iy2) in self.ellipses:
            cx1, cy1 = self._img_to_canvas(ix1, iy1)
            cx2, cy2 = self._img_to_canvas(ix2, iy2)
            oid = self.canvas.create_oval(cx1, cy1, cx2, cy2, outline='red', width=2)
            self.canvas_ovals.append(oid)

    # ================================================== Coord conversions ===

    def _canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx - self.offset_x) / self.zoom, (cy - self.offset_y) / self.zoom

    def _img_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        return ix * self.zoom + self.offset_x, iy * self.zoom + self.offset_y

    # ===================================================== Drawing tool ====

    def _hit_ellipse(self, cx: float, cy: float) -> int:
        """Topmost ellipse containing canvas point, or -1."""
        ix, iy = self._canvas_to_img(cx, cy)
        for i in range(len(self.ellipses) - 1, -1, -1):
            x1, y1, x2, y2 = self.ellipses[i]
            ecx, ecy = (x1 + x2) / 2, (y1 + y2) / 2
            a, b = (x2 - x1) / 2, (y2 - y1) / 2
            if a > 0 and b > 0 and ((ix - ecx) / a) ** 2 + ((iy - ecy) / b) ** 2 <= 1.0:
                return i
        return -1

    def _on_press(self, event):
        hit = self._hit_ellipse(event.x, event.y)
        if hit >= 0:
            self._move_idx = hit
            x1, y1, x2, y2 = self.ellipses[hit]
            click_ix, click_iy = self._canvas_to_img(event.x, event.y)
            self._move_offset = (click_ix - (x1 + x2) / 2, click_iy - (y1 + y2) / 2)
            self.canvas.itemconfig(self.canvas_ovals[hit], outline='orange', width=3)
        else:
            self._move_idx = -1
            self._drag_start_canvas = (event.x, event.y)
            self._drag_item = self.canvas.create_oval(
                event.x, event.y, event.x, event.y, outline='yellow', width=2, dash=(6, 3)
            )

    def _on_drag(self, event):
        if self._move_idx >= 0:
            ix, iy = self._canvas_to_img(event.x, event.y)
            ox, oy = self._move_offset
            x1, y1, x2, y2 = self.ellipses[self._move_idx]
            hw, hh = (x2 - x1) / 2, (y2 - y1) / 2
            iw, ih = self.orig_img.size
            ncx = max(hw, min(iw - hw, ix - ox))
            ncy = max(hh, min(ih - hh, iy - oy))
            self.ellipses[self._move_idx] = (
                int(ncx - hw), int(ncy - hh), int(ncx + hw), int(ncy + hh)
            )
            cx1, cy1 = self._img_to_canvas(ncx - hw, ncy - hh)
            cx2, cy2 = self._img_to_canvas(ncx + hw, ncy + hh)
            self.canvas.coords(self.canvas_ovals[self._move_idx], cx1, cy1, cx2, cy2)
        elif self._drag_item and self._drag_start_canvas:
            x0, y0 = self._drag_start_canvas
            self.canvas.coords(self._drag_item, x0, y0, event.x, event.y)

    def _on_release(self, event):
        if self._move_idx >= 0:
            self.canvas.itemconfig(self.canvas_ovals[self._move_idx], outline='red', width=2)
            self._move_idx = -1
            self._unsaved = True
            self._update_status()
            return

        if self._drag_item:
            self.canvas.delete(self._drag_item)
            self._drag_item = None

        if not self._drag_start_canvas:
            return

        x0, y0 = self._drag_start_canvas
        x1, y1 = event.x, event.y
        self._drag_start_canvas = None

        if abs(x1 - x0) < 4 and abs(y1 - y0) < 4:
            return

        ix0, iy0 = self._canvas_to_img(min(x0, x1), min(y0, y1))
        ix1, iy1 = self._canvas_to_img(max(x0, x1), max(y0, y1))
        iw, ih = self.orig_img.size
        ix0 = max(0, min(iw - 1, ix0))
        iy0 = max(0, min(ih - 1, iy0))
        ix1 = max(0, min(iw, ix1))
        iy1 = max(0, min(ih, iy1))

        self.ellipses.append((int(ix0), int(iy0), int(ix1), int(iy1)))
        self._unsaved = True

        cx0, cy0 = self._img_to_canvas(int(ix0), int(iy0))
        cx1, cy1 = self._img_to_canvas(int(ix1), int(iy1))
        oid = self.canvas.create_oval(cx0, cy0, cx1, cy1, outline='red', width=2)
        self.canvas_ovals.append(oid)
        self._update_status()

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
        if self.canvas_ovals:
            self.canvas.delete(self.canvas_ovals.pop())
        self._update_status()

    def clear_all(self):
        for oid in self.canvas_ovals:
            self.canvas.delete(oid)
        self.canvas_ovals = []
        self.ellipses = []
        self._update_status()

    def toggle_overlay(self):
        if self.existing_mask is None:
            self.info_var.set("No saved mask for this image yet.")
            return
        self.show_overlay = not self.show_overlay
        self._redraw()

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
                "Navigate there first, draw ellipses, then come back and press P."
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

        if self.existing_mask is not None and self.show_overlay:
            mask = self.existing_mask.copy()
        else:
            mask = Image.new('L', (iw, ih), 0)

        draw = ImageDraw.Draw(mask)
        for (x1, y1, x2, y2) in self.ellipses:
            draw.ellipse([x1, y1, x2, y2], fill=255)

        mask_path = self._mask_path_for_fname(fname)
        mask.save(mask_path)
        bscan_path = self._export_current_annotated_bscan()
        self.existing_mask = mask.copy()
        self._unsaved = False
        self.info_var.set(f"Saved mask → {mask_path} | B-scan → {bscan_path}")
        self._update_status()
        return mask_path

    def _autosave_if_needed(self):
        if self._unsaved and self.ellipses:
            self.save_mask()

    def _leave_current(self):
        """Store current ellipses in history, then autosave."""
        self._ellipse_history[self.idx] = list(self.ellipses)
        self._autosave_if_needed()

    def save_and_next(self):
        self.save_mask()
        self.next_image()

    def next_image(self):
        self._leave_current()
        next_idx = self._find_unannotated_from(self.idx, +1)
        if next_idx is not None:
            self.idx = next_idx
            self._unsaved = False
            self._load_image()
        else:
            self.info_var.set("No more unannotated scans after this one.")

    def prev_image(self):
        self._leave_current()
        prev_idx = self._find_unannotated_from(self.idx, -1)
        if prev_idx is not None:
            self.idx = prev_idx
            self._unsaved = False
            self._load_image()
        else:
            self.info_var.set("No previous unannotated scan.")


def main():
    image_dir = sys.argv[1] if len(sys.argv) > 1 else TRAINING_DIR
    root = tk.Tk()
    total_w = CANVAS_W + THUMB_W * 2 + 20
    root.geometry(f"{total_w}x{CANVAS_H + 120}")
    root.resizable(True, True)
    VesselAnnotator(root, image_dir)
    root.mainloop()


if __name__ == '__main__':
    main()
