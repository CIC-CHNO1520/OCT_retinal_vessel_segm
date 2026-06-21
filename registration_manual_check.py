#!/usr/bin/env python3
"""
Manual B-scan ↔ IR correspondence tool.

Workflow (one pair per vessel crossing):
  1. Click on the vessel in the B-scan  → pending point (white circle)
     Moving the cursor on the B-scan shows a yellow crosshair on the IR
     at the EXPECTED position from the transform (open circle = expected).
  2. Click on the corresponding vessel in the IR → pair confirmed.
     Both dots appear in the same colour.  The gap between the open circle
     (expected) and the filled dot (actual) shows the registration error.

Controls
--------
  click B-scan          mark vessel position (step 1)
  click IR              confirm correspondence (step 2)
  Z                     undo last confirmed pair
  Escape                cancel pending B-scan click
  ← / →                previous / next B-scan
  S                     save CSV + binary masks (.npy) and exit
  Q                     quit without saving

Output
------
  retinal_vessel_segmentation_manual/
      vessel_correspondences.csv    (z, bx, by, ir_x_exp, ir_y_exp,
                                     ir_x_click, ir_y_click)
      bscan_XXXX_vessel_mask.npy    binary (Y, X) mask per B-scan
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import eyepy as ep
import matplotlib.pyplot as plt

# ── CONFIG ───────────────────────────────────────────────────────────────────
E2E_PATH = Path(
    "Dataset/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42.e2e"
)
OUT_DIR = Path(
    "Output/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42"
)

MASK_HALF_X = 8   # vessel mask half-width in x (px)
MASK_HALF_Y = 8   # vessel mask half-height in y (px)

POINT_COLORS = [
    "#ff3b30", "#ff9500", "#ffcc00", "#34c759", "#30b0c7",
    "#007aff", "#5856d6", "#af52de", "#ff2d55", "#8e8e93",
]
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Pair:
    z: int
    bx: float; by: float           # B-scan pixel coords (aligned)
    ir_x_exp: float; ir_y_exp: float   # expected IR position (from transform)
    ir_x: float;     ir_y: float       # user-clicked IR position
    color: int


def load_aligned_volume(out_dir: Path) -> np.ndarray:
    from PIL import Image as _PIL
    imgs = sorted((out_dir / "OCT_aligned").glob("bscan_*.png"))
    if not imgs:
        raise FileNotFoundError(f"No aligned B-scans in {out_dir / 'OCT_aligned'}")
    return np.stack(
        [np.array(_PIL.open(p).convert("L"), dtype=np.float32) for p in imgs], axis=0
    )


def load_scan_lines(e2e_path: Path, ir_shape: tuple) -> list[tuple]:
    import eyepy.io.he.e2e_reader as he
    ir_h, ir_w = ir_shape
    lines = []
    with he.HeE2eReader(str(e2e_path)) as reader:
        series = [s for s in reader.series if s.n_bscans > 1][0]
        sx = reader.volume.localizer.scale_x
        sy = reader.volume.localizer.scale_y
        meta = series.get_bscan_meta()
        for i in range(series.n_bscans):
            m = meta[i]
            lines.append((
                m["start_x"] / sx + ir_w / 2,
                m["start_y"] / sy + ir_h / 2,
                m["end_x"]   / sx + ir_w / 2,
                m["end_y"]   / sy + ir_h / 2,
            ))
    return lines


class RegCheck:

    def __init__(self, e2e_path: Path, out_dir: Path) -> None:
        self.out_dir = out_dir
        print("Loading …")

        vol = ep.import_heyex_e2e(str(e2e_path))

        ir = np.asarray(vol.localizer.data).astype(np.float32)
        if ir.ndim == 3:
            ir = ir.mean(axis=-1)
        self.ir = (ir - ir.min()) / max(ir.max() - ir.min(), 1e-6)

        ir_mask_p = out_dir / "ir_vessel_segmentation" / "ir_vessel_mask.npy"
        self.ir_mask = np.load(ir_mask_p).astype(bool) if ir_mask_p.exists() else None

        self.scan_lines = load_scan_lines(e2e_path, self.ir.shape)
        print(f"  {len(self.scan_lines)} scan lines loaded")

        self.data = load_aligned_volume(out_dir)
        self.Z, self.Y, self.X = self.data.shape

        self.pairs: list[Pair] = []
        self._pending: tuple | None = None   # (bx, by, ir_x_exp, ir_y_exp)
        self.z = 0

        self._build_figure()
        self._refresh()
        plt.show()

    # ── Geometry ─────────────────────────────────────────────────────────────

    def _bscan_x_to_ir(self, bx: float) -> tuple[float, float]:
        px1, py1, px2, py2 = self.scan_lines[self.z]
        t = float(np.clip(bx / (self.X - 1), 0.0, 1.0))
        return px1 + t * (px2 - px1), py1 + t * (py2 - py1)

    # ── Figure ────────────────────────────────────────────────────────────────

    def _build_figure(self) -> None:
        self.fig, (self.ax_bs, self.ax_ir) = plt.subplots(
            1, 2, figsize=(16, 7),
            gridspec_kw={"width_ratios": [1.4, 1]},
            constrained_layout=True,
        )
        # Persistent crosshair (cursor on B-scan → IR position)
        self._ch_h, = self.ax_ir.plot([], [], color="yellow", lw=0.9, alpha=0.9, zorder=10)
        self._ch_v, = self.ax_ir.plot([], [], color="yellow", lw=0.9, alpha=0.9, zorder=10)
        # Pending expected-position marker on IR (open circle)
        self._exp_marker, = self.ax_ir.plot([], [], "o", mfc="none", mec="white",
                                             ms=12, mew=1.5, zorder=11)

        self.fig.canvas.mpl_connect("button_press_event",   self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event",  self._on_motion)
        self.fig.canvas.mpl_connect("key_press_event",      self._on_key)

    def _refresh(self) -> None:
        self._draw_bscan()
        self._draw_ir()
        self.fig.canvas.draw_idle()

    # ── B-scan panel ──────────────────────────────────────────────────────────

    def _draw_bscan(self) -> None:
        ax = self.ax_bs
        ax.clear()
        z = self.z

        ax.imshow(self.data[z], cmap="gray", aspect="auto",
                  vmin=0, vmax=255, origin="upper")

        # Confirmed pairs for this B-scan
        for p in self.pairs:
            if p.z != z:
                continue
            c = POINT_COLORS[p.color % len(POINT_COLORS)]
            ax.plot(p.bx, p.by, "o", color=c, ms=7, zorder=6,
                    mec="white", mew=0.8)

        # Pending B-scan point
        if self._pending is not None:
            bx, by, *_ = self._pending
            ax.plot(bx, by, "o", color="white", ms=9, zorder=7,
                    mec="gray", mew=1.0)

        n = sum(1 for p in self.pairs if p.z == z)
        pending_str = "  [click IR to confirm]" if self._pending else ""
        ax.set_title(
            f"B-scan {z} / {self.Z-1}   [{n} vessel crossings]{pending_str}\n"
            f"click vessel on B-scan → click vessel on IR  ·  Z undo  ·  ← → nav  ·  S save  ·  Q quit",
            fontsize=8,
        )
        ax.set_xlim(-0.5, self.X - 0.5)
        ax.axis("off")

    # ── IR panel ──────────────────────────────────────────────────────────────

    def _draw_ir(self) -> None:
        ax = self.ax_ir
        ax.clear()

        ax.imshow(self.ir, cmap="gray", vmin=0, vmax=1, origin="upper")
        if self.ir_mask is not None:
            ov = np.zeros((*self.ir.shape, 4), dtype=np.float32)
            ov[self.ir_mask, 0] = 1.0
            ov[self.ir_mask, 3] = 0.35
            ax.imshow(ov, origin="upper")

        # All scan lines (thin)
        for z2 in range(0, self.Z, max(1, self.Z // 12)):
            px1, py1, px2, py2 = self.scan_lines[z2]
            ax.plot([px1, px2], [py1, py2], color="gray", lw=0.5, alpha=0.4)
        # Current scan line
        px1, py1, px2, py2 = self.scan_lines[self.z]
        ax.plot([px1, px2], [py1, py2], color="cyan", lw=1.5)

        # All confirmed pairs (all B-scans) as coloured dots
        for p in self.pairs:
            c = POINT_COLORS[p.color % len(POINT_COLORS)]
            # Expected position: open circle
            ax.plot(p.ir_x_exp, p.ir_y_exp, "o", mfc="none", mec=c,
                    ms=9, mew=1.2, zorder=6)
            # Actual clicked: filled dot
            ax.plot(p.ir_x, p.ir_y, "o", color=c, ms=5, zorder=7,
                    mec="white", mew=0.5)

        ax.set_title(
            f"IR  —  B-scan {self.z} / {self.Z-1}\n"
            "open circle = expected position · filled = clicked",
            fontsize=8,
        )
        ax.axis("off")

        # Re-attach persistent artists after clear
        self._ch_h, = ax.plot([], [], color="yellow", lw=0.9, alpha=0.9, zorder=10)
        self._ch_v, = ax.plot([], [], color="yellow", lw=0.9, alpha=0.9, zorder=10)
        self._exp_marker, = ax.plot([], [], "o", mfc="none", mec="white",
                                    ms=12, mew=1.5, zorder=11)

        # If pending: show expected position open circle
        if self._pending is not None:
            _, _, ir_x_exp, ir_y_exp = self._pending
            self._exp_marker.set_data([ir_x_exp], [ir_y_exp])

    # ── Mouse events ─────────────────────────────────────────────────────────

    def _on_press(self, event) -> None:
        if event.button != 1 or event.xdata is None:
            return

        if event.inaxes is self.ax_bs:
            # Step 1: mark vessel on B-scan
            ir_x_exp, ir_y_exp = self._bscan_x_to_ir(event.xdata)
            self._pending = (event.xdata, event.ydata, ir_x_exp, ir_y_exp)
            self._draw_bscan()
            self._draw_ir()
            self.fig.canvas.draw_idle()

        elif event.inaxes is self.ax_ir and self._pending is not None:
            # Step 2: confirm IR position
            bx, by, ir_x_exp, ir_y_exp = self._pending
            color = len(self.pairs) % len(POINT_COLORS)
            self.pairs.append(Pair(
                z=self.z,
                bx=bx, by=by,
                ir_x_exp=ir_x_exp, ir_y_exp=ir_y_exp,
                ir_x=event.xdata,  ir_y=event.ydata,
                color=color,
            ))
            self._pending = None
            self._refresh()

    def _on_motion(self, event) -> None:
        if event.inaxes is self.ax_bs and event.xdata is not None:
            ir_x, ir_y = self._bscan_x_to_ir(event.xdata)
            ir_h, ir_w = self.ir.shape
            self._ch_h.set_data([0, ir_w], [ir_y, ir_y])
            self._ch_v.set_data([ir_x, ir_x], [0, ir_h])
            self.fig.canvas.draw_idle()

    # ── Key events ───────────────────────────────────────────────────────────

    def _on_key(self, event) -> None:
        if event.key == "right":
            self._pending = None
            self.z = min(self.z + 1, self.Z - 1)
        elif event.key == "left":
            self._pending = None
            self.z = max(self.z - 1, 0)
        elif event.key in ("z", "Z"):
            if self.pairs:
                self.pairs.pop()
        elif event.key == "escape":
            self._pending = None
        elif event.key in ("s", "S"):
            self._save(); plt.close(); return
        elif event.key in ("q", "Q"):
            plt.close(); return
        else:
            return
        self._refresh()

    # ── Save ─────────────────────────────────────────────────────────────────

    def _save(self) -> None:
        mask_dir = self.out_dir / "retinal_vessel_segmentation_manual"
        mask_dir.mkdir(parents=True, exist_ok=True)

        # CSV
        csv_path = mask_dir / "vessel_correspondences.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bscan_z", "bx", "by",
                        "ir_x_expected", "ir_y_expected",
                        "ir_x_clicked", "ir_y_clicked",
                        "dx_error", "dy_error"])
            for p in self.pairs:
                w.writerow([
                    p.z, f"{p.bx:.1f}", f"{p.by:.1f}",
                    f"{p.ir_x_exp:.1f}", f"{p.ir_y_exp:.1f}",
                    f"{p.ir_x:.1f}", f"{p.ir_y:.1f}",
                    f"{p.ir_x - p.ir_x_exp:.1f}",
                    f"{p.ir_y - p.ir_y_exp:.1f}",
                ])

        # Binary masks per B-scan
        from itertools import groupby
        by_z: dict[int, list[Pair]] = {}
        for p in self.pairs:
            by_z.setdefault(p.z, []).append(p)
        for z, ps in by_z.items():
            mask = np.zeros((self.Y, self.X), dtype=np.uint8)
            for p in ps:
                x0 = int(np.clip(round(p.bx) - MASK_HALF_X, 0, self.X - 1))
                x1 = int(np.clip(round(p.bx) + MASK_HALF_X, 0, self.X - 1))
                y0 = int(np.clip(round(p.by) - MASK_HALF_Y, 0, self.Y - 1))
                y1 = int(np.clip(round(p.by) + MASK_HALF_Y, 0, self.Y - 1))
                mask[y0:y1 + 1, x0:x1 + 1] = 1
            np.save(mask_dir / f"bscan_{z:04d}_vessel_mask.npy", mask)

        print(f"\nSaved {len(self.pairs)} correspondences → {csv_path}")

        # Registration error summary
        errs = np.array([[p.ir_x - p.ir_x_exp, p.ir_y - p.ir_y_exp]
                         for p in self.pairs])
        if len(errs):
            print(f"  IR registration error  dx: mean={errs[:,0].mean():+.1f}  "
                  f"std={errs[:,0].std():.1f} px")
            print(f"                         dy: mean={errs[:,1].mean():+.1f}  "
                  f"std={errs[:,1].std():.1f} px")


if __name__ == "__main__":
    e2e = Path(sys.argv[1]) if len(sys.argv) > 1 else E2E_PATH
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_DIR
    RegCheck(e2e, out)
