#!/usr/bin/env python3
"""
Axial vessel detection via a patch-based CNN trained on manual annotations.

Learns from the 12 manually annotated vessel correspondences in
vessel_correspondences.csv to detect the exact depth of retinal vessels
in every B-scan, without relying on a fixed search window below the ILM.

Pipeline
--------
1. Load manual annotations (vessel_correspondences.csv) as positive examples.
2. Augment: nearby B-scans (vessels are continuous) + x-shifts + photometric.
3. Extract ILM-flattened 2D patches for positives and random negatives.
4. Train a patch CNN with two heads:
     (a) vessel classifier  (BCEWithLogitsLoss + pos_weight)
     (b) depth regressor    (HuberLoss, activated only for positive patches)
5. Apply to all IR-flagged A-scan positions (or all columns with --all-columns).
6. Save depth_map + per-B-scan binary masks + QC overlays.

Outputs  (<out_dir>/axial_vessel_detection_dl/)
-----------------------------------------------
  model_vessel_cnn.pth        trained CNN weights
  vessel_depth_map.npy        (Z, X) float32  —  NaN where no vessel
  vessel_prob_map.npy         (Z, X) float32  —  probability map
  bscan_XXXX_vessel_mask.npy  (Y, X) uint8    —  per-B-scan binary mask
  qc_bscans.png               sample B-scans with detected vessel positions
  training_loss.png           loss curve

Usage
-----
  python axial_vessel_detection_dl.py --train          # train then predict
  python axial_vessel_detection_dl.py                  # predict (model must exist)
  python axial_vessel_detection_dl.py --all-columns    # predict everywhere (no IR prior)
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image as _PIL
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── CONFIG ───────────────────────────────────────────────────────────────────
E2E_PATH = Path(
    "Dataset/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42.e2e"
)
OUT_DIR = Path(
    "Output/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "vessel_cnn_axial.pth"

# Patch geometry (ILM-anchored)
PATCH_H  = 48    # patch height: ILM_ROW above + (PATCH_H-ILM_ROW) below ILM
ILM_ROW  = 12   # row index of ILM within patch
PATCH_W  = 32    # patch width (A-scan columns)
MAX_DEPTH = PATCH_H - ILM_ROW  # = 36 px, deepest vessel the model handles
MAX_VESSEL_DEPTH_BELOW_ILM = 50.0  # px; detections deeper than this are not vessels

# Inference
THRESHOLD     = 0.35
VESSEL_RADIUS = 8   # half-height of the binary mask around detected centre

# Training augmentation
AUG_X_SHIFTS  = [-3, -2, -1, 0, 1, 2, 3]   # x-column shifts for each annotation
AUG_Z_SPREAD  = 4                            # use z ± AUG_Z_SPREAD neighboring B-scans
NEG_PER_POS   = 8                            # negatives to sample per positive patch
NEG_EXCLUSION = 8                            # x-distance (px) to exclude around positives

# Training hyper-parameters
TRAIN_STEPS = 1500
TRAIN_LR    = 1e-3
BATCH_SIZE  = 16

DEVICE = "cuda" if torch.cuda.is_available() else (
         "mps"  if torch.backends.mps.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────


# ── Architecture ─────────────────────────────────────────────────────────────

class VesselCNN(nn.Module):
    """
    Small CNN for patch classification + depth regression.
    Input:  (B, 1, PATCH_H, PATCH_W)
    Output: (B, 1) vessel logit,  (B, 1) normalised depth [0, 1]
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                             # H/2 × W/2

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                             # H/4 × W/4

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                     # 1 × 1
        )
        self.cls = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Linear(32, 1)
        )
        self.reg = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor):
        feat = self.features(x).flatten(1)
        return self.cls(feat), self.reg(feat)


# ── Patch extraction ─────────────────────────────────────────────────────────

def extract_ilm_patch(
    bscan: np.ndarray,   # (Y, X) float32, [0, 255]
    ilm_z: np.ndarray,   # (X,)  ILM y-positions for this B-scan
    center_x: int,
) -> np.ndarray:
    """
    ILM-flattened patch of shape (PATCH_H, PATCH_W) centred at center_x.

    Each column in the patch is vertically shifted so that the ILM sits
    at row ILM_ROW, removing ILM curvature and giving the model a consistent
    reference frame regardless of ILM depth.

    Returns float32 in [0, 1].
    """
    Y, X = bscan.shape
    half_w = PATCH_W // 2
    patch = np.zeros((PATCH_H, PATCH_W), dtype=np.float32)

    for j, x in enumerate(range(center_x - half_w, center_x + half_w)):
        if x < 0 or x >= X:
            continue
        ilm_y = ilm_z[x]
        if not np.isfinite(ilm_y):
            continue
        src_y0 = int(round(ilm_y)) - ILM_ROW
        for i in range(PATCH_H):
            src_y = src_y0 + i
            if 0 <= src_y < Y:
                patch[i, j] = bscan[src_y, x]

    return patch / 255.0


# ── Dataset ──────────────────────────────────────────────────────────────────

class VesselPatchDataset(Dataset):
    """
    Builds a balanced dataset from the 12 manual annotations.

    Positive augmentation strategy:
      • x-shifts: AUG_X_SHIFTS columns around each annotation
      • z-spread: ±AUG_Z_SPREAD neighboring B-scans (vessel continuous across scans)
      • photometric: random brightness scale + Gaussian noise in __getitem__
      • horizontal flip: applied randomly in __getitem__

    The assumed depth_offset (vessel y minus ILM y) at the center column is
    propagated to neighbouring B-scans unchanged — valid because vessel depth
    relative to ILM is nearly constant across adjacent scans.
    """

    def __init__(
        self,
        data: np.ndarray,            # (Z, Y, X)
        ilm: np.ndarray,             # (Z, X)
        correspondences: list[dict],
    ):
        Z, Y, X = data.shape
        self.data = data
        self.ilm  = ilm

        # ── Positive samples ─────────────────────────────────────────────────
        pos: list[tuple[int, int, float]] = []   # (z, x, depth_offset_px)
        vessel_xs: dict[int, set[int]] = {}      # z → set of vessel x positions

        for row in correspondences:
            z  = int(row["bscan_z"])
            bx = float(row["bx"])
            by = float(row["by"])
            ilm_at = ilm[z, int(round(bx))]
            depth_offset = float(by) - float(ilm_at)

            z_range = range(max(0, z - AUG_Z_SPREAD), min(Z, z + AUG_Z_SPREAD + 1))
            for z2 in z_range:
                for dx in AUG_X_SHIFTS:
                    x2 = int(round(bx)) + dx
                    if 0 <= x2 < X:
                        pos.append((z2, x2, depth_offset))
                        vessel_xs.setdefault(z2, set()).add(x2)

        # ── Negative samples ──────────────────────────────────────────────────
        rng = np.random.default_rng(42)
        n_neg = min(len(pos) * NEG_PER_POS, Z * X // 4)
        neg: list[tuple[int, int]] = []
        attempts = 0
        while len(neg) < n_neg and attempts < n_neg * 30:
            z2 = int(rng.integers(0, Z))
            x2 = int(rng.integers(0, X))
            occupied = vessel_xs.get(z2, set())
            if not any(abs(x2 - xv) < NEG_EXCLUSION for xv in occupied):
                # Verify ILM is valid at this position
                if np.isfinite(ilm[z2, x2]):
                    neg.append((z2, x2))
            attempts += 1

        self.pos = pos
        self.neg = neg
        print(f"  Dataset: {len(pos)} positive, {len(neg)} negative patches "
              f"(from {len(correspondences)} manual annotations × "
              f"{2*AUG_Z_SPREAD+1} B-scans × {len(AUG_X_SHIFTS)} x-shifts)")

    def __len__(self) -> int:
        return len(self.pos) + len(self.neg)

    def __getitem__(self, idx: int):
        import random as _rand
        if idx < len(self.pos):
            z, x, depth_offset = self.pos[idx]
            label      = 1.0
            depth_norm = float(np.clip(depth_offset / MAX_DEPTH, 0.0, 1.0))
        else:
            z, x = self.neg[idx - len(self.pos)]
            label      = 0.0
            depth_norm = 0.0

        patch = extract_ilm_patch(self.data[z], self.ilm[z], x)

        # Horizontal flip (vessel depth unchanged — still relative to ILM)
        if _rand.random() > 0.5:
            patch = patch[:, ::-1].copy()

        # Brightness + noise
        scale = _rand.uniform(0.75, 1.25)
        patch = np.clip(patch * scale + np.random.normal(0, 0.015, patch.shape).astype(np.float32), 0.0, 1.0)

        t = torch.tensor(patch, dtype=torch.float32).unsqueeze(0)
        return (
            t,
            torch.tensor(label,      dtype=torch.float32),
            torch.tensor(depth_norm, dtype=torch.float32),
        )


# ── Training ─────────────────────────────────────────────────────────────────

def train(
    data: np.ndarray,
    ilm: np.ndarray,
    correspondences: list[dict],
    model_path: Path,
    det_dir: Path,
) -> VesselCNN:
    print("=== Training patch-based CNN ===")

    dataset = VesselPatchDataset(data, ilm, correspondences)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model   = VesselCNN().to(DEVICE)
    opt     = torch.optim.Adam(model.parameters(), lr=TRAIN_LR)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_STEPS)
    cls_fn  = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6.0]).to(DEVICE))
    reg_fn  = nn.HuberLoss(delta=0.15)

    model.train()
    step   = 0
    losses: list[float] = []
    cls_losses: list[float] = []
    reg_losses: list[float] = []

    while step < TRAIN_STEPS:
        for patches, labels, depths in loader:
            if step >= TRAIN_STEPS:
                break

            patches = patches.to(DEVICE)
            labels  = labels.to(DEVICE).unsqueeze(1)
            depths  = depths.to(DEVICE).unsqueeze(1)

            opt.zero_grad()
            cls_out, reg_out = model(patches)

            loss_cls = cls_fn(cls_out, labels)
            pos_mask = labels.squeeze(1) > 0.5
            if pos_mask.any():
                loss_reg = reg_fn(reg_out[pos_mask], depths[pos_mask])
            else:
                loss_reg = torch.zeros(1, device=DEVICE)

            loss = loss_cls + 0.5 * loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            losses.append(loss.item())
            cls_losses.append(loss_cls.item())
            reg_losses.append(loss_reg.item())
            step += 1

            if step % 200 == 0 or step == 1:
                print(f"  step {step:4d}/{TRAIN_STEPS}  "
                      f"loss={loss.item():.4f}  "
                      f"cls={loss_cls.item():.4f}  "
                      f"reg={loss_reg.item():.4f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"  Model saved → {model_path}")

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 3))
    xs = np.arange(1, len(losses) + 1)
    ax.plot(xs, losses,     label="total",      alpha=0.8)
    ax.plot(xs, cls_losses, label="cls",        alpha=0.7)
    ax.plot(xs, reg_losses, label="reg ×0.5",   alpha=0.7)
    ax.set_xlabel("Step"); ax.set_ylabel("Loss")
    ax.set_title("Training loss curve"); ax.legend()
    plt.tight_layout()
    fig.savefig(det_dir / "training_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    model.eval()
    return model


# ── Data loaders ─────────────────────────────────────────────────────────────

def load_aligned_volume(out_dir: Path) -> np.ndarray:
    aln_dir = out_dir / "OCT_aligned"
    imgs = sorted(aln_dir.glob("bscan_*.png"))
    if not imgs:
        raise FileNotFoundError(f"No aligned B-scans in {aln_dir}")
    frames = [np.array(_PIL.open(p).convert("L"), dtype=np.float32) for p in imgs]
    vol = np.stack(frames, axis=0)
    print(f"  Loaded {len(imgs)} aligned B-scans → shape {vol.shape}")
    return vol


def load_ilm(out_dir: Path) -> np.ndarray:
    p = out_dir / "retina_3d_surfaces" / "ilm_surface.npy"
    return np.load(p).astype(np.float64)


def load_alignment_log(out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    log_path = out_dir / "alignment_log_stackreg.csv"
    dx_list, dy_list = [], []
    with open(log_path) as f:
        for row in csv.DictReader(f):
            dx_list.append(float(row["smooth_dx_px"]))
            dy_list.append(float(row["smooth_dy_px"]))
    return np.array(dx_list), np.array(dy_list)


def load_lateral_map(out_dir: Path, smooth_dx: np.ndarray, X: int) -> np.ndarray:
    """Load IR lateral map and shift it into aligned x-space."""
    import scipy.ndimage as _nd
    lat_raw = np.load(
        out_dir / "ir_vessel_segmentation" / "vessel_lateral_map.npy"
    ).astype(bool)
    Z = lat_raw.shape[0]
    corrected = np.zeros_like(lat_raw)
    for z in range(Z):
        shift = int(round(smooth_dx[z]))
        if shift == 0:
            corrected[z] = lat_raw[z]
        else:
            corrected[z] = (
                _nd.shift(lat_raw[z].astype(float), shift, mode="constant", cval=0) > 0.5
            )
    return corrected


def load_correspondences(out_dir: Path) -> list[dict]:
    csv_path = (out_dir / "retinal_vessel_segmentation_manual"
                / "vessel_correspondences.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Manual correspondences not found: {csv_path}\n"
            "Run registration_manual_check.py first."
        )
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    print(f"  Loaded {len(rows)} manual annotations from {csv_path.name}")
    return rows


# ── Inference ────────────────────────────────────────────────────────────────

def predict_volume(
    model: VesselCNN,
    data: np.ndarray,        # (Z, Y, X)
    ilm: np.ndarray,         # (Z, X)
    lat_map: np.ndarray | None,   # (Z, X) bool or None (predict everywhere)
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      prob_map  (Z, X) float32 — vessel probability
      depth_map (Z, X) float32 — predicted vessel y-pos in B-scan space, NaN where below threshold
    """
    Z, Y, X = data.shape
    prob_map  = np.zeros((Z, X), dtype=np.float32)
    depth_map = np.full((Z, X), np.nan, dtype=np.float32)

    model.eval()

    for z in range(Z):
        cols = np.where(lat_map[z])[0] if lat_map is not None else np.arange(X)
        if len(cols) == 0:
            continue

        # Batch patch extraction
        patches = np.stack([
            extract_ilm_patch(data[z], ilm[z], int(x)) for x in cols
        ], axis=0)   # (N, PATCH_H, PATCH_W)

        probs_all  = np.empty(len(cols), dtype=np.float32)
        depths_all = np.empty(len(cols), dtype=np.float32)

        for i0 in range(0, len(cols), batch_size):
            chunk = patches[i0:i0 + batch_size]
            t = torch.tensor(chunk, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            with torch.no_grad():
                cls_out, reg_out = model(t)
            probs_all[i0:i0 + len(chunk)]  = torch.sigmoid(cls_out).squeeze(1).cpu().numpy()
            depths_all[i0:i0 + len(chunk)] = reg_out.squeeze(1).cpu().numpy()

        for i, x in enumerate(cols):
            p = float(probs_all[i])
            prob_map[z, int(x)] = p
            if p >= THRESHOLD:
                depth_offset = float(depths_all[i]) * MAX_DEPTH
                depth_offset = float(np.clip(depth_offset, 0, MAX_DEPTH - 1))
                depth_map[z, int(x)] = ilm[z, int(x)] + depth_offset

    return prob_map, depth_map


def filter_depth_below_ilm(depth_map: np.ndarray, ilm: np.ndarray) -> np.ndarray:
    """Reject detections more than MAX_VESSEL_DEPTH_BELOW_ILM px below ILM."""
    result = depth_map.copy()
    valid = np.isfinite(result) & np.isfinite(ilm)
    too_deep = valid & ((result - ilm) > MAX_VESSEL_DEPTH_BELOW_ILM)
    n_removed = int(too_deep.sum())
    if n_removed:
        result[too_deep] = np.nan
    print(f"  ILM depth filter: removed {n_removed} detections deeper than "
          f"{MAX_VESSEL_DEPTH_BELOW_ILM:.0f} px below ILM")
    return result


# ── QC ────────────────────────────────────────────────────────────────────────

def save_qc_bscans(
    data: np.ndarray,
    depth_map: np.ndarray,
    prob_map: np.ndarray,
    ilm: np.ndarray,
    lat_map: np.ndarray | None,
    correspondences: list[dict],
    out_path: Path,
    n_show: int = 6,
) -> None:
    Z, Y, X = data.shape
    INNER_PX = 80      # px below ILM to show in flattened panel
    FLAT_ILM = 15      # ILM row in flattened panel

    # Select B-scans with most detected vessel columns
    vessel_counts = np.array([np.isfinite(depth_map[z]).sum() for z in range(Z)])
    top_z = sorted(np.argsort(vessel_counts)[::-1][:n_show])

    # Map manual annotations by z
    manual: dict[int, list[tuple[float, float]]] = {}
    for row in correspondences:
        z = int(row["bscan_z"])
        manual.setdefault(z, []).append((float(row["bx"]), float(row["by"])))

    fig, axes = plt.subplots(len(top_z), 2,
                             figsize=(16, 3.5 * len(top_z)),
                             gridspec_kw={"width_ratios": [2, 1]})
    if len(top_z) == 1:
        axes = axes[np.newaxis, :]

    for row_i, z in enumerate(top_z):
        ilm_z   = ilm[z]
        ilm_mid = int(np.nanmedian(ilm_z))
        vx = np.where(np.isfinite(depth_map[z]))[0]
        vy = depth_map[z][vx]

        # ── Full B-scan ───────────────────────────────────────────────────────
        ax = axes[row_i, 0]
        ax.imshow(data[z], cmap="gray", aspect="auto", vmin=0, vmax=255)
        ax.plot(np.arange(X), ilm_z, color="lime", linewidth=0.8, label="ILM")

        # IR flags
        if lat_map is not None:
            ir_x = np.where(lat_map[z])[0]
            for ix in ir_x:
                y_tick = ilm_z[ix] if np.isfinite(ilm_z[ix]) else ilm_mid
                ax.plot([ix, ix], [y_tick, y_tick + 12],
                        color="cyan", linewidth=0.7, alpha=0.6)

        # Detected depths
        if vx.size:
            ax.scatter(vx, vy, s=5, c="red", zorder=6, linewidths=0)

        # Manual annotations
        for bx_m, by_m in manual.get(z, []):
            ax.plot(bx_m, by_m, "x", color="yellow", ms=8, mew=1.5, zorder=7)

        ax.set_title(
            f"B-scan {z}  |  {vessel_counts[z]} detected vessel cols  "
            f"|  {len(manual.get(z, []))} manual",
            fontsize=8,
        )
        ax.set_ylim(min(ilm_mid + INNER_PX + 10, Y - 1), max(0, ilm_mid - 25))
        ax.set_xlim(0, X - 1)
        ax.axis("off")

        # ── ILM-flattened inner retina ────────────────────────────────────────
        ax2 = axes[row_i, 1]
        flat = np.zeros((FLAT_ILM + INNER_PX + 5, X), dtype=np.float32)
        for xc in range(X):
            iy = ilm_z[xc]
            if not np.isfinite(iy):
                continue
            src0 = max(0, int(iy) - FLAT_ILM)
            src1 = min(Y, int(iy) + INNER_PX + 5)
            strip = data[z, src0:src1, xc]
            dst0  = FLAT_ILM - (int(iy) - src0)
            dst1  = dst0 + len(strip)
            flat[dst0:min(dst1, flat.shape[0]), xc] = strip[:min(dst1, flat.shape[0]) - dst0]

        ax2.imshow(flat, cmap="gray", aspect="auto", vmin=0, vmax=255)
        ax2.axhline(FLAT_ILM, color="lime", linewidth=0.8)

        # Detected depths in flat space
        for xc in vx:
            iy = ilm_z[xc]
            if np.isfinite(iy):
                flat_y = FLAT_ILM + (depth_map[z, xc] - iy)
                ax2.scatter(xc, flat_y, s=5, c="red", zorder=6, linewidths=0)

        # Manual annotations in flat space
        for bx_m, by_m in manual.get(z, []):
            xc = int(round(bx_m))
            iy = ilm_z[xc]
            if np.isfinite(iy):
                flat_y = FLAT_ILM + (by_m - iy)
                ax2.plot(bx_m, flat_y, "x", color="yellow", ms=8, mew=1.5, zorder=7)

        ax2.set_title("ILM-flattened inner retina", fontsize=8)
        ax2.set_xlim(0, X - 1)
        ax2.set_ylim(FLAT_ILM + INNER_PX, 0)
        ax2.axis("off")

    handles = [
        mpatches.Patch(color="lime",   label="ILM"),
        mpatches.Patch(color="red",    label="Detected vessel centre (DL)"),
        mpatches.Patch(color="cyan",   label="IR lateral prior"),
        mpatches.Patch(color="yellow", label="Manual annotation"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_prob_enface(prob_map: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(prob_map, cmap="hot", aspect="auto", vmin=0, vmax=1,
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="vessel probability")
    ax.set_title("Axial vessel probability map (Z × X)")
    ax.set_xlabel("A-scan index (x)")
    ax.set_ylabel("B-scan index (z)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── Mask generation ───────────────────────────────────────────────────────────

def depth_to_masks(depth_map: np.ndarray, Y: int) -> dict[int, np.ndarray]:
    Z, X = depth_map.shape
    masks: dict[int, np.ndarray] = {}
    for z in range(Z):
        mask = np.zeros((Y, X), dtype=np.uint8)
        for x in range(X):
            d = depth_map[z, x]
            if np.isfinite(d):
                y0 = int(np.clip(d - VESSEL_RADIUS, 0, Y - 1))
                y1 = int(np.clip(d + VESSEL_RADIUS, 0, Y - 1))
                mask[y0:y1 + 1, x] = 1
        masks[z] = mask
    return masks


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(
    out_dir: Path,
    do_train: bool,
    use_lateral_prior: bool,
) -> None:
    det_dir  = out_dir / "axial_vessel_detection_dl"
    mask_dir = out_dir / "retinal_vessel_segmentation_dl"
    det_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading data …")
    data = load_aligned_volume(out_dir)
    Z, Y, X = data.shape

    ilm  = load_ilm(out_dir)
    correspondences = load_correspondences(out_dir)

    smooth_dx, smooth_dy = load_alignment_log(out_dir)
    print(f"  Alignment dx [{smooth_dx.min():.1f}, {smooth_dx.max():.1f}] px  "
          f"dy [{smooth_dy.min():.1f}, {smooth_dy.max():.1f}] px")

    lat_map: np.ndarray | None = None
    if use_lateral_prior:
        lat_map = load_lateral_map(out_dir, smooth_dx, X)
        n_flagged = int(lat_map.sum())
        print(f"  IR lateral map: {n_flagged} flagged A-scan positions "
              f"({100 * n_flagged / (Z * X):.1f}%)")
    else:
        print("  --all-columns: predicting on every A-scan position")

    # ── Train / load model ────────────────────────────────────────────────────
    if do_train:
        model = train(data, ilm, correspondences, MODEL_PATH, det_dir)
    else:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model at {MODEL_PATH}\n"
                "Run with --train first."
            )
        model = VesselCNN().to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print(f"Loaded model from {MODEL_PATH}  (device: {DEVICE})")

    # ── Predict ───────────────────────────────────────────────────────────────
    print("Running inference …")
    prob_map, depth_map = predict_volume(model, data, ilm, lat_map)
    depth_map = filter_depth_below_ilm(depth_map, ilm)

    valid = int(np.isfinite(depth_map).sum())
    total = (lat_map.sum() if lat_map is not None else Z * X)
    print(f"  Detected vessel positions: {valid} / {total} "
          f"({100 * valid / max(total, 1):.1f}%)")

    np.save(det_dir / "vessel_prob_map.npy",  prob_map)
    np.save(det_dir / "vessel_depth_map.npy", depth_map)

    # ── Binary masks ──────────────────────────────────────────────────────────
    print("Generating per-B-scan binary masks …")
    masks = depth_to_masks(depth_map, Y)
    n_saved = 0
    for z, mask in masks.items():
        if mask.any():
            np.save(mask_dir / f"bscan_{z:04d}_vessel_mask.npy", mask)
            n_saved += 1
    print(f"  Saved {n_saved} non-empty masks → {mask_dir}")

    # ── QC figures ────────────────────────────────────────────────────────────
    print("Saving QC figures …")
    save_qc_bscans(data, depth_map, prob_map, ilm, lat_map,
                   correspondences, det_dir / "qc_bscans.png")
    save_prob_enface(prob_map, det_dir / "vessel_prob_enface.png")
    print(f"  Saved → {det_dir}")
    print("Done.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Patch-based CNN for axial retinal vessel detection."
    )
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DIR,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--train", action="store_true",
                        help="Train CNN on manual annotations before predicting")
    parser.add_argument("--all-columns", action="store_true",
                        help="Predict on every A-scan, not just IR-flagged ones")
    args = parser.parse_args()

    run(
        out_dir=args.out,
        do_train=args.train,
        use_lateral_prior=not args.all_columns,
    )
