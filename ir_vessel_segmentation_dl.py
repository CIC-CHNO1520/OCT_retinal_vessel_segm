#!/usr/bin/env python3
"""
IR vessel segmentation with a U-Net in PyTorch.

Training is staged for the lateral vessel model:
  1. CHASE + DRIVE grayscale fundus/IR images with binary vessel masks.
  2. RAVIR grayscale IR images with artery / vein / background labels.

Inference combines the RAVIR artery + vein probabilities into one binary
vessel mask used by the OCT pipeline.

Pipeline
--------
1. [Once] Download DRIVE, train the U-Net → saves weights to models/unet_drive.pth
2. Load weights, run inference on the IR localizer.
3. Post-process (threshold + morphological cleanup).
4. Build lateral map (same as before).

Usage
-----
  python ir_vessel_segmentation_dl.py --train          # step 1: download + train
  python ir_vessel_segmentation_dl.py                  # step 2-4: inference only
  python ir_vessel_segmentation_dl.py path/to/vol.e2e out/dir

DRIVE dataset (free, ~15 MB):
  Register at https://drive.grand-challenge.org/
  Then point DRIVE_DIR to the extracted folder, OR let --train download it
  automatically if the 'gdown' package is available.
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import eyepy as ep
from skimage.morphology import remove_small_objects, closing, disk
import matplotlib.pyplot as plt
from PIL import Image

# ── CONFIG ───────────────────────────────────────────────────────────────────
E2E_PATH = Path(
    "Dataset/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42.e2e"
)
OUT_DIR = Path(
    "Output/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42"
)
BASE_DIR = Path(__file__).resolve().parent
FUNDUS_IR_DIR = BASE_DIR / "Fundus_IR_dataset_lateral"
DRIVE_DIR = FUNDUS_IR_DIR / "DRIVE"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "unet_ir_selftrain.pth"

# Inference
PATCH_SIZE  = 512     # inference patch size (px); 0 = process full image
THRESHOLD   = 0.5     # vessel probability threshold
MIN_VESSEL_AREA = 50  # remove blobs smaller than this (px²)
CLOSING_RADIUS  = 1

# Training
TRAIN_PATCH = 256     # training patch size
PRETRAIN_STEPS = 4000
FINETUNE_STEPS = 1500
TRAIN_LR = 1e-3
FINETUNE_LR = 1e-4
BATCH_SIZE = 4
DEVICE      = "cuda" if torch.cuda.is_available() else (
              "mps"  if torch.backends.mps.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────


# ── U-Net (VesselNet architecture) ───────────────────────────────────────────

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1,
                 features: tuple = (32, 64, 128, 256)):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools    = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.upconvs  = nn.ModuleList()

        ch = in_ch
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            self.pools.append(nn.MaxPool2d(2))
            ch = f

        self.bottleneck = DoubleConv(ch, ch * 2)
        ch = ch * 2

        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(ch, f, 2, stride=2))
            self.decoders.append(DoubleConv(f * 2, f))
            ch = f

        self.final = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x):
        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x); skips.append(x); x = pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = dec(torch.cat([skip, x], dim=1))
        return self.final(x)


# ── Self-train dataset (no external data needed) ─────────────────────────────

class SelfTrainDataset(Dataset):
    """
    Train the U-Net on the IR image itself.

    Pseudo-labels come from the local dark-pixel heuristic at a permissive
    threshold (SELF_DARK_THRESH, lower than production) so the U-Net sees more
    vessel examples.  The network then learns to replicate the heuristic using
    contextual (multi-scale) features — it can generalise to faint vessels that
    the pixel-wise heuristic misses, and suppress isolated noise blobs.
    """
    def __init__(self, ir: np.ndarray, footprint: np.ndarray,
                 patch_size: int = 256, n_patches: int = 3000,
                 dark_thresh: float = 0.7):
        from scipy.ndimage import uniform_filter
        self.ir    = ir.astype(np.float32)
        self.patch = patch_size
        self.n     = n_patches

        # Permissive heuristic mask
        bg_size    = 30
        lm         = uniform_filter(ir.astype(float), size=bg_size)
        ls         = np.sqrt(np.clip(
            uniform_filter(ir.astype(float)**2, size=bg_size) - lm**2, 0, None))
        z          = (ir.astype(float) - lm) / (ls + 1e-4)
        mask       = (z < -dark_thresh) & footprint
        self.mask  = mask.astype(np.float32)
        vessel_frac = mask.mean()
        print(f"  Self-train pseudo-labels: {100*vessel_frac:.1f}% vessel pixels "
              f"(dark_thresh={dark_thresh})")

    def __len__(self): return self.n

    def __getitem__(self, _):
        import random
        H, W = self.ir.shape
        p    = self.patch
        # Prefer patches that contain some vessel pixels (retry up to 20×)
        for _ in range(20):
            y0 = random.randint(0, H - p)
            x0 = random.randint(0, W - p)
            if self.mask[y0:y0+p, x0:x0+p].sum() > 10:
                break
        img_p = self.ir[y0:y0+p, x0:x0+p].copy()
        lbl_p = self.mask[y0:y0+p, x0:x0+p].copy()
        # Flips
        if random.random() > 0.5:
            img_p = img_p[:, ::-1]; lbl_p = lbl_p[:, ::-1]
        if random.random() > 0.5:
            img_p = img_p[::-1];   lbl_p = lbl_p[::-1]
        img_p = np.ascontiguousarray(img_p)
        lbl_p = np.ascontiguousarray(lbl_p)
        # Brightness jitter
        img_p = np.clip(img_p * random.uniform(0.8, 1.2), 0, 1)
        return torch.tensor(img_p).unsqueeze(0), torch.tensor(lbl_p).unsqueeze(0)


def train_self(ir: np.ndarray, footprint: np.ndarray, model_path: Path) -> None:
    """Train U-Net on the IR image itself (no external dataset required)."""
    print("=== Self-training U-Net on IR image ===")
    dataset = SelfTrainDataset(ir, footprint)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)

    model   = UNet(in_ch=1).to(DEVICE)
    opt     = torch.optim.Adam(model.parameters(), lr=TRAIN_LR)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_STEPS)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0]).to(DEVICE))

    model.train()
    step = 0
    while step < TRAIN_STEPS:
        for imgs, lbls in loader:
            if step >= TRAIN_STEPS:
                break
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(imgs), lbls)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 500 == 0 or step == 1:
                print(f"  step {step:4d}/{TRAIN_STEPS}  loss={loss.item():.4f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"  Saved → {model_path}")


# ── External lateral training datasets ────────────────────────────────────────

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def _load_gray(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return arr


def _fit_min_size(img: np.ndarray, mask: np.ndarray, patch_size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    if h >= patch_size and w >= patch_size:
        return img, mask
    new_h = max(h, patch_size)
    new_w = max(w, patch_size)
    img_i = Image.fromarray((img * 255).astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)
    mask_i = Image.fromarray(mask.astype(np.uint8)).resize((new_w, new_h), Image.NEAREST)
    return np.array(img_i, dtype=np.float32) / 255.0, np.array(mask_i)


class BinaryFundusPatchDataset(Dataset):
    """Random patches from CHASE + DRIVE with binary vessel masks."""

    def __init__(self, root_dir: Path, patch_size: int = 256, n_patches: int = 500):
        self.patch = patch_size
        self.n = n_patches
        self.images: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self._load_chase(root_dir / "CHASE" / "train")
        self._load_drive(root_dir / "DRIVE" / "train")

        if not self.images:
            raise FileNotFoundError(
                f"No CHASE/DRIVE training pairs found in {root_dir}. "
                "Expected CHASE/train/image+label and DRIVE/train/images+labels."
            )
        print(f"  CHASE+DRIVE binary pretrain pairs: {len(self.images)}")

    def _add_pair(self, img_path: Path, mask_path: Path) -> None:
        img = _load_gray(img_path)
        mask = (np.array(Image.open(mask_path).convert("L")) > 0).astype(np.uint8)
        img, mask = _fit_min_size(img, mask, self.patch)
        self.images.append(img.astype(np.float32))
        self.labels.append(mask.astype(np.float32))

    def _load_chase(self, train_dir: Path) -> None:
        img_dir = train_dir / "image"
        mask_dir = train_dir / "label"
        for img_path in _image_files(img_dir):
            mask_path = mask_dir / f"{img_path.stem}_1stHO.png"
            if mask_path.exists():
                self._add_pair(img_path, mask_path)

    def _load_drive(self, train_dir: Path) -> None:
        img_dir = train_dir / "images"
        mask_dir = train_dir / "labels"
        for img_path in _image_files(img_dir):
            stem = img_path.stem.replace("_training", "")
            mask_path = mask_dir / f"{stem}_manual1.png"
            if mask_path.exists():
                self._add_pair(img_path, mask_path)

    def __len__(self): return self.n

    def __getitem__(self, _):
        idx = random.randrange(len(self.images))
        img, lbl = self.images[idx], self.labels[idx]
        H, W = img.shape
        p = self.patch

        for _try in range(20):
            y0 = random.randint(0, H - p)
            x0 = random.randint(0, W - p)
            if lbl[y0:y0+p, x0:x0+p].sum() > 10:
                break

        patch_img = img[y0:y0+p, x0:x0+p]
        patch_lbl = lbl[y0:y0+p, x0:x0+p]
        if random.random() > 0.5:
            patch_img = patch_img[:, ::-1].copy()
            patch_lbl = patch_lbl[:, ::-1].copy()
        if random.random() > 0.5:
            patch_img = patch_img[::-1].copy()
            patch_lbl = patch_lbl[::-1].copy()
        patch_img = np.clip(patch_img * random.uniform(0.8, 1.2), 0.0, 1.0)
        t = torch.tensor(patch_img).unsqueeze(0)
        l = torch.tensor(patch_lbl).unsqueeze(0)
        return t, l


class RAVIRPatchDataset(Dataset):
    """Random patches from RAVIR with 0=background, 1=artery, 2=vein."""

    def __init__(self, root_dir: Path, patch_size: int = 256, n_patches: int = 500):
        self.patch = patch_size
        self.n = n_patches
        img_dir = root_dir / "RAVIR Dataset" / "train" / "training_images"
        mask_dir = root_dir / "RAVIR Dataset" / "train" / "training_masks"
        self.images: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []

        for img_path in _image_files(img_dir):
            mask_path = mask_dir / f"{img_path.stem}.png"
            if not mask_path.exists():
                continue
            img = _load_gray(img_path)
            raw = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
            mask = np.zeros(raw.shape, dtype=np.uint8)
            mask[raw == 128] = 1
            mask[raw == 255] = 2
            img, mask = _fit_min_size(img, mask, self.patch)
            self.images.append(img.astype(np.float32))
            self.labels.append(mask.astype(np.int64))

        if not self.images:
            raise FileNotFoundError(f"No RAVIR training pairs found in {img_dir} / {mask_dir}")
        print(f"  RAVIR fine-tune pairs: {len(self.images)}")

    def __len__(self): return self.n

    def __getitem__(self, _):
        idx = random.randrange(len(self.images))
        img, lbl = self.images[idx], self.labels[idx]
        H, W = img.shape
        p = self.patch

        for _try in range(20):
            y0 = random.randint(0, H - p)
            x0 = random.randint(0, W - p)
            if (lbl[y0:y0+p, x0:x0+p] > 0).sum() > 10:
                break

        patch_img = img[y0:y0+p, x0:x0+p]
        patch_lbl = lbl[y0:y0+p, x0:x0+p]
        if random.random() > 0.5:
            patch_img = patch_img[:, ::-1].copy()
            patch_lbl = patch_lbl[:, ::-1].copy()
        if random.random() > 0.5:
            patch_img = patch_img[::-1].copy()
            patch_lbl = patch_lbl[::-1].copy()
        patch_img = np.clip(patch_img * random.uniform(0.8, 1.2), 0.0, 1.0)
        return torch.tensor(patch_img).unsqueeze(0), torch.tensor(patch_lbl, dtype=torch.long)


# ── Training ──────────────────────────────────────────────────────────────────

def _train_binary_stage(model: UNet, root_dir: Path, steps: int, lr: float) -> UNet:
    print("=== Lateral pretraining: CHASE + DRIVE binary vessel masks ===")
    dataset = BinaryFundusPatchDataset(root_dir, patch_size=TRAIN_PATCH,
                                       n_patches=steps * BATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0, pin_memory=False)

    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(DEVICE))

    model.train()
    step = 0
    for imgs, lbls in loader:
        if step >= steps:
            break
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(imgs), lbls)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        if step % 500 == 0 or step == 1:
            print(f"  pretrain step {step:4d}/{steps}  loss={loss.item():.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}")
    return model


def _copy_encoder_weights(binary_model: UNet, out_ch: int = 3) -> UNet:
    model = UNet(in_ch=1, out_ch=out_ch)
    src = binary_model.state_dict()
    dst = model.state_dict()
    compatible = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    dst.update(compatible)
    model.load_state_dict(dst)
    return model


def _train_ravir_stage(model: UNet, root_dir: Path, steps: int, lr: float) -> UNet:
    print("=== Lateral fine-tuning: RAVIR artery / vein / background ===")
    dataset = RAVIRPatchDataset(root_dir, patch_size=TRAIN_PATCH,
                                n_patches=steps * BATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0, pin_memory=False)

    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 8.0, 8.0], device=DEVICE))

    model.train()
    step = 0
    for imgs, lbls in loader:
        if step >= steps:
            break
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(imgs), lbls)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        if step % 250 == 0 or step == 1:
            print(f"  fine-tune step {step:4d}/{steps}  loss={loss.item():.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}")
    return model


def train_lateral(root_dir: Path, model_path: Path,
                  pretrain_steps: int = PRETRAIN_STEPS,
                  finetune_steps: int = FINETUNE_STEPS,
                  pretrain_lr: float = TRAIN_LR,
                  finetune_lr: float = FINETUNE_LR) -> None:
    binary_model = _train_binary_stage(UNet(in_ch=1, out_ch=1), root_dir,
                                       steps=pretrain_steps, lr=pretrain_lr)
    ravir_model = _copy_encoder_weights(binary_model, out_ch=3)
    ravir_model = _train_ravir_stage(ravir_model, root_dir,
                                     steps=finetune_steps, lr=finetune_lr)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": ravir_model.state_dict(),
        "out_ch": 3,
        "classes": {"background": 0, "artery": 1, "vein": 2},
        "train_root": str(root_dir),
        "pretrain": {"datasets": ["CHASE", "DRIVE"], "steps": pretrain_steps, "lr": pretrain_lr},
        "finetune": {"dataset": "RAVIR", "steps": finetune_steps, "lr": finetune_lr},
    }, model_path)
    print(f"  Saved → {model_path}")


# ── Inference ────────────────────────────────────────────────────────────────

def load_model(model_path: Path) -> tuple[UNet, int]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run with --train first:  python ir_vessel_segmentation_dl.py --train"
        )
    checkpoint = torch.load(model_path, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        out_ch = int(checkpoint.get("out_ch", 3))
        state = checkpoint["model_state"]
    else:
        out_ch = 1
        state = checkpoint
    model = UNet(in_ch=1, out_ch=out_ch).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model, out_ch


def predict_class_probs(model: UNet, ir: np.ndarray, out_ch: int = 1) -> np.ndarray:
    """
    Run inference on the full IR image (padded to next multiple of 32).

    Returns the per-class probability stack (C, H, W) float32. For the 3-class
    RAVIR model the channels are (background, artery, vein); for a binary model
    the single channel is vessel probability.
    """
    H, W = ir.shape
    pad_h = (32 - H % 32) % 32
    pad_w = (32 - W % 32) % 32
    padded = np.pad(ir, ((0, pad_h), (0, pad_w)), mode="reflect")

    t = torch.tensor(padded, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(t)
    if out_ch == 1:
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    else:
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs[:, :H, :W].astype(np.float32)


def predict_fullimage(model: UNet, ir: np.ndarray, out_ch: int = 1) -> np.ndarray:
    """
    Vessel probability map (H, W) float32, artery and vein merged.

    The artery/vein distinction is deliberately collapsed here because the OCT
    pipeline downstream only needs vessel geometry. Use `predict_class_probs`
    to keep the classes apart.
    """
    probs = predict_class_probs(model, ir, out_ch)
    if out_ch == 1:
        return probs[0]
    return probs[1] + probs[2]


def enface_localizer_transform(Z: int, X: int, ir_h: int, ir_w: int) -> np.ndarray:
    """OCT -> localizer transform for MorphOCT3D's reconstructed OCT en face.

    Same convention as vol.localizer_transform: maps [x, (Z-1) - z, 1] to
    [col, row, 1].  The en face is the (Z, X) projection with B-scan z on row z,
    stretched along the B-scans to a square (enface_to_localizer), so it shares
    nothing with the acquired IR's geometry.  Using the e2e transform on it put
    the mask at native-IR coordinates — on a 768 px en face of a 1536 px IR,
    one quarter of the mask, in the wrong place.
    """
    sx = (ir_w - 1) / max(X - 1, 1)
    sy = (ir_h - 1) / max(Z - 1, 1)
    return np.array([[sx, 0.0, 0.0],
                     [0.0, -sy, float(ir_h - 1)],
                     [0.0, 0.0, 1.0]])


def build_scan_footprint(vol: ep.EyeVolume, ir_shape: tuple,
                         T: "np.ndarray | None" = None) -> np.ndarray:
    Z, _Y, X = vol.data.shape
    ir_h, ir_w = ir_shape
    T = vol.localizer_transform.params if T is None else T
    footprint = np.zeros((ir_h, ir_w), dtype=bool)
    ax = np.arange(X, dtype=float); bz = np.arange(Z, dtype=float)
    xx, zz = np.meshgrid(ax, bz)
    # localizer_transform z-axis is reversed relative to vol.data z-index
    coords = np.stack([xx.ravel(), (Z - 1 - zz).ravel(), np.ones(Z * X)], axis=0)
    ic = T @ coords
    ix = np.round(ic[0]).astype(int); iy = np.round(ic[1]).astype(int)
    valid = (ix >= 0) & (ix < ir_w) & (iy >= 0) & (iy < ir_h)
    footprint[iy[valid], ix[valid]] = True
    from skimage.morphology import dilation
    return dilation(footprint, disk(4))


def build_lateral_map(vol: ep.EyeVolume, vessel_mask: np.ndarray,
                      T: "np.ndarray | None" = None) -> np.ndarray:
    Z, _Y, X = vol.data.shape
    ir_h, ir_w = vessel_mask.shape
    T = vol.localizer_transform.params if T is None else T
    ax = np.arange(X, dtype=float); bz = np.arange(Z, dtype=float)
    xx, zz = np.meshgrid(ax, bz)
    # localizer_transform z-axis is reversed relative to vol.data z-index
    coords = np.stack([xx.ravel(), (Z - 1 - zz).ravel(), np.ones(Z * X)], axis=0)
    ic = T @ coords
    ix = np.clip(np.round(ic[0]).astype(int), 0, ir_w - 1).reshape(Z, X)
    iy = np.clip(np.round(ic[1]).astype(int), 0, ir_h - 1).reshape(Z, X)
    return vessel_mask[iy, ix]


# ── Run ───────────────────────────────────────────────────────────────────────

def _save_overlay(ir_norm: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    """Save a clean standalone overlay: IR (gray) + vessel mask (cyan, alpha=0.40)."""
    ir_u8 = (np.clip(ir_norm, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([ir_u8, ir_u8, ir_u8], axis=-1).astype(float)
    alpha = 0.40
    m = mask.astype(bool)
    rgb[m, 0] = rgb[m, 0] * (1 - alpha)                      # R: darken
    rgb[m, 1] = np.clip(rgb[m, 1] * (1 - alpha) + 220 * alpha, 0, 255)  # G: cyan
    rgb[m, 2] = np.clip(rgb[m, 2] * (1 - alpha) + 255 * alpha, 0, 255)  # B: cyan
    Image.fromarray(rgb.astype(np.uint8)).save(str(out_path))


def run(e2e_path: Path, out_dir: Path, model_path: Path | None = None) -> None:
    try:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "MorphOCT3D"))
        from output_layout import od as _od
        seg_dir = _od(out_dir, "ir_vessel_segmentation")
    except Exception:
        seg_dir = out_dir / "ir_vessel_segmentation"
    seg_dir.mkdir(parents=True, exist_ok=True)

    print("Loading E2E:", e2e_path)
    vol = ep.import_heyex_e2e(str(e2e_path))
    Z, Y, X = vol.data.shape

    # An image scan (PNG/JPEG/TIFF) has no localizer in the volume: MorphOCT3D
    # reconstructs one by projecting the B-scans over an ILM-following slab and
    # caches it as ir_image.npy.  Prefer that cache whenever it holds something,
    # otherwise the segmentation would run on a blank placeholder.
    ir = None
    _ir_cache = Path(out_dir) / "Analysis" / "ir_image.npy"
    if not _ir_cache.exists():
        _ir_cache = Path(out_dir) / "ir_image.npy"
    if _ir_cache.exists():
        try:
            _cached = np.asarray(np.load(str(_ir_cache))).astype(np.float32)
            if _cached.size and float(_cached.max()) - float(_cached.min()) > 1e-6:
                ir = _cached
                print(f"  Using cached localizer: {_ir_cache.name}")
        except Exception:
            ir = None
    _from_enface = False
    if ir is None:
        ir = np.asarray(vol.localizer.data).astype(np.float32)
    else:
        _from_enface = (Path(_ir_cache).parent / "enface.npy").exists()
    if ir.ndim == 3: ir = ir.mean(axis=-1)
    ir = (ir - ir.min()) / max(ir.max() - ir.min(), 1e-6)
    print(f"  {'OCT en face' if _from_enface else 'IR'}: {ir.shape}")

    # The model was trained on IR, where vessels are DARK.  On an OCT en face
    # over a superficial slab they are BRIGHT, so the image is inverted for
    # inference only: fed as-is the network locks onto the gaps between vessels
    # (mask covering 32% of the frame, sitting on the darker pixels), while
    # inverted it returns the vessel network (20%, on the brighter pixels).
    ir_for_model = (1.0 - ir) if _from_enface else ir

    # Where each A-scan lands on the map that is actually being segmented.
    T_loc = (enface_localizer_transform(Z, X, *ir.shape) if _from_enface
             else vol.localizer_transform.params)

    print("Building scan footprint …")
    footprint = build_scan_footprint(vol, ir.shape, T_loc)

    print("Loading U-Net …")
    # MorphOCT3D resolves the checkpoint itself (Weights/, an environment
    # variable, or the legacy location) and passes it in, so the file it
    # checked for is the file that actually gets loaded.  Called directly,
    # this still falls back to the copy beside this module.
    model, out_ch = load_model(model_path or MODEL_PATH)
    print(f"  Running on: {DEVICE}")

    print("Running inference …")
    prob = predict_fullimage(model, ir_for_model, out_ch=out_ch)

    print("Thresholding …")
    # Full-image threshold — no footprint restriction so the mask is continuous.
    # The footprint is saved separately for reference but not applied to the mask.
    mask = prob > THRESHOLD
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
    vessel_px = mask.sum()
    print(f"  Vessel pixels: {vessel_px} / {mask.size} ({100*vessel_px/mask.size:.1f}%)")

    print("Building lateral map …")
    lateral_map = build_lateral_map(vol, mask, T_loc)
    flagged = lateral_map.sum()
    print(f"  Flagged A-scan positions: {flagged} / {Z*X} ({100*flagged/(Z*X):.1f}%)")

    np.save(seg_dir / "ir_vessel_prob.npy",        prob.astype(np.float32))
    np.save(seg_dir / "ir_vessel_footprint.npy",   footprint.astype(np.uint8))
    np.save(seg_dir / "ir_vessel_mask.npy",        mask.astype(np.uint8))
    np.save(seg_dir / "vessel_lateral_map.npy",    lateral_map.astype(np.uint8))
    # Save transform so the thickness-map code can re-project at IR native resolution
    np.save(seg_dir / "localizer_transform.npy",   T_loc)
    np.save(seg_dir / "volume_nzx.npy",            np.array([Z, X], dtype=np.int32))
    # Save normalised IR so reapply_ir_threshold can rebuild the overlay without out_dir
    np.save(seg_dir / "ir_image_norm.npy",         ir.astype(np.float32))

    # Clean standalone overlay (IR + semi-transparent cyan vessel mask)
    _save_overlay(ir, mask, seg_dir / "ir_vessel_overlay.png")

    # QC figure (3-panel: IR | probability | overlay + B-scan lines)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].imshow(ir, cmap="gray"); axes[0].set_title("IR"); axes[0].axis("off")
    axes[1].imshow(prob, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("U-Net vessel probability"); axes[1].axis("off")
    ov = np.zeros((*ir.shape, 4))
    ov[mask, 0] = 0.0; ov[mask, 1] = 0.86; ov[mask, 2] = 1.0; ov[mask, 3] = 0.5
    axes[2].imshow(ir, cmap="gray"); axes[2].imshow(ov)
    T = T_loc
    for z in range(0, Z, max(1, Z // 12)):
        zt = Z - 1 - z
        pts = T @ np.array([[0, X-1], [zt, zt], [1, 1]], dtype=float)
        axes[2].plot(pts[0], pts[1], color="yellow", lw=0.7, alpha=0.7)
    axes[2].set_title("Vessel mask + B-scan lines"); axes[2].axis("off")
    plt.tight_layout()
    fig.savefig(seg_dir / "ir_vessel_qc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved → {seg_dir}")
    print("Done.")


def reapply_ir_threshold(
    seg_dir: Path,
    threshold: float,
    min_size: int = MIN_VESSEL_AREA,
    manual_override: "np.ndarray | None" = None,
    threshold_map: "np.ndarray | None" = None,
    continuity: bool = False,
) -> None:
    """Re-threshold the saved IR vessel probability map and overwrite the mask files.

    Reads ir_vessel_prob.npy, applies *threshold* + size filter, then optionally
    applies *manual_override* (int8 array: +1=force vessel, -1=force background, 0=auto),
    and rebuilds ir_vessel_mask.npy and vessel_lateral_map.npy in place.
    *continuity* applies the vessel continuity prior to the probability first.
    *threshold_map* (float, same shape as the probability map) replaces the
    single *threshold* pixel by pixel — used for the local ROI thresholds drawn
    in the threshold GUI.
    Requires localizer_transform.npy and volume_nzx.npy (saved by run()).
    """
    seg_dir = Path(seg_dir)
    prob      = np.load(seg_dir / "ir_vessel_prob.npy").astype(np.float32)
    footprint = np.load(seg_dir / "ir_vessel_footprint.npy").astype(bool)
    T         = np.load(seg_dir / "localizer_transform.npy")
    nzx       = np.load(seg_dir / "volume_nzx.npy")
    Z, X      = int(nzx[0]), int(nzx[1])
    ir_h, ir_w = prob.shape

    if continuity:
        # Vessels are continuous: bridge short gaps between strong pixels
        # (conservative DL preset, see vessel_continuity.DL_PRESET).
        from vessel_continuity import DL_PRESET, continuity_boost
        prob = continuity_boost(prob, **DL_PRESET)
    if threshold_map is not None and threshold_map.shape == prob.shape:
        mask = prob > threshold_map
    else:
        mask = prob > threshold
    if CLOSING_RADIUS > 0:
        mask = closing(mask, disk(CLOSING_RADIUS))
    if min_size > 0:
        try:
            mask = remove_small_objects(mask.astype(bool), max_size=int(min_size))
        except TypeError:
            mask = remove_small_objects(mask.astype(bool), min_size=int(min_size))

    # Apply manual pixel-level corrections on top of the automatic mask
    if manual_override is not None and manual_override.shape == mask.shape:
        mask = mask.copy()
        mask[manual_override ==  1] = True
        mask[manual_override == -1] = False

    # Rebuild lateral map using the saved transform
    ax = np.arange(X, dtype=float); bz = np.arange(Z, dtype=float)
    xx, zz = np.meshgrid(ax, bz)
    coords = np.stack([xx.ravel(), (Z - 1 - zz).ravel(), np.ones(Z * X)], axis=0)
    ic = T @ coords
    ix = np.clip(np.round(ic[0]).astype(int), 0, ir_w - 1).reshape(Z, X)
    iy = np.clip(np.round(ic[1]).astype(int), 0, ir_h - 1).reshape(Z, X)
    lateral_map = mask[iy, ix]

    np.save(seg_dir / "ir_vessel_mask.npy",      mask.astype(np.uint8))
    np.save(seg_dir / "vessel_lateral_map.npy",  lateral_map.astype(np.uint8))

    # Load normalised IR background (saved by run())
    ir_norm_path = seg_dir / "ir_image_norm.npy"
    ir_bg: np.ndarray | None = None
    if ir_norm_path.exists():
        ir_bg = np.load(str(ir_norm_path)).astype(float)

    # Clean standalone overlay (IR + semi-transparent cyan vessel mask)
    if ir_bg is not None:
        _save_overlay(ir_bg, mask, seg_dir / "ir_vessel_overlay.png")

    # Update QC figure (probability | overlay)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(prob, cmap="hot", vmin=0, vmax=1)
    axes[0].set_title(f"IR vessel probability"); axes[0].axis("off")
    if ir_bg is not None:
        axes[1].imshow(ir_bg, cmap="gray")
    ov = np.zeros((*prob.shape, 4))
    ov[mask, 0] = 0.0; ov[mask, 1] = 0.86; ov[mask, 2] = 1.0; ov[mask, 3] = 0.5
    axes[1].imshow(ov)
    axes[1].set_title(f"Vessel mask  (threshold={threshold:.2f})"); axes[1].axis("off")
    plt.tight_layout()
    fig.savefig(seg_dir / "ir_vessel_qc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ IR vessel threshold {threshold:.2f} applied — mask + overlay updated.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IR vessel segmentation with U-Net."
    )
    parser.add_argument("e2e", nargs="?", type=Path, default=E2E_PATH)
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DIR)
    parser.add_argument("--train", action="store_true",
                        help="Train lateral model: CHASE+DRIVE pretrain, then RAVIR fine-tune")
    parser.add_argument("--train-only", action="store_true",
                        help="Train and exit without running E2E inference")
    parser.add_argument("--self-train", action="store_true",
                        help="Train directly on this IR image (no external data needed)")
    parser.add_argument("--fundus-ir-dir", type=Path, default=FUNDUS_IR_DIR,
                        help="Path to Fundus_IR_dataset_lateral")
    parser.add_argument("--pretrain-steps", type=int, default=PRETRAIN_STEPS)
    parser.add_argument("--finetune-steps", type=int, default=FINETUNE_STEPS)
    parser.add_argument("--pretrain-lr", type=float, default=TRAIN_LR)
    parser.add_argument("--finetune-lr", type=float, default=FINETUNE_LR)
    args = parser.parse_args()

    if args.self_train:
        import eyepy as _ep
        _vol = _ep.import_heyex_e2e(str(args.e2e))
        _ir  = np.asarray(_vol.localizer.data).astype(np.float32)
        if _ir.ndim == 3: _ir = _ir.mean(axis=-1)
        _ir  = (_ir - _ir.min()) / max(_ir.max() - _ir.min(), 1e-6)
        _fp  = build_scan_footprint(_vol, _ir.shape)
        train_self(_ir, _fp, MODEL_PATH)
    elif args.train:
        train_lateral(args.fundus_ir_dir, MODEL_PATH,
                      pretrain_steps=args.pretrain_steps,
                      finetune_steps=args.finetune_steps,
                      pretrain_lr=args.pretrain_lr,
                      finetune_lr=args.finetune_lr)
        if args.train_only:
            raise SystemExit(0)

    run(args.e2e, args.out)
