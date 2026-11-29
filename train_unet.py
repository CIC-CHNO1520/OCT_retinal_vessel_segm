"""
Attention U-Net training for OCT retinal vessel segmentation.

Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MIDL 2018.
           Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.

Usage:
    python train_unet.py [--epochs 150] [--batch 4] [--lr 1e-4] [--size 512]
"""

import os
import sys
import math
import time
import random
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt

from annotation_paths import ANNOTATIONS_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_RAW_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training')
TRAIN_IMG_DIR = os.path.join(TRAIN_RAW_DIR, 'Annotated_Bscan')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training', 'masks')
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints_artery_vein')
os.makedirs(CKPT_DIR, exist_ok=True)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
IR_SPLIT_W = 496
IR_CROP_BOTTOM = 100
# Classes 1-3 are vessels resolvable in the B-scan; 4-6 are the same classes for
# vessels visible only in the IR/en-face view (annotator's "only IR" flag). The
# annotator writes them into one label mask with values shifted by 3.
NUM_CLASSES = 7
CLASS_NAMES = {
    0: 'background',
    1: 'artery',
    2: 'vein',
    3: 'unknown',
    4: 'artery_only_ir',
    5: 'vein_only_ir',
    6: 'unknown_only_ir',
}
CLASS_RGB = {
    0: (0, 0, 0),
    1: (230, 40, 40),
    2: (40, 90, 240),
    # White, matching the GUIs: these colours are blended over a greyscale
    # B-scan, where grey read as background. Background is masked out of the
    # overlay rather than drawn, so white is free.
    3: (255, 255, 255),
    # Only-IR variants: dimmer shades of the same hues to read as "same class,
    # IR-only" in overlays.
    4: (150, 30, 30),
    5: (30, 60, 150),
    6: (150, 150, 150),
}


def _is_ir_bscan_file(rel_path: str) -> bool:
    parts = rel_path.replace('\\', '/').split('/')
    return 'IR_Bscan' in parts or 'IR_Bscan' in os.path.basename(rel_path)


def _discover_training_sources(root_dir: str) -> list[str]:
    images: list[str] = []
    skip_dirs = {'masks', 'Annotated_Bscan'}
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith('.')]
        rel_root = os.path.relpath(root, root_dir)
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


def _mask_path_for_source(mask_dir: str, rel_path: str) -> str:
    stem = os.path.splitext(os.path.basename(rel_path))[0]
    return os.path.join(mask_dir, f'{stem}_mask.png')


def _label_mask_path_for_source(mask_dir: str, rel_path: str) -> str:
    stem = os.path.splitext(os.path.basename(rel_path))[0]
    return os.path.join(mask_dir, f'{stem}_label_mask.png')


def _bscan_from_training_source(path: str, rel_path: str) -> Image.Image:
    img = Image.open(path)
    if _is_ir_bscan_file(rel_path):
        w, h = img.size
        split_x = min(IR_SPLIT_W, max(1, w - 1))
        crop_h = max(1, h - IR_CROP_BOTTOM)
        return img.crop((split_x, 0, w, crop_h)).convert('L')
    return img.convert('L')


def prepare_annotated_bscan_folder(
    raw_dir: str = TRAIN_RAW_DIR,
    out_dir: str = TRAIN_IMG_DIR,
    mask_dir: str = TRAIN_MASK_DIR,
) -> int:
    """Create the normalized B-scan image folder used by training."""
    os.makedirs(out_dir, exist_ok=True)
    exported = 0
    for rel_path in _discover_training_sources(raw_dir):
        mask_path = _label_mask_path_for_source(mask_dir, rel_path)
        if not os.path.exists(mask_path):
            continue
        stem = os.path.splitext(os.path.basename(rel_path))[0]
        out_path = os.path.join(out_dir, f'{stem}.png')
        bscan = _bscan_from_training_source(os.path.join(raw_dir, rel_path), rel_path)
        bscan.save(out_path)
        exported += 1
    return exported


# =========================================================================
# Model: Attention U-Net
# =========================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """Soft attention gate that highlights relevant skip-connection features."""
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = F.relu(g1 + x1, inplace=True)
        return x * self.psi(psi)


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 features: list[int] = None, dropout: float = 0.2):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.pool = nn.MaxPool2d(2, 2)
        self.encoder = nn.ModuleList()
        self.decoder_up = nn.ModuleList()
        self.attn = nn.ModuleList()
        self.decoder_conv = nn.ModuleList()

        # Encoder
        ch = in_channels
        for f in features:
            self.encoder.append(DoubleConv(ch, f))
            ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout=dropout)

        # Decoder
        for f in reversed(features):
            self.decoder_up.append(nn.ConvTranspose2d(f * 2, f, 2, stride=2))
            self.attn.append(AttentionGate(F_g=f, F_l=f, F_int=f // 2))
            self.decoder_conv.append(DoubleConv(f * 2, f))

        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i, (up, att, conv) in enumerate(zip(self.decoder_up, self.attn, self.decoder_conv)):
            x = up(x)
            skip = skips[i]
            # Handle size mismatch from odd dimensions
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            skip = att(g=x, x=skip)
            x = conv(torch.cat([skip, x], dim=1))

        return self.final(x)


# =========================================================================
# Loss
# =========================================================================

def multiclass_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    smooth: float = 1.0,
) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    target_1h = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    losses = []
    for cls in range(1, num_classes):
        pred_flat = probs[:, cls].contiguous().view(-1)
        tgt_flat = target_1h[:, cls].contiguous().view(-1)
        intersection = (pred_flat * tgt_flat).sum()
        dice = (2 * intersection + smooth) / (pred_flat.sum() + tgt_flat.sum() + smooth)
        losses.append(1 - dice)
    return torch.stack(losses).mean()


def combined_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, target.long())
    dice = multiclass_dice_loss(logits, target)
    return 0.5 * ce + 0.5 * dice


# =========================================================================
# Dataset
# =========================================================================

def collect_training_pairs(
    img_dir: str, mask_dir: str, volume_root: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Read volume folders plus legacy flat saves, preferring volume copies."""
    pairs: list[tuple[str, str]] = []
    volume_image_names: set[str] = set()
    if volume_root is not None and Path(volume_root).is_dir():
        for volume in sorted(Path(volume_root).iterdir()):
            images = volume / 'Annotated_Bscan'
            if not images.is_dir():
                continue
            for image in sorted(images.iterdir()):
                if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                    continue
                mask = volume / 'masks' / f'{image.stem}_label_mask.png'
                if mask.is_file():
                    pairs.append((str(image), str(mask)))
                    volume_image_names.add(image.name)

    if Path(img_dir).is_dir():
        for image in sorted(Path(img_dir).iterdir()):
            if (not image.is_file() or image.suffix.lower() not in IMAGE_EXTS
                    or image.name in volume_image_names):
                continue
            mask = Path(mask_dir) / f'{image.stem}_label_mask.png'
            if mask.is_file():
                pairs.append((str(image), str(mask)))
    return pairs


class VesselDataset(Dataset):
    def __init__(self, img_dir: str, mask_dir: str, size: int = 512, augment: bool = True,
                 volume_root: str | Path | None = None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = size
        self.augment = augment

        self.pairs = collect_training_pairs(img_dir, mask_dir, volume_root)

        if not self.pairs:
            raise RuntimeError(
                f"No image-mask pairs found.\n"
                f"  Images: {img_dir}\n"
                f"  Masks:  {mask_dir}\n"
                f"  Volumes: {volume_root}\n"
                f"Run annotate_vessels.py first to create label masks."
            )
        print(f"Found {len(self.pairs)} annotated image(s).")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        img = Image.open(img_path).convert('L')
        # No convert('L'): the label mask is a paletted PNG whose pixel *indices*
        # are the class values (0..6). convert('L') would map through the palette
        # to luminance and destroy them. np.array on the P (or legacy L) image
        # yields the indices directly. Augmentations below are all NEAREST, so
        # the indices survive.
        mask = Image.open(mask_path)

        img, mask = self._augment(img, mask)

        img_t = TF.to_tensor(img)           # [1, H, W] in [0,1]
        mask_np = np.array(mask, dtype=np.int64)
        mask_np = np.clip(mask_np, 0, NUM_CLASSES - 1)
        mask_t = torch.from_numpy(mask_np).long()  # [H, W], values 0..3

        return img_t, mask_t

    def _augment(self, img: Image.Image, mask: Image.Image):
        target_size = (self.size, self.size)

        img = img.resize(target_size, Image.LANCZOS)
        mask = mask.resize(target_size, Image.NEAREST)

        if not self.augment:
            return img, mask

        # Random horizontal flip
        if random.random() > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        # Random vertical flip
        if random.random() > 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)

        # Random rotation ±30°
        if random.random() > 0.3:
            angle = random.uniform(-30, 30)
            img = TF.rotate(img, angle, interpolation=Image.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle, interpolation=Image.NEAREST, fill=0)

        # Random crop and resize (scale 0.75–1.0)
        if random.random() > 0.5:
            scale = random.uniform(0.75, 1.0)
            w, h = img.size
            cw, ch = int(w * scale), int(h * scale)
            left = random.randint(0, w - cw)
            top = random.randint(0, h - ch)
            img = img.crop((left, top, left + cw, top + ch)).resize(target_size, Image.LANCZOS)
            mask = mask.crop((left, top, left + cw, top + ch)).resize(target_size, Image.NEAREST)

        # Brightness / contrast jitter (image only)
        if random.random() > 0.5:
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))
        if random.random() > 0.5:
            from PIL import ImageEnhance
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))

        # Gaussian noise
        if random.random() > 0.5:
            arr = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, 5, arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, 'L')

        return img, mask


# =========================================================================
# Metrics
# =========================================================================

def compute_multiclass_metrics(logits: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES):
    pred = torch.argmax(logits, dim=1)
    metrics = {}
    foreground_dice = []
    foreground_iou = []

    for cls in range(1, num_classes):
        pred_cls = pred == cls
        tgt_cls = target == cls
        tp = (pred_cls & tgt_cls).sum().item()
        fp = (pred_cls & ~tgt_cls).sum().item()
        fn = (~pred_cls & tgt_cls).sum().item()
        if tp + fp + fn == 0:
            dice = float('nan')
            iou = float('nan')
        else:
            dice = (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7)
            iou = (tp + 1e-7) / (tp + fp + fn + 1e-7)
        name = CLASS_NAMES.get(cls, f'class_{cls}')
        metrics[f'{name}_dice'] = dice
        metrics[f'{name}_iou'] = iou
        if not math.isnan(dice):
            foreground_dice.append(dice)
        if not math.isnan(iou):
            foreground_iou.append(iou)

    metrics['mean_foreground_dice'] = float(np.mean(foreground_dice)) if foreground_dice else 0.0
    metrics['mean_foreground_iou'] = float(np.mean(foreground_iou)) if foreground_iou else 0.0
    return metrics


# =========================================================================
# Training loop
# =========================================================================

def train(args):
    ckpt_dir = getattr(args, 'ckpt_dir', CKPT_DIR)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = (
        torch.device('mps') if torch.backends.mps.is_available()
        else torch.device('cuda') if torch.cuda.is_available()
        else torch.device('cpu')
    )
    print(f"Device: {device}")

    n_exported = prepare_annotated_bscan_folder()
    print(f"Prepared {n_exported} annotated B-scan image(s): {TRAIN_IMG_DIR}")

    dataset = VesselDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, size=args.size, augment=True,
                            volume_root=ANNOTATIONS_DIR)

    n_total = len(dataset)
    n_val = max(1, int(n_total * 0.2))
    n_train = n_total - n_val

    if n_train < 1:
        raise RuntimeError(f"Not enough annotated images (need ≥ 2, found {n_total}).")

    torch.manual_seed(42)
    train_set, val_set = random_split(dataset, [n_train, n_val])

    # Disable augment for val — patch into dataset via a wrapper
    val_set.dataset = VesselDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, size=args.size, augment=False,
                                   volume_root=ANNOTATIONS_DIR)

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=False)

    model = AttentionUNet(in_channels=1, out_channels=NUM_CLASSES,
                          features=[32, 64, 128, 256], dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_dice = 0.0
    best_ckpt = os.path.join(ckpt_dir, 'best_model_multiclass.pth')
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mean_foreground_dice': [],
        'val_mean_foreground_iou': [],
        'val_artery_dice': [],
        'val_vein_dice': [],
        'val_unknown_dice': [],
    }

    print(f"\nTraining: {n_train} images | Validation: {n_val} images")
    print(f"Epochs: {args.epochs} | Batch: {args.batch} | LR: {args.lr} | Size: {args.size}x{args.size}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # --- Train ---
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = combined_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_set)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        metric_totals = None
        metric_counts = None
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = combined_loss(logits, masks)
                val_loss += loss.item()
                m = compute_multiclass_metrics(logits, masks)
                if metric_totals is None:
                    metric_totals = {k: 0.0 for k in m}
                    metric_counts = {k: 0 for k in m}
                for k, v in m.items():
                    if isinstance(v, float) and math.isnan(v):
                        continue
                    metric_totals[k] += v
                    metric_counts[k] += 1
        val_loss /= len(val_set)
        all_metrics = {}
        for k, total in (metric_totals or {}).items():
            count = (metric_counts or {}).get(k, 0)
            all_metrics[k] = total / count if count else float('nan')

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mean_foreground_dice'].append(all_metrics.get('mean_foreground_dice', 0.0))
        history['val_mean_foreground_iou'].append(all_metrics.get('mean_foreground_iou', 0.0))
        history['val_artery_dice'].append(all_metrics.get('artery_dice', 0.0))
        history['val_vein_dice'].append(all_metrics.get('vein_dice', 0.0))
        history['val_unknown_dice'].append(all_metrics.get('unknown_dice', 0.0))

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"mean_dice {all_metrics.get('mean_foreground_dice', 0.0):.4f} | "
              f"artery {all_metrics.get('artery_dice', 0.0):.4f} | "
              f"vein {all_metrics.get('vein_dice', 0.0):.4f} | "
              f"unknown {all_metrics.get('unknown_dice', 0.0):.4f} | "
              f"{elapsed:.1f}s")

        score = all_metrics.get('mean_foreground_dice', 0.0)
        if isinstance(score, float) and math.isnan(score):
            score = 0.0
        if score > best_val_dice:
            best_val_dice = score
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_dice': best_val_dice,
                'val_metrics': all_metrics,
                'num_classes': NUM_CLASSES,
                'class_names': CLASS_NAMES,
                'args': vars(args),
            }, best_ckpt)
            print(f"  → Best model saved (mean foreground dice={best_val_dice:.4f})")

    # Save last checkpoint
    torch.save({
        'epoch': args.epochs,
        'model_state': model.state_dict(),
        'val_dice': all_metrics.get('mean_foreground_dice', 0.0),
        'val_metrics': all_metrics,
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'args': vars(args),
    }, os.path.join(ckpt_dir, 'last_model_multiclass.pth'))

    # Save history
    history_path = os.path.join(ckpt_dir, 'history_multiclass.json')
    with open(history_path, 'w') as f:
        json.dump(history, f)

    # Plot
    _plot_history(history, ckpt_dir)

    print(f"\nTraining complete. Best mean foreground Dice: {best_val_dice:.4f}")
    print(f"Best checkpoint: {best_ckpt}")


def _plot_history(history: dict, ckpt_dir: str = CKPT_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss curves')
    axes[0].legend()

    axes[1].plot(history['val_mean_foreground_dice'], label='Mean foreground Dice')
    axes[1].plot(history['val_artery_dice'], label='Artery Dice')
    axes[1].plot(history['val_vein_dice'], label='Vein Dice')
    axes[1].plot(history['val_unknown_dice'], label='Unknown Dice')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Validation Dice by class')
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(ckpt_dir, 'training_curves_multiclass.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Training curves saved: {out}")


def main():
    parser = argparse.ArgumentParser(description="Train Attention U-Net for vessel segmentation")
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--size', type=int, default=512, help="Input image size (square)")
    parser.add_argument(
        '--ckpt-dir',
        default=CKPT_DIR,
        help="Output checkpoint directory (default: checkpoints_artery_vein; existing checkpoints/ is left untouched)",
    )
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
