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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_RAW_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training')
TRAIN_IMG_DIR = os.path.join(TRAIN_RAW_DIR, 'Annotated_Bscan')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Training', 'masks')
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints')
os.makedirs(CKPT_DIR, exist_ok=True)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
IR_SPLIT_W = 496
IR_CROP_BOTTOM = 100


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
        mask_path = _mask_path_for_source(mask_dir, rel_path)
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

        return torch.sigmoid(self.final(x))


# =========================================================================
# Loss
# =========================================================================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_flat = pred.view(-1)
    tgt_flat = target.view(-1)
    intersection = (pred_flat * tgt_flat).sum()
    return 1 - (2 * intersection + smooth) / (pred_flat.sum() + tgt_flat.sum() + smooth)


def combined_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy(pred, target)
    dice = dice_loss(pred, target)
    return 0.5 * bce + 0.5 * dice


# =========================================================================
# Dataset
# =========================================================================

class VesselDataset(Dataset):
    def __init__(self, img_dir: str, mask_dir: str, size: int = 512, augment: bool = True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = size
        self.augment = augment

        mask_files = {os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith('_mask.png')}
        self.pairs: list[tuple[str, str]] = []
        for f in sorted(os.listdir(img_dir)):
            if os.path.splitext(f)[1].lower() not in IMAGE_EXTS:
                continue
            stem = os.path.splitext(f)[0]
            mask_stem = f'{stem}_mask'
            if mask_stem in mask_files:
                self.pairs.append((
                    os.path.join(img_dir, f),
                    os.path.join(mask_dir, f'{mask_stem}.png')
                ))

        if not self.pairs:
            raise RuntimeError(
                f"No image-mask pairs found.\n"
                f"  Images: {img_dir}\n"
                f"  Masks:  {mask_dir}\n"
                f"Run annotate_vessels.py first to create masks."
            )
        print(f"Found {len(self.pairs)} annotated image(s).")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img, mask = self._augment(img, mask)

        img_t = TF.to_tensor(img)           # [1, H, W] in [0,1]
        mask_t = TF.to_tensor(mask).float() # [1, H, W] in [0,1]
        mask_t = (mask_t > 0.5).float()     # binarize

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

def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    pred_bin = (pred > threshold).float()
    tgt = target.float()

    tp = (pred_bin * tgt).sum().item()
    fp = (pred_bin * (1 - tgt)).sum().item()
    fn = ((1 - pred_bin) * tgt).sum().item()
    tn = ((1 - pred_bin) * (1 - tgt)).sum().item()

    dice = (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7)
    iou = (tp + 1e-7) / (tp + fp + fn + 1e-7)
    sensitivity = (tp + 1e-7) / (tp + fn + 1e-7)
    specificity = (tn + 1e-7) / (tn + fp + 1e-7)

    return {'dice': dice, 'iou': iou, 'sensitivity': sensitivity, 'specificity': specificity}


# =========================================================================
# Training loop
# =========================================================================

def train(args):
    device = (
        torch.device('mps') if torch.backends.mps.is_available()
        else torch.device('cuda') if torch.cuda.is_available()
        else torch.device('cpu')
    )
    print(f"Device: {device}")

    n_exported = prepare_annotated_bscan_folder()
    print(f"Prepared {n_exported} annotated B-scan image(s): {TRAIN_IMG_DIR}")

    dataset = VesselDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, size=args.size, augment=True)

    n_total = len(dataset)
    n_val = max(1, int(n_total * 0.2))
    n_train = n_total - n_val

    if n_train < 1:
        raise RuntimeError(f"Not enough annotated images (need ≥ 2, found {n_total}).")

    torch.manual_seed(42)
    train_set, val_set = random_split(dataset, [n_train, n_val])

    # Disable augment for val — patch into dataset via a wrapper
    val_set.dataset = VesselDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, size=args.size, augment=False)

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=False)

    model = AttentionUNet(in_channels=1, out_channels=1,
                          features=[32, 64, 128, 256], dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_dice = 0.0
    best_ckpt = os.path.join(CKPT_DIR, 'best_model.pth')
    history = {'train_loss': [], 'val_loss': [], 'val_dice': [], 'val_iou': []}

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
            preds = model(imgs)
            loss = combined_loss(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_set)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        all_metrics = {'dice': 0, 'iou': 0, 'sensitivity': 0, 'specificity': 0}
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                loss = combined_loss(preds, masks)
                val_loss += loss.item()
                m = compute_metrics(preds, masks)
                for k in all_metrics:
                    all_metrics[k] += m[k]
        val_loss /= len(val_set)
        for k in all_metrics:
            all_metrics[k] /= len(val_set)

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(all_metrics['dice'])
        history['val_iou'].append(all_metrics['iou'])

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"dice {all_metrics['dice']:.4f} | iou {all_metrics['iou']:.4f} | "
              f"sens {all_metrics['sensitivity']:.4f} | spec {all_metrics['specificity']:.4f} | "
              f"{elapsed:.1f}s")

        if all_metrics['dice'] > best_val_dice:
            best_val_dice = all_metrics['dice']
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_dice': best_val_dice,
                'args': vars(args),
            }, best_ckpt)
            print(f"  → Best model saved (dice={best_val_dice:.4f})")

    # Save last checkpoint
    torch.save({
        'epoch': args.epochs,
        'model_state': model.state_dict(),
        'val_dice': all_metrics['dice'],
        'args': vars(args),
    }, os.path.join(CKPT_DIR, 'last_model.pth'))

    # Save history
    history_path = os.path.join(CKPT_DIR, 'history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f)

    # Plot
    _plot_history(history)

    print(f"\nTraining complete. Best val Dice: {best_val_dice:.4f}")
    print(f"Best checkpoint: {best_ckpt}")


def _plot_history(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss curves')
    axes[0].legend()

    axes[1].plot(history['val_dice'], label='Val Dice')
    axes[1].plot(history['val_iou'], label='Val IoU')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Validation metrics')
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(CKPT_DIR, 'training_curves.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Training curves saved: {out}")


def main():
    parser = argparse.ArgumentParser(description="Train Attention U-Net for vessel segmentation")
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--size', type=int, default=512, help="Input image size (square)")
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
