"""
Inference and evaluation for the trained Attention U-Net.

Usage:
    python test_unet.py [--ckpt checkpoints/best_model.pth] [--tta] [--threshold 0.5]

Outputs:
    OCT_Dataset_axial/Test/predictions/<filename>_pred_label.png   (0=background, 1=artery, 2=vein, 3=unknown)
    OCT_Dataset_axial/Test/predictions/<filename>_artery.png       (binary artery mask)
    OCT_Dataset_axial/Test/predictions/<filename>_vein.png         (binary vein mask)
    OCT_Dataset_axial/Test/predictions/<filename>_unknown.png      (binary unknown-vessel mask)
    OCT_Dataset_axial/Test/predictions/<filename>_overlay.png      (image + colored overlay)
    OCT_Dataset_axial/Test/predictions/metrics.json                (if ground truth label masks exist)
"""

import os
import sys
import json
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMG_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Test')
TEST_MASK_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Test', 'masks')   # optional GT
PRED_DIR = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Test', 'predictions')
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints_artery_vein')
os.makedirs(PRED_DIR, exist_ok=True)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


# =========================================================================
# Import model (must match train_unet.py exactly)
# =========================================================================

sys.path.insert(0, BASE_DIR)
from train_unet import AttentionUNet, CLASS_NAMES, CLASS_RGB, NUM_CLASSES, compute_multiclass_metrics


# =========================================================================
# Preprocessing
# =========================================================================

def load_and_preprocess(img_path: str, size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Load image, return tensor [1,1,H,W] and original (W, H)."""
    img = Image.open(img_path).convert('L')
    orig_size = img.size  # (W, H)
    img_resized = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return tensor, orig_size


def postprocess(logits_tensor: torch.Tensor, orig_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities [C,H,W], label_mask [H,W]) at original image size."""
    probs = F.softmax(logits_tensor, dim=1).squeeze(0).cpu().numpy()
    resized_probs = []
    for cls_prob in probs:
        prob_img = Image.fromarray((cls_prob * 255).astype(np.uint8), 'L')
        prob_img = prob_img.resize(orig_size, Image.LANCZOS)
        resized_probs.append(np.array(prob_img, dtype=np.float32) / 255.0)
    prob_np = np.stack(resized_probs, axis=0)
    label_mask = np.argmax(prob_np, axis=0).astype(np.uint8)
    return prob_np, label_mask


# =========================================================================
# Test-time augmentation (TTA): flips
# =========================================================================

def predict_with_tta(model: torch.nn.Module, tensor: torch.Tensor,
                     device: torch.device) -> torch.Tensor:
    """Average predictions over 4 flip augmentations."""
    preds = []
    for flip_h in [False, True]:
        for flip_v in [False, True]:
            t = tensor.clone()
            if flip_h:
                t = torch.flip(t, dims=[3])
            if flip_v:
                t = torch.flip(t, dims=[2])
            with torch.no_grad():
                p = model(t.to(device))
            if flip_h:
                p = torch.flip(p, dims=[3])
            if flip_v:
                p = torch.flip(p, dims=[2])
            preds.append(p)
    return torch.mean(torch.stack(preds), dim=0)


# =========================================================================
# Visualization
# =========================================================================

def label_mask_to_rgb(label_mask: np.ndarray) -> Image.Image:
    rgb = np.zeros((*label_mask.shape, 3), dtype=np.uint8)
    for cls, color in CLASS_RGB.items():
        rgb[label_mask == cls] = color
    return Image.fromarray(rgb, 'RGB')


def blend_label_overlay(orig: Image.Image, label_mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    overlay = label_mask_to_rgb(label_mask).resize(orig.size, Image.NEAREST)
    mask = Image.fromarray((label_mask > 0).astype(np.uint8) * 255, 'L').resize(orig.size, Image.NEAREST)
    blended = Image.blend(orig, overlay, alpha)
    return Image.composite(blended, orig, mask)


def make_overlay(img_path: str, pred_label: np.ndarray, gt_label: np.ndarray | None) -> Image.Image:
    """Create side-by-side visualization: original | prediction | GT (if available)."""
    orig = Image.open(img_path).convert('RGB')
    W, H = orig.size

    pred_rgb = blend_label_overlay(orig, pred_label)

    panels = [orig, pred_rgb]
    labels = ['Original', 'Prediction']

    if gt_label is not None:
        gt_rgb = blend_label_overlay(orig, gt_label)
        panels.append(gt_rgb)
        labels.append('Ground Truth')

    total_w = sum(p.size[0] for p in panels) + 10 * (len(panels) - 1)
    combined = Image.new('RGB', (total_w, H + 25), (30, 30, 30))
    x = 0
    for panel, label in zip(panels, labels):
        combined.paste(panel, (x, 25))
        draw = ImageDraw.Draw(combined)
        draw.text((x + 5, 5), label, fill=(255, 255, 255))
        x += panel.size[0] + 10

    return combined


def _label_mask_path(mask_dir: str, stem: str, ext: str) -> str:
    return os.path.join(mask_dir, f'{stem}_label_mask{ext}')


# =========================================================================
# Main inference loop
# =========================================================================

def run_inference(args):
    device = (
        torch.device('mps') if torch.backends.mps.is_available()
        else torch.device('cuda') if torch.cuda.is_available()
        else torch.device('cpu')
    )
    print(f"Device: {device}")

    ckpt_path = args.ckpt or os.path.join(CKPT_DIR, 'best_model_multiclass.pth')
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run train_unet.py first.")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved_args = ckpt.get('args', {})
    img_size = saved_args.get('size', 512)
    num_classes = int(ckpt.get('num_classes', NUM_CLASSES))

    model = AttentionUNet(in_channels=1, out_channels=num_classes, features=[32, 64, 128, 256])
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    val_dice = ckpt.get('val_dice', float('nan'))
    print(f"Loaded checkpoint: epoch {ckpt.get('epoch', '?')} | best mean foreground Dice: {val_dice:.4f}")
    print(f"Input size: {img_size}x{img_size} | classes: {num_classes} | TTA: {args.tta}\n")

    test_files = sorted([
        f for f in os.listdir(TEST_IMG_DIR)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS and not f.startswith('.')
    ])

    all_metrics = []
    has_gt = os.path.isdir(TEST_MASK_DIR)

    for fname in test_files:
        img_path = os.path.join(TEST_IMG_DIR, fname)
        stem = os.path.splitext(fname)[0]

        tensor, orig_size = load_and_preprocess(img_path, img_size)

        if args.tta:
            pred_tensor = predict_with_tta(model, tensor, device)
        else:
            with torch.no_grad():
                pred_tensor = model(tensor.to(device))

        prob_np, pred_label = postprocess(pred_tensor, orig_size)

        # Save multiclass prediction masks
        pred_label_path = os.path.join(PRED_DIR, f'{stem}_pred_label.png')
        Image.fromarray(pred_label, 'L').save(pred_label_path)
        for cls in range(1, num_classes):
            cls_name = CLASS_NAMES.get(cls, f'class_{cls}')
            cls_mask = (pred_label == cls).astype(np.uint8) * 255
            Image.fromarray(cls_mask, 'L').save(os.path.join(PRED_DIR, f'{stem}_{cls_name}.png'))

        # Load GT mask if available
        gt_label_np = None
        for ext in ['.png', '.jpg']:
            gt_path = _label_mask_path(TEST_MASK_DIR, stem, ext)
            if os.path.exists(gt_path):
                # No convert('L'): the label mask is a paletted PNG whose pixel
                # indices are the class values (0..6). convert('L') would map
                # them through the palette to luminance; np.array on the P (or
                # legacy L) image yields the indices directly.
                gt_label_pil = Image.open(gt_path)
                gt_label_np = np.array(gt_label_pil.resize(orig_size, Image.NEAREST), dtype=np.uint8)
                gt_label_np = np.clip(gt_label_np, 0, num_classes - 1)
                break

        # Compute metrics if GT available
        if gt_label_np is not None:
            pred_logits = torch.from_numpy(prob_np).unsqueeze(0)
            gt_t = torch.from_numpy(gt_label_np.astype(np.int64)).unsqueeze(0)
            m = compute_multiclass_metrics(pred_logits, gt_t, num_classes=num_classes)
            m['file'] = fname
            all_metrics.append(m)
            metric_str = (
                f"  mean_dice={m.get('mean_foreground_dice', 0.0):.3f} "
                f"artery={m.get('artery_dice', 0.0):.3f} "
                f"vein={m.get('vein_dice', 0.0):.3f}"
            )
        else:
            metric_str = ""

        # Overlay visualization
        overlay = make_overlay(img_path, pred_label, gt_label_np)
        overlay.save(os.path.join(PRED_DIR, f'{stem}_overlay.png'))

        print(f"[{fname}]{metric_str} → {pred_label_path}")

    # Summary
    if all_metrics:
        mean_metrics = {}
        metric_keys = [key for key in all_metrics[0] if key != 'file']
        for key in metric_keys:
            values = [
                m[key] for m in all_metrics
                if key in m and not (isinstance(m[key], float) and math.isnan(m[key]))
            ]
            mean_metrics[key] = float(np.mean(values)) if values else float('nan')
        print(f"\n--- Test set metrics ({len(all_metrics)} images with GT) ---")
        for key, value in mean_metrics.items():
            print(f"  {key}: {value:.4f}")

        metrics_out = {
            'per_image': all_metrics,
            'mean': mean_metrics,
            'class_names': {str(k): v for k, v in CLASS_NAMES.items()},
        }
        metrics_path = os.path.join(PRED_DIR, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_out, f, indent=2)
        print(f"\nMetrics saved: {metrics_path}")

        # Bar chart per image
        _plot_per_image_metrics(all_metrics)

    print(f"\nAll predictions saved to: {PRED_DIR}")


def _plot_per_image_metrics(metrics: list[dict]):
    names = [m['file'] for m in metrics]
    mean_dices = [m.get('mean_foreground_dice', 0.0) for m in metrics]
    artery_dices = [m.get('artery_dice', 0.0) for m in metrics]
    vein_dices = [m.get('vein_dice', 0.0) for m in metrics]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.5), 5))
    ax.bar(x - 0.25, mean_dices, 0.25, label='Mean Dice', color='steelblue')
    ax.bar(x, artery_dices, 0.25, label='Artery Dice', color='firebrick')
    ax.bar(x + 0.25, vein_dices, 0.25, label='Vein Dice', color='royalblue')
    ax.set_xticks(x)
    ax.set_xticklabels([os.path.splitext(n)[0] for n in names], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Score')
    ax.set_title('Per-image multiclass Dice on Test set')
    ax.legend()
    ax.axhline(np.mean(mean_dices), color='steelblue', linestyle='--', alpha=0.5)
    plt.tight_layout()
    out = os.path.join(PRED_DIR, 'per_image_metrics.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Per-image metrics chart: {out}")


def main():
    parser = argparse.ArgumentParser(description="Test Attention U-Net on OCT images")
    parser.add_argument('--ckpt', type=str, default=None,
                        help="Path to checkpoint (default: checkpoints_artery_vein/best_model_multiclass.pth)")
    parser.add_argument('--tta', action='store_true',
                        help="Enable test-time augmentation (4 flips, averaged)")
    parser.add_argument('--threshold', type=float, default=0.5,
                        help="Ignored for multiclass checkpoints; kept for CLI compatibility")
    args = parser.parse_args()
    run_inference(args)


if __name__ == '__main__':
    main()
