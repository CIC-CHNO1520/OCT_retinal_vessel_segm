"""
Inference and evaluation for the trained Attention U-Net.

Usage:
    python test_unet.py [--ckpt checkpoints/best_model.pth] [--tta] [--threshold 0.5]

Outputs:
    OCT_Dataset_axial/Test/predictions/<filename>_pred.png   (binary mask)
    OCT_Dataset_axial/Test/predictions/<filename>_overlay.png (image + overlay)
    OCT_Dataset_axial/Test/predictions/metrics.json          (if ground truth masks exist)
"""

import os
import sys
import json
import argparse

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
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints')
os.makedirs(PRED_DIR, exist_ok=True)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


# =========================================================================
# Import model (must match train_unet.py exactly)
# =========================================================================

sys.path.insert(0, BASE_DIR)
from train_unet import AttentionUNet, compute_metrics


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


def postprocess(pred_tensor: torch.Tensor, orig_size: tuple[int, int],
                threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (prob_map, binary_mask) at original image size."""
    prob = pred_tensor.squeeze().cpu().numpy()  # [H, W]
    prob_img = Image.fromarray((prob * 255).astype(np.uint8), 'L')
    prob_img = prob_img.resize(orig_size, Image.LANCZOS)
    prob_np = np.array(prob_img, dtype=np.float32) / 255.0
    binary = (prob_np > threshold).astype(np.uint8) * 255
    return prob_np, binary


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

def make_overlay(img_path: str, binary_mask: np.ndarray, gt_mask: np.ndarray | None) -> Image.Image:
    """Create side-by-side visualization: original | prediction | GT (if available)."""
    orig = Image.open(img_path).convert('RGB')
    W, H = orig.size

    pred_pil = Image.fromarray(binary_mask, 'L').resize((W, H), Image.NEAREST)
    pred_rgb = Image.new('RGB', (W, H), (0, 0, 0))
    red_overlay = Image.new('RGB', (W, H), (255, 80, 80))
    pred_rgb = Image.composite(red_overlay, orig, pred_pil)

    panels = [orig, pred_rgb]
    labels = ['Original', 'Prediction']

    if gt_mask is not None:
        gt_pil = Image.fromarray(gt_mask, 'L').resize((W, H), Image.NEAREST)
        gt_rgb = Image.composite(Image.new('RGB', (W, H), (80, 255, 80)), orig, gt_pil)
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

    ckpt_path = args.ckpt or os.path.join(CKPT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run train_unet.py first.")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved_args = ckpt.get('args', {})
    img_size = saved_args.get('size', 512)

    model = AttentionUNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256])
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    val_dice = ckpt.get('val_dice', float('nan'))
    print(f"Loaded checkpoint: epoch {ckpt.get('epoch', '?')} | best val Dice: {val_dice:.4f}")
    print(f"Input size: {img_size}x{img_size} | TTA: {args.tta} | Threshold: {args.threshold}\n")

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

        prob_np, binary = postprocess(pred_tensor, orig_size, threshold=args.threshold)

        # Save binary prediction mask
        pred_mask_path = os.path.join(PRED_DIR, f'{stem}_pred.png')
        Image.fromarray(binary, 'L').save(pred_mask_path)

        # Load GT mask if available
        gt_mask_np = None
        gt_mask_pil = None
        for ext in ['.png', '.jpg']:
            gt_path = os.path.join(TEST_MASK_DIR, f'{stem}_mask{ext}')
            if os.path.exists(gt_path):
                gt_mask_pil = Image.open(gt_path).convert('L')
                gt_arr = np.array(gt_mask_pil.resize(orig_size, Image.NEAREST), dtype=np.uint8)
                gt_mask_np = gt_arr
                break

        # Compute metrics if GT available
        if gt_mask_np is not None:
            pred_t = torch.from_numpy(binary.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
            gt_t = torch.from_numpy((gt_mask_np > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0)
            m = compute_metrics(pred_t, gt_t, threshold=0.5)
            m['file'] = fname
            all_metrics.append(m)
            metric_str = f"  dice={m['dice']:.3f} iou={m['iou']:.3f}"
        else:
            metric_str = ""

        # Overlay visualization
        overlay = make_overlay(img_path, binary, gt_mask_np)
        overlay.save(os.path.join(PRED_DIR, f'{stem}_overlay.png'))

        print(f"[{fname}]{metric_str} → {pred_mask_path}")

    # Summary
    if all_metrics:
        avg_dice = np.mean([m['dice'] for m in all_metrics])
        avg_iou = np.mean([m['iou'] for m in all_metrics])
        avg_sens = np.mean([m['sensitivity'] for m in all_metrics])
        avg_spec = np.mean([m['specificity'] for m in all_metrics])
        print(f"\n--- Test set metrics ({len(all_metrics)} images with GT) ---")
        print(f"  Dice:        {avg_dice:.4f}")
        print(f"  IoU:         {avg_iou:.4f}")
        print(f"  Sensitivity: {avg_sens:.4f}")
        print(f"  Specificity: {avg_spec:.4f}")

        metrics_out = {
            'per_image': all_metrics,
            'mean': {'dice': avg_dice, 'iou': avg_iou,
                     'sensitivity': avg_sens, 'specificity': avg_spec}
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
    dices = [m['dice'] for m in metrics]
    ious = [m['iou'] for m in metrics]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.5), 5))
    ax.bar(x - 0.2, dices, 0.4, label='Dice', color='steelblue')
    ax.bar(x + 0.2, ious, 0.4, label='IoU', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels([os.path.splitext(n)[0] for n in names], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Score')
    ax.set_title('Per-image Dice & IoU on Test set')
    ax.legend()
    ax.axhline(np.mean(dices), color='steelblue', linestyle='--', alpha=0.5, label=f'Mean Dice={np.mean(dices):.3f}')
    plt.tight_layout()
    out = os.path.join(PRED_DIR, 'per_image_metrics.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Per-image metrics chart: {out}")


def main():
    parser = argparse.ArgumentParser(description="Test Attention U-Net on OCT images")
    parser.add_argument('--ckpt', type=str, default=None,
                        help="Path to checkpoint (default: checkpoints/best_model.pth)")
    parser.add_argument('--tta', action='store_true',
                        help="Enable test-time augmentation (4 flips, averaged)")
    parser.add_argument('--threshold', type=float, default=0.5,
                        help="Binarization threshold for predictions")
    args = parser.parse_args()
    run_inference(args)


if __name__ == '__main__':
    main()
