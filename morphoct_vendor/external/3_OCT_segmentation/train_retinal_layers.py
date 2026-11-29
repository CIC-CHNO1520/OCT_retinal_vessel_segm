#!/usr/bin/env python3
"""Train a 2-D/2.5-D retinal layer segmenter from the MorphOCT3D packages.

The ZIP files in ``Dataset/Drepa_Necker`` and ``Dataset/LP_PRthickness`` are
read directly; they do not need to be unpacked.  The network predicts one
heatmap per retinal boundary (ILM, RNFL, ..., BM).  At inference, the layer
coordinate for each A-scan is the row of the heatmap maximum.  Splits are by
patient package, never by B-scan, to prevent adjacent scans from leaking
between train and validation/test sets.

Example:
  python train_retinal_layers.py --epochs 40 --channels 3 --output runs/retina

Requires: Python 3.10+, numpy, Pillow and PyTorch.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet34_Weights, resnet34

LAYERS = ("ilm", "rnfl", "gcl", "ipl", "inl", "opl", "elm", "pr1", "pr2", "rpe", "bm")
# MorphOCT3D uses matplotlib's tab10 palette in layer order.
MORPHOCT_TAB10 = (
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207),
)


def _patient_from_zip(path: Path) -> str:
    return path.stem[:-3] if path.stem.endswith("_ML") else path.stem


@dataclass(frozen=True)
class SampleRef:
    zip_path: str
    root: str
    index: int
    patient: str


class MorphOCTZipDataset(Dataset):
    """Lazy ZIP-backed dataset returning ``image[C,H,W]`` and heatmap targets."""

    def __init__(self, refs: List[SampleRef], height: int = 256, width: int = 512,
                 channels: int = 3, sigma_px: float = 2.0):
        if channels not in (1, 3):
            raise ValueError("--channels must be 1 or 3")
        self.refs, self.height, self.width = refs, height, width
        self.channels, self.sigma_px = channels, float(sigma_px)
        self._zips: Dict[str, ZipFile] = {}
        self._surfaces: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}

    def __len__(self):
        return len(self.refs)

    def _zip(self, path: str) -> ZipFile:
        if path not in self._zips:
            self._zips[path] = ZipFile(path, "r")
        return self._zips[path]

    def _surface_dict(self, ref: SampleRef) -> Dict[str, np.ndarray]:
        key = (ref.zip_path, ref.root)
        if key not in self._surfaces:
            z = self._zip(ref.zip_path)
            result = {}
            for layer in LAYERS:
                member = f"{ref.root}/surfaces/{layer}_surface.npy"
                result[layer] = np.load(io.BytesIO(z.read(member)), allow_pickle=False).astype(np.float32)
            self._surfaces[key] = result
        return self._surfaces[key]

    def __getitem__(self, item: int):
        ref = self.refs[item]
        z = self._zip(ref.zip_path)
        image_members = [f"{ref.root}/images/bscan_{i:04d}.png" for i in (ref.index - 1, ref.index, ref.index + 1)]
        frames = []
        # Read the centre first.  At the volume edges, replicate it for the
        # missing neighbour instead of padding with a black artificial scan.
        centre_member = image_members[1]
        with Image.open(io.BytesIO(z.read(centre_member))) as im:
            centre = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        requested = image_members if self.channels == 3 else [centre_member]
        for member in requested:
            try:
                with Image.open(io.BytesIO(z.read(member))) as im:
                    frames.append(np.asarray(im.convert("L"), dtype=np.float32) / 255.0)
            except KeyError:
                # Edge scans: replicate the central scan rather than crossing a volume.
                frames.append(centre.copy())
        image = np.stack([np.asarray(Image.fromarray((f * 255).astype(np.uint8)).resize(
            (self.width, self.height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 for f in frames])

        surfaces = self._surface_dict(ref)
        target = np.zeros((len(LAYERS), self.height, self.width), dtype=np.float32)
        valid = np.zeros((len(LAYERS), self.width), dtype=np.float32)
        yy = np.arange(self.height, dtype=np.float32)[:, None]
        for k, layer in enumerate(LAYERS):
            row = surfaces[layer][ref.index]
            x_old = np.arange(row.shape[0], dtype=np.float32)
            finite = np.isfinite(row) & (row >= 0) & (row < max(1, frames[0].shape[0]))
            if finite.sum() < 2:
                continue
            x_new = np.linspace(0, row.shape[0] - 1, self.width, dtype=np.float32)
            y_new = np.interp(x_new, x_old[finite], row[finite]) * (self.height / frames[0].shape[0])
            ok = np.interp(x_new, x_old, finite.astype(np.float32)) > 0.5
            valid[k] = ok.astype(np.float32)
            target[k] = np.exp(-0.5 * ((yy - y_new[None, :]) / self.sigma_px) ** 2) * valid[k][None, :]
        return torch.from_numpy(image), torch.from_numpy(target), torch.from_numpy(valid)


def discover(dataset_root: Path) -> List[SampleRef]:
    refs: List[SampleRef] = []
    for zp in sorted(dataset_root.glob("*/*_ML.zip")):
        patient = _patient_from_zip(zp)
        with ZipFile(zp) as z:
            names = set(z.namelist())
            image_members = sorted(n for n in names if "/images/bscan_" in n and n.endswith(".png"))
            roots = sorted({n.rsplit("/images/", 1)[0] for n in image_members})
            for root in roots:
                # A volume is eligible only if all retinal boundaries exist.
                if not all(f"{root}/surfaces/{layer}_surface.npy" in names for layer in LAYERS):
                    continue
                for n in image_members:
                    if not n.startswith(root + "/images/"):
                        continue
                    stem = Path(n).stem
                    try:
                        index = int(stem.split("_")[-1])
                    except ValueError:
                        continue
                    refs.append(SampleRef(str(zp), root, index, patient))
    return refs


def split_by_patient(refs: List[SampleRef], seed: int, val_frac: float, test_frac: float):
    patients = sorted({r.patient for r in refs})
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_test = max(1, round(len(patients) * test_frac)) if test_frac else 0
    n_val = max(1, round(len(patients) * val_frac)) if val_frac else 0
    test, val = set(patients[:n_test]), set(patients[n_test:n_test + n_val])
    train = set(patients[n_test + n_val:])
    return ([r for r in refs if r.patient in train],
            [r for r in refs if r.patient in val],
            [r for r in refs if r.patient in test],
            {"train": sorted(train), "val": sorted(val), "test": sorted(test)})


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)


class _Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = DoubleConv(in_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class ResUNet34(nn.Module):
    """U-Net decoder on a ResNet-34 ImageNet encoder."""
    def __init__(self, in_channels=3, out_channels=len(LAYERS), pretrained=True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        enc = resnet34(weights=weights)
        if in_channels != 3:
            old = enc.conv1
            conv = nn.Conv2d(in_channels, old.out_channels, old.kernel_size,
                             old.stride, old.padding, bias=False)
            with torch.no_grad():
                conv.weight[:] = old.weight.mean(dim=1, keepdim=True) if in_channels == 1 else old.weight[:, :in_channels]
            enc.conv1 = conv
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.e1, self.e2, self.e3, self.e4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.d3 = _Up(512, 256, 256)
        self.d2 = _Up(256, 128, 128)
        self.d1 = _Up(128, 64, 64)
        self.d0 = _Up(64, 64, 32)
        self.out = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        s = self.stem(x)       # H/2
        a = self.e1(self.pool(s))  # H/4
        b = self.e2(a)          # H/8
        c = self.e3(b)          # H/16
        d = self.e4(c)          # H/32
        u = self.d3(d, c); u = self.d2(u, b); u = self.d1(u, a); u = self.d0(u, s)
        u = nn.functional.interpolate(u, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(u)


def run_epoch(model, loader, optimizer, device):
    train = optimizer is not None; model.train(train); total = 0.0; count = 0
    for image, target, valid in loader:
        image, target, valid = image.to(device), target.to(device), valid.to(device)
        pred = torch.sigmoid(model(image))
        weight = 1.0 + 8.0 * target
        mask = valid[:, :, None, :]
        loss = ((pred - target).pow(2) * weight * mask).sum() / (weight * mask).sum().clamp_min(1.0)
        if train:
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        total += float(loss.detach()) * image.size(0); count += image.size(0)
    return total / max(1, count)


@torch.no_grad()
def save_epoch_overlays(model, refs, dataset, device, folder: Path, epoch: int, count: int = 4):
    """Save prediction/target overlays from one held-out patient every epoch."""
    if not refs:
        return float("nan")
    patient = refs[0].patient
    chosen = [r for r in refs if r.patient == patient][:count]
    out_dir = folder / f"epoch_{epoch:03d}_{patient}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval(); errors = []
    for j, ref in enumerate(chosen):
        x, target, valid = dataset[dataset.refs.index(ref)]
        pred = torch.sigmoid(model(x.unsqueeze(0).to(device)))[0].cpu().numpy()
        target = target.numpy(); valid = valid.numpy()
        # Central grayscale image, enlarged to the model's output dimensions.
        img = (x[1 if x.shape[0] == 3 else 0].numpy() * 255).clip(0, 255).astype(np.uint8)
        base = Image.fromarray(img, mode="L").convert("RGB")
        # Left = model prediction, right = ground truth, same layer colors.
        canvas = Image.new("RGB", (base.width * 2, base.height), (0, 0, 0))
        canvas.paste(base, (0, 0)); canvas.paste(base, (base.width, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, base.width - 1, 18), fill=(0, 0, 0))
        draw.rectangle((base.width, 0, base.width * 2 - 1, 18), fill=(0, 0, 0))
        draw.text((6, 3), "Prediction", fill=(255, 255, 255))
        draw.text((base.width + 6, 3), "Ground truth", fill=(255, 255, 255))
        error_rows = []
        for k in range(len(LAYERS)):
            ok = valid[k] > 0.5
            if not ok.any():
                continue
            yt = np.argmax(target[k], axis=0)
            yp = np.argmax(pred[k], axis=0)
            error_rows.extend(np.abs(yp[ok] - yt[ok]).tolist())
            color = MORPHOCT_TAB10[k % len(MORPHOCT_TAB10)]
            xs = np.flatnonzero(ok)
            pred_pts = [(int(xx), int(yp[xx])) for xx in xs]
            truth_pts = [(int(xx) + base.width, int(yt[xx])) for xx in xs]
            if len(pred_pts) > 1:
                draw.line(pred_pts, fill=color, width=2)
                draw.line(truth_pts, fill=color, width=2)
        canvas.save(out_dir / f"bscan_{ref.index:04d}.png")
        if error_rows:
            errors.extend(error_rows)
    return float(np.mean(errors)) if errors else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path(__file__).parent / "Dataset")
    ap.add_argument("--output", type=Path, default=Path(__file__).parent / "runs" / "retinal_layers")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--height", type=int, default=512); ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--channels", type=int, choices=(1, 3), default=3); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True,
                    help="use ImageNet ResNet-34 weights (default)")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                    help="initialize the ResNet encoder randomly")
    ap.add_argument("--val-fraction", type=float, default=.15); ap.add_argument("--test-fraction", type=float, default=.15)
    ap.add_argument("--workers", type=int, default=0); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    refs = discover(args.dataset)
    if not refs: raise SystemExit("No complete volumes with all retinal surfaces were found.")
    train, val, test, groups = split_by_patient(refs, args.seed, args.val_fraction, args.test_fraction)
    args.output.mkdir(parents=True, exist_ok=True); (args.output / "split.json").write_text(json.dumps(groups, indent=2))
    print(f"Samples: train={len(train)} val={len(val)} test={len(test)}; patients={ {k: len(v) for k,v in groups.items()} }")
    common = dict(height=args.height, width=args.width, channels=args.channels)
    tr = DataLoader(MorphOCTZipDataset(train, **common), args.batch_size, shuffle=True, num_workers=args.workers)
    va_dataset = MorphOCTZipDataset(val, **common)
    test_dataset = MorphOCTZipDataset(test, **common)
    va = DataLoader(va_dataset, args.batch_size, shuffle=False, num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = ResUNet34(args.channels, pretrained=args.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        tl, vl = run_epoch(model, tr, opt, device), run_epoch(model, va, None, device)
        overlay_error = save_epoch_overlays(model, test, test_dataset, device,
                                            args.output / "overlays", epoch, count=4)
        print(f"epoch {epoch:03d}/{args.epochs}: train={tl:.6f} val={vl:.6f} "
              f"heldout_overlay_MAE={overlay_error:.2f}px "
              f"overlays={args.output / 'overlays'} device={device}")
        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                        "heldout_overlay_mae_px": overlay_error})
        with (args.output / "losses.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(7, 4)); plt.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train")
            plt.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="validation")
            plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(alpha=.25); plt.legend(); plt.tight_layout()
            plt.savefig(args.output / "loss_curve.png", dpi=150); plt.close()
        except Exception as exc: print(f"warning: could not save loss curve: {exc}")
        if vl < best:
            best = vl; torch.save({"model": model.state_dict(), "layers": LAYERS, "height": args.height, "width": args.width, "channels": args.channels, "backbone": "resnet34", "pretrained": args.pretrained}, args.output / "best.pt")
    print(f"Saved {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
