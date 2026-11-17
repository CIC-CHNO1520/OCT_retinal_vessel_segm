#!/usr/bin/env python3
"""
Pre-seed the IR artery/vein GUI with predictions from the lateral U-Net.

The lateral model (models/unet_ir_selftrain.pth) is already trained on RAVIR
with 3 classes (background / artery / vein), but `ir_vessel_segmentation_dl`
merges artery and vein into one vessel mask because the OCT pipeline only wants
geometry. This script keeps the classes apart and turns them into *seeds* for
`ir_vessel_label_gui`, so the first-stage GUI opens with the vessel tree already
classified instead of blank.

Seeds, not a dense mask, on purpose:

  * The GUI loads an existing label mask into `label_manual`, and `_combined_mask`
    forces every labelled pixel to be vessel. A dense prediction there would pin
    the mask open and the `Threshold` slider would stop shrinking it.
  * The GUI already knows how to turn sparse seeds into a full classification --
    that is what `A/V apply` does. Seeding plays to that instead of duplicating it.

A seed is only emitted where the model *and* the GUI's classical detector agree
there is vessel, because the graph is built on the classical candidate mask: a
seed off that mask propagates nowhere and trips the MIN_LOCAL_VESSELNESS guard.

Usage
-----
  python ir_av_preseed.py Dataset/scan.E2E              # write seeds
  python ir_av_preseed.py Dataset/scan.E2E --dense      # write full prediction
  python ir_av_preseed.py Dataset/scan.E2E --dry-run    # report, write nothing
  python ir_av_preseed.py Dataset/scan.E2E --preview qc.png

Then open the GUI as usual and press `A/V apply` (R):
  python annotate_vessels.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.measure import label as cc_label
from skimage.morphology import dilation, disk, skeletonize

from ir_vessel_label_gui import (
    LABEL_NAMES,
    dark_vessel_probability,
    filter_small_components,
    ir_output_paths,
    load_ir_from_e2e,
    save_ir_label_outputs,
)
from ir_vessel_segmentation_dl import MODEL_PATH, load_model, predict_class_probs

# Defaults mirror ir_vessel_label_gui's own startup state, so the seeds land on
# the same candidate mask the user will see when the GUI opens.
GUI_THRESHOLD = 0.15
GUI_MIN_SIZE = 60

# A seed is a claim about a vessel's class, so it should only be planted where
# the model is actually sure. Below this the segment is left unlabelled for the
# user to call.
#
# 0.90 is chosen from the model's own calibration on RAVIR, measured on vessel
# centrelines (where seeds go):
#
#     confidence >=   0.50   0.70   0.80   0.90   0.95
#     A/V accuracy    0.71   0.84   0.91   0.97   0.99
#     centreline kept  100%    51%    32%    17%     9%
#
# The two failure modes are not symmetric. An unlabelled vessel costs one click;
# a *wrongly* labelled one propagates through the whole branch on `A/V apply` and
# has to be spotted before it can be fixed. Seeds are sparse (one per ~45px of
# centreline), so keeping only the top 17% of centreline pixels still leaves far
# more candidates than there are branches -- precision is nearly free here.
# Those numbers come from images the model trained on, so treat them as a
# ceiling and prefer the conservative end.
MIN_SEED_CONFIDENCE = 0.90
# Spacing between seeds along a vessel centreline (px). The graph propagates
# from each seed, so one per branch is enough; a few give it redundancy.
SEED_SPACING = 45
# Seeds are drawn as small disks so they survive the GUI's own filtering and are
# visible as brush strokes.
SEED_RADIUS = 2
ARTERY, VEIN = 1, 2


def av_predictions(ir: np.ndarray, model_path: Path = MODEL_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Return (class_map, confidence) for the IR image.

    class_map is 0=background / 1=artery / 2=vein, confidence is the winning
    artery-vs-vein probability where the model sees vessel at all.
    """
    model, out_ch = load_model(model_path)
    if out_ch != 3:
        raise SystemExit(
            f"{model_path} is a {out_ch}-channel model; artery/vein pre-seeding needs the "
            "3-class RAVIR model. Retrain with:\n"
            "  python ir_vessel_segmentation_dl.py --train"
        )
    probs = predict_class_probs(model, ir, out_ch)
    p_art, p_vein = probs[1], probs[2]

    vessel = (p_art + p_vein) >= 0.5
    class_map = np.where(p_art >= p_vein, ARTERY, VEIN).astype(np.uint8)
    class_map[~vessel] = 0
    # Confidence in the *class*, not in vesselness: how lopsided the artery/vein
    # split is once we have decided there is a vessel here.
    denom = p_art + p_vein
    confidence = np.divide(
        np.maximum(p_art, p_vein), denom,
        out=np.zeros_like(p_art), where=denom > 1e-6,
    )
    return class_map, confidence.astype(np.float32)


def classical_candidate_mask(ir: np.ndarray, threshold: float, min_size: int) -> np.ndarray:
    """The vessel mask the GUI itself will build at these slider settings."""
    prob = dark_vessel_probability(ir)
    return filter_small_components(prob >= float(threshold), int(min_size))


def _sample_along(component: np.ndarray, spacing: int) -> list[tuple[int, int]]:
    """Pick points spread out along one skeleton component.

    Greedy farthest-first over the component's pixels: take a pixel, exclude
    everything within `spacing` of it, repeat. Keeps seeds off each other's toes
    without needing a real branch decomposition.
    """
    ys, xs = np.nonzero(component)
    if len(ys) == 0:
        return []
    picked: list[tuple[int, int]] = []
    remaining = np.ones(len(ys), dtype=bool)
    while remaining.any():
        idx = int(np.flatnonzero(remaining)[len(np.flatnonzero(remaining)) // 2])
        y, x = int(ys[idx]), int(xs[idx])
        picked.append((y, x))
        d2 = (ys - y) ** 2 + (xs - x) ** 2
        remaining &= d2 > spacing**2
    return picked


def build_seed_mask(
    class_map: np.ndarray,
    confidence: np.ndarray,
    candidate: np.ndarray,
    spacing: int = SEED_SPACING,
    min_conf: float = MIN_SEED_CONFIDENCE,
    radius: int = SEED_RADIUS,
) -> tuple[np.ndarray, dict]:
    """Turn a dense A/V prediction into sparse seeds on the candidate mask."""
    agree = (class_map > 0) & candidate
    seeds = np.zeros(class_map.shape, dtype=np.uint8)
    stats = {"segments": 0, "seeded": 0, "skipped_low_conf": 0, "artery": 0, "vein": 0}
    if not agree.any():
        return seeds, stats

    # Seeds go on the centreline: it is the part of the vessel the GUI's graph
    # is built from, and it stays clear of the boundary where the model is least
    # certain which side of the wall it is on.
    skeleton = skeletonize(agree) & agree
    # Distance to the mask edge lets us prefer the vessel core over its rim.
    depth = distance_transform_edt(agree)

    components = cc_label(skeleton, connectivity=2)
    for comp_id in range(1, int(components.max()) + 1):
        component = components == comp_id
        stats["segments"] += 1
        for y, x in _sample_along(component, spacing):
            if confidence[y, x] < min_conf:
                stats["skipped_low_conf"] += 1
                continue
            cls = int(class_map[y, x])
            if cls == 0:
                continue
            seeds[y, x] = cls
            stats["seeded"] += 1
            stats["artery" if cls == ARTERY else "vein"] += 1

    if radius > 0 and seeds.any():
        grown = np.zeros_like(seeds)
        for cls in (ARTERY, VEIN):
            m = dilation(seeds == cls, disk(radius)) & agree
            grown[m] = cls
        # Keep the exact seed pixels authoritative if dilation overlapped.
        grown[seeds > 0] = seeds[seeds > 0]
        seeds = grown

    stats["depth_median"] = float(np.median(depth[skeleton])) if skeleton.any() else 0.0
    return seeds, stats


# A real retinal field carries both arteries and veins in roughly comparable
# amounts -- on RAVIR this model puts 40-56% of vessel pixels in the artery
# class. If a scan comes back overwhelmingly one class, the A/V head has
# collapsed rather than found an unusual eye, and its seeds are worthless.
# Observed on a 30-degree Heidelberg E2E localizer: 18 confident artery pixels
# against 16412 vein. Refuse rather than seed the whole tree wrong.
MIN_CLASS_SHARE = 0.10


def check_class_balance(stats: dict) -> str | None:
    """Return a complaint if the artery/vein split looks degenerate."""
    total = stats["artery"] + stats["vein"]
    if total == 0:
        return "no seeds passed the confidence cut"
    share = min(stats["artery"], stats["vein"]) / total
    if share < MIN_CLASS_SHARE:
        minority = "artery" if stats["artery"] < stats["vein"] else "vein"
        return (
            f"seeds are {stats['artery']} artery / {stats['vein']} vein -- "
            f"{minority} is {share * 100:.1f}% of them, under the {MIN_CLASS_SHARE * 100:.0f}% "
            "floor. The classifier has collapsed to one class on this scan"
        )
    return None


def _preview(ir: np.ndarray, label: np.ndarray, out_path: Path) -> None:
    from ir_vessel_label_gui import _make_overlay_image

    ir_rgb = Image.fromarray((np.clip(ir, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _make_overlay_image(ir_rgb, label).save(out_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("e2e", type=Path, help="Path to the .E2E scan")
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--threshold", type=float, default=GUI_THRESHOLD,
                    help="Match the GUI's Threshold slider (default: %(default)s)")
    ap.add_argument("--min-size", type=int, default=GUI_MIN_SIZE)
    ap.add_argument("--spacing", type=int, default=SEED_SPACING,
                    help="Seed spacing along a vessel in px (default: %(default)s)")
    ap.add_argument("--min-conf", type=float, default=MIN_SEED_CONFIDENCE)
    ap.add_argument("--dense", action="store_true",
                    help="Write the full predicted A/V mask instead of sparse seeds. "
                         "Pins the GUI's vessel mask open -- use only for inspection.")
    ap.add_argument("--dry-run", action="store_true", help="Report only, write nothing")
    ap.add_argument("--allow-degenerate", action="store_true",
                    help="Write seeds even if the artery/vein split looks collapsed. "
                         "You almost certainly do not want this.")
    ap.add_argument("--preview", type=Path, default=None, help="Also save an overlay PNG here")
    args = ap.parse_args(argv)

    if not args.e2e.exists():
        print(f"error: no such scan: {args.e2e}", file=sys.stderr)
        return 2

    paths = ir_output_paths(args.e2e)
    legacy_mask = Path(__file__).resolve().parent / "IR_Annotations" / paths["label_mask"].name
    existing_mask = paths["label_mask"] if paths["label_mask"].exists() else legacy_mask
    if existing_mask.exists() and not args.dry_run:
        print(f"error: {existing_mask} already exists -- it holds labels for this scan.\n"
              "       Refusing to overwrite. Move or delete it first if you want to re-seed.",
              file=sys.stderr)
        return 1

    print(f"Loading IR localizer from {args.e2e.name}")
    ir = load_ir_from_e2e(args.e2e)
    print(f"  IR {ir.shape[1]}x{ir.shape[0]}")

    print(f"Predicting artery/vein with {args.model.name}")
    class_map, confidence = av_predictions(ir, args.model)

    candidate = classical_candidate_mask(ir, args.threshold, args.min_size)
    dl_vessel = class_map > 0
    agree = dl_vessel & candidate
    print(f"  model vessel      {dl_vessel.mean() * 100:5.2f}% of image")
    print(f"  classical mask    {candidate.mean() * 100:5.2f}% of image (threshold={args.threshold})")
    print(f"  agreement         {agree.mean() * 100:5.2f}% of image"
          f"  ({agree.sum() / max(dl_vessel.sum(), 1) * 100:.1f}% of model vessel)")

    if args.dense:
        label = np.zeros(ir.shape, dtype=np.uint8)
        label[agree] = class_map[agree]
    else:
        label, stats = build_seed_mask(
            class_map, confidence, candidate,
            spacing=args.spacing, min_conf=args.min_conf,
        )
        print(f"  skeleton segments {stats['segments']}")
        print(f"  seeds planted     {stats['seeded']}  "
              f"(artery {stats['artery']}, vein {stats['vein']})")
        print(f"  seeds skipped     {stats['skipped_low_conf']} below confidence {args.min_conf}")

        complaint = check_class_balance(stats)
        if complaint:
            print(f"\nREFUSING TO SEED: {complaint}.\n"
                  "\n"
                  "Seeding from a collapsed classifier is worse than not seeding at all:\n"
                  "`A/V apply` would propagate the wrong class across whole branches, and\n"
                  "you would have to notice each one to undo it.\n"
                  "\n"
                  "This usually means the scan is outside what the model was trained on\n"
                  "(RAVIR, optic-disc-centred). Options:\n"
                  "  * label this scan by hand in the GUI, as before;\n"
                  "  * fine-tune on your own labelled localizers once you have some;\n"
                  "  * inspect with --dry-run --preview qc.png to see it for yourself;\n"
                  "  * override with --allow-degenerate if you really mean to.",
                  file=sys.stderr)
            if not args.allow_degenerate:
                if args.preview:
                    _preview(ir, label, args.preview)
                    print(f"  preview  -> {args.preview}")
                return 1

    if not label.any():
        print("\nNo labels produced -- nothing to seed. The model and the classical\n"
              "detector may not overlap; try lowering --threshold or --min-conf.",
              file=sys.stderr)
        return 1

    if args.preview:
        _preview(ir, label, args.preview)
        print(f"  preview  -> {args.preview}")

    if args.dry_run:
        print("\nDry run: no files written.")
        return 0

    written = save_ir_label_outputs(
        args.e2e, ir, label,
        params={
            "source": "ir_av_preseed",
            "model": str(args.model),
            "mode": "dense" if args.dense else "seeds",
            "threshold": args.threshold,
            "min_size": args.min_size,
            "spacing": args.spacing,
            "min_confidence": args.min_conf,
            "labels": LABEL_NAMES,
        },
    )
    print(f"\nWrote:\n  " + "\n  ".join(str(p) for p in written.values()))
    print("\nNow open the GUI and press `A/V apply` (R) to grow these seeds into a\n"
          "full classification, then correct by hand:\n"
          "  python annotate_vessels.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
