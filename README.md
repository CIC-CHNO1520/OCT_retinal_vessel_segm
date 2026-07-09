# OCT Retinal Vessel Segmentation

Utilities for annotating retinal vessels in OCT B-scans and training/testing artery/vein vessel segmentation models. The main interactive tool is a Tkinter annotation GUI that uses an infrared localizer next to each B-scan.

For step-by-step annotation instructions, see [USER_GUIDE.md](USER_GUIDE.md).

## Contents

- `annotate_vessels.py` - manual OCT B-scan vessel annotation GUI.
- `master_run.py` - convenience entry point for annotation, training, and inference.
- `train_unet.py` - Attention U-Net training script.
- `test_unet.py` - model inference and overlay generation.
- `ir_vessel_segmentation.py` - classical IR vessel segmentation workflow.
- `ir_vessel_segmentation_dl.py` - deep-learning IR vessel segmentation workflow.
- `axial_vessel_detection.py` - classical axial OCT vessel detection workflow.
- `axial_vessel_detection_dl.py` - deep-learning axial OCT vessel detection workflow.
- `registration_manual_check.py` - manual B-scan to IR correspondence checker.

## Expected Data Layout

Local datasets, checkpoints, generated annotations, and trained weights are intentionally kept out of version control. Place or generate them under the project root as needed:

- `Dataset/` - source Heidelberg `.E2E` scans for annotation.
- `OCT_Dataset_axial/Training/` - training B-scans, masks, and exported annotated B-scans.
- `OCT_Dataset_axial/Test/` - test B-scans.
- `OCT_Dataset_axial/Test/predictions/` - inference overlays and predictions.
- `Annotations/` - completed per-E2E annotation exports.
- `Done/` - completed `.E2E` scans moved after all B-scans are saved.
- `checkpoints/` - existing MorphOCT3D-compatible checkpoints; left untouched by the artery/vein training workflow.
- `checkpoints_artery_vein/` - new multiclass artery/vein/unknown checkpoints.
- `models/` - trained IR/lateral model weights.
- `Fundus_IR_dataset_lateral/` - optional fundus/IR data for lateral model training.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some workflows use optional packages such as `eyepy`, PyTorch, or scientific-image dependencies. Install any missing package reported by the command you are running.

## Quick Start

Open the annotation GUI:

```bash
python annotate_vessels.py
```

Annotate a specific E2E file:

```bash
python annotate_vessels.py Dataset/example.E2E
```

Run through the pipeline entry point:

```bash
python master_run.py annotate
python master_run.py train --epochs 150 --batch 4 --size 512
python master_run.py test --tta --show
```

After you finish annotating the patients in `Dataset/`, run:

```bash
python master_run.py train --epochs 150 --batch 4 --lr 1e-4 --size 512
```

Training uses `*_label_mask.png` files with these class values: `0=background`, `1=artery`, `2=vein`, `3=unknown vessel`.

By default, this writes to `checkpoints_artery_vein/best_model_multiclass.pth`. It does not overwrite the existing `checkpoints/best_model.pth` used by MorphOCT3D.

## Annotation Shortcuts

- `Left` / `Right`: previous / next B-scan.
- `A`, `V`, `U`: set artery, vein, or unknown label for the new or selected ellipse.
- `I`: toggle Only IR for the new or selected ellipse.
- `M`: toggle Modify mode.
- `Delete` / `Backspace`: delete the selected ellipse in Modify mode.
- `T`: toggle annotation fill and ellipse visibility.
- `P`: toggle the zoomed IR inset.
- `Q`: toggle the zoomed annotation inset.
- `Ctrl+P`: copy annotations from the previous scan.
- `Ctrl+Z`: undo the last ellipse.
- `Ctrl+S`: save the current mask.
- `Space`: save and go to the next B-scan.
- `Escape`: leave fullscreen.

## Generated Annotation Files

For each saved B-scan, the GUI writes:

- `OCT_Dataset_axial/Training/masks/<stem>_mask.png`
- `OCT_Dataset_axial/Training/masks/<stem>_label_mask.png`
- `OCT_Dataset_axial/Training/masks/<stem>_only_ir_label_mask.png`
- `OCT_Dataset_axial/Training/masks/<stem>_annotations.json`
- `OCT_Dataset_axial/Training/Annotated_Bscan/<stem>.png`

When every B-scan from an E2E file has a saved mask, the tool exports a completed package to `Annotations/<E2E name>/` and moves the original E2E file to `Done/`.

The model is trained from `OCT_Dataset_axial/Training/Annotated_Bscan/<stem>.png` and `OCT_Dataset_axial/Training/masks/<stem>_label_mask.png`.

## More Detail

Read [USER_GUIDE.md](USER_GUIDE.md) for the recommended annotation workflow, panel descriptions, output definitions, and troubleshooting notes.
