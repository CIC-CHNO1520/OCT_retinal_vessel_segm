# User Guide

This guide covers the manual annotation workflow for `annotate_vessels.py`, plus the artery/vein multiclass training and inference commands exposed through `master_run.py`.

## 1. Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If a command reports a missing optional package, install it in the active environment and rerun the command.

## 2. Starting the Annotation Tool

Open the file picker and choose a Heidelberg `.E2E` scan:

```bash
python annotate_vessels.py
```

Open a specific E2E file directly:

```bash
python annotate_vessels.py Dataset/example.E2E
```

Use an explicit image folder and E2E file:

```bash
python annotate_vessels.py OCT_Dataset_axial/Training --e2e Dataset/example.E2E
```

The application opens fullscreen. Press `Escape` to leave fullscreen.

## 3. Screen Layout

The annotation window has four main areas:

- Top toolbar: navigation, edit controls, save controls, label controls, brightness, and contrast.
- Left panel: the IR localizer for E2E/IR-Bscan inputs. A yellow marker follows the current B-scan x-position.
- Center panel: the B-scan annotation canvas.
- Bottom panel: preview of the next B-scan.

The status bar shows the current scan index, mask state, unsaved state, selected label, mode, and whether E2E geometry is active.

## 4. Recommended Annotation Workflow

1. Start the tool and choose the E2E scan.
2. Move the pointer across the B-scan and verify the yellow marker tracks the correct IR location.
3. Choose a label: `A` for artery, `V` for vein, or `U` for unknown.
4. Draw vessel regions by clicking and dragging on the B-scan.
5. Toggle `P` if you need a magnified view of the IR panel.
6. Toggle `Q` if you need a magnified view of the annotation canvas.
7. Press `M` to enter Modify mode when an ellipse needs adjustment.
8. Press `Ctrl+S` to save, or `Space` to save and advance to the next B-scan.
9. Continue until every B-scan in the E2E has been saved.

When all B-scans are complete, the tool exports the completed annotation package and moves the original E2E file to `Done/`.

## 5. Drawing and Editing

Draw mode is the default mode.

- Click and drag on empty B-scan space to draw a new ellipse.
- Click inside an existing ellipse and drag to move it.
- Use the label controls before drawing to set the label for new ellipses.
- Use `I` before drawing to mark the next ellipse as Only IR.

Modify mode is enabled with `M`.

- Click an ellipse to select it.
- Drag inside the selected ellipse to move it.
- Drag square handles to resize it.
- Press `A`, `V`, `U`, or `I` to change the selected ellipse.
- Press `Delete` or `Backspace` to delete the selected ellipse.
- Press `M` again to return to Draw mode.

## 6. Labels

The tool stores three vessel labels:

- Artery: label value `1`, displayed in red.
- Vein: label value `2`, displayed in blue.
- Unknown: label value `3`, displayed in gray. Use this when you know the annotation is a vessel but do not know whether it is an artery or vein.

Only IR annotations are stored separately in the Only IR label mask. They are useful for findings that should be tracked from the IR view but not used as ordinary B-scan vessel mask pixels.

## 7. Zoom and Display Controls

- Mouse wheel: zoom the B-scan canvas around the pointer.
- Middle mouse drag: pan the B-scan canvas.
- Brightness and contrast sliders: adjust B-scan display only.
- IR brightness and contrast sliders: adjust the IR panel display only.
- `T`: toggle annotation overlay fill and ellipse outlines.
- `P`: toggle a zoomed inset on the IR panel.
- `Q`: toggle a zoomed inset on the annotation panel.

The zoom insets are display aids only. They do not change annotation coordinates or saved masks.

## 8. Navigation and Saving

- `Left`: go to the previous B-scan.
- `Right`: go to the next B-scan.
- `Space`: save the current B-scan and go to the next one.
- `Ctrl+S`: save without advancing.
- `Ctrl+Z`: undo the most recent ellipse.
- `Ctrl+P`: copy annotations from the previous scan into the current scan.

Navigation autosaves if the current B-scan has unsaved changes.

## 9. Saved Files

For a source image stem `<stem>`, saving writes:

- `OCT_Dataset_axial/Training/masks/<stem>_mask.png`
  Binary vessel mask for non-Only IR annotations.
- `OCT_Dataset_axial/Training/masks/<stem>_label_mask.png`
  Multi-label mask for artery, vein, and unknown non-Only IR annotations.
- `OCT_Dataset_axial/Training/masks/<stem>_only_ir_label_mask.png`
  Multi-label mask for Only IR annotations.
- `OCT_Dataset_axial/Training/masks/<stem>_annotations.json`
  Editable ellipse metadata with labels and bounding boxes.
- `OCT_Dataset_axial/Training/Annotated_Bscan/<stem>.png`
  The B-scan image used for training.

When a full E2E scan is complete, the export directory `Annotations/<E2E name>/` contains:

- `manifest.json`
- `bscan_####_overlay.jpg`
- `bscan_####_mask.json`

The completed source `.E2E` is moved to `Done/`.

## 10. Training

After you finish annotating the patients in `Dataset/`, train the axial segmentation model:

```bash
python master_run.py train --epochs 150 --batch 4 --lr 1e-4 --size 512
```

The training script reads B-scans from `OCT_Dataset_axial/Training/Annotated_Bscan/` and multiclass labels from `OCT_Dataset_axial/Training/masks/*_label_mask.png`.

Class values are:

- `0`: background
- `1`: artery
- `2`: vein
- `3`: unknown vessel

The model writes checkpoints under `checkpoints_artery_vein/`. The best checkpoint is selected by mean foreground Dice across artery, vein, and unknown vessel classes.

The existing `checkpoints/` directory is kept for MorphOCT3D-compatible checkpoints. The artery/vein training command does not overwrite `checkpoints/best_model.pth`. If you later decide the new artery/vein model should replace an older checkpoint in another workflow, copy it manually after validation.

## 11. Inference

Run inference on the test set:

```bash
python master_run.py test
```

Run inference with test-time augmentation and open the result viewer:

```bash
python master_run.py test --tta --show
```

Prediction outputs are written under `OCT_Dataset_axial/Test/predictions/`.

For each test B-scan, inference writes:

- `<stem>_pred_label.png`: multiclass prediction mask with values `0..3`
- `<stem>_artery.png`: binary artery mask
- `<stem>_vein.png`: binary vein mask
- `<stem>_unknown.png`: binary unknown-vessel mask
- `<stem>_overlay.png`: color overlay for visual review

## 12. Troubleshooting

- No file appears in the picker: confirm `.E2E` files are in `Dataset/`, or pass the path directly on the command line.
- IR panel is missing: the selected input may not be an E2E/IR-Bscan source, or E2E geometry could not be loaded.
- `P` says no IR panel is available: the current image has no IR localizer.
- Previous annotations do not copy with `Ctrl+P`: visit and annotate the previous scan in the current session first.
- Saved masks look stale: use `Clear All` before redrawing a mask that should replace existing saved annotations.
- The model checkpoint is missing during inference: run training first or pass `--ckpt path/to/checkpoint.pth`.
