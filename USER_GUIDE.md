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

The tool opens in two stages:

1. IR vessel labeling: threshold vessels on the IR localizer, correct the vessel selection, and paint artery/vein/unknown labels.
2. B-scan annotation: annotate vessel regions on each B-scan.

Open a specific E2E file directly:

```bash
python annotate_vessels.py Dataset/example.E2E
```

Use an explicit image folder and E2E file:

```bash
python annotate_vessels.py OCT_Dataset_axial/Training --e2e Dataset/example.E2E
```

Skip the first-stage IR labeling window when needed:

```bash
python annotate_vessels.py --skip-ir-label Dataset/example.E2E
```

The application opens fullscreen. Press `Escape` to leave fullscreen.

## 3. IR Vessel Labeling Window

Use this first window to create labels on the IR localizer before B-scan annotation starts. The layout follows the MorphOCT3D IR vessel-threshold correction GUI with three synchronized Matplotlib panels:

- `IR image`: original IR localizer.
- `IR vessel probability`: local-darkness probability map used for thresholding.
- `Vessel mask`: corrected mask with artery, vein, unknown, and erased pixels.

- `IR contrast`: two-handle display range slider for the IR panel.
- `Threshold`: global vessel probability threshold for the automatic background mask.
- `Min size (px)`: connected components smaller than this are removed from the automatic background mask.
- `Local thr` (`T`) and `ROI thr`: draw a freehand outline on any panel to give that region its own threshold (the `ROI thr` slider, up to 0.80). An outline started inside an ROI grows it, `Shift` cuts it back, a click selects it. ROIs are saved as `*_ir_roi_threshold.png` and reloaded when you reopen the scan.
- The probability map includes a continuity prior: vessels are continuous, so pixels lying between two strong vessel pixels along the same direction are raised, bridging short gaps without growing isolated specks.
- `Mark seed`: left-click or drag to mark artery/vein/unknown seed points or segments that anchor the vessel tree. Right-click directly on a seed to remove that seed without erasing the underlying vessel. If you click where no vessel was detected, the threshold is lowered *locally* to recover the vessel you are pointing at (it will not invent one on empty retina).
- `Eraser`: click the button to enter erase mode, then click or drag on the image to brush away part of the vessel mask (and any labels on it). Erased pixels disappear from the mask panel.
- `Restore mask`: brush back the automatic mask, discarding your edits under the cursor.
- `A/V apply`: build a vessel graph from the candidate map (segments split at junctions, crossings recovered from split junctions) and propagate your seeds through it, then classify the full vessel mask. Re-running **updates** the classification rather than replacing it: a tree that carries a seed is recomputed in full, so re-seeding still changes its class and seeding `unknown` still clears it, but a tree this run had nothing to say about keeps the label it already had. Without that, adding one seed and re-running would quietly unlabel every tree you were not pointing at -- including a whole session's work reloaded from disk. The status line reports how many pixels were kept this way. Arteries and veins look almost identical at the IR localizer's ~815 nm, so classification is driven by topology, not appearance: a segment holds one class end to end, a bifurcation keeps the parent's class, and the two vessels at a crossing take opposite classes. One seed therefore labels an entire tree -- and often the crossing tree too.
- `Local (px)`: radius used for permissive candidate-mask cleanup before random-forest classification.
- `Erase all`: brush pixels out of the final vessel mask.
- `Erase manual correction`: clear manual labels/seeds/erase edits so pixels return to the automatic threshold result.
- `Optic disc` (`D`): draw a freeform outline around the optic disc; release to hold that whole region out of the vessel mask. The disc rim is a bright ridge and its vessels are stacked and unresolvable, so the detector fires on it at any threshold -- ringing it once is cheaper than tuning around it. Hold `Shift` while dragging to cut back a region you overshot, and `Z` undoes an outline whole. It survives `Erase manual correction`, wins over your own strokes, and is saved next to the labels as `*_ir_disc_mask.png` rather than as a label value, so nothing downstream has to learn a fifth class. It is reloaded when you reopen the scan.
- `Brush` / `↑` `↓`: brush and eraser radius. The arrow keys change it with the pointer still over the vessel, which is usually where you want it.
- `Brush (px)`: brush diameter for erasing and for seed points/segments.
- `Keep manual corrections`: apply manual labels/erasures on top of the automatic threshold mask.
- `Confirm`: save IR labels and continue to B-scan annotation. `Enter` does the same. What is saved is the vessel mask and its classification, **not the seed marks you drew**: a seed is painted as a full brush disc, and counting it as vessel bulges the mask wherever the disc overhangs the vessel it was marking. You still see your seeds while working -- they are dropped only on the way out, so the B-scan GUI gets vessels rather than brush prints. Vessel a seed genuinely recovered is kept; that is traced geometry, not the brush print.
- `Skip`: continue without saving IR labels.
- `Artery`, `Vein`, `Unknown`: choose the class for seed marking; shortcuts are `A`, `V`, and `U`.

Mouse controls:

- In `Mark seed` mode, click vessel points or drag short segments on the IR image, probability panel, or vessel mask.
- Mark one seed per vessel tree, then press `A/V apply` or `R` to classify the whole vessel map.
- You can keep tuning after classifying: moving `Threshold` or `Min size` rebuilds the vessel mask and clears the previous classification (which described a mask that no longer exists), while **keeping your seeds**. Press `A/V apply` again to reclassify on the new mask. Iterate until the mask looks right. You rarely need more than a seed or two: the status line reports how many trees are still unseeded (left `unknown`) and how many topology conflicts were found. Your seeds always win, so re-seeding a mislabelled segment fixes it.
- RF labels the local vessel skeleton first, then propagates those labels back to the full vessel width so thick and thin portions of the same vessel remain one structure.
- Hollow-looking vessels with two close edge responses are bridged during candidate-mask cleanup and treated as one vessel segment.
- In erase modes, hold and drag on any panel for free-form erasing.
- Use Matplotlib pan/zoom controls to inspect all three synchronized panels.
- Press `P` to toggle a zoomed IR inset near the mouse. It draws the labels over the magnified IR at 45% opacity, so a stroke appears there as you make it -- you mark seeds on the IR panel, and this is the inset that follows the cursor while you do. The vessel stays visible under the colour, so you can see where the stroke landed relative to it.
- Press `Q` to toggle a zoomed vessel-mask inset near the mouse.
- Press `Z` to undo the last manual edit.
- Press `R` to run random-forest correction/classification.

First-stage IR labeling writes:

- `IR_Annotations/<E2E name>_ir_label_mask.png`
- `IR_Annotations/<E2E name>_ir_vessel_mask.png`
- `IR_Annotations/<E2E name>_ir_overlay.png`
- `IR_Annotations/<E2E name>_ir_labels.json`

## 4. B-Scan Annotation Screen Layout

The annotation window has four main areas:

- Top toolbar: navigation, edit controls, save controls, label controls, brightness, and contrast.
- `Previous: IR`: save current B-scan edits and return to IR segmentation/classification. Confirm the IR edits to save them, or use Skip/close to keep the previous saved IR labels. The B-scan window resumes at the same scan with its annotations preserved. The new IR labels affect future unannotated B-scans; completed B-scans keep their saved ovals.
- Left panel: the IR localizer for E2E/IR-Bscan inputs. A yellow marker follows the current B-scan x-position.
- Center panel: the B-scan annotation canvas.
- Bottom panel: preview of the next B-scan.

The status bar shows the current scan index, mask state, unsaved state, selected label, mode, and whether E2E geometry is active.

## 5. Recommended Annotation Workflow

1. Start the tool and choose the E2E scan.
2. Move the pointer across the B-scan and verify the yellow marker tracks the correct IR location.
   On a new scan, the app proposes vessel ovals from IR intersections and fits their independent width and height to the B-scan vessel model. The top touches your model's ILM. Unresolved crossings are left for manual annotation. Drag an oval or its handles to fit it freely. The model's ONL lower boundary (ELM), shown as an amber dashed line, is a hard depth limit. Saved annotations are kept on reopening. `Add IR proposals` adds missing fits while keeping current ovals.
3. Choose a label: `A` for artery, `V` for vein, or `U` for unknown.
4. Draw vessel regions by clicking and dragging on the B-scan.
5. Toggle `P` if you need a magnified view of the IR panel.
6. Toggle `Q` if you need a magnified view of the annotation canvas.
7. Press `M` to enter Modify mode when an ellipse needs adjustment.
8. Press `Ctrl+S` to save, or `→` (Right arrow) to save and advance to the next B-scan.
9. Continue until every B-scan in the E2E has been saved.

Outputs are grouped under `Annotations/<E2E name>/` from the first save: `IR_Annotations/` for IR labels, `masks/` for B-scan label masks and annotation JSON, and `Annotated_Bscan/` for B-scan images. Existing flat saves are copied into the matching volume folder when reopened; their originals are kept.

Proposal scale uses the scan width in the filename divided by the stored image width (or the filename's legacy direct pixel pitch). Axial pitch is 3.87 µm/pixel, matching the existing Spectralis pipeline. The inter-B-scan distance field is not used as axial pitch. The retinal layer model's ILM is cached in this volume's `ILM/` folder. Its cache is refreshed if the source scan, model checkpoint, or scale changes. Where the model has no valid ILM, no oval is proposed.

When all B-scans are complete, the tool adds overlays, mask JSON exports, and a manifest to that same volume folder and moves the original E2E file to `Done/`.

## 6. Drawing and Editing

Draw mode is the default mode.

- Click and drag on empty B-scan space to draw a new ellipse.
- Click inside an existing ellipse and drag to move it.
- Use the label controls before drawing to set the label for new ellipses.
- Use `I` before drawing to mark the next ellipse as Only IR.
- Use `N` (or the `Not on IR` checkbox) to mark a vessel seen on the B-scan but not on the IR image. It is drawn with a dotted outline and a cross appears at its location on the IR view; crosses from the other B-scans of the volume are shown smaller. It is saved as an ordinary B-scan vessel (mask values 1..3) with `"not_on_ir": true` in the annotation JSON. Only IR and Not on IR are mutually exclusive.

Modify mode is enabled with `M`.

Width and height can be changed independently to fit each vessel. The ONL lower boundary from the layer model caps all proposals and manual edits; saved masks are clipped pixel by pixel to the same boundary. `Fit current vessels` uses the B-scan vessel model to refit existing ovals on this scan, preserving their labels and Only IR flags. Earlier scans stay unchanged.

- Click an ellipse to select it.
- Drag inside the selected ellipse to move it.
- Drag square handles to resize it.
- Press `A`, `V`, `U`, or `I` to change the selected ellipse.
- Press `Delete` or `Backspace` to delete the selected ellipse.
- Press `M` again to return to Draw mode.

## 7. Labels

The tool stores three vessel labels:

- Artery: label value `1`, displayed in red.
- Vein: label value `2`, displayed in blue.
- Unknown: label value `3`, displayed in white. Use this when you know the annotation is a vessel but do not know whether it is an artery or vein. (It was grey until it turned out that grey blended over a greyscale IR or B-scan is very nearly invisible -- and `unknown` is both the default label and the one an honest classifier emits most.)

Only IR annotations are stored separately in the Only IR label mask. They are useful for findings that should be tracked from the IR view but not used as ordinary B-scan vessel mask pixels.

## 8. Zoom and Display Controls

- Mouse wheel: zoom the B-scan canvas around the pointer.
- Middle mouse drag: pan the B-scan canvas.
- Brightness and contrast sliders: adjust B-scan display only.
- IR brightness and contrast sliders: adjust the IR panel display only.
- `H` or `T`: hide/show annotation fill, ellipse outlines, and selection handles.
- `P`: toggle a zoomed inset on the IR panel.
- `Q`: toggle a zoomed inset on the annotation panel.

The zoom insets are display aids only. They do not change annotation coordinates or saved masks.

## 9. Navigation and Saving

- `Left`: go to the previous B-scan (autosaves the current one if changed).
- `Right`: save the current B-scan and go to the next one.
- `Ctrl+S`: save without advancing.
- `Ctrl+Z`: undo the most recent ellipse.
- `Ctrl+P`: copy annotations from the previous scan into the current scan.

Navigation autosaves if the current B-scan has unsaved changes.

## 10. Saved Files

For a source image stem `<stem>`, saving writes inside `Annotations/<E2E name>/`:

- `masks/<stem>_label_mask.png`
  Merged label mask: background `0`, artery/vein/unknown `1..3`, and their Only IR variants `4..6`.
- `masks/<stem>_annotations.json`
  Editable ellipse metadata with labels and bounding boxes.
- `Annotated_Bscan/<stem>.png`
  The B-scan image used for training.

When a full E2E scan is complete, the export directory `Annotations/<E2E name>/` contains:

- `manifest.json`
- `bscan_####_overlay.jpg`
- `bscan_####_mask.json`

The completed source `.E2E` is moved to `Done/`.

## 11. Training

After you finish annotating the patients in `Dataset/`, train the axial segmentation model:

```bash
python master_run.py train --epochs 150 --batch 4 --lr 1e-4 --size 512
```

The training script reads B-scans and matching label masks from each `Annotations/<E2E name>/` folder. It also reads legacy flat training pairs, without counting migrated copies twice.

Class values are:

- `0`: background
- `1`: artery
- `2`: vein
- `3`: unknown vessel

The model writes checkpoints under `checkpoints_artery_vein/`. The best checkpoint is selected by mean foreground Dice across artery, vein, and unknown vessel classes.

The existing `checkpoints/` directory is kept for MorphOCT3D-compatible checkpoints. The artery/vein training command does not overwrite `checkpoints/best_model.pth`. If you later decide the new artery/vein model should replace an older checkpoint in another workflow, copy it manually after validation.

## 12. Inference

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

## 13. Troubleshooting

- No file appears in the picker: confirm `.E2E` files are in `Dataset/`, or pass the path directly on the command line.
- IR panel is missing: the selected input may not be an E2E/IR-Bscan source, or E2E geometry could not be loaded.
- `P` says no IR panel is available: the current image has no IR localizer.
- Previous annotations do not copy with `Ctrl+P`: visit and annotate the previous scan in the current session first.
- Saved masks look stale: use `Clear All` before redrawing a mask that should replace existing saved annotations.
- The model checkpoint is missing during inference: run training first or pass `--ckpt path/to/checkpoint.pth`.
