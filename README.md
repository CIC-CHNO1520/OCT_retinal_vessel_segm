# OCT Retinal Vessel Segmentation

Utilities for annotating retinal vessels in OCT B-scans and training/testing artery/vein vessel segmentation models. The main interactive tool is a Tkinter annotation GUI that uses an infrared localizer next to each B-scan.

For step-by-step annotation instructions, see [USER_GUIDE.md](USER_GUIDE.md).

## Contents

- `annotate_vessels.py` - manual OCT B-scan vessel annotation GUI.
- `master_run.py` - convenience entry point for annotation, training, and inference.
- `train_unet.py` - Attention U-Net training script.
- `test_unet.py` - model inference and overlay generation.
- `vessel_graph_av.py` - vessel-graph artery/vein classification (segment features + topological seed propagation).
- `ir_vessel_segmentation.py` - classical IR vessel segmentation workflow.
- `ir_vessel_segmentation_dl.py` - deep-learning IR vessel segmentation workflow.
- `ir_av_preseed.py` - pre-seed the IR labeling GUI with artery/vein predictions from the lateral model (see [Pre-seeding artery/vein](#pre-seeding-arteryvein)).
- `axial_vessel_detection.py` - classical axial OCT vessel detection workflow.
- `axial_vessel_detection_dl.py` - deep-learning axial OCT vessel detection workflow.
- `registration_manual_check.py` - manual B-scan to IR correspondence checker.

## Expected Data Layout

Local datasets and generated annotations are kept out of version control. The three model weights the tools need are in Git LFS (see Setup); other checkpoints stay local. Place or generate the rest under the project root as needed:

- `Dataset/` - source Heidelberg `.E2E` scans for annotation.
- `Annotations/<E2E name>/` - per-volume output folder, created when the scan is opened. Contains `IR_Annotations/`, `masks/`, and `Annotated_Bscan/`.
- `IR_Annotations/` and `OCT_Dataset_axial/Training/` - legacy flat saves; automatically copied into the matching volume folder when reopened. The originals remain available.
- `OCT_Dataset_axial/Test/` - test B-scans.
- `OCT_Dataset_axial/Test/predictions/` - inference overlays and predictions.
- `Done/` - completed `.E2E` scans moved after all B-scans are saved.
- `checkpoints/` - MorphOCT3D-compatible checkpoints; `best_model.pth` (B-scan vessel U-Net) is in Git LFS, the others stay local. Left untouched by the artery/vein training workflow.
- `checkpoints_artery_vein/` - new multiclass artery/vein/unknown checkpoints.
- `models/` - trained IR/lateral model weights; `unet_ir_selftrain.pth` (IR vessel U-Net) is in Git LFS.
- `Weights/weights_retinal_segm.pt` - retinal layer model (ILM/ONL limits), in Git LFS.
- `morphoct_vendor/` - copies of the MorphOCT3D modules this repository uses (see its README).
- `Fundus_IR_dataset_lateral/` - optional fundus/IR data for lateral model training.

## Setup

```bash
brew install git-lfs        # once per machine (or see git-lfs.com)
git lfs install             # once per machine
git clone git@github.com:CIC-CHNO1520/OCT_retinal_vessel_segm.git   # pulls the weights
# in an existing clone: git lfs pull
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some workflows use optional packages such as `eyepy`, PyTorch, or scientific-image dependencies. Install any missing package reported by the command you are running.

Vessel fitting and the ONL depth limit use MorphOCT3D code, which is vendored in `morphoct_vendor/`, so the repository runs on its own. If `MORPHOCT_ROOT` is set, or a `MorphOCT3D` folder sits next to this repository, that live copy is used instead. The retinal layer model is `Weights/weights_retinal_segm.pt` and B-scan vessel fitting uses `checkpoints/best_model.pth`, both from Git LFS.

The B-scan pixel size is read from the filename (e.g. `_6mm_`); when the name has none, it comes from the E2E scan length in degrees at 0.29 mm/deg (an assumed emmetropic eye).

## Quick Start

Open the annotation GUI:

```bash
python annotate_vessels.py
```

This opens a first-stage IR vessel labeling window before the B-scan annotation window. It shows synchronized IR image, vessel probability, and vessel mask panels with `IR contrast`, `Threshold`, `Min size`, `Mark seed`, `A/V apply`, `Erase all`, `Erase manual correction`, `Optic disc`, `Brush`, `Keep manual corrections`, and `Confirm` controls. A `Shortcuts` box in the lower right lists every key binding; `↑`/`↓` resize the brush and eraser without leaving the vessel you are working on. Select artery, vein, or unknown, then left-click or drag to mark vessel seeds on the IR image, probability panel, or vessel mask; right-click a seed to remove it without erasing the vessel. Press `A/V apply` or `R` to classify the whole vessel tree from those seeds. The candidate mask bridges close paired edges from hollow-looking vessels before skeletonization.

### Pre-seeding artery/vein

`models/unet_ir_selftrain.pth` is a 3-class model (background / artery / vein): it is
pretrained on CHASE+DRIVE vessel masks, then fine-tuned on RAVIR. `ir_vessel_segmentation_dl`
merges artery and vein into one mask because the OCT pipeline only wants geometry.
`ir_av_preseed.py` keeps the classes apart and writes them to `IR_Annotations/` as
*seeds*, so the GUI opens with the tree pre-classified and `A/V apply` grows it:

```bash
python ir_av_preseed.py Dataset/scan.E2E --dry-run --preview qc.png   # look first
python ir_av_preseed.py Dataset/scan.E2E                              # then write
```

**This does not currently work on the 30° Heidelberg E2E localizers in `Dataset/`.**
The model's vessel *geometry* transfers, but its artery/vein head collapses: on
`BAXmar_OD_...horizontal_9.E2E` it labels ~84% of vessel pixels vein and yields 18
confident artery pixels against 16412 vein, where on RAVIR it splits a healthy 40-56%
artery. Known non-causes, each tested and ruled out: intensity/contrast (histogram
matching and CLAHE do not recover arteries), optic-disc centring (disc-free crops of
RAVIR still classify fine), and physical scale (RAVIR's burnt-in bar measures
200 µm / 17 px = 11.8 µm/px against the localizer's 0.0390625°/px = 11.3 µm/px -- they
already agree). Upsampling the localizer ~3x does rebalance the output, but there is no
A/V ground truth for these scans, so a balanced split is not evidence of a correct one.

`ir_av_preseed.py` therefore refuses to write when the artery/vein split is degenerate
(see `MIN_CLASS_SHARE`) rather than seeding a whole tree with the wrong class -- a wrong
seed propagates on `A/V apply` and has to be *noticed* before it can be undone, whereas
an unlabelled vessel just costs a click. Label these scans by hand for now; the route to
making this work is fine-tuning on your own labelled localizers, which the GUI produces.

### Vessel detection

The IR localizer is dominated by mottled choroidal and nerve-fibre texture. A plain local-darkness threshold has no shape prior and fires on all of it, so `dark_vessel_probability` uses a **Sato tubularity filter** (responds to ridges, suppresses blobs) multiplied by a **local-darkness gate** (discards *bright* ridges such as the foveal reflex and the disc rim). The candidate mask the A/V graph is built on then grows by hysteresis from confidently-detected vessel, and fills only small holes — an unbounded hole-fill is wrong once the mask is well connected, because the vasculature encloses large patches of retina.

Default `Threshold` is 0.15, which yields roughly 8% of the image as vessel on a 6mm localizer. Raise it if texture leaks in, lower it if thin vessels break up.

### How artery/vein classification works

At the IR localizer's ~815 nm the hemoglobin absorption of arteries and veins is nearly identical (the Hb/HbO2 isosbestic point is ~800 nm), so arteries and veins differ photometrically by only a few percent — less than the illumination gradient across the image. Per-pixel appearance classification cannot work in this modality. `vessel_graph_av.py` uses topology instead, following the graph-based A/V literature (Rothaus 2009; Dashtbozorg 2014; Estrada 2015):

- the skeleton is split at junctions into **segments**, and a segment carries one class along its whole length;
- at a **bifurcation** every branch shares the parent's class;
- at a **crossing** the two through-paths take *opposite* classes (arteries do not cross arteries, veins do not cross veins).

These become same/opposite constraints solved with a parity union-find, so each constraint component has exactly two consistent labelings and **a single seed anywhere in it decides between them**. In practice one seed can label several trees: a crossing links an artery tree to a vein tree with an *opposite*-class constraint, so seeding one determines the other. Segments left unseeded and unreachable stay `unknown`, and the status line says how many trees still need a seed.

**Pointing at a vessel the threshold missed.** The `Threshold` slider is a single compromise for the whole image: high enough to reject choroidal texture, which also loses faint or poorly-illuminated vessels. If you drop a seed where no vessel was detected, the tool re-thresholds *locally* around the click, lowering the level until it finds the vessel you are pointing at and stopping before it swells into texture. Clicking genuinely empty retina recovers nothing — it will not invent a vessel.

**Low confidence is reported as `unknown`, not guessed.** A label is only asserted when the evidence supports it: seeds are authoritative, propagation through sound constraints inherits the seed's confidence, but anything whose label had to travel through a topology contradiction, or that the appearance model called near 50/50, comes back `unknown` (drawn white). On this modality a confident wrong colour costs you far more than an honest "I don't know" — you can see an unclassified vessel and drop a seed on it, but you have to *notice* a wrong red before you can fix it.

Your seeds are authoritative — a seeded segment always keeps the class you gave it, so clicking a mistake always fixes it. The status line also reports **topology conflicts**: if it is non-zero, two vessels are fusing somewhere (usually vessels running nearly parallel rather than crossing cleanly) and that region needs manual correction. `P` toggles an IR zoom inset and `Q` toggles a mask zoom inset near the mouse.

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

- `Previous: IR` toolbar button: save current B-scan edits, reopen the IR editor, then return to the same B-scan with refreshed IR labels. IR changes are used for future unannotated B-scans; completed B-scan annotations stay unchanged. Confirm saves IR changes; Skip or closing the editor keeps the previous saved labels.
- `Left`: previous B-scan (auto-saves the current one if changed).
- `Right`: save the current B-scan and go to the next.
- `A`, `V`, `U`: set artery, vein, or unknown label for the new or selected ellipse.
- `I`: toggle Only IR for the new or selected ellipse.
- `N`: toggle Not on IR (vessel seen on the B-scan but not on IR) for the new or selected ellipse. Dotted outline; a cross marks its position on the IR panel (all scans of an E2E volume). Mask value stays 1..3; the flag is `not_on_ir` in the JSON.
- `M`: toggle Modify mode.
- `Delete` / `Backspace`: delete the selected ellipse in Modify mode.
- `H` or `T`: hide/show annotation fill, ellipse outlines, and selection handles.
- `P`: toggle the zoomed IR inset.
- `Q`: toggle the zoomed annotation inset.
- `Ctrl+P`: copy annotations from the previous scan.
- `Ctrl+Z`: undo the last ellipse.
- `Ctrl+S`: save the current mask.
- `Escape`: leave fullscreen.

## Generated Annotation Files

Each volume saves under `Annotations/<E2E name>/` from the first save, even while annotation is incomplete. First-stage IR labeling writes inside that volume folder:

- `IR_Annotations/<E2E name>_ir_label_mask.png`
- `IR_Annotations/<E2E name>_ir_vessel_mask.png`
- `IR_Annotations/<E2E name>_ir_overlay.png`
- `IR_Annotations/<E2E name>_ir_labels.json`

For each saved B-scan, the GUI writes:

- `masks/<stem>_label_mask.png` (merged label mask, including Only IR classes)
- `masks/<stem>_annotations.json`
- `Annotated_Bscan/<stem>.png`

New B-scans open with editable vessel ovals located by the labelled IR crossings and fitted to the existing B-scan vessel U-Net. Each fit has independent horizontal and vertical dimensions. The top touches the ILM from your retinal layer model. The same model's ELM surface, the lower edge of the ONL, supplies the hard depth limit. Both surfaces are cached under the volume's `ILM/` folder. Crossings without a matching B-scan vessel detection are left for manual annotation rather than assigned an invented height.

Saved B-scan edits take priority when reopening, including scans deliberately saved without vessels. Use `Add IR proposals` to add missing crossings to an existing scan while keeping its current ovals. Proposals retain artery/vein/unknown labels and open in Modify mode, ready to move, resize, relabel, delete, or mark Only IR. If vessel fitting is unavailable, existing ovals remain editable provided the retinal model can supply the ONL boundary. A missing filename scale or retinal model is reported and prevents edits or saves whose depth limit cannot be checked.

Drawing and resizing are free: there is no locked aspect ratio. Proposals, drawing, moving, resizing, and saved mask pixels stay above the model's ONL lower boundary, including where it curves across the oval. A dashed amber trace shows this limit and is hidden with `H`. If a reliable boundary is unavailable, an invalid edit/save is refused. `Fit current vessels` refits the current scan while keeping its labels and Only IR flags. It does not edit earlier saved scans.

When every B-scan from an E2E file has a saved mask, the tool adds `bscan_NNNN_overlay.jpg`, `bscan_NNNN_mask.json`, and `manifest.json` to the same volume folder and moves the original E2E file to `Done/`.

The model reads `Annotations/*/Annotated_Bscan/<stem>.png` and matching `masks/<stem>_label_mask.png` files. Legacy flat training pairs are also supported; migrated copies are counted once.

## More Detail

Read [USER_GUIDE.md](USER_GUIDE.md) for the recommended annotation workflow, panel descriptions, output definitions, and troubleshooting notes.
