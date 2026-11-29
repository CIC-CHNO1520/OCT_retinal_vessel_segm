# OCT Retinal Vessel Segmentation

Annotate retinal vessels (artery / vein / unknown) on Heidelberg OCT B-scans using the IR localizer, then train and test a B-scan vessel U-Net. Step-by-step instructions: [USER_GUIDE.md](USER_GUIDE.md).

## Launch

```bash
python master_run.py annotate     # IR labelling window, then B-scan annotation (file picker)
python master_run.py train        # train the artery/vein U-Net on your annotations
python master_run.py test --show  # inference on OCT_Dataset_axial/Test + result viewer
python master_run.py all          # annotate -> train -> test
```

`python annotate_vessels.py [Dataset/scan.E2E]` opens the annotation tool directly.

## Setup

```bash
brew install git-lfs && git lfs install      # once per machine
gh repo clone CIC-CHNO1520/OCT_retinal_vessel_segm   # pulls the LFS weights
pip install -r requirements.txt
```

In an existing clone, `git lfs pull` fetches the weights.

The repository runs on its own: the MorphOCT3D modules it needs are copied in `morphoct_vendor/`. If `MORPHOCT_ROOT` is set or a `MorphOCT3D` folder sits next to this one, that live copy is used instead. MorphOCT3D in turn loads `ir_vessel_segmentation_dl.py`, `axial_vessel_detection.py` and `vessel_continuity.py` from this folder, so keep their interfaces stable.

B-scan pixel size comes from the filename (e.g. `_6mm_`), else from the E2E scan length at 0.29 mm/deg.

## Files

| File | Role |
|---|---|
| `master_run.py` | launcher (annotate / train / test / all) |
| `annotate_vessels.py` | B-scan annotation GUI |
| `ir_vessel_label_gui.py` | first-stage IR vessel labelling window |
| `vessel_graph_av.py` | artery/vein classification by vessel-graph topology |
| `vessel_continuity.py` | continuity prior for vessel probability maps |
| `ir_bscan_proposals.py` | vessel ovals proposed from IR crossings, fitted to the B-scan U-Net, bounded by ILM/ONL |
| `annotation_paths.py` | output folder layout |
| `train_unet.py`, `test_unet.py` | B-scan U-Net training and inference |
| `ir_vessel_segmentation_dl.py`, `axial_vessel_detection.py` | used by MorphOCT3D |
| `morphoct_vendor/` | vendored MorphOCT3D modules |
| `tests/` | `python -m unittest discover -s tests` |

Weights (Git LFS): `Weights/weights_retinal_segm.pt` (retinal layers), `checkpoints/best_model.pth` (B-scan vessel U-Net, used by MorphOCT3D), `models/unet_ir_selftrain.pth` (IR vessel U-Net). Training writes to `checkpoints_artery_vein/` and never overwrites `checkpoints/best_model.pth`.

## Data layout (local, not in git)

- `Dataset/` - `.E2E` scans to annotate; finished ones move to `Done/`.
- `Annotations/<E2E name>/` - per volume: `IR_Annotations/`, `masks/` (`*_label_mask.png`: 0 background, 1 artery, 2 vein, 3 unknown), `Annotated_Bscan/`.
- `OCT_Dataset_axial/Test/` - test B-scans; predictions in `Test/predictions/`.

## How it works

- **IR vessel probability**: Sato tubularity filter times a local-darkness gate (rejects choroidal texture and bright ridges), then a continuity prior that bridges short gaps along the vessel direction. Default threshold 0.15; local thresholds can be drawn per region.
- **Artery/vein**: at ~815 nm arteries and veins look nearly identical, so classification uses topology (Rothaus 2009; Dashtbozorg 2014; Estrada 2015): one class per segment, branches keep the parent's class, crossing vessels take opposite classes. One seed labels a whole tree; unresolved segments stay `unknown` rather than guessed.
- **B-scan proposals**: each IR vessel crossing becomes an editable oval fitted to the B-scan U-Net, touching the ILM and kept above the ONL lower boundary from the retinal layer model.
