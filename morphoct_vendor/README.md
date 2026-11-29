# morphoct_vendor/ — MorphOCT3D modules used by this repository

Copies of the MorphOCT3D files that `ir_bscan_proposals.py` imports,
kept in MorphOCT3D's own folder layout with one change: `_bootstrap.py` pins `ROOT` to this folder (its search for
`Master_run.py` would otherwise stop at this repository's `master_run.py` on a
case-insensitive disk).
Copied from MorphOCT3D @ `f38aa69` on 2026-11-29.

| File | Used for |
|---|---|
| `0_shared/oct_scale_parsing.py` | B-scan pixel size from the filename |
| `3_retina_layers/layer_model_inference.py` (+ `widefield_layers.py`, `0_shared/weights.py`, `external/3_OCT_segmentation/train_retinal_layers.py`) | ILM / ONL limits from the retinal layer model |
| `2_vessels/unet_vessel_segm.py` (+ `0_shared/output_layout.py`, `0_shared/fovea_detect.py`) | B-scan vessel probability for the IR proposals |

**Resolution order** (`ir_bscan_proposals.morphoct_root`): `$MORPHOCT_ROOT`, then a
live sibling `../MorphOCT3D`, then this copy. On a machine with MorphOCT3D next
to this repository the sibling wins, so re-copy a file here after changing it
there, or a clone will run the older version.

Weights (Git LFS, run `git lfs install` once, then `git lfs pull`):
`Weights/weights_retinal_segm.pt` (layer model), `checkpoints/best_model.pth`
(B-scan vessel U-Net), `models/unet_ir_selftrain.pth` (IR vessel U-Net).
