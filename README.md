# OCT Retinal Vessel Segmentation

Utilities for OCT and infrared retinal vessel segmentation, including manual annotation, classical feature-based detection, deep learning training, and inference scripts.

## Contents

- `annotate_vessels.py` - Tkinter annotation utility for vessel masks.
- `axial_vessel_detection.py` - Classical axial OCT vessel detection workflow.
- `axial_vessel_detection_dl.py` - Deep learning axial vessel detection workflow.
- `ir_vessel_segmentation.py` - Classical infrared vessel segmentation workflow.
- `ir_vessel_segmentation_dl.py` - Deep learning infrared vessel segmentation workflow.
- `train_unet.py` - Attention U-Net training script.
- `test_unet.py` - Model evaluation and inference helpers.
- `master_run.py` - Convenience entry point for running workflows.

## Data and Models

Local datasets, checkpoints, and trained model weights are intentionally excluded from git. Place them in the expected local folders when running the scripts:

- `Fundus_IR_dataset_lateral/`
- `OCT_Dataset_axial/`
- `checkpoints/`
- `models/`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
