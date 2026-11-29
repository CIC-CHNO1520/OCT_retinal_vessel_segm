"""Per-volume annotation storage, including imports from the old flat folders."""

import json
from pathlib import Path
import shutil


BASE_DIR = Path(__file__).resolve().parent
ANNOTATIONS_DIR = BASE_DIR / "Annotations"
LEGACY_TRAINING_DIR = BASE_DIR / "OCT_Dataset_axial" / "Training"
LEGACY_IR_DIR = BASE_DIR / "IR_Annotations"
IR_SUFFIXES = {
    "label_mask": "ir_label_mask.png",
    "vessel_mask": "ir_vessel_mask.png",
    "seed_mask": "ir_seed_mask.png",
    "disc_mask": "ir_disc_mask.png",
    "roi_mask": "ir_roi_threshold.png",
    "overlay": "ir_overlay.png",
    "metadata": "ir_labels.json",
}


def volume_output_dir(e2e_path: str | Path) -> Path:
    return ANNOTATIONS_DIR / Path(e2e_path).stem


def ir_output_paths(e2e_path: str | Path) -> dict[str, Path]:
    stem = Path(e2e_path).stem
    folder = volume_output_dir(e2e_path) / "IR_Annotations"
    return {key: folder / f"{stem}_{suffix}" for key, suffix in IR_SUFFIXES.items()}


def prepare_volume_outputs(e2e_path: str | Path, migrate_bscans: bool = True) -> Path:
    """Create the volume folders and copy any newer legacy saves into them.

    Keep the originals so an already-running older app can still use them.
    Comparing mtimes also picks up saves it makes before the user relaunches.
    IR editing disables B-scan migration to keep completed annotations intact.
    """
    stem = Path(e2e_path).stem
    folder = volume_output_dir(e2e_path)
    groups = (
        (LEGACY_TRAINING_DIR / "masks", folder / "masks", f"{stem}_bscan_"),
        (LEGACY_TRAINING_DIR / "Annotated_Bscan", folder / "Annotated_Bscan", f"{stem}_bscan_"),
        (LEGACY_IR_DIR, folder / "IR_Annotations", f"{stem}_ir_"),
    )
    copied_metadata = False
    paths = ir_output_paths(e2e_path)
    for source_dir, target_dir, prefix in groups:
        if not migrate_bscans and target_dir.name != 'IR_Annotations':
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        if not source_dir.is_dir():
            continue
        for source in source_dir.iterdir():
            if not source.is_file() or not source.name.startswith(prefix):
                continue
            target = target_dir / source.name
            if not target.exists() or source.stat().st_mtime_ns > target.stat().st_mtime_ns:
                shutil.copy2(source, target)
                copied_metadata |= target == paths["metadata"]

    if copied_metadata:
        metadata = paths["metadata"]
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # Preserve unreadable legacy metadata; the GUI already handles it.
        else:
            payload["files"] = {key: str(path) for key, path in paths.items() if path.exists()}
            metadata.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return folder
