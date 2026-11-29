"""
output_layout.py — centralised output folder structure for MorphOCT3D
======================================================================

All scripts import this module and call ``od(out_dir, key)`` instead of
writing ``out_dir / "FolderName"`` directly.  This keeps the entire
folder structure in one place.

New structure
─────────────
  <out_dir>/
  ├── Quality_control_metrics/
  │   ├── axial_vessel_detection/
  │   ├── Fovea_bscan/
  │   ├── ir_vessel_segmentation/
  │   ├── PR_irregularity/
  │   └── Vitreous_reference_masks/
  ├── Raw_data/
  │   ├── AOOCT/
  │   ├── OCT_aligned_raw/
  │   ├── OCT_denoised_passes/   (retina/ + choroid/ denoising passes, denoise_dual)
  │   ├── Retina_3d_surfaces/
  │   ├── Retinal_vessel_segmentation/
  │   ├── retinal_vessel_segmentation_ml/   (not kept: deleted when packing)
  │   └── Scan_annotations/

  At the end of a run Raw_data/ and Quality_control_metrics/ are replaced by
  Raw_data.zip and Quality_control_metrics.zip (pack_output_archives); the
  next run, or any od() call into them, unpacks them again.
  └── Analysis/
      ├── Thickness_maps/
      │   ├── etdrs_maps/
      │   ├── drep1_maps/
      │   ├── drep2_maps/
      │   ├── drep2_measurement_bscan_jpegs/
      │   └── <all thickness PNG/JPG files>
      ├── Bscan_overlays/
      ├── Choroidal_vessel_masks/
      ├── Cvi_maps/
      ├── Drusen_ML/   (drusen pixel masks + bounding boxes for training)
      ├── Pseudodrusen_ML/   (same for pseudodrusen)
      ├── OCT_aligned_denoised/
      ├── SRD_PR_defect_overlays/
      ├── blender_export/
      ├── choroid_3d_surfaces/
      └── <root files: xlsx, csv, json, npy …>

Backward compatibility
──────────────────────
``od()`` checks whether the OLD flat path already exists on disk.
If it does and the new path does not, the old path is returned so that
existing data is read correctly.  On write, always use the new path
(callers should call ``.mkdir(parents=True, exist_ok=True)`` as usual).
"""

from __future__ import annotations
from pathlib import Path

# ── Folder mapping: key → path relative to out_dir ───────────────────────────

_FOLDERS: dict[str, str] = {
    # Quality control
    "axial_vessel_detection":           "Quality_control_metrics/axial_vessel_detection",
    "Fovea_bscan":                      "Quality_control_metrics/Fovea_bscan",
    "Vitreous_reference_masks":         "Quality_control_metrics/Vitreous_reference_masks",
    "PR_irregularity_qc":               "Quality_control_metrics/PR_irregularity",
    # Raw / intermediate data
    "AOOCT":                            "Raw_data/AOOCT",
    "OCT_aligned":                      "Raw_data/OCT_aligned_raw",
    "Denoised_passes":                  "Raw_data/OCT_denoised_passes",
    "Retina_3d_surfaces":               "Raw_data/Retina_3d_surfaces",
    "Retinal_vessel_segmentation":      "Raw_data/Retinal_vessel_segmentation",
    "retinal_vessel_segmentation_ml":   "Raw_data/retinal_vessel_segmentation_ml",
    "Scan_annotations":                 "Raw_data/Scan_annotations",
    # Analysis — thickness sub-folder
    "etdrs_maps":                       "Analysis/Thickness_maps/etdrs_maps",
    "drep1_maps":                       "Analysis/Thickness_maps/drep1_maps",
    "drep2_maps":                       "Analysis/Thickness_maps/drep2_maps",
    "drep2_measurement_bscan_jpegs":    "Analysis/Thickness_maps/drep2_measurement_bscan_jpegs",
    # Analysis — other folders
    "Bscan_overlays":                   "Analysis/Bscan_overlays",
    "Choroidal_vessel_masks":           "Analysis/Choroidal_vessel_masks",
    "Cvi_maps":                         "Analysis/Cvi_maps",
    "Drusen_ML":                        "Analysis/Drusen_ML",
    "Pseudodrusen_ML":                  "Analysis/Pseudodrusen_ML",
    "Denoised_bscans":                  "Analysis/OCT_aligned_denoised",
    "SRD_PR_defect_overlays":           "Analysis/SRD_PR_defect_overlays",
    "blender_export":                   "Analysis/blender_export",
    "choroid_3d_surfaces":              "Analysis/choroid_3d_surfaces",
    "ir_vessel_segmentation":           "Quality_control_metrics/ir_vessel_segmentation",
    "oa_vessel_segmentation":           "Quality_control_metrics/oa_vessel_segmentation",
}

_LEGACY_FOLDERS: dict[str, tuple[str, ...]] = {
    "OCT_aligned": ("Raw_data/OCT_aligned", "OCT_aligned"),
    "Denoised_bscans": ("Analysis/Denoised_bscans", "Denoised_bscans"),
}

# Files whose name contains these substrings go into Analysis/Thickness_maps/
_THICKNESS_SUBSTRINGS = (
    "thickness_map",
    "pr1pr2_srd_3d",
    "PR1_PR2_thickness_map",
)

# Root-level files that go directly inside Analysis/
_ANALYSIS_ROOT_FILES = {
    "alignment_log_stackreg.csv",
    "axial_length.json",
    "drusen_heights.npy",
    "fovea_location.json",
    "ir_image.npy",
    "skipped_scans.json",
    "vessel_depth_map.npy",
    "vessel_lateral_map.npy",
}


# Top-level folders shipped as <name>.zip at the end of a run (2026-10-16).
# Thousands of small .npy files per scan — plus a ._ AppleDouble twin for each
# on exFAT drives — made the outputs slow to copy; one zip each fixes that.
ARCHIVED_FOLDERS = ("Raw_data", "Quality_control_metrics")

# Left out of the archives and deleted when packing.  The axial-detection masks
# are only Quality_control_metrics/axial_vessel_detection/vessel_depth_map.npy
# rasterised by depth_to_masks(), and nothing reads them back.
_NOT_ARCHIVED = ("Raw_data/retinal_vessel_segmentation_ml",)

# macOS metadata that must never travel inside an archive.
_JUNK_NAMES = (".DS_Store",)


def _is_junk(name: str) -> bool:
    return Path(name).name.startswith("._") or Path(name).name in _JUNK_NAMES


def _is_excluded(rel: str) -> bool:
    return any(rel == ex or rel.startswith(ex + "/") for ex in _NOT_ARCHIVED)


def unpack_output_archives(out_dir: Path, verbose: bool = True) -> None:
    """Restore Raw_data/ and Quality_control_metrics/ from their zips.

    A file already on disk wins over its zipped copy: it is either newer or
    one the user extracted and edited by hand.  The zip is deleted once
    everything in it is on disk, so the folders are again the only copy while
    the pipeline works on them.
    """
    import zipfile

    out_dir = Path(out_dir)
    root = out_dir.resolve()
    for name in ARCHIVED_FOLDERS:
        zpath = out_dir / f"{name}.zip"
        if not zpath.is_file():
            continue
        kept = 0
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                target = (out_dir / info.filename).resolve()
                if root not in target.parents or not info.filename.startswith(name + "/"):
                    raise ValueError(f"{zpath.name}: unexpected member {info.filename!r}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target.exists():
                    kept += 1
                    continue
                zf.extract(info, out_dir)
        zpath.unlink()
        if verbose:
            msg = f"📦 Unpacked {zpath.name}"
            if kept:
                msg += f" ({kept} file(s) already on disk kept as they were)"
            print(msg)


def pack_output_archives(out_dir: Path, verbose: bool = True) -> None:
    """Replace Raw_data/ and Quality_control_metrics/ by <name>.zip.

    The zip is written to a .part file, read back and checked against the
    folder before it takes the final name; only then is the folder removed.
    A failure leaves the folder untouched.
    """
    import os
    import shutil
    import zipfile

    out_dir = Path(out_dir)
    for ex in _NOT_ARCHIVED:
        shutil.rmtree(out_dir / ex, ignore_errors=True)

    for name in ARCHIVED_FOLDERS:
        folder = out_dir / name
        if not folder.is_dir():
            continue
        zpath = out_dir / f"{name}.zip"
        part = out_dir / f"{name}.zip.part"
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and not _is_junk(p.name)
            and not _is_excluded(p.relative_to(out_dir).as_posix())
        )
        expected = {p.relative_to(out_dir).as_posix() for p in files}
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED,
                                 compresslevel=6, allowZip64=True) as zf:
                for p in files:
                    zf.write(p, p.relative_to(out_dir).as_posix())
                # An older zip next to the folder (unpacking skipped or
                # interrupted): carry over whatever the folder lacks.
                if zpath.is_file():
                    with zipfile.ZipFile(zpath) as old:
                        for info in old.infolist():
                            if (info.is_dir() or info.filename in expected
                                    or _is_junk(info.filename)
                                    or _is_excluded(info.filename)):
                                continue
                            zf.writestr(info, old.read(info))
                            expected.add(info.filename)
            with zipfile.ZipFile(part) as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise IOError(f"corrupt member {bad}")
                if set(zf.namelist()) != expected:
                    raise IOError("member list does not match the folder")
        except Exception as exc:
            part.unlink(missing_ok=True)
            print(f"⚠ Could not zip {name}/ ({exc}) — the folder is left as it is.")
            continue
        os.replace(part, zpath)
        shutil.rmtree(folder)
        if verbose:
            mb = zpath.stat().st_size / 1e6
            print(f"📦 {name}/ → {zpath.name} ({len(expected)} files, {mb:.0f} MB)")


def od(base: Path, key: str) -> Path:
    """Return the canonical path for *key* under *base*.

    For folders: uses the new sub-folder structure.
    For files:   routes thickness files to Analysis/Thickness_maps/,
                 other known files to Analysis/, stem-based files to Analysis/.

    Backward compatibility: if a known old path exists and the new path
    does not exist yet, returns the old path so existing data can be read.

    A path inside a zipped Raw_data/ or Quality_control_metrics/ unpacks
    that zip first, so standalone tools read a finished run unchanged.
    """
    new_path = _new_path(base, key)
    try:
        top = new_path.relative_to(base).parts[0]
    except (ValueError, IndexError):
        top = None
    if top in ARCHIVED_FOLDERS and (Path(base) / f"{top}.zip").is_file():
        unpack_output_archives(base)
    for rel in _LEGACY_FOLDERS.get(key, (key,)):
        old_path = base / rel
        if old_path != new_path and old_path.exists() and not new_path.exists():
            return old_path
    return new_path


def _new_path(base: Path, key: str) -> Path:
    """Pure new-structure path (no backward-compat check)."""
    if key in _FOLDERS:
        return base / _FOLDERS[key]

    # Thickness map files
    if any(s in key for s in _THICKNESS_SUBSTRINGS):
        return base / "Analysis" / "Thickness_maps" / key

    # Known analysis root files
    if key in _ANALYSIS_ROOT_FILES:
        return base / "Analysis" / key

    # xlsx / docx reports → Analysis root
    if key.endswith((".xlsx", ".docx")):
        return base / "Analysis" / key

    # Default: Analysis root
    return base / "Analysis" / key


# ── Convenience accessors ─────────────────────────────────────────────────────

def qc_dir(base: Path) -> Path:
    return base / "Quality_control_metrics"

def raw_dir(base: Path) -> Path:
    return base / "Raw_data"

def analysis_dir(base: Path) -> Path:
    return base / "Analysis"

def thickness_dir(base: Path) -> Path:
    return base / "Analysis" / "Thickness_maps"


# ── Migration helper ──────────────────────────────────────────────────────────

def migrate_output_structure(out_dir: Path, verbose: bool = True) -> None:
    """Move existing flat-layout files/folders to the new sub-folder structure.

    Safe to call on every run: skips items that are already in the right place
    or that do not exist.
    """
    import shutil

    def _move(src: Path, dst: Path):
        if not src.exists() or src == dst:
            return
        if dst.exists():
            if src.is_dir() and dst.is_dir():
                # Merge: move files from stale flat folder into the canonical one.
                for child in list(src.iterdir()):
                    if not child.is_file():
                        continue
                    child_dst = dst / child.name
                    if not child_dst.exists():
                        shutil.move(str(child), str(child_dst))
                        if verbose:
                            print(f"  [layout] merged → {child_dst.relative_to(out_dir)}")
                    else:
                        # Both copies exist — keep whichever is newer, remove the other.
                        if child.stat().st_mtime > child_dst.stat().st_mtime:
                            shutil.copy2(str(child), str(child_dst))
                        child.unlink()
                try:
                    src.rmdir()  # only succeeds if now empty
                except OSError:
                    pass
            else:
                if verbose:
                    print(f"  [layout] skip (destination exists): {dst.name}")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        if verbose:
            print(f"  [layout] moved → {dst.relative_to(out_dir)}")

    # Folders
    for key, rel in _FOLDERS.items():
        _move(out_dir / key, out_dir / rel)
        for legacy_rel in _LEGACY_FOLDERS.get(key, ()):
            _move(out_dir / legacy_rel, out_dir / rel)

    # Thickness map files at the flat root
    for item in list(out_dir.iterdir()):
        if item.is_file() and any(s in item.name for s in _THICKNESS_SUBSTRINGS):
            _move(item, out_dir / "Analysis" / "Thickness_maps" / item.name)

    # Known analysis root files
    for fname in _ANALYSIS_ROOT_FILES:
        _move(out_dir / fname, out_dir / "Analysis" / fname)

    # xlsx / docx at flat root
    for item in list(out_dir.iterdir()):
        if item.is_file() and item.suffix in (".xlsx", ".docx"):
            _move(item, out_dir / "Analysis" / item.name)
