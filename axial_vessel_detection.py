#!/usr/bin/env python3
"""
Axial vessel detection from A-scan profiles, supervised by the IR lateral map.

The IR lateral map tells us WHICH A-scan columns contain a vessel (lateral prior).
This script uses those labels to train a model that finds WHERE in the A-scan
the vessel body sits (axial position) — the step IR cannot do.

Strategy
--------
  1.  Extract ILM-anchored A-scan profiles (first WINDOW_PX below ILM) for
      every (z, x) position.
  2.  Train a Random Forest classifier using IR vessel flag as the label.
      This confirms the IR lateral map and reveals which depths drive prediction.
  3.  Compute per-depth discriminative weights (feature importances) → the
      peak weight depth is the vessel body centre.
  4.  For each flagged column: slide the profile over a small depth window,
      score it with the classifier, pick the depth that maximises the vessel
      probability → vessel y-position.
  5.  Generate per-B-scan binary masks (Y × X), same format as the existing
      retinal_vessel_segmentation masks, and save QC overlays.

Outputs  (<out_dir>/axial_vessel_detection/)
--------------------------------------------
  profiles_vessel.npy         (N_vessel, WINDOW_PX)  — raw ILM-anchored profiles
  profiles_nonvessel.npy      (N_nonvessel, WINDOW_PX)
  model_feature_importance.npy (WINDOW_PX,)           — per-depth importance
  vessel_depth_map.npy        (Z, X) float32          — predicted vessel y-pos (NaN where no vessel)
  bscan_XXXX_vessel_mask.npy  (Y, X) uint8            — per-B-scan binary mask
  profile_analysis.png        — average profiles + feature importance
  qc_bscans.png               — sample B-scans with detected vessel positions
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import eyepy as ep
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import classification_report

# ── CONFIG ──────────────────────────────────────────────────────────────────
E2E_PATH = Path(
    "Dataset/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42.e2e"
)
OUT_DIR = Path(
    "Output/BARhub_20260101_HS_raster_6mm_20deg_25_124um_horizontal_42"
)

WINDOW_PX     = 80    # ILM-anchored profile length (px below ILM+ILM_SKIP)
ILM_SKIP      = 2     # skip first 2 px below ILM (noisy ILM reflection)
VESSEL_RADIUS = 8     # half-height of the vessel mask (px) around detected centre

N_TREES       = 100
RANDOM_STATE  = 42
MAX_SAMPLES   = 8000  # cap non-vessel samples to balance classes
# Hard caps on what the forest is trained and scored on.  The model's only
# output used downstream is the per-depth feature importance (a figure and one
# printed number): find_vessel_depth deliberately ignores it and takes the
# brightest pixel in a window instead.  Importance is stable well below the full
# sample count, so training on everything only costs time — on a 300-B-scan
# volume the unbounded version spent over twenty minutes single-threaded here.
MAX_TRAIN_POS = 15000
MAX_TRAIN_NEG = 30000
MAX_EVAL      = 10000
LEAF_MIN      = 5     # shallower trees: same importance ranking, far less work

# Fovea zone: within this radius the IR lateral map is NOT required —
# all A-scan columns are passed to the depth finder (foveal vessels are
# too small/faint to reliably appear in the IR image).
FOVEA_RADIUS_UM = 750.0   # µm

# Expand the IR lateral prior slightly in x before axial depth picking. This is
# intentionally permissive: the axial stage can then recover vessels whose IR
# mask was shifted or too thin by a column or two.
LATERAL_DILATION_X = 2

# Connectivity filter: remove detected clusters (connected components in the
# Z×X vessel map) smaller than this threshold — isolated noise rather than
# real vessels, which form an interconnected network spanning many B-scans.
MIN_VESSEL_CLUSTER = 4   # minimum (z, x) positions in a connected cluster
MAX_VESSEL_DEPTH_BELOW_ILM = 50.0  # px; detections deeper than this are not vessels
# ────────────────────────────────────────────────────────────────────────────


def _od(out_dir: Path, key: str) -> Path:
    """Resolve an output path via output_layout.od() if available, else flat."""
    try:
        from output_layout import od
        return od(out_dir, key)
    except ImportError:
        return out_dir / key


def load_surface(out_dir: Path, name: str) -> np.ndarray | None:
    p = _od(out_dir, "Retina_3d_surfaces") / f"{name}_surface.npy"
    if not p.exists():  # fallback: old flat path
        p = out_dir / "retina_3d_surfaces" / f"{name}_surface.npy"
    return np.load(p).astype(float) if p.exists() else None


def extract_profiles(
    data: np.ndarray,
    ilm: np.ndarray,
    lat_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (vessel_profiles, nonvessel_profiles, vessel_coords, nonvessel_coords).
    Profiles are ILM-anchored: data[z, ilm+ILM_SKIP : ilm+ILM_SKIP+WINDOW_PX, x].
    """
    Z, Y, X = data.shape
    vessel_p, nonvessel_p = [], []
    vessel_c, nonvessel_c = [], []

    for z in range(Z):
        for x in range(X):
            i = ilm[z, x]
            if not np.isfinite(i):
                continue
            y0 = int(np.clip(i + ILM_SKIP, 0, Y - 1))
            y1 = y0 + WINDOW_PX
            if y1 > Y:
                continue
            profile = data[z, y0:y1, x].astype(np.float32)
            if lat_map[z, x]:
                vessel_p.append(profile)
                vessel_c.append((z, x))
            else:
                nonvessel_p.append(profile)
                nonvessel_c.append((z, x))

    return (
        np.array(vessel_p),
        np.array(nonvessel_p),
        np.array(vessel_c),
        np.array(nonvessel_c),
    )


def train_classifier(
    vessel_p: np.ndarray,
    nonvessel_p: np.ndarray,
) -> tuple[RandomForestClassifier, float]:
    """
    Train Random Forest, vessel=1, non-vessel=0.
    Returns (model, balanced_accuracy).
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # Balanced sampling (non-vessel >> vessel), both classes capped.
    n_v = min(len(vessel_p), MAX_TRAIN_POS)
    n_nv = min(len(nonvessel_p), max(n_v * 2, MAX_SAMPLES), MAX_TRAIN_NEG)
    idx = rng.choice(len(nonvessel_p), n_nv, replace=False)
    v_idx = (rng.choice(len(vessel_p), n_v, replace=False)
             if n_v < len(vessel_p) else np.arange(len(vessel_p)))

    X_pos = vessel_p[v_idx]
    X_neg = nonvessel_p[idx]
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * n_v + [0] * n_nv)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2,
                                      random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y))

    clf = RandomForestClassifier(
        n_estimators=N_TREES,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        min_samples_leaf=LEAF_MIN,
        n_jobs=-1,
    )
    print(f"  training on {len(train_idx)} profiles "
          f"({n_v} vessel / {n_nv} non-vessel), {N_TREES} trees …", flush=True)
    clf.fit(X[train_idx], y[train_idx])

    # Scoring is informational; a capped sample gives the same figure to three
    # decimals and keeps the step from dominating the run.
    if len(test_idx) > MAX_EVAL:
        test_idx = rng.choice(test_idx, MAX_EVAL, replace=False)
    y_pred = clf.predict(X[test_idx])
    report = classification_report(y[test_idx], y_pred,
                                   target_names=["no-vessel", "vessel"])
    print(report)

    from sklearn.metrics import balanced_accuracy_score
    ba = balanced_accuracy_score(y[test_idx], y_pred)
    return clf, ba


VESSEL_SEARCH_START = 0   # px below ILM to start looking for vessel body
VESSEL_SEARCH_END   = 28  # px below ILM — permissive vessel search window


def find_vessel_depth(
    data: np.ndarray,
    ilm: np.ndarray,
    lat_map: np.ndarray,
    importance: np.ndarray,   # kept for signature compatibility, unused
) -> np.ndarray:
    """
    For each IR-flagged (z, x), find the vessel y-position as the
    brightest pixel in [ILM + VESSEL_SEARCH_START, ILM + VESSEL_SEARCH_END].

    Vessel bodies are hyperreflective (bright) and sit right at the inner
    retinal surface, so a simple argmax in a tight window below ILM is more
    reliable than RF-importance weighting on the longer profile.

    Returns depth_map (Z, X) with NaN for non-vessel positions.
    """
    Z, Y, X = data.shape
    depth_map = np.full((Z, X), np.nan, dtype=np.float32)

    for z in range(Z):
        # Smooth across x to reduce single-column noise before peak search
        row_data = data[z].astype(np.float32)   # (Y, X)

        for x in range(X):
            if not lat_map[z, x]:
                continue
            i = ilm[z, x]
            if not np.isfinite(i):
                continue
            y0 = int(np.clip(i + VESSEL_SEARCH_START, 0, Y - 1))
            y1 = int(np.clip(i + VESSEL_SEARCH_END,   0, Y - 1))
            if y1 <= y0:
                continue
            # Average 3 neighbouring columns to reduce single-pixel noise
            x0c = max(0, x - 1); x1c = min(X, x + 2)
            profile = row_data[y0:y1, x0c:x1c].mean(axis=1)
            offset = int(np.argmax(profile))
            depth_map[z, x] = y0 + offset

    return depth_map


def depth_to_masks(
    depth_map: np.ndarray,
    Y: int,
) -> dict[int, np.ndarray]:
    """Convert depth_map (Z, X) → per-B-scan binary masks (Y, X)."""
    Z, X = depth_map.shape
    masks: dict[int, np.ndarray] = {}
    for z in range(Z):
        mask = np.zeros((Y, X), dtype=np.uint8)
        for x in range(X):
            d = depth_map[z, x]
            if np.isfinite(d):
                y0 = int(np.clip(d - VESSEL_RADIUS, 0, Y - 1))
                y1 = int(np.clip(d + VESSEL_RADIUS, 0, Y - 1))
                mask[y0:y1 + 1, x] = 1
        masks[z] = mask
    return masks


def save_profile_analysis(
    vessel_p: np.ndarray,
    nonvessel_p: np.ndarray,
    importance: np.ndarray,
    out_path: Path,
) -> None:
    depths = np.arange(WINDOW_PX)
    vm, vs = vessel_p.mean(0), vessel_p.std(0)
    nm, ns = nonvessel_p.mean(0), nonvessel_p.std(0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Mean profiles
    ax = axes[0]
    ax.fill_between(depths, vm - vs, vm + vs, alpha=0.25, color="red")
    ax.fill_between(depths, nm - ns, nm + ns, alpha=0.25, color="blue")
    ax.plot(depths, vm, color="red",  label=f"vessel (n={len(vessel_p)})")
    ax.plot(depths, nm, color="blue", label=f"no-vessel (n={len(nonvessel_p)})")
    ax.set_xlabel("Depth offset below ILM (px)")
    ax.set_ylabel("Intensity")
    ax.set_title("Mean A-scan profiles (ILM-anchored)")
    ax.legend()

    # Difference
    ax = axes[1]
    diff = vm - nm
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.plot(depths, diff, color="purple")
    ax.fill_between(depths, 0, diff, where=diff > 0, alpha=0.3, color="red",
                    label="vessel brighter")
    ax.fill_between(depths, 0, diff, where=diff < 0, alpha=0.3, color="blue",
                    label="vessel darker (shadow)")
    ax.set_xlabel("Depth offset below ILM (px)")
    ax.set_ylabel("Δ intensity (vessel − no-vessel)")
    ax.set_title("Profile difference")
    ax.legend()

    # Feature importance
    ax = axes[2]
    ax.bar(depths, importance, color="forestgreen", alpha=0.7, width=1)
    ax.set_xlabel("Depth offset below ILM (px)")
    ax.set_ylabel("Feature importance")
    ax.set_title("Random Forest feature importance\n(per depth px)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_qc_bscans(
    data: np.ndarray,
    depth_map: np.ndarray,
    ilm: np.ndarray,
    lat_map: np.ndarray,
    out_path: Path,
    n_show: int = 6,
    inner_retina_px: int = 120,   # px below ILM to show in zoomed panel
) -> None:
    Z, Y, X = data.shape

    vessel_counts = np.array([
        np.isfinite(depth_map[z]).sum() for z in range(Z)
    ])
    top_z = sorted(np.argsort(vessel_counts)[::-1][:n_show])

    # Two columns: full B-scan | zoomed inner retina
    fig, axes = plt.subplots(len(top_z), 2,
                             figsize=(16, 3.5 * len(top_z)),
                             gridspec_kw={"width_ratios": [2, 1]})
    if len(top_z) == 1:
        axes = axes[np.newaxis, :]

    for row, z in enumerate(top_z):
        ilm_z = ilm[z]
        valid_ilm = np.where(np.isfinite(ilm_z))[0]
        ilm_mid = int(np.nanmedian(ilm_z)) if valid_ilm.size else Y // 4

        vx = np.where(np.isfinite(depth_map[z]))[0]
        vy = depth_map[z][vx]
        ir_x = np.where(lat_map[z])[0]

        # ── Left: full B-scan ───────────────────────────────────────────────
        ax = axes[row, 0]
        ax.imshow(data[z], cmap="gray", aspect="auto", vmin=0, vmax=255)
        if valid_ilm.size:
            ax.plot(valid_ilm, ilm_z[valid_ilm], color="lime", linewidth=0.8)
        ax.scatter(vx, vy, s=6, c="red", zorder=5, linewidths=0)
        # IR flags as short ticks just below ILM
        for ix in ir_x:
            y_tick = ilm_z[ix] if np.isfinite(ilm_z[ix]) else ilm_mid
            ax.plot([ix, ix], [y_tick, y_tick + 15],
                    color="cyan", linewidth=0.8, alpha=0.7)
        ax.set_title(f"B-scan {z}  |  {vessel_counts[z]} vessel cols  "
                     f"|  {len(ir_x)} IR flags", fontsize=8)
        ax.set_xlim(0, X - 1)
        ax.set_ylim(min(ilm_mid + inner_retina_px + 20, Y - 1), max(0, ilm_mid - 20))
        ax.axis("off")

        # ── Right: zoomed inner retina, ILM-flattened ──────────────────────
        ax2 = axes[row, 1]
        # Flatten: shift each column so ILM is at row FLAT_ILM
        FLAT_ILM = 20
        flat = np.zeros((FLAT_ILM + inner_retina_px + 10, X), dtype=np.float32)
        for x in range(X):
            i = ilm_z[x]
            if not np.isfinite(i):
                continue
            y0 = max(0, int(i) - FLAT_ILM)
            y1 = min(Y, int(i) + inner_retina_px + 10)
            strip = data[z, y0:y1, x]
            dst0 = FLAT_ILM - (int(i) - y0)
            dst1 = dst0 + len(strip)
            dst1 = min(dst1, flat.shape[0])
            flat[dst0:dst1, x] = strip[:dst1 - dst0]

        ax2.imshow(flat, cmap="gray", aspect="auto", vmin=0, vmax=255,
                   interpolation="nearest")
        ax2.axhline(FLAT_ILM, color="lime", linewidth=0.8)

        # Detected vessel depths (relative to flat ILM)
        for x in vx:
            i = ilm_z[x]
            if np.isfinite(i):
                flat_y = FLAT_ILM + (depth_map[z, x] - i)
                ax2.scatter(x, flat_y, s=6, c="red", zorder=5, linewidths=0)

        # IR flags as vertical ticks
        for ix in ir_x:
            ax2.axvline(ix, color="cyan", linewidth=0.5, alpha=0.5)

        ax2.set_title("ILM-flattened inner retina", fontsize=8)
        ax2.set_xlim(0, X - 1)
        ax2.set_ylim(FLAT_ILM + inner_retina_px, 0)
        ax2.axis("off")

    handles = [
        mpatches.Patch(color="lime",  label="ILM"),
        mpatches.Patch(color="red",   label="Detected vessel centre"),
        mpatches.Patch(color="cyan",  label="IR vessel flag"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_aligned_volume(out_dir: Path) -> np.ndarray:
    """
    Load the OCT_aligned PNGs (produced by OCT_align) rather than the raw
    E2E volume.  These are the B-scans that surface segmentation was run on,
    so ILM/RNFL surface y-coordinates index correctly into this volume.
    """
    aln_dir = _od(out_dir, "OCT_aligned")
    imgs = sorted(aln_dir.glob("bscan_*.png"))
    if not imgs:
        raise FileNotFoundError(f"No aligned B-scans found in {aln_dir}")
    from PIL import Image as _PIL
    frames = [np.array(_PIL.open(p).convert("L"), dtype=np.float32) for p in imgs]
    vol = np.stack(frames, axis=0)   # (Z, Y, X)
    print(f"  Loaded {len(imgs)} aligned B-scans from {aln_dir.name}/")
    return vol


def load_alignment_log(out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read alignment_log_stackreg.csv → (smooth_dx, smooth_dy) arrays, shape (Z,).
    Used to correct the IR lateral map: an aligned x-column x_aln maps to
    raw x_raw = x_aln - smooth_dx[z] in the original E2E scan geometry.
    """
    import csv
    log_path = _od(out_dir, "alignment_log_stackreg.csv")
    dx_list, dy_list = [], []
    with open(log_path) as f:
        for row in csv.DictReader(f):
            dx_list.append(float(row["smooth_dx_px"]))
            dy_list.append(float(row["smooth_dy_px"]))
    return np.array(dx_list), np.array(dy_list)


def apply_alignment_to_lateral_map(
    lat_map: np.ndarray, smooth_dx: np.ndarray, X: int
) -> np.ndarray:
    """
    The IR lateral map is in raw E2E x-space.  Shift each B-scan row by
    smooth_dx[z] to move it into aligned x-space so it indexes correctly
    against the aligned volume and surface arrays.
    """
    Z = lat_map.shape[0]
    corrected = np.zeros_like(lat_map)
    for z in range(Z):
        shift = int(round(smooth_dx[z]))
        if shift == 0:
            corrected[z] = lat_map[z]
        else:
            src = lat_map[z].astype(float)
            import scipy.ndimage as _nd
            shifted = _nd.shift(src, shift, mode="constant", cval=0)
            corrected[z] = shifted > 0.5
    if LATERAL_DILATION_X > 0:
        from scipy.ndimage import binary_dilation
        structure = np.ones((1, 2 * LATERAL_DILATION_X + 1), dtype=bool)
        corrected = binary_dilation(corrected, structure=structure)
    return corrected


def _load_pixel_spacings(out_dir: Path, e2e_path: Path) -> tuple[float, float]:
    """Return (mx_um_per_px, mz_um_per_bscan) from saved metadata or filename."""
    import json, re
    mx = 11.79
    p = _od(out_dir, "axial_length.json")
    if p.exists():
        d = json.loads(p.read_text())
        mx = float(d.get("mx_corrected_um", d.get("mx_device_um", mx)))
    m = re.search(r"_(\d+)um[_.]", e2e_path.name)
    mz = float(m.group(1)) if m else 124.0
    return mx, mz


def expand_lat_map_near_fovea(
    lat_map: np.ndarray,
    out_dir: Path,
    e2e_path: Path,
) -> np.ndarray:
    """
    Within FOVEA_RADIUS_UM of the fovea, override the IR lateral map and
    include every A-scan column.  Foveal vessels are too fine to show reliably
    in IR; the depth finder runs on the raw image content instead.
    """
    import json
    fov_path = _od(out_dir, "fovea_location.json")
    if not fov_path.exists():
        print("  Fovea location not found — IR lateral map used everywhere.")
        return lat_map

    d = json.loads(fov_path.read_text())
    z_fov = int(d["bscan_index"])
    x_fov = int(d["a_scan_index"])
    mx_um, mz_um = _load_pixel_spacings(out_dir, e2e_path)

    Z, X = lat_map.shape
    zz = np.arange(Z)[:, None]
    xx = np.arange(X)[None, :]
    dist2_um2 = ((zz - z_fov) * mz_um) ** 2 + ((xx - x_fov) * mx_um) ** 2
    fovea_zone = dist2_um2 < FOVEA_RADIUS_UM ** 2

    expanded = lat_map | fovea_zone
    n_added  = int(fovea_zone.sum()) - int((lat_map & fovea_zone).sum())
    print(f"  Fovea zone ({FOVEA_RADIUS_UM:.0f} µm radius, centre z={z_fov} x={x_fov}): "
          f"{fovea_zone.sum()} positions, {n_added} newly added beyond IR map")
    return expanded


def filter_small_clusters(depth_map: np.ndarray) -> np.ndarray:
    """
    Remove isolated vessel detections whose connected cluster in the Z×X map
    has fewer than MIN_VESSEL_CLUSTER positions.

    Real vessels form a continuous network spanning many B-scans; single-B-scan
    or very sparse detections are noise.
    """
    from scipy.ndimage import label as _label
    binary  = np.isfinite(depth_map)
    labeled, n_comp = _label(binary, structure=np.ones((3, 3), dtype=bool))

    result    = depth_map.copy()
    n_removed = 0
    for cid in range(1, n_comp + 1):
        mask = labeled == cid
        if int(mask.sum()) < MIN_VESSEL_CLUSTER:
            result[mask] = np.nan
            n_removed   += 1

    kept = np.isfinite(result).sum()
    print(f"  Connectivity filter: {n_comp} clusters — removed {n_removed} "
          f"(< {MIN_VESSEL_CLUSTER} positions), {kept} vessel positions kept")
    return result


def filter_depth_below_ilm(depth_map: np.ndarray, ilm: np.ndarray) -> np.ndarray:
    """Reject detections more than MAX_VESSEL_DEPTH_BELOW_ILM px below ILM."""
    result = depth_map.copy()
    valid = np.isfinite(result) & np.isfinite(ilm)
    too_deep = valid & ((result - ilm) > MAX_VESSEL_DEPTH_BELOW_ILM)
    n_removed = int(too_deep.sum())
    if n_removed:
        result[too_deep] = np.nan
    print(f"  ILM depth filter: removed {n_removed} detections deeper than "
          f"{MAX_VESSEL_DEPTH_BELOW_ILM:.0f} px below ILM")
    return result


def run(e2e_path: Path, out_dir: Path) -> None:
    det_dir = _od(out_dir, "axial_vessel_detection")
    mask_dir = _od(out_dir, "retinal_vessel_segmentation_ml")
    det_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────────
    print("Loading data …")

    # Use aligned B-scans — these match the surface coordinates
    data = load_aligned_volume(out_dir)
    Z, Y, X = data.shape

    # Load alignment shifts and correct the lateral map into aligned x-space
    smooth_dx, smooth_dy = load_alignment_log(out_dir)
    print(f"  Alignment: dx range [{smooth_dx.min():.1f}, {smooth_dx.max():.1f}] px  "
          f"dy range [{smooth_dy.min():.1f}, {smooth_dy.max():.1f}] px")

    ilm     = load_surface(out_dir, "ilm")
    lat_map_raw = np.load(
        _od(out_dir, "ir_vessel_segmentation") / "vessel_lateral_map.npy"
    ).astype(bool)
    lat_map = apply_alignment_to_lateral_map(lat_map_raw, smooth_dx, X)
    print(f"  Volume: Z={Z} Y={Y} X={X}  |  vessel columns (IR map, aligned): {lat_map.sum()}")

    # Within FOVEA_RADIUS_UM of the fovea, include all columns regardless of IR
    lat_map = expand_lat_map_near_fovea(lat_map, out_dir, e2e_path)
    print(f"  Vessel columns after fovea expansion: {lat_map.sum()}")

    # ── Extract profiles ─────────────────────────────────────────────────────
    print("Extracting ILM-anchored A-scan profiles …")
    v_prof, nv_prof, v_coords, nv_coords = extract_profiles(data, ilm, lat_map)
    print(f"  Vessel: {len(v_prof)}   Non-vessel: {len(nv_prof)}")
    np.save(det_dir / "profiles_vessel.npy",    v_prof)
    np.save(det_dir / "profiles_nonvessel.npy", nv_prof)

    # ── Train classifier ─────────────────────────────────────────────────────
    print("\nTraining Random Forest …")
    clf, ba = train_classifier(v_prof, nv_prof)
    print(f"  Balanced accuracy: {ba:.3f}")
    importance = clf.feature_importances_    # (WINDOW_PX,)
    np.save(det_dir / "model_feature_importance.npy", importance)

    peak_depth = int(np.argmax(importance))
    print(f"  Most discriminative depth: ILM + {ILM_SKIP} + {peak_depth} px"
          f"  =  ILM + {ILM_SKIP + peak_depth} px below ILM")

    # ── Profile analysis figure ───────────────────────────────────────────────
    print("Saving profile analysis figure …")
    save_profile_analysis(v_prof, nv_prof, importance,
                          det_dir / "profile_analysis.png")

    # ── Predict vessel depth ─────────────────────────────────────────────────
    print("Estimating vessel y-positions …")
    depth_map = find_vessel_depth(data, ilm, lat_map, importance)
    print(f"  Raw vessel depth estimates: {np.isfinite(depth_map).sum()} / {lat_map.sum()}")

    print("Filtering disconnected clusters …")
    depth_map = filter_small_clusters(depth_map)
    depth_map = filter_depth_below_ilm(depth_map, ilm)
    np.save(det_dir / "vessel_depth_map.npy", depth_map)
    valid = np.isfinite(depth_map).sum()
    print(f"  Valid vessel depth estimates after filtering: {valid}")

    # ── Generate per-B-scan masks ────────────────────────────────────────────
    print("Generating per-B-scan masks …")
    masks = depth_to_masks(depth_map, Y)
    for z, mask in masks.items():
        if mask.any():
            p = mask_dir / f"bscan_{z:04d}_vessel_mask.npy"
            np.save(p, mask)
    print(f"  Saved {sum(m.any() for m in masks.values())} non-empty masks → {mask_dir}")

    # ── QC overlays ──────────────────────────────────────────────────────────
    print("Saving QC B-scan overlays …")
    save_qc_bscans(data, depth_map, ilm, lat_map,
                   det_dir / "qc_bscans.png")
    print(f"  Saved → {det_dir / 'qc_bscans.png'}")
    print("\nDone.")


if __name__ == "__main__":
    e2e = Path(sys.argv[1]) if len(sys.argv) > 1 else E2E_PATH
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_DIR
    run(e2e, out)
