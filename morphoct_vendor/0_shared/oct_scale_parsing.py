"""Shared parser for OCT lateral-scale fields in Heidelberg E2E filenames.

Single source of truth for the three call sites that used to each re-implement
(and diverge on) this logic:

    export_excel._parse_scales
    Master_run._parse_scales_from_filename
    plot_thickness_map._parse_scales

It parses only the *raw* fields from the filename; each caller derives its own
per-A-scan pitch ``mx`` (the divisor differs: 512 physical A-scans vs. the
actual stored image width) and supplies its own ``my`` / default ``mz``.

Supported filename conventions
------------------------------
* ``..._<width>mm_..._<dist>um_...``   raster / line scans (width + distance)
* ``..._<width>mm_...``                single-B-scan line/RNFL (width only;
                                       distance field is a unitless ``00``)
* ``..._HR|HS_[type_]<width>_<ang>_<n>_<dist>_...``  unitless Heidelberg export
* ``..._<mx>_<dist>um``                legacy direct-pitch export

The physical width ``<width>mm`` is matched anywhere in the name, so the eye and
date fields may appear in either order.
"""

from __future__ import annotations

import re
from pathlib import Path


def parse_filename_scale_fields(
    name: str,
) -> tuple[float | None, float | None, float | None]:
    """Parse lateral-scale fields from a Heidelberg E2E filename.

    Args:
        name: filename or stem (the extension, if any, is stripped).

    Returns:
        ``(sizeX_mm, mz_um, legacy_mx)`` where

        * ``sizeX_mm`` – physical scan width in mm, or None when only a legacy
          direct pitch was found.
        * ``mz_um`` – inter-B-scan distance in µm, or None when the filename
          carries no distance field (single-B-scan scans); the caller chooses a
          default.
        * ``legacy_mx`` – direct A-scan pitch (µm) from the legacy
          ``_<mx>_<dist>um`` format, else None. When set, callers use it as
          ``mx`` directly (it is already a per-pixel pitch, not a width).

    Raises:
        ValueError: when no usable scale fields can be parsed.
    """
    stem = Path(name).stem.rstrip(".")
    parts = stem.split("_")

    # 1) Physical width: first <float>mm field, matched anywhere.
    size_x_mm: float | None = None
    for part in parts:
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)mm", part)
        if m:
            size_x_mm = float(m.group(1))
            break

    # 2) Inter-B-scan distance: first <number>um field, matched anywhere.
    mz_um: float | None = None
    for part in parts:
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)um", part)
        if m:
            mz_um = float(m.group(1))
            break

    # When the physical width is present, that is enough: derive mx from it.
    # (mz_um may be None for single-B-scan line/RNFL scans → caller defaults.)
    if size_x_mm is not None:
        return size_x_mm, mz_um, None

    # 3) Unitless Heidelberg export:
    #    {pre}_{date}_{eye}_{HR|HS}[_type]_{width}_{angle}_{nBscans}_{dist}_...
    #    The optional measure-type token between HR/HS and the numbers is
    #    skipped by scanning up to two positions past the resolution field.
    for res_i, part in enumerate(parts):
        if part.upper() not in {"HR", "HS"}:
            continue
        for i in range(res_i + 1, min(res_i + 3, len(parts) - 3)):
            if (
                re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[i])
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[i + 1])
                and re.fullmatch(r"[0-9]+", parts[i + 2])
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[i + 3])
            ):
                return float(parts[i]), float(parts[i + 3]), None

    # 4) Legacy direct-pitch format: _<mx>_<dist>um
    m = re.search(r"_([0-9]+(?:\.[0-9]+)?)_([0-9]+)um$", stem)
    if m:
        return None, float(m.group(2)), float(m.group(1))

    raise ValueError(f"Cannot parse OCT scale fields from filename: {name}")
