"""Where the trained model weights live.

The weights ship as ``Weights.zip``, which unpacks to a ``Weights/`` folder
beside this file.  Everything that loads a checkpoint asks here, so a new
download only has to be unzipped in place: no path editing, no environment
variable, nothing to remember.

Each model still accepts an explicit path and an environment variable, and the
locations used before the weights were renamed are searched last, so an install
that predates the rename keeps working untouched.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

def _repo_root() -> Path:
    """The repository root: the nearest ancestor holding Master_run.py.

    Found rather than counted from __file__, so this module can be moved
    between the numbered pipeline folders without the weights going missing.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "Master_run.py").exists():
            return parent
    return here.parent


WEIGHTS_DIR = _repo_root() / "Weights"

# Filenames inside Weights/, as shipped in Weights.zip.
RETINAL_LAYERS = "weights_retinal_segm.pt"
DSR = "weights_dsr.pt"
CHOROID = "weights_choroid.pt"
DENOISING = "weights_denoising.pt"   # OctResUNet (denoise_oct_resunet_pretrait)
VESSELS = "weights_vessels.pth"


def find_weights(filename: str, *, env: str | None = None,
                 legacy: Iterable[Path | str] = (),
                 explicit: Path | str | None = None) -> Path | None:
    """Locate one checkpoint, or return None rather than prompting.

    In order: an explicit path, the environment variable, ``Weights/`` beside
    this module, then the legacy locations.  Returning None lets the caller
    report a missing model, which is always better than a dialog appearing in
    the middle of a headless run.
    """
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    if env:
        value = os.environ.get(env)
        if value and Path(value).exists():
            return Path(value)
    bundled = WEIGHTS_DIR / filename
    if bundled.exists():
        return bundled
    return next((Path(p) for p in legacy if Path(p).exists()), None)


def missing_message(filename: str, env: str | None = None) -> str:
    """One line telling the user how to fix a checkpoint that is not there."""
    hint = f", or set {env}" if env else ""
    return (f"{filename} not found. Unzip Weights.zip next to MorphOCT3D "
            f"so that Weights/{filename} exists{hint}.")
