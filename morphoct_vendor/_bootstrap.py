"""Make the numbered pipeline folders importable.

The scripts are grouped into folders named ``0_shared``, ``1_scan_import``, … so
that a directory listing reads in the order ``Master_run`` calls them.  A name
that starts with a digit cannot be a Python identifier, so those folders can
never be packages — ``import 1_scan_import.enface`` is a syntax error.  The
modules therefore keep flat names (``import enface``) and this module makes that
work by putting every numbered folder on ``sys.path``, the same mechanism that
already makes the sibling research repositories importable.

Any script that is run directly, or that imports a sibling module, starts with::

    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    import _bootstrap  # noqa: F401,E402

``ROOT`` is also the anchor for everything found relative to the repository —
``Weights/``, the sibling repositories — so moving a script between folders
cannot silently change where its data is looked up.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _find_root(start: Path) -> Path:
    """The repository root: the nearest ancestor holding Master_run.py."""
    for parent in [start, *start.parents]:
        if (parent / "Master_run.py").exists():
            return parent
    return start


# Vendored copy (OCT_retinal_vessel_segm/morphoct_vendor): the root is this
# folder. _find_root would stop at the host repository instead, whose
# master_run.py matches "Master_run.py" on a case-insensitive disk.
ROOT = Path(__file__).resolve().parent

# The sibling research repositories live next to the repository, not inside it.
OCT_ROOT = ROOT.parent

# Copies of the code MorphOCT3D imports from those repositories, so that a clone
# runs on its own.  See external/README.md.
EXTERNAL = ROOT / "external"


# Folders that live in a different place on every machine — the training
# project, DeepGPET — are never written into the code.  Each is looked up as:
# its environment variable, then the git-ignored local_paths.json at the
# repository root (copy local_paths.example.json), then a default next to the
# repository.
LOCAL_PATHS_FILE = ROOT / "local_paths.json"


def local_path(key: str, env: str | None = None,
               default: str | Path | None = None) -> Path | None:
    """A machine-specific folder: ``$env``, else ``local_paths.json[key]``,
    else *default*."""
    import json
    import os
    value = os.environ.get(env) if env else None
    if not value:
        try:
            value = json.loads(LOCAL_PATHS_FILE.read_text()).get(key)
        except (OSError, ValueError, AttributeError):
            value = None
    if value:
        return Path(value).expanduser()
    return Path(default) if default is not None else None


# The retinal layer / choroid training project (ResUNet34, its runs/).
TRAIN_DIR = local_path("train_dir", "MORPHOCT_TRAIN_DIR",
                       OCT_ROOT / "3_OCT_segmentation")


def external(name: str, sibling: str | Path | None = None) -> Path:
    """The folder to import ``name`` from: the live sibling repository when it
    exists (``OCT_ROOT / name``, or ``sibling``), else the copy in external/."""
    live = Path(sibling) if sibling is not None else OCT_ROOT / name
    return live if live.exists() else EXTERNAL / name


def folders() -> list[Path]:
    """The numbered pipeline folders, in pipeline order."""
    out = []
    for p in ROOT.iterdir():
        head = p.name.split("_", 1)[0]
        if p.is_dir() and head.isdigit():
            out.append((int(head), p))
    return [p for _, p in sorted(out)]


def install() -> None:
    """Put the repository root and every numbered folder on sys.path."""
    for path in [ROOT, *folders()]:
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


install()
