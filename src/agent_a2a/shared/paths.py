"""Locating the project's on-disk assets, editable install or not.

``Path(__file__).resolve().parents[N]`` is a trap for packaging: it is correct
only while the package is imported from the source tree. Install it non-editable
(``uv sync --no-editable``, which is what the runtime image does) and the module
lives in ``site-packages``, so level ``N`` no longer lands on the repository
root — the config profiles and ``alembic.ini`` are then "missing" even though
they sit right there in the image.

Walking up from the package until a directory carries the project's markers works
in both layouts and needs no build-time code generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

#: Files that identify a directory as the repository root.
_ROOT_MARKERS: Final[tuple[str, ...]] = ('pyproject.toml', 'config/default.json')


def find_project_root(start: Path | None = None) -> Path:
    """Return the repository root, or the best available guess if none matches."""
    here = (start or Path(__file__).resolve()).parent
    for candidate in here.parents:
        if all((candidate / marker).is_file() for marker in _ROOT_MARKERS):
            return candidate
    # No marker found: this is not a checkout (a wheel installed elsewhere, a
    # frozen bundle). Falling back keeps the path sane rather than raising at
    # import time, and the caller still reports a missing profile as a warning.
    return here.parents[2] if len(here.parents) > 2 else here


__all__ = ['find_project_root']
