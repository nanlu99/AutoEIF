"""The library signatures a model is shown: ``#check`` output for a curated list of identifiers.

``data/library_identifiers.txt`` is the curated list (kept in the repository); ``data/library_signatures.txt``
is what ``scripts/gen_lean_assist_signatures.py`` makes of it with the pinned Lean. A signature is the TYPE of a
declaration, never a proof body. Every signature in the file resolved against the pinned libraries and the frozen
prelude when it was generated.
"""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import List

_PACKAGE = "autoeif.lean_assist"
SIGNATURES_PATH = Path(__file__).resolve().parent / "data" / "library_signatures.txt"


def _read(name: str) -> str:
    res = files(_PACKAGE).joinpath("data").joinpath(name)
    return res.read_text(encoding="utf-8") if res.is_file() else (Path(__file__).resolve().parent / "data" / name).read_text(encoding="utf-8")


def identifiers() -> List[str]:
    """The curated identifier list, in order, without comments."""
    out: List[str] = []
    for ln in _read("library_identifiers.txt").splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            out.append(ln)
    return out


def library_signatures() -> str:
    """The signature text shown in prompts (one declaration per line)."""
    return _read("library_signatures.txt").strip()
