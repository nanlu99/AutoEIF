"""The optional frozen LIBRARY block of a ``lean-assist`` statement file.

A statement file is ``prelude + library block + system header + the model's part``. The library block is a second frozen,
versioned and byte-pinned block of proved Lean lemmas (for example chain rules for derivatives of integrals along the affine
path), pasted after the prelude exactly as the prelude is: the model neither writes nor changes it, it appears in
``Statement.lean`` and in the bundle, its signatures are listed to the model, and everything outside the model's two regions is
compared byte for byte against the confirmed statement, library included.

The block is described by ``data/library_block.json``::

    {"version": "", "name": "", "lean_proofs_file": "", "transform": "strip_imports_and_axiom_prints",
     "block_sha256": "", "signatures_file": "", "usage_file": ""}

An empty ``lean_proofs_file`` means NO library block: the statement file is prelude and model part only. When it names a file of
``lean/proofs`` (read as a package resource, like every proof file the certificates inline) the block is that file with the named
transform of :mod:`autoeif.formal.prelude_pin` applied, framed by a header comment and the closing marker line
``-- END LIBRARY BLOCK``. ``block_sha256`` pins the exact text: a file that no longer produces it is refused, never pasted.
``signatures_file`` (type signatures of the block's lemmas, shown to the model) and the optional ``usage_file`` (a short note on how
to use the library, shown to the model) are read from the package data directory, else from ``lean/proofs``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, Optional

from .statement import LIBRARY_END, prelude_text

LIBRARY_BEGIN = "/-! ## Library block"
MANIFEST_NAME = "library_block.json"
_DATA = Path(__file__).resolve().parent / "data"


class LibraryError(RuntimeError):
    """The library block named by the manifest is missing or is not the pinned text."""


@dataclass(frozen=True)
class LibraryBlock:
    name: str
    version: str
    source: str
    text: str                 # the exact block pasted into the statement file
    sha256: str
    signatures: str           # type signatures shown to the model (no proof bodies)
    usage: str = ""           # a short note on using the library, shown to the model

    def record(self) -> Dict[str, str]:
        return {"name": self.name, "version": self.version, "source": self.source, "sha256": self.sha256}


def _data(name: str) -> str:
    res = files("autoeif.lean_assist").joinpath("data").joinpath(name)
    return res.read_text(encoding="utf-8") if res.is_file() else (_DATA / name).read_text(encoding="utf-8")


def _resource(name: str) -> str:
    """A text file named by the manifest: the package data directory first, then ``lean/proofs``."""
    try:
        return _data(name)
    except OSError:
        from ..formal.functional_codegen import proof_source

        return proof_source(name)


def _manifest() -> Dict[str, Any]:
    try:
        value = json.loads(_data(MANIFEST_NAME))
    except (OSError, ValueError) as exc:
        raise LibraryError(f"the library manifest {MANIFEST_NAME} is missing or unreadable") from exc
    if type(value) is not dict:
        raise LibraryError(f"{MANIFEST_NAME} must hold one JSON object")
    return value


def block_text(name: str, version: str, source_file: str, body: str) -> str:
    """The exact block for a library file's (already transformed) text."""
    head = (f"{LIBRARY_BEGIN} `{name}` (version {version})\n\nFrozen like the prelude: inlined verbatim from "
            f"`lean/proofs/{source_file}`. -/\n")
    return head + body.rstrip("\n") + "\n" + LIBRARY_END + "\n"


def load_library(manifest: Optional[Dict[str, Any]] = None) -> Optional[LibraryBlock]:
    """The library block, or ``None`` when the manifest names none. Raises :class:`LibraryError` for a pin that does not hold."""
    m = _manifest() if manifest is None else manifest
    source = m.get("lean_proofs_file") or ""
    if not source:
        return None
    for key in ("name", "version", "block_sha256", "transform"):
        if type(m.get(key)) is not str or not m[key]:
            raise LibraryError(f"the library manifest has no {key!r}")
    from ..formal.functional_codegen import proof_source
    from ..formal.prelude_pin import TRANSFORMS

    if m["transform"] not in TRANSFORMS:
        raise LibraryError(f"unknown transform {m['transform']!r}")
    try:
        raw = proof_source(source)
    except FileNotFoundError as exc:
        raise LibraryError(str(exc)) from exc
    body = TRANSFORMS[m["transform"]](raw, f"lean/proofs/{source}")
    text = block_text(m["name"], m["version"], source, body)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if sha != m["block_sha256"]:
        raise LibraryError(f"the library block made from lean/proofs/{source} has sha256 {sha}, not the pinned "
                           f"{m['block_sha256']}: the file changed without a new manifest")
    texts = {}
    for key in ("signatures_file", "usage_file"):
        texts[key] = ""
        if m.get(key):
            try:
                texts[key] = _resource(m[key]).strip()
            except (OSError, FileNotFoundError) as exc:
                raise LibraryError(f"the library file {m[key]} named by {key} is missing") from exc
    return LibraryBlock(m["name"], m["version"], source, text, sha, texts["signatures_file"], texts["usage_file"])


def elided(lib: LibraryBlock) -> str:
    """The one-comment stand-in for the block in the text a prompt shows: the model reads the signatures, not the proofs."""
    lines = lib.text.count("\n")
    return (f"/-! ## Library block `{lib.name}` (version {lib.version}): {lines} lines of proved lemmas, sha256 {lib.sha256}. The block is part "
            "of the file at this place; only the signatures of its lemmas are shown, above. -/\n")


def frozen_prelude(library: Optional[LibraryBlock] = None, *, use_manifest: bool = True) -> str:
    """The text every statement file starts with: the prelude, then the library block when there is one."""
    lib = library if library is not None or not use_manifest else load_library()
    base = prelude_text()
    if lib is None:
        return base
    return base.rstrip("\n") + "\n\n" + lib.text
