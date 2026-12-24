"""The StatLean complement AutoEIF ships, and how a certificate carries it.

``lean/statlean_ext/`` holds general StatLean modules -- the passage from a tangent
span to its closure, and sufficient conditions for differentiability in quadratic
mean -- that a certificate states its theorem against, but that the shared prebuilt
StatLean tree does not contain: that tree is read-only. The files keep their
StatLean paths and module names, so nothing that imports them depends on where
they live; the repository holds exactly one copy of each.

A certificate that imports one is made SELF-CONTAINED by inlining:

* every ``import`` of an ext module is removed, and the ext modules it needs --
  the transitive closure, dependencies first -- are written into the certificate
  in its place, each module's text BYTE FOR BYTE except its own import lines;
* those import lines name either ext modules (inlined too) or pinned libraries
  (StatLean, Mathlib), which are hoisted into the certificate's header, since an
  ``import`` must precede every other command;
* each module sits in its own ``section … end``, so its top-level ``open``s end
  where the module ends, exactly as they do when it is imported rather than
  inlined. Without that, ``open MeasureTheory Filter Topology`` from a module
  would stay in force for the certificate's own text, which was elaborated
  without it, and could make one of its names ambiguous.

Two comment lines mark each block (:data:`BEGIN`/:data:`END` plus the module's
path) so a test can cut it out again and compare it with the repository copy.
Inlining moves no proof obligation: the kernel re-checks the inlined declarations
like every other declaration of the certificate, and the trusted audit replays and
axiom-audits them with the rest.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["BEGIN", "END", "Inlined", "ext_source", "is_ext_module", "imports_of",
           "closure", "inline_plan", "self_contained", "module_relpath",
           "inlined_blocks"]

#: The wheel resource (``pyproject.toml`` force-includes ``lean/statlean_ext`` here).
_RESOURCE = "lean_statlean_ext"

#: The marker lines around one inlined module. Lean comments, so the source scan
#: and the kernel see straight through them.
BEGIN = "-- statlean_ext BEGIN "
END = "-- statlean_ext END "

_IMPORT = re.compile(r"^import\s+(\S+)\s*$")


def _checkout_root() -> Path:
    return Path(__file__).resolve().parents[3] / "lean" / "statlean_ext"


def module_relpath(module: str) -> str:
    """``A.B.C`` -> ``A/B/C.lean``: where an ext module lives under the root."""
    parts = [p for p in module.split(".") if p]
    if not parts:
        raise ValueError("empty module name")
    return "/".join(parts) + ".lean"


def ext_source(module: str) -> Optional[str]:
    """The text of one ext module (installed resource first, then the checkout), or
    ``None`` when the module is not part of the complement."""
    if not module.startswith("StatLean."):
        return None
    parts = module_relpath(module).split("/")
    from importlib.resources import files

    try:
        # One component per call: `joinpath` takes several only from Python 3.11.
        res = files("autoeif.formal").joinpath(_RESOURCE)
        for part in parts:
            res = res.joinpath(part)
        if res.is_file():
            return _noted(module, res.read_text(encoding="utf-8"))
    except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError):
        pass
    local = _checkout_root().joinpath(*parts)
    if local.is_file():
        return _noted(module, local.read_text(encoding="utf-8"))
    return None


def _noted(module: str, text: str) -> str:
    """Tell the prelude recorder what certificate generation read (`prelude_pin`)."""
    from .prelude_pin import ext_path, note_read

    note_read(ext_path(module), text)
    return text


def is_ext_module(module: str) -> bool:
    return ext_source(module) is not None


def imports_of(text: str) -> List[str]:
    """The modules ``text`` imports, in order (one ``import`` per line, as written)."""
    return [m.group(1) for m in (_IMPORT.match(ln) for ln in text.splitlines()) if m]


def _strip_imports(text: str) -> str:
    """``text`` without its import lines; every other byte kept."""
    return "".join(ln for ln in text.splitlines(keepends=True)
                   if not _IMPORT.match(ln.rstrip("\n")))


def closure(modules: Sequence[str]) -> List[str]:
    """The ext modules ``modules`` need, transitively, dependencies first.

    Deterministic: a depth-first walk in import order. A module named here that is
    not part of the complement raises, as does an import cycle -- neither can be
    inlined, and guessing would produce a certificate that does not say what the
    one it replaces said.
    """
    order: List[str] = []
    state: Dict[str, str] = {}

    def visit(m: str) -> None:
        if state.get(m) == "done":
            return
        if state.get(m) == "active":
            raise ValueError(f"import cycle through {m}")
        text = ext_source(m)
        if text is None:
            raise ValueError(f"{m} is not a module of lean/statlean_ext")
        state[m] = "active"
        for dep in imports_of(text):
            if is_ext_module(dep):
                visit(dep)
        state[m] = "done"
        order.append(m)

    for m in modules:
        visit(m)
    return order


@dataclass(frozen=True)
class Inlined:
    """What a certificate carries in place of its ext imports."""

    #: The ext modules inlined, dependencies first.
    modules: Tuple[str, ...]
    #: The imports the inlined modules need from the pinned libraries, in order.
    imports: Tuple[str, ...]
    #: The inlined text: one marked ``section … end`` block per module.
    blocks: str


def inline_plan(ext_imports: Sequence[str]) -> Inlined:
    """The inlining of ``ext_imports`` (ext module names a source imports)."""
    order = closure(ext_imports)
    hoisted: List[str] = []
    out: List[str] = []
    for m in order:
        text = ext_source(m)
        assert text is not None          # closure() checked it
        for dep in imports_of(text):
            if not is_ext_module(dep) and dep not in hoisted:
                hoisted.append(dep)
        # The block itself comes from the shared pinning mechanism, which records
        # it so the runner can re-derive it from the repository module and refuse
        # a certificate whose copy differs (`prelude_pin.ext_section_block`).
        from .prelude_pin import ext_path, inline_prelude

        out.append(inline_prelude(ext_path(m), "statlean_ext_section"))
    return Inlined(modules=tuple(order), imports=tuple(hoisted), blocks="".join(out))


def self_contained(source: str) -> str:
    """A Lean file that imports ext modules, made to compile without them.

    The file's own non-ext imports come first, then the imports the inlined modules
    hoist (each once), then the inlined blocks, then the rest of the file byte for
    byte; any text before the first import line (a header comment) stays in front.
    A file that imports no ext module is returned unchanged.
    """
    lines = source.splitlines(keepends=True)
    matches = [_IMPORT.match(ln.rstrip("\n")) for ln in lines]
    idx = [i for i, m in enumerate(matches) if m]
    if not idx:
        return source
    imported = [m.group(1) for m in matches if m]
    ext = [m for m in imported if is_ext_module(m)]
    if not ext:
        return source
    plan = inline_plan(ext)
    keep = [m for m in imported if m not in ext]
    header = keep + [m for m in plan.imports if m not in keep]
    first, last = idx[0], idx[-1]
    between = [ln for ln in lines[first:last + 1] if not _IMPORT.match(ln.rstrip("\n"))]
    if any(ln.strip() for ln in between):
        raise ValueError("text between import lines; the import block must be contiguous")
    return ("".join(lines[:first]) + "".join(f"import {m}\n" for m in header)
            + plan.blocks + "".join(lines[last + 1:]))


def inlined_blocks(text: str) -> Dict[str, str]:
    """``path -> inlined body`` for every marked block in ``text`` (the module text
    between ``section`` and ``end``), for the byte-identity check."""
    out: Dict[str, str] = {}
    pattern = re.compile(re.escape(BEGIN) + r"(\S+)\nsection\n(.*?)end\n" + re.escape(END)
                         + r"\1\n", re.S)
    for m in pattern.finditer(text):
        out[m.group(1)] = m.group(2)
    return out
