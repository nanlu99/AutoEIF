#!/usr/bin/env python3
"""Derive ``src/autoeif/formal/lean_reserved.py``: the identifiers a generated
certificate uses itself, per proof route.

A certificate spells a user-chosen name (a coordinate, a nuisance, a parameter)
with :func:`autoeif.formal.lean_names.lean_name`, which extends a name that the
route's certificate already uses. What the certificate uses is MEASURED, not
listed by hand:

``measure CASE OUTDIR``
    Runs the pipeline (no Lean) on the corpus specification ``CASE``
    (``tests/_name_clash_support.CORPUS``) with every user-chosen name replaced by
    a placeholder, and records, per route, every identifier of the generated
    text: the verbatim inlined preludes, comments, named-argument labels, the
    placeholders and the names the derivation itself gives its nuisances
    excluded. Everything that is left is the generator's own: binders,
    hypotheses, definitions, the library names the text applies, Lean keywords.

``lean scripts/lean_tokens.lean > TOKENS``
    Not a subcommand of this script: Lean prints its token table, which is the
    ``TOKENS`` argument of ``merge`` (the identifier-like tokens parse as
    keywords, not as binders).

``merge OUTDIR TOKENS``
    Writes the module from the measurements. A name with digits becomes a family
    (``hk0`` -> ``hk\\d+``): the number of kernels, jacobians or arms depends on
    the candidate.

``tests/test_lean_name_clash.py`` re-measures a sample and fails when the
module is stale.

Usage::

    derive_lean_reserved.py measure CASE OUTDIR
    derive_lean_reserved.py merge OUTDIR TOKENS
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def measure(case: str, outdir: Path) -> None:
    import _name_clash_support as S

    spec, modes = S.CORPUS[case]
    out = {}
    for mode in modes:
        try:
            out[mode] = S.measured_identifiers(case, mode)
        except Exception as exc:  # recorded in the output: a case that no longer generates
            out[mode] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{case}.json").write_text(json.dumps(out, sort_keys=True))
    print(case, {m: list(v.get("routes", {})) or v.get("error") for m, v in out.items()})


def _family(token: str) -> str:
    return re.sub(r"\d+", "\0", re.escape(token)).replace("\0", r"\d+")


def merge(outdir: Path, tokens_file: Path) -> None:
    names: dict = {}
    functions: dict = {}
    for f in sorted(outdir.glob("*.json")):
        for mode, v in json.loads(f.read_text()).items():
            if "error" in v:
                raise SystemExit(f"{f.name} ({mode}): {v['error']}")
            for route, toks in v["routes"].items():
                names.setdefault(route, set()).update(t for t in toks if PLAIN.fullmatch(t))
            for route, fns in v.get("functions", {}).items():
                functions.setdefault(route, set()).update(t for t in fns if PLAIN.fullmatch(t))
    lean_tokens = sorted(t for t in tokens_file.read_text().splitlines() if PLAIN.fullmatch(t))
    def words(items, indent="    "):
        text = textwrap.fill(" ".join(items), width=96, initial_indent=indent,
                             subsequent_indent=indent)
        return text

    lines = [
        '"""Identifiers a generated certificate uses itself (derived; do not edit).',
        "",
        "Written by ``scripts/derive_lean_reserved.py`` from the generators'",
        "own text; see :mod:`autoeif.formal.lean_names`. ``TOKENS`` are the Lean",
        "tokens that parse as keywords; ``NAMES`` the plain identifiers of each",
        "proof route's certificate; ``FUNCTIONS`` the nuisance functions and",
        "parameters that certificate names itself; ``FAMILIES`` its numbered",
        "identifiers (``hk0``, ``hk1``, ...) as patterns.",
        '"""',
        "from __future__ import annotations",
        "",
        "import re",
        "from functools import lru_cache",
        "from typing import Dict, FrozenSet, Pattern, Tuple",
        "",
        "",
        "def _words(text: str) -> FrozenSet[str]:",
        "    return frozenset(text.split())",
        "",
        "",
        "TOKENS: FrozenSet[str] = _words(",
        '    """',
        words(lean_tokens),
        '    """)',
        "",
        "NAMES: Dict[str, FrozenSet[str]] = {",
    ]
    families: dict = {}
    for route in sorted(names):
        plain = sorted(t for t in names[route] if not re.search(r"\d", t))
        families[route] = sorted({_family(t) for t in names[route] if re.search(r"\d", t)})
        lines.append(f'    "{route}": _words(')
        lines.append('        """')
        lines.append(words(plain, "        "))
        lines.append('        """),')
    lines += ["}", "", "#: Nuisance functions and parameters the route's certificate names itself: kept",
              "#: apart from coordinates.", "FUNCTIONS: Dict[str, FrozenSet[str]] = {"]
    for route in sorted(functions):
        lines.append(f'    "{route}": _words(')
        lines.append('        """')
        lines.append(words(sorted(functions[route]), "        "))
        lines.append('        """),')
    lines += ["}", "", "FAMILIES: Dict[str, Tuple[str, ...]] = {"]
    for route in sorted(families):
        lines.append(f'    "{route}": (')
        lines += [f"        {f!r}," for f in families[route]]
        lines.append("    ),")
    lines += ["}", "", "",
              "@lru_cache(maxsize=None)",
              "def family_patterns(route: str) -> Tuple[Pattern[str], ...]:",
              '    """The compiled numbered-identifier patterns of ``route``."""',
              "    return tuple(re.compile(p) for p in FAMILIES.get(route, ()))", ""]
    target = ROOT / "src" / "autoeif" / "formal" / "lean_reserved.py"
    target.write_text("\n".join(lines))
    print(f"wrote {target}: {len(names)} routes, {len(lean_tokens)} tokens")


def main(argv: list) -> None:
    if len(argv) >= 3 and argv[0] == "measure":
        measure(argv[1], Path(argv[2]))
    elif len(argv) == 3 and argv[0] == "merge":
        merge(Path(argv[1]), Path(argv[2]))
    elif argv and argv[0] in ("-h", "--help"):
        print(__doc__)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
