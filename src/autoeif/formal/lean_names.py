"""Spelling user-derived names in generated Lean, without capture.

A generated certificate binds its own identifiers -- helper theorems
(``hRepr_memLp``, ``jac_0``), binders (``h``, ``s``, ``M``), names it uses
unqualified after ``open`` (``MemLp``, ``Filter``, ``Measure``) -- and Lean and
its libraries have keywords and tokens (``at``, ``fun``, ``using``, ``haveI``,
``to``, ...). A coordinate or parameter spelled with one of those names is
captured: the certificate then fails, and its failure reason blames the
candidate.

In the routes whose generator uses :class:`Reservations`, every user-derived
name is spelled ``obs_<name>``. No Lean keyword or
token starts with ``obs_``, so no token table -- the toolchain's or a library's
-- can capture a user name, whatever it is; a hand-kept keyword list cannot make
that promise (keywords such as ``using``, ``forall``, ``haveI`` and ``to`` are
easy to leave out). The generator's OWN
identifiers can have any spelling, so they are MEASURED: each generator is
rendered once with placeholder names and every identifier in the text, other
than the placeholders, is reserved; an ``obs_<name>`` that is reserved is
prefixed again until it is free. The derivation, the IR and the report keep the
user's names.

The other routes spell a user name as it is, unless the certificate being generated
uses it itself: :func:`lean_name` then appends ``_c`` (``Q`` becomes ``Q_c``). What a
route's certificate uses is measured from its generator (``lean_reserved``, written by
``scripts/derive_lean_reserved.py``) -- the binders, hypotheses and definitions of the
text outside the inlined preludes, the library names it applies, Lean's tokens -- and
the nuisance functions and parameters of the problem are kept apart from the
coordinates. :func:`naming_scope` selects the route; the route's generator, its
independent request contract and the target-derivative contract each run inside one,
so they spell a name alike. A certificate that renamed something says so in its header.
"""
from __future__ import annotations

import contextlib
import contextvars
import re
from typing import Callable, Dict, FrozenSet, Iterable, Iterator, Optional, Sequence

#: Lean 4 keywords and notation tokens that lex as identifiers, plus core names
#: whose shadowing breaks elaboration. Part of every reservation; it is NOT what
#: prevents capture (it is incomplete): the ``obs_`` prefix is.
LEAN_KEYWORDS: FrozenSet[str] = frozenset({
    "abbrev", "admit", "at", "attribute", "axiom", "break", "by", "calc", "catch",
    "class", "continue", "def", "deriving", "do", "else", "end", "example", "export",
    "False", "finally", "for", "from", "fun", "have", "if", "import", "in",
    "inductive", "infix", "infixl", "infixr", "instance", "lemma", "let", "local",
    "macro", "match", "mut", "mutual", "namespace", "noncomputable", "nofun",
    "nomatch", "notation", "obtain", "omit", "include", "opaque", "open", "partial",
    "postfix", "prefix", "private", "Prop", "protected", "return", "section",
    "set_option", "show", "Sort", "sorry", "structure", "suffices", "syntax", "then",
    "theorem", "this", "True", "try", "Type", "universe", "unless", "unsafe",
    "variable", "where", "with", "λ", "Π", "Σ", "Nat", "Real", "Int", "Rat",
})

_TOKEN = re.compile(r"[^\W\d][\w'!?]*")
_PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def identifier_tokens(text: str) -> FrozenSet[str]:
    """Every identifier component in Lean ``text`` (comments removed; a dotted
    name contributes each component)."""
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    text = re.sub(r"--[^\n]*", " ", text)
    text = text.replace("→L[", "→[")           # notation (continuous linear maps), not a name
    out: set = set()
    for tok in _TOKEN.findall(text):
        out.update(p for p in tok.split(".") if p)
    return frozenset(out)


def plain_ascii(name: str) -> bool:
    """A name Lean spells as itself in every position: ASCII letters, digits and
    underscore, not starting with a digit."""
    return _PLAIN.fullmatch(name) is not None


class Reservations:
    """The identifiers one generator's certificate uses itself.

    ``render`` produces the generator's Lean text for a specification whose
    user-derived names are ``placeholders``; ``patterns`` reserve indexed
    helpers (``jac_\\d+``) whose count depends on the candidate.
    """

    def __init__(self, render: Callable[[], str], placeholders: Iterable[str],
                 extra: Iterable[str] = (), patterns: Sequence[str] = ()):
        self._render = render
        self._placeholders = frozenset(placeholders)
        self._extra = frozenset(extra)
        self._patterns = tuple(re.compile(p) for p in patterns)
        self._cache: Optional[FrozenSet[str]] = None
        self._computing = False

    def reserved(self) -> FrozenSet[str]:
        if self._cache is None:
            self._computing = True
            try:
                text = self._render()
            finally:
                self._computing = False
            self._cache = ((identifier_tokens(text) - self._placeholders)
                           | LEAN_KEYWORDS | self._extra)
        return self._cache

    def taken(self, name: str) -> bool:
        return name in self.reserved() or any(p.fullmatch(name) for p in self._patterns)

    def spell(self, name: str) -> str:
        """``obs_<name>`` -- ALWAYS, so no keyword or token can capture it -- prefixed
        again while a generated identifier, keyword or indexed helper has that
        spelling. The placeholder rendering that measures the
        reservation keeps its placeholders as they are."""
        if self._computing:
            return name
        out = f"obs_{name}"
        while self.taken(out):
            out = f"obs_{out}"
        return out


# ---------------------------------------------------------------------------
# The name map of the certificates that spell a user name as it is
# ---------------------------------------------------------------------------
#: Appended to a user name that the certificate being generated already uses for
#: something else. ``Q`` becomes ``Q_c``; ``Q_c`` itself becomes ``Q_c_c``, so the
#: map is injective whatever other names the specification declares.
RENAME_SUFFIX = "_c"

_ROUTE: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "autoeif_lean_naming_route", default=None)
_RENAMED: "contextvars.ContextVar[Optional[Dict[str, str]]]" = contextvars.ContextVar(
    "autoeif_lean_naming_renamed", default=None)


_FUNCTIONS: "contextvars.ContextVar[FrozenSet[str]]" = contextvars.ContextVar(
    "autoeif_lean_naming_functions", default=frozenset())


def function_names(*nodes: object) -> FrozenSet[str]:
    """The names of the nuisance functions and scalar parameters in the IR ``nodes``.

    A certificate binds them beside the coordinates, so a coordinate may not be
    spelled like one of them.
    """
    from ..ir import Nuisance, ScalarParam

    out = set()
    stack = [n for n in nodes if n is not None and hasattr(n, "children")]
    while stack:
        n = stack.pop()
        if isinstance(n, (Nuisance, ScalarParam)):
            out.add(n.name)
        stack.extend(n.children())
    return frozenset(out)


@contextlib.contextmanager
def naming_scope(route: str, *nodes: object) -> Iterator[Dict[str, str]]:
    """Spell names for the certificate of ``route`` inside the block.

    ``nodes`` are the IR nodes the certificate is made from: the names of their
    nuisance functions and parameters are spelled as they are, and a coordinate
    with one of those names is spelled apart from it. Yields the renames made inside
    the block (user name -> Lean name); an enclosing scope receives them too, so a
    route that generates another route's text reports one record, and a nested
    scope keeps the functions of the enclosing one.
    """
    seen: Dict[str, str] = {}
    outer = _RENAMED.get()
    t_route = _ROUTE.set(route)
    t_seen = _RENAMED.set(seen)
    t_funcs = _FUNCTIONS.set(_FUNCTIONS.get() | function_names(*nodes))
    try:
        yield seen
    finally:
        _FUNCTIONS.reset(t_funcs)
        _RENAMED.reset(t_seen)
        _ROUTE.reset(t_route)
        if outer is not None:
            outer.update(seen)


def reserved_names(route: Optional[str] = None) -> FrozenSet[str]:
    """The plain identifiers ``route``'s certificates use themselves, and the
    Lean tokens that lex as identifiers (always)."""
    from . import lean_reserved as data

    return data.TOKENS | LEAN_KEYWORDS | data.NAMES.get(route or "", frozenset())


def _families(route: Optional[str]):
    from . import lean_reserved as data

    return data.family_patterns(route or "")


def is_reserved(name: str, route: Optional[str] = None) -> bool:
    """Whether ``name`` is an identifier the certificate of ``route`` uses itself."""
    return name in reserved_names(route) or any(p.fullmatch(name) for p in _families(route))


def _route_functions(route: Optional[str]) -> FrozenSet[str]:
    from . import lean_reserved as data

    return data.FUNCTIONS.get(route or "", frozenset())


def _spell(name: str, taken: FrozenSet[str], route_functions: bool = False) -> str:
    route = _ROUTE.get()
    if route_functions:
        taken = taken | _route_functions(route)
    base = name
    while base.endswith(RENAME_SUFFIX) and len(base) > len(RENAME_SUFFIX):
        base = base[: -len(RENAME_SUFFIX)]
    if not (is_reserved(name, route) or is_reserved(base, route)
            or name in taken or base in taken):
        return name
    out = name + RENAME_SUFFIX
    seen = _RENAMED.get()
    if seen is not None:
        seen[name] = out
    return out


def lean_name(name: str) -> str:
    """The spelling of the user-chosen coordinate ``name`` in the certificate being generated.

    ``name`` itself unless the certificate already uses it -- as a binder, a
    hypothesis, a definition, a library name opened in the file, a Lean token, or the
    name of a nuisance function or parameter -- when it is ``name`` followed by
    :data:`RENAME_SUFFIX`. A name that is already such a spelling is extended too, so
    two different names never share a spelling. Called inside :func:`naming_scope`,
    which selects the identifiers the route's certificate uses; outside one, only the
    Lean tokens are reserved. The user's own spelling stays in the derivation, the IR
    and the report.
    """
    return _spell(name, _FUNCTIONS.get(), True)


def lean_function_name(name: str) -> str:
    """The spelling of a nuisance function or parameter ``name``: as
    :func:`lean_name`, except that it is not spelled apart from itself."""
    return _spell(name, frozenset())


def lean_derived(prefix: str, spelled: str) -> str:
    """The identifier ``prefix`` + ``spelled`` of a hypothesis made from a coordinate's
    spelling (``h`` + ``Y`` is ``hY``), unless the certificate uses that identifier
    itself (``h`` + ``h`` is ``hh``, ``h`` + ``b`` is ``hb``): then
    ``prefix`` + ``_`` + ``spelled``. Not recorded as a rename: the coordinate keeps its
    spelling."""
    out = prefix + spelled
    if is_reserved(out, _ROUTE.get()) or out in _FUNCTIONS.get():
        return f"{prefix}_{spelled}"
    return out


def lean_names(names: Iterable[str], sep: str = " ") -> str:
    """``sep``-joined :func:`lean_name` of each name, in the order given."""
    return sep.join(lean_name(n) for n in names)


def spelling_note(source: str, renamed: Dict[str, str]) -> str:
    """``source`` with a comment line recording ``renamed`` (user name -> Lean
    name) in its header; the header of a certificate that renamed nothing is not
    touched."""
    line = "  Lean spelling : " + ", ".join(f"{k} -> {v}" for k, v in sorted(renamed.items()))
    marker = re.search(r"^  StatLean rev  :[^\n]*$", source, flags=re.M)
    if marker is not None:
        return source[: marker.end()] + "\n" + line + source[marker.end():]
    return "/-\n" + line + "\n-/\n" + source
