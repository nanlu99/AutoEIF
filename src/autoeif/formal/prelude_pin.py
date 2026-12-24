"""Pinning the preludes a certificate inlines.

THE PROBLEM. Many routes make a certificate self-contained by pasting a
hand-written Lean file (``lean/proofs/*.lean``, the "prelude") and modules of
the StatLean complement (``lean/statlean_ext``) into it. The runner pins the
declared statement's text and the candidate/derivative bindings. Without a pin
on the DEFINITIONS that statement names, an added ``zz_vacuous : False`` field
in the inlined law would keep the result VERIFIED and bound.

WHY NOT TEXT. Comparing the pasted text with the repository and reading the
declarations lexically can be defeated by Lean syntax the lexer does not
model -- the original block put inside a block comment and a modified copy
after it, a quoted name ``«MDP2DensityLaw»``, a char literal ``'"'``, a
library name captured in the theorem's namespace, ``open X in <command>``. A
lexer that is not Lean's cannot decide what a Lean file declares.

THE DESIGN: the decision is made on elaborated declarations.

* **The trust anchor is the reference module.** From the route's pins
  (repository path, transform, file SHA-256, the commands recorded before the
  block), :func:`reference_source` rebuilds the pinned blocks from the
  REPOSITORY files as they are now, and the runner compiles that text alone --
  never the certificate -- under the certificate's own module name, in the same
  containment, with ``lean`` and the pinned search path, cached by content
  (``runner.build_reference``).
* **The audit driver elaborates independently and compares.** It builds a
  REFERENCE ENVIRONMENT holding only the pinned base libraries, the reference
  module's declarations and the route's generated names (:func:`generated_names`)
  as axioms carrying the certificate's types. It elaborates the declared
  statement and the binding equations there, and requires (``refCheck``):
  the certificate's own elaboration of the same text to be the same term (which
  the headline proves, through the kernel-checked typed witness); and every
  constant the term reaches outside the base libraries to be a generated name (type walked,
  value pinned by ``rfl``) or a declaration that is the SAME in both
  environments -- same kind, universes, type, value and inductive data, compared
  as kernel terms; a theorem by its statement -- walked transitively. Anything
  else is REJECTED.
* **Generated helpers.** A definition the route's codegen emits and a binding
  equation names (the discounted-value route's ``occDens``) is recorded with :func:`pinned_generated`
  and joins the reference from that generation-time record.
* **The text pins stay as a cheap early rejection of drift**
  (:func:`prelude_violation`): a stored certificate whose repository file or
  inlined copy has changed is refused before anything compiles. They detect
  drift; they do not detect forgery, and nothing relies on them for that.

Generation records the pins: every route's ``generate`` runs under a recorder
(``routes.Route.__init_subclass__``, and the pipeline records around the call
too), preludes are pasted through :func:`inline_prelude`, and a proof file read
with ``proof_source`` and pasted with a standard transform is recognised. The
recorder is a COMPLETENESS aid, not part of soundness: a prelude it misses has
no pin, so it is not in the reference environment, so a statement that names one
of its declarations does not elaborate there and is refused (fail closed).
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

__all__ = [
    "PreludePin", "PreludePinError", "TRANSFORMS", "PROOFS_DIR", "EXT_DIR",
    "inline_prelude", "note_read", "recording", "pin_source", "prelude_violation",
    "read_repository_source", "proof_path", "ext_path", "psideriv_block",
    "projection_block", "contrast_block", "ext_section_block", "reference_source",
    "binding_heads", "generated_names", "statement_names_a_prelude",
    "pinned_generated", "GENERATED_HELPER", "GENERATED_LEMMAS",
]

#: Repository-relative roots. A pin names its file by one of these.
PROOFS_DIR = "lean/proofs/"
EXT_DIR = "lean/statlean_ext/"

#: The reason prefixes the runner reports, so a reader (and a test) can tell a
#: prelude refusal from every other refusal.
DRIFT = "prelude drift"
REFERENCE = "prelude reference"


class PreludePinError(RuntimeError):
    """Generation could not pin a prelude it inlined; no certificate is produced."""


def _sha(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# The pin
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreludePin:
    """One inlined repository file, as the generator pasted it.

    Offsets and lengths are in BYTES of the UTF-8 certificate, so the block can
    be cut out by hand (``tail -c +$((offset+1)) cert.lean | head -c length``).
    """

    #: Repository-relative path of the file the block was made from.
    source: str
    #: Name of the transform (:data:`TRANSFORMS`) that turns the file into the block.
    transform: str
    #: SHA-256 of the repository file's bytes when the certificate was generated.
    file_sha256: str
    #: SHA-256 of the exact pasted block.
    block_sha256: str
    offset: int
    length: int
    #: SHA-256 of the commands the block is elaborated after (imports and opens,
    #: comments removed, one per line), excluding earlier pinned blocks.
    context_sha256: str
    #: Those commands themselves: the trusted side's record of what the block is
    #: elaborated after, from which the runner rebuilds the reference module.
    context: str = ""
    #: For a GENERATED helper (``transform == "generated_helper"``, ``source ==
    #: "generated"``): the exact declaration text the route's codegen emitted.
    #: A helper the statement reaches through a binding equation's right-hand
    #: side (the discounted-value route's ``occDens``) is part of what the equation means, so it joins
    #: the reference, from this trusted record rather than from the artifact.
    text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreludePin":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


# ---------------------------------------------------------------------------
# Transforms: file text -> the block a certificate carries. A CLOSED registry:
# a pin names one of these, and the runner re-derives the block with it.
# ---------------------------------------------------------------------------

#: `lean/proofs/PsiDeriv.lean`: from the first definition to the worked example;
#: the conditional-expectation section only when the certificate imports it.
PSIDERIV_DEFS_START = "/-- The affine path"
PSIDERIV_CONDEXP_START = "/-! ## The iterated mean: the tower property, proved"
PSIDERIV_END = "/-! ## A nontrivial instance"


def psideriv_block(src: str, condexp: bool) -> str:
    core = src[src.index(PSIDERIV_DEFS_START):src.index(PSIDERIV_CONDEXP_START)]
    tail = (src[src.index(PSIDERIV_CONDEXP_START):src.index(PSIDERIV_END)]
            if condexp else "")
    return (
        "/-! ## Inlined from `lean/proofs/PsiDeriv.lean`\n\n"
        "Verbatim, so this certificate is self-contained: a reader re-checking\n"
        "it needs only `lean` and the pinned StatLean, not an AutoEIF checkout. -/\n"
        "namespace AutoEIF.PsiDeriv\n\n"
        "variable {Ω : Type*} [MeasurableSpace Ω]\n\n"
        + core + tail +
        "\nend AutoEIF.PsiDeriv\n"
    )


PROJECTION_START = "/-! ## Candidates as vectors"
PROJECTION_END = "#print axioms smulC_toL2"


def projection_block(src: str) -> str:
    body = src[src.index(PROJECTION_START):src.index(PROJECTION_END)]
    return (
        "/-! ## Inlined from `lean/proofs/Projection.lean`\n\n"
        "Verbatim, so this certificate is self-contained. These are the reusable\n"
        "pieces: agreement on generators propagates to the span, and a candidate\n"
        "satisfying the normal equations that lies in the span is the EIF. No\n"
        "dimension, matrix or determinant appears in any of them. -/\n"
        "namespace AutoEIF.Projection\n\n"
        "open AsymptoticStatistics.Core\n"
        "open AsymptoticStatistics.Core.Hilbert\n"
        "open AsymptoticStatistics.Core.Pathwise\n\n"
        "variable {Ω : Type*} [MeasurableSpace Ω]\n"
        "variable {P : Measure Ω} [IsProbabilityMeasure P]\n\n"
        + body +
        "\nend AutoEIF.Projection\n"
    )


CONTRAST_START = "/-! ## Rendering a contrast as a difference of arms"
CONTRAST_END = "#print axioms isEfficientInfluenceFunction_sub"


def contrast_block(src: str) -> str:
    body = src[src.index(CONTRAST_START):src.index(CONTRAST_END)]
    return (
        "/-! ## Inlined from `lean/proofs/Contrast.lean`\n\n"
        "The contrast lemma and the difference-of-candidates constructor, so\n"
        "this certificate is self-contained. -/\n"
        "namespace AutoEIF.Contrast\n\n"
        "open AsymptoticStatistics.Core\n"
        "open AsymptoticStatistics.Core.Hilbert\n"
        "open AsymptoticStatistics.Core.Pathwise\n\n"
        "variable {Ω : Type*} [MeasurableSpace Ω]\n"
        "variable {P : Measure Ω} [IsProbabilityMeasure P]\n"
        "variable {T : Submodule ℝ ↥(L2ZeroMean P)}\n\n"
        + body +
        "\nend AutoEIF.Contrast\n"
    )


AFFINE_CHAIN_BEGIN = "-- BEGIN AFFINE PATH CHAIN LIBRARY"
AFFINE_CHAIN_END = "-- END AFFINE PATH CHAIN LIBRARY"


def affine_chain_block(src: str, path: str = "") -> str:
    """`lean/proofs/AffinePathChain.lean`: the lines strictly between its BEGIN and END library marker lines
    (the header, the prelude copy and the closing lines of the file are not part of the block)."""
    lines = src.split("\n")
    try:
        first = next(i for i, ln in enumerate(lines) if ln.strip() == AFFINE_CHAIN_BEGIN)
        last = next(i for i, ln in enumerate(lines) if ln.strip() == AFFINE_CHAIN_END)
    except StopIteration:
        raise PreludePinError(f"{path or 'the file'} has no `{AFFINE_CHAIN_BEGIN}` / `{AFFINE_CHAIN_END}` marker lines") from None
    if last <= first:
        raise PreludePinError(f"{path or 'the file'}: the library END marker precedes its BEGIN marker")
    return "\n".join(lines[first + 1:last]).strip("\n") + "\n"


def _strip_lines(src: str, *prefixes: str) -> str:
    return "\n".join(ln for ln in src.split("\n") if not ln.startswith(prefixes))


def ext_section_block(src: str, path: str) -> str:
    """One StatLean-complement module as `statlean_ext.inline_plan` inlines it."""
    from .statlean_ext import BEGIN, END, _strip_imports

    rel = path[len(EXT_DIR):] if path.startswith(EXT_DIR) else path
    body = _strip_imports(src)
    if not body.endswith("\n"):
        body += "\n"
    return f"{BEGIN}{rel}\nsection\n{body}end\n{END}{rel}\n"


#: name -> (file text, repository path) -> block.
TRANSFORMS: Dict[str, Callable[[str, str], str]] = {
    "strip_imports_and_axiom_prints":
        lambda s, p: _strip_lines(s, "import ", "#print axioms"),
    "strip_imports": lambda s, p: _strip_lines(s, "import "),
    "psideriv": lambda s, p: psideriv_block(s, condexp=False),
    "psideriv_condexp": lambda s, p: psideriv_block(s, condexp=True),
    "projection": lambda s, p: projection_block(s),
    "contrast": lambda s, p: contrast_block(s),
    "statlean_ext_section": ext_section_block,
    "affine_path_chain_library": affine_chain_block,
}

#: Transforms tried, in order, for a proof file a route read through
#: `proof_source` and pasted without naming a transform.
_DEFAULT_PROOF_TRANSFORMS = ("strip_imports_and_axiom_prints", "strip_imports")

# ---------------------------------------------------------------------------
# Reading repository files
# ---------------------------------------------------------------------------

_SUSPEND: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "autoeif_prelude_suspend", default=False)


@contextlib.contextmanager
def _suspended() -> Iterator[None]:
    tok = _SUSPEND.set(True)
    try:
        yield
    finally:
        _SUSPEND.reset(tok)


def proof_path(name: str) -> str:
    return name if name.startswith(PROOFS_DIR) else PROOFS_DIR + name


def ext_path(module: str) -> str:
    from .statlean_ext import module_relpath

    return EXT_DIR + module_relpath(module)


def read_repository_source(path: str) -> str:
    """The current text of a pinned file, through the same loaders generation used
    (installed package resource first, then the checkout)."""
    with _suspended():
        if path.startswith(PROOFS_DIR):
            from .functional_codegen import proof_source

            return proof_source(path[len(PROOFS_DIR):])
        if path.startswith(EXT_DIR) and path.endswith(".lean"):
            from .statlean_ext import ext_source

            module = path[len(EXT_DIR):-len(".lean")].replace("/", ".")
            text = ext_source(module)
            if text is None:
                raise FileNotFoundError(f"{path} is not a module of lean/statlean_ext")
            return text
    raise FileNotFoundError(f"{path} is not under {PROOFS_DIR} or {EXT_DIR}")


# ---------------------------------------------------------------------------
# Recording, during generation
# ---------------------------------------------------------------------------

@dataclass
class _Ref:
    source: str
    transform: str
    file_sha256: str
    block: str


@dataclass
class _Recorder:
    explicit: List[_Ref] = field(default_factory=list)
    reads: Dict[str, str] = field(default_factory=dict)


_RECORDER: contextvars.ContextVar[Optional[_Recorder]] = contextvars.ContextVar(
    "autoeif_prelude_recorder", default=None)


@contextlib.contextmanager
def recording() -> Iterator[_Recorder]:
    """Record every prelude inlined (and every proof file read) inside the block.

    Nested recorders hand what they saw to the enclosing one on exit, so a route
    whose ``generate`` calls another route's still pins everything it carries.
    """
    parent = _RECORDER.get()
    rec = _Recorder()
    tok = _RECORDER.set(rec)
    try:
        yield rec
    finally:
        _RECORDER.reset(tok)
        if parent is not None:
            parent.explicit.extend(rec.explicit)
            for k, v in rec.reads.items():
                parent.reads.setdefault(k, v)


def note_read(path: str, text: str) -> None:
    """Called by the proof-file loaders: remember what generation read."""
    rec = _RECORDER.get()
    if rec is not None and not _SUSPEND.get():
        rec.reads.setdefault(path, text)


def inline_prelude(path: str, transform: str) -> str:
    """The block a certificate carries for ``path`` (a ``lean/proofs`` file name or
    a repository path), recorded for pinning. The ONE way routes paste a prelude."""
    if transform not in TRANSFORMS:
        raise PreludePinError(f"unknown prelude transform {transform!r}")
    path = path if path.startswith((PROOFS_DIR, EXT_DIR)) else proof_path(path)
    text = read_repository_source(path)
    block = TRANSFORMS[transform](text, path)
    rec = _RECORDER.get()
    if rec is not None:
        rec.explicit.append(_Ref(path, transform, _sha(text), block))
    return block


GENERATED = "generated"
GENERATED_HELPER = "generated_helper"


def pinned_generated(text: str) -> str:
    """``text`` -- one or more helper declarations the route's codegen emits in the
    theorem's namespace -- recorded for the reference. Use it for every generated
    definition that a binding equation's right-hand side names."""
    rec = _RECORDER.get()
    if rec is not None:
        rec.explicit.append(_Ref(GENERATED, GENERATED_HELPER, _sha(text), text))
    return text


def _looks_inlined(text: str, source: str) -> bool:
    """Whether a proof file read during generation was visibly pasted into the
    certificate (by a transform this module does not know)."""
    lines = {ln.strip() for ln in source.split("\n")}
    subst = [ln.strip() for ln in text.split("\n")
             if len(ln.strip()) >= 25 and not ln.startswith(("import ", "#print", "--"))]
    if len(subst) < 10:
        return False
    hit = sum(1 for ln in subst if ln in lines)
    return hit >= 10 and hit * 2 >= len(subst)


def pin_source(source: str, rec: _Recorder, *,
               imports_and_opens_only: bool = False) -> Tuple[PreludePin, ...]:
    """The pins for a generated certificate, from what its generation recorded.

    Raises :class:`PreludePinError` when a recorded block is not in the source
    exactly once, when two blocks overlap, or when a proof file was visibly
    pasted by an unregistered transform: a certificate whose preludes cannot be
    pinned is not produced.
    """
    data = source.encode("utf-8")
    refs: List[_Ref] = []
    seen: Set[Tuple[str, str]] = set()
    for r in rec.explicit:
        key = (r.source, r.transform if r.source != GENERATED else r.file_sha256)
        if key not in seen:
            seen.add(key)
            refs.append(r)
    covered = {r.source for r in refs if r.source != GENERATED}
    for path, text in rec.reads.items():
        if path in covered:
            continue
        tries = (("statlean_ext_section",) if path.startswith(EXT_DIR)
                 else _DEFAULT_PROOF_TRANSFORMS)
        for t in tries:
            block = TRANSFORMS[t](text, path)
            if block.strip() and data.count(block.encode("utf-8")) == 1:
                refs.append(_Ref(path, t, _sha(text), block))
                break
        else:
            if path.startswith(PROOFS_DIR) and _looks_inlined(text, source):
                raise PreludePinError(
                    f"{path} is pasted into the certificate by a transform the "
                    f"prelude pinning does not know; paste it through "
                    f"prelude_pin.inline_prelude with a registered transform")
    located = []
    for r in refs:
        b = r.block.encode("utf-8")
        n = data.count(b)
        if n != 1:
            raise PreludePinError(
                f"the block inlined from {r.source} ({r.transform}) occurs {n} times "
                f"in the certificate; a pinned prelude must occur exactly once")
        located.append((data.index(b), r, b))
    located.sort(key=lambda x: x[0])
    for (o1, r1, b1), (o2, r2, _) in zip(located, located[1:]):
        if o1 + len(b1) > o2:
            raise PreludePinError(f"the inlined blocks of {r1.source} and {r2.source} "
                                  f"overlap")
    spans = [(o, o + len(b)) for o, _, b in located]
    pins = []
    for i, (o, r, b) in enumerate(located):
        ctx = _context(data, o, spans[:i], imports_and_opens_only)
        pins.append(PreludePin(
            source=r.source, transform=r.transform, file_sha256=r.file_sha256,
            block_sha256=_sha(b), offset=o, length=len(b),
            context_sha256=_sha(ctx), context=ctx,
            text=r.block if r.source == GENERATED else ""))
    return tuple(pins)


# ---------------------------------------------------------------------------
# Helpers: comment blanking (for the recorded context), binding heads
# ---------------------------------------------------------------------------

def _blank(text: str) -> str:
    """``text`` with comments and string-literal contents replaced by spaces,
    newlines kept. Used ONLY to normalise the commands a block is elaborated
    after (the recorded context) and to find a route's binding heads in its
    own, trusted, text -- never to decide anything about an artifact."""
    out = list(text)
    i, n, depth = 0, len(text), 0
    while i < n:
        if depth:
            if text.startswith("/-", i):
                depth += 1
                out[i] = out[i + 1] = " "
                i += 2
            elif text.startswith("-/", i):
                depth -= 1
                out[i] = out[i + 1] = " "
                i += 2
            else:
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if text.startswith("/-", i):
            depth = 1
            out[i] = out[i + 1] = " "
            i += 2
        elif text.startswith("--", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif text[i] == '"':
            i += 1
            while i < n and text[i] not in '"\n':
                if text[i] == "\\" and i + 1 < n and text[i + 1] != "\n":
                    out[i] = out[i + 1] = " "
                    i += 2
                    continue
                out[i] = " "
                i += 1
            i += 1
        else:
            i += 1
    return "".join(out)


def _context(data: bytes, offset: int, earlier: Sequence[Tuple[int, int]],
             imports_and_opens_only: bool = False) -> str:
    """The commands before ``offset``, outside earlier blocks: comments removed,
    one stripped non-blank line each.

    ``imports_and_opens_only`` keeps only the ``import`` lines and the top-level
    ``open`` lines (not those inside a ``namespace``/``section``, and not
    ``open ... in``). It is for a certificate in which a pinned block FOLLOWS
    generated declarations (the target-derivative proof task puts the default
    certificate first): the reference module is rebuilt from the pins alone, and
    stripped-of-indentation generated declarations are neither needed by a
    self-contained prelude block nor compilable as context. Dropping them can
    only make the reference environment poorer: a block that elaborated
    differently because of them is then a DIFFERENT declaration in the two
    environments and the audit refuses it. The default (False) is
    what every ordinary route uses."""
    pieces = []
    pos = 0
    for s, e in earlier:
        pieces.append(data[pos:s])
        pos = e
    pieces.append(data[pos:offset])
    text = _blank(b"".join(pieces).decode("utf-8", errors="replace"))
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not imports_and_opens_only:
        return "\n".join(lines)
    kept, depth = [], 0
    for ln in lines:
        head = ln.split(None, 1)[0]
        if head in ("namespace", "section"):
            depth += 1
        elif head == "end":
            depth = max(0, depth - 1)
        elif head == "import":
            kept.append(ln)
        elif head == "open" and depth == 0 and not re.search(r"\bin\s*$", ln):
            kept.append(ln)
    return "\n".join(kept)


_ID_ATOM = r"(?:[^\W\d]|_)[\w'!?₀-₉ₐ-ₜᵢ-ᵪⱼ]*"
_IDENT = re.compile(rf"{_ID_ATOM}(?:\.{_ID_ATOM})*")
_OPENERS = {"(": ")", "[": "]", "{": "}", "⟨": "⟩", "⦃": "⦄"}


def _top_level_split(text: str, sep: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in _OPENERS:
            depth += 1
        elif ch in _OPENERS.values():
            depth -= 1
        if depth == 0 and text.startswith(sep, i):
            out.append("".join(cur))
            cur = []
            i += len(sep)
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def _heads_of(x: str) -> List[str]:
    x = x.strip().lstrip("@").strip()
    if x.startswith("("):
        depth, close = 0, len(x) - 1
        for k, ch in enumerate(x):
            if ch in _OPENERS:
                depth += 1
            elif ch in _OPENERS.values():
                depth -= 1
            if depth == 0:
                close = k
                break
        inner = x[1:close]
        parts = _top_level_split(inner, ",")
        if len(parts) > 1:
            return [h for part in parts for h in _heads_of(part)]
        return _heads_of(inner)
    m = _IDENT.match(x)
    return [m.group(0)] if m else []


def binding_heads(bindings: Sequence[str]) -> List[str]:
    """The generated names a route's binding equations pin, read from the
    route's OWN (trusted) equation text: the head identifier of each left-hand
    side, of each component of a tuple left-hand side, and of the argument of a
    projection (``(candidate ...).raw``). The runner allows the declared
    statement to name exactly these generated declarations, in the theorem's
    namespace; anything else the certificate declares must be the repository's.
    """
    heads: List[str] = []
    for b in bindings:
        if not b:
            continue
        t = _blank(b).strip()
        while t.startswith("∀"):
            parts = _top_level_split(t[1:], ",")
            if len(parts) < 2:
                break
            t = ",".join(parts[1:]).strip()
        lhs = _top_level_split(t, " = ")[0]
        for h in _heads_of(lhs):
            if h not in heads:
                heads.append(h)
    return heads


#: Generated LEMMAS a route's declared statement or binding equations may name,
#: beyond the binding heads: the representer's square-integrability, which the
#: derivative is built from (``deriv P … (hRepr_memLp …)``). A lemma joins the
#: reference environment as an axiom with the certificate's statement, which must
#: itself be a statement over that environment; its proof is irrelevant. Named
#: here, explicitly, because an allowance read from text would let a certificate
#: capture a library name.
GENERATED_LEMMAS = ("hRepr_memLp",)


def generated_names(theorem: str, bindings: Sequence[str],
                    statement_names: Sequence[str] = ()) -> List[str]:
    """Full names of the generated declarations the declared statement may name:
    the heads of the binding equations, :data:`GENERATED_LEMMAS`, and the
    caller's ``statement_names``. All in the theorem's namespace."""
    ns = theorem.rsplit(".", 1)[0] if "." in theorem else ""
    out = []
    for h in list(binding_heads(bindings)) + list(GENERATED_LEMMAS) + list(statement_names):
        # A caller-supplied name may be given fully qualified (``_root_.A.B.c``) when it
        # lives outside the theorem's namespace (the target-derivative proof task states
        # its headline in ``AutoEIF.Final`` over names of ``AutoEIF.Generated``).
        if h.startswith("_root_."):
            full = h[len("_root_."):]
        else:
            full = f"{ns}.{h}" if ns else h
        if full not in out:
            out.append(full)
    return out


def _namespaces_in(text: str) -> List[str]:
    return [m.group(1) for m in re.finditer(r"^namespace\s+(\S+)", _blank(text), re.M)]


def statement_names_a_prelude(pins: Sequence[Any], *texts: str) -> bool:
    """Whether the statement plausibly names a declaration of a pinned block.

    A COST heuristic only: it decides whether the reference preludes are
    compiled for this check. A wrong "no" cannot make a check pass -- without the
    reference, every prelude declaration the statement reaches is refused."""
    joined = "\n".join(t or "" for t in texts)
    for p in pins:
        pin = p if isinstance(p, PreludePin) else PreludePin.from_dict(p)
        if pin.transform == GENERATED_HELPER:
            return True
        try:
            block = TRANSFORMS[pin.transform](read_repository_source(pin.source), pin.source)
        except (FileNotFoundError, KeyError, ValueError):
            return True
        for ns in _namespaces_in(block):
            if ns.split(".")[-1] in joined:
                return True
    return False


# ---------------------------------------------------------------------------
# The trusted reference: the pinned preludes, rebuilt from the repository
# ---------------------------------------------------------------------------

def reference_source(pins: Sequence[Any]) -> str:
    """The Lean source of the REFERENCE module: the pinned blocks, in certificate
    order, each preceded by exactly the commands the generator recorded before
    it. A repository block is derived from the repository file as it is now; a
    generated helper is the text the route's codegen recorded at generation.
    Nothing in it comes from the certificate.

    Raises :class:`PreludePinError` on drift (the file changed since the pin
    was made) or an inconsistent pin."""
    out: List[str] = []
    prev = ""
    allpins = sorted((p if isinstance(p, PreludePin) else PreludePin.from_dict(p)
                      for p in pins), key=lambda p: p.offset)
    for p in allpins:
        if p.transform == GENERATED_HELPER:
            if p.source != GENERATED or _sha(p.text) != p.block_sha256:
                raise PreludePinError(f"{DRIFT}: a generated-helper pin does not "
                                      f"describe its own text")
            block = p.text
        else:
            block = _repository_block(p)
        if _sha(p.context) != p.context_sha256 or not p.context.startswith(prev):
            raise PreludePinError(f"{DRIFT}: the recorded commands before {p.source} "
                                  f"are inconsistent")
        delta = p.context[len(prev):].strip("\n")
        if delta:
            out.append(delta + "\n")
        out.append(block if block.endswith("\n") else block + "\n")
        prev = p.context
    return "".join(out)


def _repository_block(p: PreludePin) -> str:
    """The block pin ``p`` names, made from the repository file as it is now."""
    text = read_repository_source(p.source)
    if _sha(text) != p.file_sha256:
        raise PreludePinError(
            f"{DRIFT}: {p.source} has changed since this certificate was generated "
            f"(pinned sha256 {p.file_sha256}, repository now {_sha(text)})")
    t = TRANSFORMS.get(p.transform)
    if t is None:
        raise PreludePinError(f"{DRIFT}: unknown prelude transform {p.transform!r}")
    block = t(text, p.source)
    if _sha(block) != p.block_sha256:
        raise PreludePinError(f"{DRIFT}: the pin for {p.source} does not describe "
                              f"the block its transform makes from the repository file")
    return block


# ---------------------------------------------------------------------------
# The cheap early check, on the text (drift detection; never the decision)
# ---------------------------------------------------------------------------

def prelude_violation(source: str, pins: Sequence[Any] = ()) -> Optional[str]:
    """A cheap EARLY rejection before anything is compiled: each pin is checked
    against the repository file and against the certificate's bytes.

    This detects drift -- a stored certificate whose inlined copy, or whose
    repository file, has changed -- and is not a defence against forgery: text
    checks read Lean source with a lexer that is not Lean's (a block can be
    commented out and a modified copy follow it). The
    decision is the reference check in the audit driver (`refCheck`), which
    compares elaborated declarations against the repository preludes compiled
    by the trusted side.
    """
    data = source.encode("utf-8")
    pinned = sorted((p if isinstance(p, PreludePin) else PreludePin.from_dict(p)
                     for p in pins), key=lambda p: p.offset)
    end = 0
    for pin in pinned:
        if pin.transform == GENERATED_HELPER:
            gb = pin.text.encode("utf-8")
            if (_sha(gb) != pin.block_sha256 or pin.offset < end
                    or data[pin.offset:pin.offset + pin.length] != gb):
                return (f"{DRIFT}: the artifact does not contain the pinned generated "
                        f"helper at byte {pin.offset}")
            end = pin.offset + pin.length
            continue
        try:
            text = read_repository_source(pin.source)
        except FileNotFoundError as missing:
            return (f"{DRIFT}: the pinned prelude {pin.source} is not available in "
                    f"this installation ({missing})")
        now = _sha(text)
        if now != pin.file_sha256:
            return (f"{DRIFT}: {pin.source} has changed since this certificate was "
                    f"generated (pinned sha256 {pin.file_sha256}, repository now "
                    f"{now}); the inlined copy is no longer the repository's prelude")
        t = TRANSFORMS.get(pin.transform)
        if t is None:
            return f"{DRIFT}: unknown prelude transform {pin.transform!r} for {pin.source}"
        block = t(text, pin.source).encode("utf-8")
        if _sha(block) != pin.block_sha256 or len(block) != pin.length:
            return (f"{DRIFT}: the pin for {pin.source} does not describe the block its "
                    f"transform {pin.transform!r} makes from the repository file")
        if pin.offset < end or data[pin.offset:pin.offset + pin.length] != block:
            return (f"{DRIFT}: the artifact does not contain the pinned text of "
                    f"{pin.source} at byte {pin.offset}; an inlined prelude was "
                    f"edited, moved or replaced")
        end = pin.offset + pin.length
    return None
