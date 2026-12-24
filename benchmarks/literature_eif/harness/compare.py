"""Comparing an AutoEIF formula with a published one.

The rule that drives every design choice here: *do not
judge equality by string equality, and do not call a mismatch of notation a
mathematical failure.* Equally, *do not call agreement on a handful of numbers
a proof.* So the comparison is layered, each layer establishes strictly less
than the one above it, and the result records the **strongest layer that
actually succeeded** — never the one that would have been nicest.

Layer 1 — notation normalisation
    Both sides are rewritten into one canonical alphabet declared per case.
    Renaming is explicit and auditable: an atom with no declared meaning is
    *reported*, never guessed at. A benchmark that silently renamed nuisances
    would pass by construction.

Layer 2 — centering
    A published *uncentred* influence curve differs from a centred EIF by
    exactly Ψ. Handled by adding Ψ to whichever side needs it, driven by the
    manifest's ``reference_eif.centered`` flag rather than by trying both and
    keeping whichever matched.

Layer 3 — symbolic equivalence
    Prove ``φ_auto − φ_ref = 0``. First with algebra alone (level A). Then,
    if that fails, under a declared list of *generic* statistical identities
    (level B) — the tower property, a residual having zero conditional mean, a
    Bellman equation — each of which carries the assumption it needs, and each
    of which is stated for a general expression rather than for one benchmark.
    A rewrite that only fires on one case is a hard-coded answer wearing a
    rule's clothes, and ``assert_generic`` exists to keep them out.

Layer 3d — declared discrete support (``support_case_split``)
    Runs only when the case declares ``discrete_support`` and the layers above
    failed. For each assignment of the observation's starred discrete
    coordinates to their declared finite support, the difference must cancel
    exactly; equality is therefore established ON the declared support, and
    that support is recorded as an assumption. Two further definitional
    substitutions are available, both case-declared data: ``definitions``
    (a reference symbol written in AutoEIF's printed atom alphabet) and pmf
    normalisation over the declared joint level set. A definition may use the
    observation only through a declared coordinate's selector and must be
    smaller than AutoEIF's output (:func:`_check_definition_alphabet`). Level
    B whenever the closure rests on an assumption (non-empty
    ``assumptions_used``: a split coordinate's declared support, a definition,
    a normalisation) -- ``status.py`` defines level A as notation alignment
    only; level A only for a closure with no assumption at all. The runner
    promotes a result from this stage only together with a numerical PASS.

Budget -- a soft deadline and a size guard
    ``compare_symbolic(..., deadline=)`` takes a soft deadline in
    ``time.monotonic()`` seconds. It is checked between layers, between the
    normalisers of one algebra check, between identity applications and
    between support cases -- never inside a SymPy call, which only the
    caller's hard stop can interrupt. Once it has passed the comparison stops
    and returns what it has: ``INCORRECT`` at level E, with
    :data:`SYMBOLIC_BUDGET_EXHAUSTED` and the stage it stopped at in
    ``detail`` and in ``ComparisonResult.budget``. A step that did not run can
    only fail to ADD evidence of a zero, so the deadline never promotes
    anything; the runner scores such a row on the numerical layer (level D
    when the numbers agree). Because a soft deadline cannot interrupt one SymPy
    call, under a deadline a difference above :data:`WHOLE_DIFFERENCE_OPS_LIMIT`
    skips the whole-difference layers 3a-3c and goes straight to the split
    decision (:data:`WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT`, same result shape
    when undecided). Independently of any deadline, a support split whose
    estimated work (cases x operations of the difference) exceeds
    :data:`SPLIT_WORK_LIMIT` is not attempted (:data:`SPLIT_SKIPPED_WORK_LIMIT`,
    same result shape), as a support above :data:`MAX_SUPPORT_CASES` is not.
    ``deadline=None`` is the unbounded behaviour.

Levels C (proved change of representation), D (numerical only) and E
(unresolved) are assigned by the runner from the outcome of this module plus
the numerical layer.
"""
from __future__ import annotations

import collections.abc as cabc
import itertools
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import sympy as sp

from autoeif.expand_dag import cancel_default_dag, expand_default_dag
from autoeif.rational_dag import RationalDAGLimits

from .status import ComparisonStatus, EquivalenceLevel

try:  # the engine's definitional unfold (optional)
    from autoeif.identities.expectation_recognition import (
        unfold_iterated_expectations as _UNFOLD_ITERATED,
    )
except Exception:  # pragma: no cover
    _UNFOLD_ITERATED = None

__all__ = [
    "Identity",
    "IdentityFactory",
    "declared_conditional_means",
    "GENERIC_IDENTITIES",
    "ComparisonResult",
    "atoms_of",
    "unmapped_atoms",
    "apply_notation_map",
    "align_centering",
    "compare_symbolic",
    "SUPPORT_CASE_SPLIT",
    "MAX_SUPPORT_CASES",
    "SPLIT_WORK_LIMIT",
    "SPLIT_SKIPPED_WORK_LIMIT",
    "SYMBOLIC_BUDGET_EXHAUSTED",
    "WHOLE_DIFFERENCE_OPS_LIMIT",
    "WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT",
    "DEFINITION_IS_WHOLE_OUTPUT",
    "DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR",
    "SupportDeclarationError",
    "SupportSplitOutcome",
    "normalise_discrete_support",
    "parse_printed_form",
    "parse_definitions",
    "reference_in_printed_alphabet",
    "support_case_split",
]


# --------------------------------------------------------------- identities


@dataclass(frozen=True)
class Identity:
    """A generic statistical rewrite, with the assumption that licenses it.

    ``apply`` takes and returns a SymPy expression. It must be written against a
    *shape* (an expectation of a residual, a nested expectation, a Bellman
    backup), never against a particular benchmark's symbols — see
    :func:`assert_generic`.
    """

    name: str
    statement: str            # human-readable, goes verbatim into the report
    apply: Callable[[sp.Expr], sp.Expr]
    assumptions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentityFactory:
    """A case-declared generic identity that needs the derivation's CONTEXT.

    Some generic rewrites are only meaningful relative to the problem's own
    declarations -- which density head is which marginal, which registered
    nuisance is which conditional mean. ``build(context)`` receives
    ``{"density_bindings", "nuisances", "estimand"}`` from the case's own DSL
    derivation and returns an ordinary :class:`Identity`, which the runner then
    passes through :func:`assert_generic` like any other.
    """

    name: str
    build: Callable[[Mapping[str, object]], "Identity"]


def declared_conditional_means(binary: Sequence[str] = (),
                               psi: Optional[sp.Symbol] = None,
                               definitions: Sequence = (),
                               target: Optional[sp.Expr] = None) -> IdentityFactory:
    """Close atoms by the problem's OWN conditional-mean and pmf definitions.

    :func:`autoeif.conditional_closure.close_conditional_means`: each rule is an
    equality of random variables (definitional, or almost sure for the declared
    ``binary`` coordinates), never an equality in expectation; atoms it cannot
    name are left in place, so a partial closure cannot pass.

    The definitions are the bundle's registered nuisances, plus any
    ``definitions`` (:class:`autoeif.conditional_closure.NuisanceDefinition`)
    a case states as DATA -- the source's named objects (a regression, an
    exposure mechanism), never pieces of a derivation's output. ``target`` is
    the estimand's integrand ``T`` with ``ψ = E[T]`` when the estimand is not
    itself written as ``E[T]`` (the source's identification formula).
    """
    def build(context: Mapping[str, object]) -> "Identity":
        from autoeif.conditional_closure import RULES, close_conditional_means

        estimand = context.get("estimand")
        outer = getattr(estimand, "expr", None)
        tgt = target
        if tgt is None:
            tgt = (getattr(outer, "target", None)
                   if not getattr(outer, "given", ()) else None)
        nuisances = tuple(context.get("nuisances") or ())
        bindings = dict(context.get("density_bindings") or {})

        def apply(expr: sp.Expr) -> sp.Expr:
            return close_conditional_means(expr, nuisances=nuisances,
                                           definitions=tuple(definitions), bindings=bindings,
                                           binary=binary, target=tgt, psi=psi).expr

        return Identity(
            name="declared_conditional_means",
            statement=(r"E[V \mid C] = N(C)\text{ for a registered } N := E[V \mid C];\;"
                       r"f_{C,A}(c,a) = \pi(c)^a(1-\pi(c))^{1-a} f_C(c)\text{ for binary }A;\;"
                       r"\text{tower};\;\text{Bayes};\;\text{linearity}"),
            apply=apply,
            assumptions=tuple(RULES.values()) + tuple(
                f"{b} takes values in {{0, 1}}" for b in binary),
        )

    return IdentityFactory("declared_conditional_means", build)


def assert_generic(identity: Identity, forbidden: Iterable[str]) -> None:
    """Refuse an identity whose code mentions a case-specific name.

    A crude check, deliberately: it inspects the closure's own source for the
    benchmark ids and short names in the corpus. It cannot catch every possible
    smuggled constant, but it catches the tempting one — a rule that fires only
    when it sees the symbol from the case it was written for.
    """
    import inspect

    try:
        src = inspect.getsource(identity.apply)
    except (OSError, TypeError):
        return
    hits = sorted({name for name in forbidden if name and name in src})
    if hits:
        raise ValueError(
            f"identity {identity.name!r} references case-specific names {hits}; "
            f"identities must be generic rewrites, not per-benchmark answers"
        )


def _tower(expr: sp.Expr) -> sp.Expr:
    """E[ E[X | A, B] | A ] → E[X | A]  — the tower property.

    Fires on the generic shape "a conditional-expectation atom whose argument
    is itself a conditional-expectation atom on a finer conditioning set".
    """
    E = sp.Function("E")

    def walk(e):
        if isinstance(e, sp.Function) and e.func == E and len(e.args) >= 2:
            inner = e.args[0]
            if isinstance(inner, sp.Function) and inner.func == E and len(inner.args) >= 2:
                outer_given = set(e.args[1:])
                inner_given = set(inner.args[1:])
                if outer_given <= inner_given:
                    return walk(sp.Function("E")(inner.args[0], *e.args[1:]))
        if e.args:
            return e.func(*[walk(a) for a in e.args])
        return e

    return walk(expr)


def _residual_mean_zero(expr: sp.Expr) -> sp.Expr:
    """E[ X − E[X | A] | A ] → 0  — a residual has zero conditional mean."""
    E = sp.Function("E")

    def walk(e):
        if isinstance(e, sp.Function) and e.func == E and len(e.args) >= 2:
            arg = sp.expand(e.args[0])
            given = e.args[1:]
            centred = sp.expand(arg - sp.Function("E")(arg, *given))
            if sp.simplify(centred) == 0:
                return sp.Integer(0)
        if e.args:
            return e.func(*[walk(a) for a in e.args])
        return e

    return walk(expr)


def _linearity(expr: sp.Expr) -> sp.Expr:
    """E[aX + bY | A] → aE[X|A] + bE[Y|A] for constants a, b."""
    E = sp.Function("E")

    def walk(e):
        if e.args:
            e = e.func(*[walk(a) for a in e.args])
        if isinstance(e, sp.Function) and e.func == E and len(e.args) >= 1:
            arg = sp.expand(e.args[0])
            given = e.args[1:]
            if arg.is_Add:
                return sp.Add(*[sp.Function("E")(t, *given) for t in arg.args])
        return e

    return walk(expr)


GENERIC_IDENTITIES: Tuple[Identity, ...] = (
    Identity(
        name="tower",
        statement=r"E\!\left[E[X \mid A, B] \mid A\right] = E[X \mid A]",
        apply=_tower,
        assumptions=("integrability of X",),
    ),
    Identity(
        name="residual_mean_zero",
        statement=r"E\!\left[X - E[X \mid A] \mid A\right] = 0",
        apply=_residual_mean_zero,
        assumptions=("integrability of X",),
    ),
    Identity(
        name="conditional_linearity",
        statement=r"E[aX + bY \mid A] = aE[X \mid A] + bE[Y \mid A]",
        apply=_linearity,
        assumptions=("integrability of X and Y",),
    ),
)


# ------------------------------------------------------------------- atoms


#: Node types that are *statistical atoms*: the traversal stops at them rather
#: than descending. ``Expectation(Y)`` is one indivisible quantity — E_P[Y] —
#: and the ``Y`` inside it is bound by the expectation, not a free observation.
#: Descending would report that bound ``Y`` as an unmapped atom and, worse,
#: would let a rename of the observation leak inside an expectation.
_ATOMIC = (sp.Function, sp.Integral, sp.Sum, sp.Derivative, sp.Subs)


def atoms_of(expr: sp.Expr) -> Set[sp.Basic]:
    """The *maximal* statistical atoms of ``expr``.

    Free symbols that stand alone, plus every function application, integral,
    sum, derivative or ``Subs`` node — recorded whole, without descending into
    it. These are exactly the pieces an unrefolded AutoEIF output is made of,
    and exactly the pieces a comparison has to be able to interpret.
    """
    out: Set[sp.Basic] = set()

    def walk(node: sp.Basic) -> None:
        if isinstance(node, _ATOMIC):
            out.add(node)
            return
        if isinstance(node, sp.Symbol):
            out.add(node)
            return
        for arg in node.args:
            walk(arg)

    walk(expr)
    return out


def unmapped_atoms(expr: sp.Expr, alphabet: Iterable[sp.Basic]) -> List[str]:
    """Atoms of ``expr`` outside the declared canonical alphabet.

    Reported rather than tolerated: an atom nobody gave a meaning to is the
    difference between "these formulas agree" and "these formulas agree on the
    part I understood". Compared by printed form, because two SymPy symbols
    with the same name but different assumptions are the same statistical
    object and would otherwise be reported as a spurious mismatch.
    """
    allowed = {str(a) for a in alphabet}
    return sorted({str(a) for a in atoms_of(expr)} - allowed)


def apply_notation_map(expr: sp.Expr, mapping: Mapping[str, sp.Expr]) -> sp.Expr:
    """Layer 1. Rename AutoEIF's atoms into the case's canonical alphabet.

    The map is keyed by the **printed form** of the atom, e.g.
    ``"Expectation(Y)" -> E_Y`` or ``"pi(Z_star)" -> pi_Z``. Two reasons:

    * it is auditable — a reader sees the exact string being identified, and
      can disagree with it — which is what "never silently rename a nuisance"
      requires in practice;
    * it is robust to SymPy assumption metadata. AutoEIF's ``Y_star`` may carry
      assumptions (``real=True``, say) that a reconstructed ``Symbol('Y_star')``
      does not, and the two then compare unequal, so a key built by rebuilding
      the object would silently fail to fire and every case would look like a
      mismatch.
    """
    if not mapping:
        return expr
    pairs = [(atom, mapping[str(atom)]) for atom in atoms_of(expr)
             if str(atom) in mapping]
    if not pairs:
        return expr
    # OUTERMOST FIRST, and sequentially. Atoms can nest: the variance estimand
    # returns
    #     Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)
    # whose printed form CONTAINS ``Expectation(Y)``. Replacing the inner atom
    # first rewrites the outer one's arguments, its printed form stops matching
    # the key the case declared, and a correct formula would be reported as
    # an unmapped atom and a mismatch.
    #
    # Sorting by printed length puts the containing atom first; substituting it
    # for a plain symbol removes the nested occurrences along with it, and any
    # remaining top-level occurrences of the inner atom are still replaced by
    # the later pairs.
    pairs.sort(key=lambda kv: -len(str(kv[0])))
    for old_atom, new_atom in pairs:
        expr = expr.subs(old_atom, new_atom)
    return expr


def align_centering(
    auto: sp.Expr,
    reference: sp.Expr,
    reference_centered: bool,
    psi: sp.Symbol,
    auto_centered: bool = True,
) -> Tuple[sp.Expr, sp.Expr, str]:
    """Layer 2. Put both formulas on the centred (mean-zero) convention.

    Driven by the manifest, not by search: trying ``±Ψ`` until something matches
    would turn a real discrepancy of exactly Ψ into a pass.
    """
    note = "both already centred"
    if not reference_centered:
        reference = reference - psi
        note = "reference was uncentred; subtracted Ψ"
    if not auto_centered:
        auto = auto - psi
        note += "; AutoEIF output was uncentred, subtracted Ψ"
    return auto, reference, note


# -------------------------------------------------------------- comparison


@dataclass
class ComparisonResult:
    status: ComparisonStatus
    level: EquivalenceLevel
    difference: str = ""
    identities_used: List[str] = field(default_factory=list)
    assumptions_used: List[str] = field(default_factory=list)
    unmapped: List[str] = field(default_factory=list)
    centering_note: str = ""
    detail: str = ""
    #: The comparison stage that produced this result when it is not one of
    #: layers 1-3c -- currently only :data:`SUPPORT_CASE_SPLIT`. The runner
    #: reads it to apply that stage's numerical guard. Empty otherwise, and then
    #: omitted from :meth:`to_dict`, so existing records are byte-identical.
    stage: str = ""
    #: Set only when the comparison stopped before deciding (module docstring,
    #: "Budget"): ``{"reason": SYMBOLIC_BUDGET_EXHAUSTED or
    #: SPLIT_SKIPPED_WORK_LIMIT, "stage": <where>}``, plus, for the support
    #: split, its size estimate (``cases``, ``ops``, ``estimate``, ``limit``) and
    #: ``cases_decided``. Empty otherwise, and then omitted from
    #: :meth:`to_dict`, like ``stage``.
    budget: Dict[str, object] = field(default_factory=dict)
    certificate: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "status": self.status.value,
            "level": self.level.value,
            "difference": self.difference,
            "identities_used": self.identities_used,
            "assumptions_used": self.assumptions_used,
            "unmapped_atoms": self.unmapped,
            "centering_note": self.centering_note,
            "detail": self.detail,
        }
        if self.stage:
            out["stage"] = self.stage
        if self.budget:
            out["budget"] = dict(self.budget)
        if self.certificate:
            out["certificate"] = dict(self.certificate)
        return out


#: Above this many operations the normalisers built on ``sympy.simplify`` (and
#: ``radsimp``) are not attempted: their cost is unbounded on large inputs,
#: and a heuristic that is not run can only fail to ADD evidence of a zero -- it can never turn a mismatch into a match.
#: ``expand`` and ``cancel(together(.))`` still run at every size. Comparisons
#: that close at level A or B in the corpus stay below this limit, so none
#: depends on the skipped normalisers.
SIMPLIFY_OPS_LIMIT = 2000


def _size(e: sp.Expr) -> int:
    try:
        return int(sp.count_ops(e))
    except Exception:  # noqa: BLE001 -- a size probe must not decide anything
        return 0


def _cached_size(expr: sp.Expr, sizes: Optional[Dict[sp.Basic, int]]) -> int:
    """:func:`_size`, remembered in ``sizes`` when given.

    ``count_ops`` walks the whole expression, and one comparison probes the
    same large difference several times (each algebra check, the residual).
    """
    if sizes is None:
        return _size(expr)
    try:
        hit = sizes.get(expr)
    except TypeError:  # an unhashable expression is measured, not memoised
        return _size(expr)
    if hit is None:
        hit = sizes[expr] = _size(expr)
    return hit


#: Reason code of a comparison stopped by its soft deadline
#: (``compare_symbolic(..., deadline=)``; module docstring, "Budget"). Leads
#: the stage's note in ``ComparisonResult.detail`` and is
#: ``ComparisonResult.budget["reason"]``. The result is INCORRECT at level E:
#: not evidence of a mismatch, and never a promotion.
SYMBOLIC_BUDGET_EXHAUSTED = "SYMBOLIC_BUDGET_EXHAUSTED"

#: The soft deadline's clock. A module attribute so a test can drive it.
_clock = time.monotonic

#: With a deadline set (only then), above this many operations (``count_ops``)
#: of the notation-aligned difference ``phi_auto - phi_ref`` the
#: whole-difference layers are not attempted: 3a (``expand`` and
#: ``cancel(together(.))`` over the whole difference), 3b (the generic identity
#: rewrites, which walk and rebuild it) and 3c (the iterated-expectation retry).
#: Each is one SymPy call over the whole difference that a soft deadline cannot
#: interrupt. The comparison goes straight to the split decision (layer 3d,
#: with its own :data:`SPLIT_WORK_LIMIT`); undecided there it is INCORRECT at
#: level E with :data:`WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT` and the size in
#: ``detail`` and ``ComparisonResult.budget``, so the numerical layer decides
#: the row. ``deadline=None`` attempts every layer at every size.
#:
#: Calibration. On H19:
#: a 325,791-operation candidate, a 313,315-operation difference; derivation
#: 248 s, layer 1 (notation map) 22 s, ``count_ops`` 2 s, then ``expand`` 85 s
#: and ``cancel(together(.))`` 189 s -- one call that started before the 450 s
#: soft deadline and ended past it, leaving the numerical layer (53 s) no room
#: before the 600 s alarm. The candidates whose comparison closes have at most
#: ~16k operations (2,864 to 15,671 operations). 100k keeps
#: those 6x below the bound and H19/H20 3x above it.
WHOLE_DIFFERENCE_OPS_LIMIT = 100_000

#: Reason code: layers 3a-3c were not attempted because the difference exceeds
#: :data:`WHOLE_DIFFERENCE_OPS_LIMIT` under a deadline.
WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT = "WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT"

#: Where a comparison can stop, as recorded in ``ComparisonResult.budget``.
_STAGE_NOTATION = "notation_alignment"      # layers 1-2
_STAGE_ALGEBRA = "algebra"                  # layer 3a
_STAGE_IDENTITIES = "generic_identities"    # layer 3b
_STAGE_ITERATED = "iterated_expectations"   # layer 3c
_STAGE_RESIDUAL = "residual"                # display only: decides nothing

#: The residual of a comparison that stopped before deciding (deadline, or a
#: split skipped for its size) is printed only up to this many expression
#: nodes: printing is display-only, and on a candidate of a few hundred
#: thousand operations it costs as much as a layer.
_LATE_PRINT_NODES = 20000


class _Budget:
    """One comparison's soft deadline, checked only BETWEEN pieces of work.

    ``deadline`` is a :func:`time.monotonic` instant, or ``None`` for none
    (every check passes: the unbounded behaviour). The first check that finds
    it passed records the current ``stage`` as ``exhausted_at``; from then on
    every check fails, so every loop stops at its next boundary. Nothing here
    interrupts a SymPy call that is already running.
    """

    def __init__(self, deadline: Optional[float]) -> None:
        self.deadline = deadline
        self.stage = ""
        self.exhausted_at = ""

    def exhausted(self) -> bool:
        if self.exhausted_at:
            return True
        if self.deadline is not None and _clock() >= self.deadline:
            self.exhausted_at = self.stage or "comparison"
            return True
        return False


def _over_budget(budget: Optional[_Budget]) -> bool:
    return budget is not None and budget.exhausted()


def _cancel_together(e: sp.Expr) -> sp.Expr:
    return cancel_default_dag(sp.together(e))


def _zero_by_algebra(diff: sp.Expr, *,
                     simplified: Optional[Dict[sp.Basic, sp.Basic]] = None,
                     budget: Optional[_Budget] = None,
                     cancel_tried: bool = False,
                     sizes: Optional[Dict[sp.Basic, int]] = None) -> bool:
    """Is ``diff`` identically zero by algebra alone?

    Several normalisers are tried because none of them is a decision procedure
    and they fail on different shapes. A ``True`` here is evidence, not proof —
    which is why it is level A and not a certificate, and why the numerical
    layer runs regardless. Above :data:`SIMPLIFY_OPS_LIMIT` only the
    polynomial-arithmetic normalisers run (see there).

    ``simplified``, when given, receives ``diff -> sp.simplify(diff)`` whenever
    that normaliser ran and returned, so a caller that needs the same
    ``simplify`` again (``compare_symbolic``'s residual) can reuse it. It
    changes nothing about the answer.

    ``budget`` (:class:`_Budget`) is checked before each normaliser; once it is
    exhausted the rest are not tried and the answer is ``False`` -- an
    untried normaliser can only fail to add evidence, so this never turns a
    mismatch into a match. ``cancel_tried`` leaves out ``cancel(together(.))``
    for a caller that has just tried it on ``diff`` (:func:`_case_cancels`);
    ``sizes`` caches the size probe (:func:`_cached_size`). With all three at
    their defaults this is the unbounded check.
    """
    cheap = (expand_default_dag,) + (() if cancel_tried else (_cancel_together,))
    heuristic = (sp.simplify, lambda e: sp.radsimp(sp.expand(e)),
                 lambda e: sp.simplify(sp.expand(sp.powsimp(e, force=True))))
    normalisers = (cheap if _cached_size(diff, sizes) > SIMPLIFY_OPS_LIMIT
                   else cheap + heuristic)
    for index, normalise in enumerate(normalisers):
        if _over_budget(budget):
            return False
        try:
            normal = normalise(diff)
            if normal == 0:
                return True
        except (TypeError, ValueError, AttributeError, NotImplementedError,
                ZeroDivisionError, RecursionError):
            continue
        if simplified is not None and index == len(cheap):  # heuristic[0]: sp.simplify
            simplified[diff] = normal
    return False


#: Within one :func:`compare_symbolic` call the expensive algebra is a
#: deterministic function of the expression it is given, and the layers ask
#: about the same expression repeatedly (``rewritten`` is ``diff`` when no
#: identity fired; the iterated-expectation retry is ``diff`` again when there
#: was nothing to unfold). True memoises it per call, skips that retry when its
#: difference is the one layers 3a/3b already decided, and reuses the
#: ``simplify`` of ``rewritten`` for the residual. A module switch so a test can
#: compute the unmemoised result and compare.
_ALGEBRA_MEMO = True


class _AlgebraMemo:
    """One comparison's memo of :func:`_zero_by_algebra` and its ``simplify``.

    Also the comparison's size probes (``sizes``) and its :class:`_Budget`; a
    ``False`` reached because the budget ran out is an answer about the clock,
    not about the expression, and is not memoised.
    """

    def __init__(self, budget: Optional[_Budget] = None) -> None:
        self.zero: Dict[sp.Basic, bool] = {}
        self.simplified: Dict[sp.Basic, sp.Basic] = {}
        self.sizes: Dict[sp.Basic, int] = {}
        self.budget = budget

    def zero_by_algebra(self, expr: sp.Expr) -> bool:
        try:
            if expr in self.zero:
                return self.zero[expr]
        except TypeError:  # an unhashable expression is evaluated, not memoised
            return _zero_by_algebra(expr, budget=self.budget)
        result = _zero_by_algebra(expr, simplified=self.simplified, budget=self.budget,
                                  sizes=self.sizes)
        if result or self.budget is None or not self.budget.exhausted_at:
            self.zero[expr] = result
        return result

    def simplified_of(self, expr: sp.Expr) -> Optional[sp.Basic]:
        """``sp.simplify(expr)`` if :meth:`zero_by_algebra` already computed it."""
        try:
            return self.simplified.get(expr)
        except TypeError:
            return None


def _fixed_point(expr: sp.Expr, identities: Sequence[Identity],
                 max_rounds: int = 8,
                 budget: Optional[_Budget] = None) -> Tuple[sp.Expr, List[str]]:
    """Apply identities to a fixed point, recording which ones changed anything.

    ``budget`` is checked before each application; once it is exhausted the
    expression rewritten so far is returned.
    """
    used: List[str] = []
    for _ in range(max_rounds):
        before = expr
        for ident in identities:
            if _over_budget(budget):
                return expr, used
            try:
                after = ident.apply(expr)
            except (TypeError, ValueError, AttributeError, RecursionError,
                    NotImplementedError):
                continue
            if after != expr:
                expr = after
                if ident.name not in used:
                    used.append(ident.name)
        if expr == before:
            break
    return expr, used


# ------------------------------------------------- declared discrete support
#
# Layer 3d. AutoEIF's DSL output for a functional of DISCRETE coordinates is a
# rational function of ground atoms: joint pmf heads ``f_D_X(1, 0)``, leaf
# conditional means ``Expectation(Y, Eq(D, 1), Eq(X, 0))``, observation
# indicators ``KroneckerDelta(1, D_star)`` and ``Y_star``. A paper writes the
# same function with the observation's discrete coordinates as VALUES (``D``,
# ``g(0, X)``) and with named nuisances (``m``, ``p``). Algebra alone cannot see
# ``sum_c 1[C = c] = 1``, ``1[C = c] 1[C = c'] = delta(c, c')`` or
# ``C = sum_c c 1[C = c]``: those are facts about the SUPPORT of ``C``, which the
# DSL does not carry (an RV knows only whether it is continuous), so the case
# has to declare it.
#
# Given the declared support the stage is a decision procedure for this
# fragment: substitute every assignment of the observation's discrete
# coordinates and require ``phi_auto - phi_ref`` to cancel exactly in every
# case. Two further substitutions are available, both visible case data and
# both definitional (decided by exact computer algebra, not by a kernel proof):
#
# * ``definitions`` -- a reference symbol (``m``) written in AutoEIF's printed
#   alphabet, substituted into the reference only. Same discipline as
#   ``notation_map``: the paper's own notation, never a piece of a derivation's
#   output. Two parts of that are enforced mechanically
#   (:func:`_check_definition_alphabet`): the observation enters a definition
#   only through a declared coordinate's selector, and no definition is as
#   large as the output. The rest is the per-module sign-off record in
#   ``benchmarks/literature_eif/tests/test_comparator_definition_signoff.py``.
# * pmf normalisation -- the cells of a joint pmf head sum to one over the
#   declared joint level set; tried only for a case that fails without it.
#
# Each rewrites the comparison difference only, never the candidate, and each is
# recorded in ``assumptions_used``. Equality is established on the declared
# support only -- the support the numerical laws use -- and the runner promotes
# a result from this stage only together with a numerical PASS.

#: ``ComparisonResult.stage`` (and ``identities_used`` entry) of Layer 3d.
SUPPORT_CASE_SPLIT = "support_case_split"

#: Upper bound on the number of support cases one comparison enumerates. Above
#: it the stage declines (UNSUPPORTED) rather than running for hours.
MAX_SUPPORT_CASES = 4096

#: Upper bound on the estimated work of one support split: the number of cases
#: times the operation count (``count_ops``) of the difference before any case
#: is substituted, ``ops(phi_auto) + ops(phi_ref)`` in AutoEIF's printed
#: alphabet with the definitions substituted. Every case runs
#: ``cancel(together(.))`` on a difference of up to that size, at a cost that
#: grows faster than linearly in it. Above the bound the split is not attempted
#: (:data:`SPLIT_SKIPPED_WORK_LIMIT`: INCORRECT at level E, the estimate in
#: ``detail`` and ``ComparisonResult.budget``), so the numerical layer decides
#: the row instead of the split spending the case's whole budget.
#:
#: Calibration on the corpus cases: the splits that close -- H01, H10,
#: H11, H17 -- have 2 to 8 cases on differences of about 1k to 16k operations
#: (the largest declared support, H17's, has 18 cases: 288k at 16k
#: operations), i.e. at most a few hundred thousand; H19 and H20 have 16 cases
#: on a candidate of about 325k operations, about 5.2M, and ran past a 600 s
#: budget in the split. 1M keeps the first group 3.5x (H17 worst case) to 8x
#: below the bound and the second 5x above it.
SPLIT_WORK_LIMIT = 1_000_000

#: Reason code of a support split not attempted because its estimated work
#: exceeds :data:`SPLIT_WORK_LIMIT`.
SPLIT_SKIPPED_WORK_LIMIT = "SPLIT_SKIPPED_WORK_LIMIT"

#: Method name of the exact fallback for a split above SPLIT_WORK_LIMIT
#: (:func:`_bounded_support_rational`), recorded in its certificate.
RATIONAL_DAG_METHOD = "bounded_rational_dag_v1"

#: Bounds of that fallback (``autoeif.rational_dag.RationalDAGLimits``).
#: Calibration: H19/H20 (16 cases, 41 generators) close with 6,059 memoised
#: nodes, at most 2,580 terms per polynomial and 497,656 cumulative term
#: products in about 25 s on one core, i.e. 2x below ``products`` and 1.6x
#: below ``terms``; the products bound keeps the fallback well inside the
#: soft deadline's share of the 600 s item budget.
RATIONAL_DAG_LIMITS = RationalDAGLimits(
    nodes=20_000, generators=128, terms=4096, degree=64,
    coefficient_bits=4096, products=1_000_000, power=16)

#: Reason codes of a refused ``definitions`` entry. Each one starts the
#: :class:`SupportDeclarationError` message, which -- like every refused
#: declaration -- makes :func:`compare_symbolic` return ``UNSUPPORTED`` at level
#: E with the message in ``detail`` (see :func:`_check_definition_alphabet`).
DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR = "DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR"
DEFINITION_IS_WHOLE_OUTPUT = "DEFINITION_IS_WHOLE_OUTPUT"

#: AutoEIF names the observation's coordinate ``C`` by the symbol ``C_star``.
_STAR = "_star"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RATIONAL_TEXT = re.compile(r"\s*([+-]?\d+)\s*(?:/\s*(\d+)\s*)?")
_TOKEN = re.compile(r"(?P<ws>\s+)|(?P<num>\d+)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                    r"|(?P<op>\*\*|[-+*/(),])")
_NOT_FINITE = (sp.nan, sp.zoo, sp.oo, sp.S.NegativeInfinity)


class SupportDeclarationError(ValueError):
    """A ``discrete_support`` / ``definitions`` declaration that cannot be used.

    Raised -- and inside :func:`compare_symbolic` reported as ``UNSUPPORTED`` --
    rather than repaired: a declaration the comparator had to guess at would be
    a pass the case author never stated.
    """


def _symbol_names(expr: sp.Basic) -> Set[str]:
    return {s.name for s in expr.atoms(sp.Symbol)}


def _head(atom: sp.Basic) -> str:
    return str(getattr(atom.func, "__name__", type(atom).__name__))


def _support_value(coord: str, value: object) -> sp.Rational:
    """One declared level, as an exact SymPy rational."""
    if isinstance(value, bool):
        raise SupportDeclarationError(
            f"support of {coord!r}: {value!r} is a boolean; write the level as 0 or 1")
    if isinstance(value, sp.Rational):
        return value
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    if isinstance(value, str):
        m = _RATIONAL_TEXT.fullmatch(value)
        if m is not None and (m.group(2) is None or int(m.group(2)) != 0):
            return sp.Rational(int(m.group(1)), int(m.group(2) or 1))
    raise SupportDeclarationError(
        f"support of {coord!r}: level {value!r} is not an exact rational "
        f"(int, Fraction or a literal such as '1/2'); KroneckerDelta and value "
        f"recovery are only decided exactly on exact levels")


def normalise_discrete_support(
    support: Optional[Mapping[str, Sequence[object]]],
) -> Dict[str, Tuple[sp.Rational, ...]]:
    """Validate a declared finite support; return it with exact SymPy levels.

    ``{coordinate: levels}``. A coordinate is an RV name (its observation symbol
    is ``<name>_star``); levels are distinct exact rationals. An empty support,
    a duplicated level, a float or a non-numeric label is refused with
    :class:`SupportDeclarationError`.
    """
    if not support:
        return {}
    if not isinstance(support, cabc.Mapping):
        raise SupportDeclarationError(
            "discrete_support must map coordinate names to finite supports, got "
            f"{type(support).__name__}")
    out: Dict[str, Tuple[sp.Rational, ...]] = {}
    for coord, values in support.items():
        if (not isinstance(coord, str) or not _NAME.fullmatch(coord)
                or coord.endswith("_star")):
            raise SupportDeclarationError(
                f"discrete_support key {coord!r} is not a coordinate name")
        if isinstance(values, (str, bytes)) or not isinstance(values, cabc.Iterable):
            raise SupportDeclarationError(
                f"the support of {coord!r} must be a finite sequence of levels, "
                f"got {values!r}")
        levels = tuple(_support_value(coord, v) for v in values)
        if not levels:
            raise SupportDeclarationError(f"the support of {coord!r} is empty")
        duplicated = sorted({str(v) for v in levels if levels.count(v) > 1})
        if duplicated:
            raise SupportDeclarationError(
                f"the support of {coord!r} lists duplicate levels {duplicated}; a "
                f"support is a set of distinct levels")
        out[coord] = levels
    return out


class _PrintedFormReader:
    """Recursive-descent reader for AutoEIF's PRINTED atom alphabet.

    The comparator receives AutoEIF's output as SymPy objects and identifies
    atoms across the two sides by their printed form (see
    :func:`apply_notation_map`); this reads text written in that same printed
    form back into SymPy, so the identification carries over unchanged. It
    accepts integer literals, names, calls ``name(arg, ...)``, ``+ - * / **``
    and parentheses -- nothing else. There is no ``eval``: a name is a
    ``Symbol``, a call is an undefined function of that name, except
    ``KroneckerDelta`` and ``Eq``, which are SymPy's.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: List[Tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if m is None:
                raise self._error(f"unexpected character {text[pos]!r} at position {pos}")
            if m.lastgroup != "ws":
                self.tokens.append((m.lastgroup or "", m.group()))
            pos = m.end()
        self.i = 0

    def _error(self, why: str) -> SupportDeclarationError:
        return SupportDeclarationError(f"cannot parse {self.text!r}: {why}")

    def _peek(self) -> str:
        return self.tokens[self.i][1] if self.i < len(self.tokens) else ""

    def _take(self, expected: Optional[str] = None) -> Tuple[str, str]:
        if self.i >= len(self.tokens):
            raise self._error("unexpected end of input"
                              + (f", expected {expected!r}" if expected else ""))
        kind, tok = self.tokens[self.i]
        if expected is not None and tok != expected:
            raise self._error(f"expected {expected!r}, found {tok!r}")
        self.i += 1
        return kind, tok

    def parse(self) -> sp.Basic:
        if not self.tokens:
            raise self._error("empty expression")
        expr = self._sum()
        if self.i != len(self.tokens):
            raise self._error(f"unexpected {self.tokens[self.i][1]!r}")
        return expr

    def _sum(self) -> sp.Basic:
        expr = self._product()
        while self._peek() in ("+", "-"):
            _, op = self._take()
            rhs = self._product()
            expr = expr + rhs if op == "+" else expr - rhs
        return expr

    def _product(self) -> sp.Basic:
        expr = self._unary()
        while self._peek() in ("*", "/"):
            _, op = self._take()
            rhs = self._unary()
            expr = expr * rhs if op == "*" else expr / rhs
        return expr

    def _unary(self) -> sp.Basic:
        if self._peek() in ("+", "-"):
            _, op = self._take()
            operand = self._unary()
            return -operand if op == "-" else operand
        return self._power()

    def _power(self) -> sp.Basic:
        base = self._atom()
        if self._peek() == "**":
            self._take("**")
            return base ** self._unary()
        return base

    def _atom(self) -> sp.Basic:
        kind, tok = self._take()
        if kind == "num":
            return sp.Integer(int(tok))
        if kind == "name":
            if self._peek() != "(":
                return sp.Symbol(tok)
            self._take("(")
            args = [self._sum()]
            while self._peek() == ",":
                self._take(",")
                args.append(self._sum())
            self._take(")")
            return self._apply(tok, args)
        if tok == "(":
            inner = self._sum()
            self._take(")")
            return inner
        raise self._error(f"unexpected {tok!r}")

    def _apply(self, head: str, args: List[sp.Basic]) -> sp.Basic:
        if head in ("KroneckerDelta", "Eq"):
            if len(args) != 2:
                raise self._error(f"{head} takes two arguments, got {len(args)}")
            if head == "KroneckerDelta":
                return sp.KroneckerDelta(args[0], args[1])
            return sp.Eq(args[0], args[1], evaluate=False)
        return sp.Function(head)(*args)


def parse_printed_form(text: str) -> sp.Basic:
    """Read ``text`` written in AutoEIF's printed atom alphabet (no ``eval``).

    ``"KroneckerDelta(0, X_star)*f_D_X(1, 0)/(f_D_X(0, 0) + f_D_X(1, 0))"`` reads
    back to the expression whose atoms print exactly as AutoEIF prints its own.
    Raises :class:`SupportDeclarationError` on anything outside the grammar
    (floats, strings, attribute access, implicit multiplication, ...).
    """
    if not isinstance(text, str):
        raise SupportDeclarationError(f"expected a string, got {type(text).__name__}")
    try:
        return _PrintedFormReader(text).parse()
    except SupportDeclarationError:
        raise
    except (TypeError, ValueError, AttributeError, RecursionError) as exc:
        # e.g. arithmetic on a relational, ``Eq(X, 1) + 1``
        raise SupportDeclarationError(
            f"cannot parse {text!r}: {type(exc).__name__}: {exc}") from None


def parse_definitions(definitions: Optional[Mapping[str, str]]) -> Dict[str, sp.Expr]:
    """Parse ``{reference symbol: definition in AutoEIF's printed alphabet}``.

    Syntax and well-formedness only; whether every atom of a definition belongs
    to a given AutoEIF output is checked by :func:`support_case_split`, which
    has that output.
    """
    if not definitions:
        return {}
    if not isinstance(definitions, cabc.Mapping):
        raise SupportDeclarationError(
            "definitions must map reference symbol names to strings, got "
            f"{type(definitions).__name__}")
    out: Dict[str, sp.Expr] = {}
    for name, text in definitions.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise SupportDeclarationError(f"definitions key {name!r} is not a symbol name")
        if not isinstance(text, str) or not text.strip():
            raise SupportDeclarationError(
                f"the definition of {name!r} must be a non-empty string in AutoEIF's "
                f"printed atom alphabet")
        try:
            expr = parse_printed_form(text)
        except SupportDeclarationError as exc:
            raise SupportDeclarationError(f"the definition of {name!r}: {exc}") from None
        if not isinstance(expr, sp.Expr):
            raise SupportDeclarationError(
                f"the definition of {name!r} is not an arithmetic expression: {expr}")
        if expr.has(*_NOT_FINITE):
            raise SupportDeclarationError(f"the definition of {name!r} is not finite: {expr}")
        if name in _symbol_names(expr):
            raise SupportDeclarationError(f"{name!r} is defined in terms of itself")
        out[name] = expr
    return out


def _invertible_notation(
    notation_map: Mapping[str, sp.Expr],
) -> Tuple[Dict[str, sp.Basic], Dict[str, sp.Expr]]:
    """Split the notation map into entries readable backwards and the rest.

    An entry ``printed atom -> symbol`` is inverted (the reference's symbol is
    replaced by the atom, read back by :func:`parse_printed_form`) when the
    symbol names exactly one atom and the atom reads back to exactly its own
    printed form. Every other entry stays a forward rename, applied to both
    sides, so its symbol is an opaque atom of the comparison -- sound, never
    guessed.
    """
    counts = Counter(str(v) for v in notation_map.values())
    inverted: Dict[str, sp.Basic] = {}
    forward: Dict[str, sp.Expr] = {}
    for key, value in notation_map.items():
        value = sp.sympify(value)
        parsed: Optional[sp.Basic] = None
        if isinstance(value, sp.Symbol) and counts[str(value)] == 1:
            try:
                parsed = parse_printed_form(key)
            except SupportDeclarationError:
                parsed = None
            if parsed is not None and (not isinstance(parsed, sp.Expr) or str(parsed) != key):
                parsed = None
        if parsed is None:
            forward[key] = value
        else:
            inverted[value.name] = parsed
    return inverted, forward


def reference_in_printed_alphabet(
    reference: sp.Expr,
    *,
    notation_map: Optional[Mapping[str, sp.Expr]] = None,
    definitions: Optional[Mapping[str, str]] = None,
) -> Tuple[sp.Expr, List[str], Dict[str, sp.Expr]]:
    """Rewrite a reference into AutoEIF's printed atom alphabet.

    Each reference symbol with a declared definition is replaced by it; each
    symbol an invertible ``notation_map`` entry names is replaced by its printed
    atom (``I_D1 -> KroneckerDelta(1, D_star)``, ``X -> X_star``). Both in one
    simultaneous substitution, so a definition's own atoms (``Eq(X, 1)``) are
    never rewritten by the inversion. Non-invertible entries are then applied
    forward. Returns ``(expression, definitions used, forward map)``.

    AutoEIF-free: the numerical layer's evaluator can read the result, which is
    how a case checks its definitions against its own ``phi_ref``.
    """
    parsed = parse_definitions(definitions)
    inverted, forward = _invertible_notation(dict(notation_map or {}))
    clash = sorted(set(parsed) & (set(inverted) | {str(v) for v in forward.values()}))
    if clash:
        raise SupportDeclarationError(
            f"{clash} are both named by notation_map and given a definition; a "
            f"reference symbol has one meaning")
    ref = sp.sympify(reference)
    rule: Dict[sp.Basic, sp.Basic] = {}
    used: Set[str] = set()
    for sym in ref.atoms(sp.Symbol):
        if sym.name in parsed:
            rule[sym] = parsed[sym.name]
            used.add(sym.name)
        elif sym.name in inverted:
            rule[sym] = inverted[sym.name]
    out = apply_notation_map(ref.xreplace(rule), forward)
    return out, sorted(used), forward


def _atom_count(expr: sp.Basic) -> int:
    """The number of DISTINCT maximal statistical atoms of ``expr``, by printed form.

    The size :func:`_check_definition_alphabet` compares a definition with
    AutoEIF's output by. Maximal atoms (:func:`atoms_of`: free symbols standing
    alone, and function applications, integrals, sums, derivatives recorded
    whole) are the units both sides are written in and the units the support
    split identifies (:func:`_atomise`); counting them by printed form makes
    AutoEIF's ``real=True`` symbols and a definition's plain ones agree. The
    count is invariant under algebraic rewriting: an expanded, factored or
    reordered copy of the output still names every atom the output depends on.
    An operation or node count is not (a factored copy of the output is
    smaller than the output), and SymPy's ``expr.atoms()`` collects only leaf
    symbols and numbers (``Y``, ``0``, ``1``), which every expression of a case
    shares.
    """
    return len({str(a) for a in atoms_of(expr)})


def _observation_names(expr: sp.Basic) -> Set[str]:
    return {n for n in _symbol_names(expr) if n.endswith(_STAR)}


def _is_declared_selector(node: sp.Basic, support: Mapping[str, object]) -> bool:
    """Is ``node`` ``KroneckerDelta(level, C_star)``, ``level`` exact, ``C`` declared?

    Either argument order: SymPy orders a ``KroneckerDelta``'s arguments
    canonically, so the order a case wrote them in is not preserved.
    """
    if not isinstance(node, sp.KroneckerDelta) or len(node.args) != 2:
        return False
    first, second = node.args
    return any(
        isinstance(level, sp.Rational) and isinstance(obs, sp.Symbol)
        and obs.name.endswith(_STAR) and obs.name[:-len(_STAR)] in support
        for level, obs in ((first, second), (second, first)))


def _observations_outside_selectors(expr: sp.Basic,
                                    support: Mapping[str, object]) -> List[str]:
    """Where ``expr`` uses the observation other than through a declared selector.

    Walks the arithmetic skeleton (sums, products, powers). A
    ``KroneckerDelta(level, C_star)`` with an exact level and ``C`` declared in
    ``support`` is a selector and is accepted. Reported, by printed form: a
    bare observation symbol ``*_star``; a ``KroneckerDelta`` with an
    observation symbol that is not such a selector (an undeclared coordinate,
    no exact level); any other node -- a function application, an ``Eq`` --
    with an observation symbol anywhere inside.
    """
    found: Set[str] = set()

    def walk(node: sp.Basic) -> None:
        if isinstance(node, sp.Symbol):
            if node.name.endswith(_STAR):
                found.add(str(node))
            return
        if isinstance(node, sp.KroneckerDelta):
            if _observation_names(node) and not _is_declared_selector(node, support):
                found.add(str(node))
            return
        if isinstance(node, (sp.Add, sp.Mul, sp.Pow)):
            for arg in node.args:
                walk(arg)
            return
        if _observation_names(node):
            found.add(str(node))

    walk(expr)
    return sorted(found)


def _check_definition_alphabet(parsed: Mapping[str, sp.Expr], auto: sp.Expr,
                               support: Mapping[str, object]) -> None:
    """Refuse a definition that is not one of the source's named quantities.

    ``auto`` is AutoEIF's output as the comparator received it (before
    centring and the notation map), i.e. in the alphabet definitions are
    written in; ``support`` is the declared discrete support. Three checks per
    definition, in this order; each failure raises
    :class:`SupportDeclarationError`, which :func:`compare_symbolic` reports --
    like every refused declaration -- as ``UNSUPPORTED`` at level E with the
    message, led by the reason code where there is one, in ``detail``:

    1. Alphabet. Every atom of the definition must belong to AutoEIF's output.
       Function heads must occur in the output (or be ``KroneckerDelta``/
       ``Eq``); symbols must occur in it at the same depth, or be a declared
       coordinate's observation symbol. A definition naming anything else -- a
       typo, a symbol from the paper's notation -- would make the reference
       uncomparable or, worse, quietly different, so it is refused rather than
       carried along.
    2. :data:`DEFINITION_IS_WHOLE_OUTPUT`: the definition has at least as many
       distinct atoms (:func:`_atom_count`) as the output. A definition as
       large as the answer is the answer: the reference symbol it defines would
       carry AutoEIF's own formula into the reference, and the comparison would
       close by construction whatever the paper's formula says.
    3. :data:`DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR`: an observation
       symbol ``C_star`` occurs other than as ``KroneckerDelta(level, C_star)``
       with an exact level and ``C`` declared in ``discrete_support``
       (:func:`_observations_outside_selectors`). A named quantity is a
       function of the law, evaluated at the observation only through the
       declared support's selectors (``sum_x KroneckerDelta(x, X_star)*h(x)``);
       a bare ``Y_star``, or one inside a nuisance's arguments, is a piece of
       an influence function, not a definition. Value recovery (``X ->
       X_star``) belongs in the notation map, not in a definition.

    Neither 2 nor 3 shows that a definition IS the paper's quantity: that is
    the AutoEIF-free self-check against the case's ``phi_ref`` and the
    per-module sign-off record of the definitions
    (``benchmarks/literature_eif/tests/test_comparator_definition_signoff.py``).
    """
    heads = {"KroneckerDelta", "Eq"} | {_head(f) for f in auto.atoms(sp.Function)}
    top = {a.name for a in atoms_of(auto) if isinstance(a, sp.Symbol)}
    anywhere = _symbol_names(auto)
    stars = {f"{c}_star" for c in support}
    auto_atoms = _atom_count(auto)
    for name, expr in parsed.items():
        unknown = {_head(f) for f in expr.atoms(sp.Function)} - heads
        unknown |= {a.name for a in atoms_of(expr) if isinstance(a, sp.Symbol)} - top - stars
        unknown |= _symbol_names(expr) - anywhere - stars
        if unknown:
            raise SupportDeclarationError(
                f"the definition of {name!r} refers to {sorted(unknown)}, which "
                f"AutoEIF's output does not contain; definitions must be written "
                f"in its printed atom alphabet")
        size = _atom_count(expr)
        if size >= auto_atoms:
            raise SupportDeclarationError(
                f"{DEFINITION_IS_WHOLE_OUTPUT}: the definition of {name!r} has {size} "
                f"distinct atoms and AutoEIF's output has {auto_atoms}; a definition "
                f"at least as large as the output is the answer, not one of the "
                f"source's named quantities")
        outside = _observations_outside_selectors(expr, support)
        if outside:
            raise SupportDeclarationError(
                f"{DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR}: the definition of "
                f"{name!r} uses the observation in {outside}; an observation symbol "
                f"C_star may occur in a definition only as KroneckerDelta(level, "
                f"C_star) with an exact level and C declared in discrete_support")


def _substitute_stars(expr: sp.Basic, assignment: Mapping[str, sp.Rational]) -> sp.Basic:
    """Put the observation's discrete coordinates at one support point.

    Matched by NAME (``X_star``), like the notation map: AutoEIF's observation
    symbols carry ``real=True`` and a symbol read back from text does not.
    """
    if not assignment:
        return expr
    values = {f"{c}_star": v for c, v in assignment.items()}
    rule = {s: values[s.name] for s in expr.atoms(sp.Symbol) if s.name in values}
    return expr.xreplace(rule) if rule else expr


def _atomise(expr: sp.Basic, table: Dict[str, sp.Symbol],
             seen: Dict[str, sp.Basic]) -> sp.Basic:
    """Replace each maximal atom by one symbol per PRINTED form.

    Both sides share ``table``, so the candidate's ``Expectation(Y, Eq(D, 0))``
    and the same atom read back from a definition become one variable whatever
    their SymPy classes and assumptions -- the identification
    :func:`apply_notation_map` already uses.
    """
    rule: Dict[sp.Basic, sp.Basic] = {}
    for atom in atoms_of(expr):
        key = str(atom)
        if key not in table:
            table[key] = sp.Dummy(f"atom{len(table)}")
        seen.setdefault(key, atom)
        rule[atom] = table[key]
    return expr.xreplace(rule) if rule else expr


def _segment_head(body: str, arity: int,
                  support: Mapping[str, object]) -> Optional[Tuple[str, ...]]:
    """``"A_W" -> ("A", "W")``: the declared coordinates a pmf head names.

    ``None`` unless EXACTLY one split of the head into declared coordinate names
    matches the arity, with no coordinate named twice -- an ambiguous head
    (coordinates ``A``, ``A_B``, ``B_C``, ``C`` and ``f_A_B_C`` of arity two)
    is not normalised.
    """
    parts = body.split("_")
    found: List[Tuple[str, ...]] = []

    def walk(i: int, acc: Tuple[str, ...]) -> None:
        if len(found) > 1 or len(acc) > arity:
            return
        if i == len(parts):
            if len(acc) == arity:
                found.append(acc)
            return
        for j in range(i + 1, len(parts) + 1):
            name = "_".join(parts[i:j])
            if name in support:
                walk(j, acc + (name,))

    walk(0, ())
    if len(found) != 1 or len(set(found[0])) != len(found[0]):
        return None
    return found[0]


def _levels(values: Sequence[sp.Rational]) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


def _normalise_pmf(
    diff: sp.Basic, seen: Mapping[str, sp.Basic], table: Dict[str, sp.Symbol],
    support: Mapping[str, Tuple[sp.Rational, ...]],
) -> Tuple[sp.Basic, Dict[str, Tuple[Tuple[str, ...], str]]]:
    """Reduce ``diff`` modulo ``sum of a joint pmf head's cells = 1``.

    A head ``f_C1_..._Ck`` qualifies only if it names declared coordinates
    unambiguously and every occurrence's arguments are levels of the declared
    supports; then one cell (the last of the joint level set) is replaced by one
    minus the others. Anything else is left alone, so the identity stays
    unproven rather than being proven under a normalisation nobody declared.
    """
    heads: Dict[str, Tuple[str, ...]] = {}
    refused: Set[str] = set()
    for atom in seen.values():
        if not isinstance(atom, sp.Function):
            continue
        head = _head(atom)
        if not head.startswith("f_"):
            continue
        coords = _segment_head(head[2:], len(atom.args), support)
        ok = coords is not None and all(
            isinstance(arg, sp.Rational) and arg in support[c]
            for arg, c in zip(atom.args, coords))
        if not ok or heads.get(head, coords) != coords:
            refused.add(head)
            continue
        assert coords is not None
        heads[head] = coords
    rule: Dict[sp.Basic, sp.Basic] = {}
    statements: Dict[str, Tuple[Tuple[str, ...], str]] = {}
    for head in sorted(set(heads) - refused):
        coords = heads[head]
        cells: List[sp.Symbol] = []
        for cell in itertools.product(*(support[c] for c in coords)):
            key = str(sp.Function(head)(*cell))
            if key not in table:
                table[key] = sp.Dummy(f"atom{len(table)}")
            cells.append(table[key])
        rule[cells[-1]] = 1 - sp.Add(*cells[:-1])
        statements[head] = (coords, (
            f"pmf normalisation: {head} summed over ({', '.join(coords)}) in "
            + " x ".join(_levels(support[c]) for c in coords) + " equals 1"))
    if not rule:
        return diff, {}
    return diff.xreplace(rule), statements


def _is_exact_rational_function(expr: sp.Basic) -> bool:
    """Only symbols, exact rationals, sums, products and integer powers?"""
    for node in sp.preorder_traversal(expr):
        if node.is_Symbol or node.is_Rational or node.is_Add or node.is_Mul:
            continue
        if node.is_Pow and node.exp.is_Integer:
            continue
        return False
    return True


def _case_cancels(diff: sp.Basic, budget: Optional[_Budget] = None) -> Optional[bool]:
    """Does one support case's difference cancel exactly? ``None``: undecided.

    ``cancel(together(.))`` first, alone. After :func:`_atomise` a case is
    normally a rational function of independent atoms with exact coefficients,
    and for those it is a decision procedure: it returns the reduced canonical
    fraction, which is 0 iff the difference is, so its answer is final either
    way -- the heuristic normalisers can add nothing there, only time on a case
    that does not cancel. On anything else a non-zero answer is not final and
    :func:`_zero_by_algebra` runs its OTHER normalisers (``cancel_tried``), so
    the set of normalisers tried, and with it the answer, is the one
    :func:`_zero_by_algebra` alone would give.

    ``None`` when ``budget`` ran out before the answer was reached; the caller
    then stops rather than reading it as "does not cancel".
    """
    if _over_budget(budget):
        return None
    exact = _is_exact_rational_function(diff)
    try:
        if _cancel_together(diff) == 0:
            return True
        if exact:
            return False
    except (TypeError, ValueError, AttributeError, NotImplementedError,
            ZeroDivisionError, RecursionError):
        pass
    if _zero_by_algebra(diff, budget=budget, cancel_tried=True):
        return True
    return None if budget is not None and budget.exhausted_at else False


@dataclass
class SupportSplitOutcome:
    """What :func:`support_case_split` established.

    ``error`` is set for a declaration that could not be used (reported as
    ``UNSUPPORTED``); ``proven`` only when every support case cancelled.
    ``skipped`` is set when the stage stopped WITHOUT deciding:
    :data:`SPLIT_SKIPPED_WORK_LIMIT` (not attempted, ``work`` above
    :data:`SPLIT_WORK_LIMIT`) or :data:`SYMBOLIC_BUDGET_EXHAUSTED` (the
    deadline passed after ``cases_decided`` of ``cases`` cancelled).
    """

    proven: bool
    error: str = ""
    detail: str = ""
    cases: int = 0
    coordinates: List[str] = field(default_factory=list)
    definitions_used: List[str] = field(default_factory=list)
    normalisation: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    skipped: str = ""
    cases_decided: int = 0
    #: The size estimate: ``cases``, ``ops`` (of the difference before any case
    #: is substituted), ``estimate`` (their product) and ``limit``
    #: (:data:`SPLIT_WORK_LIMIT`). Empty when the stage stopped before it.
    work: Dict[str, int] = field(default_factory=dict)
    certificate: Dict[str, object] = field(default_factory=dict)

    def budget_record(self) -> Dict[str, object]:
        """``ComparisonResult.budget`` for a split that stopped without deciding."""
        if not self.skipped:
            return {}
        return {"reason": self.skipped, "stage": SUPPORT_CASE_SPLIT,
                "cases": self.cases, "cases_decided": self.cases_decided,
                **{k: v for k, v in self.work.items() if k != "cases"}}


def _bounded_support_rational(auto, reference, support, split_on, used, budget,
                              limits=None):
    """Layer 3d's exact fallback for a split above :data:`SPLIT_WORK_LIMIT`.

    Decides ``auto == reference`` on every case of the declared support with
    :class:`autoeif.rational_dag.RationalDAG` instead of ``cancel(together(.))``
    on each case's expanded difference. Called only after the declarations
    passed the ordinary checks of :func:`support_case_split`.

    Soundness (the argument follows).
    (1) Every maximal atom (:func:`atoms_of`) becomes one indeterminate per
    printed form, the identification :func:`_atomise` already uses; treating
    atoms as algebraically independent can only make equality HARDER to prove,
    since an identity in Q(x_1..x_n) holds under every specialisation of the
    x_i at which the denominators are nonzero. (2) For each assignment of the
    split coordinates, an atom that changes under ``C_star := c`` must become an
    exact rational (a selector ``KroneckerDelta(c', C_star)`` -> 0/1, a bare
    ``C_star`` -> c); any other observation-dependent atom declines. (3) Each
    side is mapped node by node to a reduced fraction over QQ[x]; the map is a
    field homomorphism on the grammar (rationals, indeterminates, +, *, integer
    powers), anything else declines, and a zero denominator declines. (4)
    Identical fractions are equal; otherwise their exact difference must have
    a zero polynomial numerator. Equality in every case
    proves the identity on the declared finite support, for all values of the
    remaining atoms at which the original denominators are nonzero.

    No numerical value, sampling or tolerance is used. ``limits`` (default
    :data:`RATIONAL_DAG_LIMITS`) or the deadline stopping the work, a nonzero
    case, or an unsupported node returns ``proven=False`` with the reason.
    """
    from autoeif.rational_dag import RationalDAG, RationalDAGLimit, dag_xreplace

    limits = RATIONAL_DAG_LIMITS if limits is None else limits
    cases = 1
    for c in split_on:
        cases *= len(support[c])
    table: Dict[str, sp.Symbol] = {}
    seen: Dict[str, sp.Basic] = {}
    rule: Dict[sp.Basic, sp.Symbol] = {}
    # Atomise ONCE, preserving the large expression's sharing.
    for expr in (auto, reference):
        for atom in atoms_of(expr):
            key = str(atom)
            if key not in table:
                table[key] = sp.Dummy(f"atom{len(table)}")
            seen.setdefault(key, atom)
            rule[atom] = table[key]
    memo: Dict[sp.Basic, sp.Basic] = {}
    left = dag_xreplace(auto, rule, memo)
    right = dag_xreplace(reference, rule, memo)
    decided = 0
    engine = None

    def declined(reason: str) -> SupportSplitOutcome:
        stats = ("" if engine is None else
                 f"; nodes={len(engine.memo)}, term_products={engine.products}, "
                 f"max_terms={engine.max_terms}")
        return SupportSplitOutcome(
            False, cases=cases, cases_decided=decided,
            skipped=(SYMBOLIC_BUDGET_EXHAUSTED if budget.exhausted_at
                     else SPLIT_SKIPPED_WORK_LIMIT),
            detail=(f"bounded rational DAG ({RATIONAL_DAG_METHOD}): NOT_ESTABLISHED "
                    f"({reason}); {decided}/{cases} support case(s) decided{stats}"))

    try:
        engine = RationalDAG(table.values(), stop=budget.exhausted, limits=limits)
        for values in itertools.product(*(support[c] for c in split_on)):
            engine.check()
            assignment = dict(zip(split_on, values))
            replacements: Dict[sp.Basic, sp.Basic] = {}
            for key, atom in seen.items():
                specialised = _substitute_stars(atom, assignment)
                if specialised != atom:
                    if not specialised.is_Rational:
                        raise RationalDAGLimit(
                            f"observation-dependent atom {key[:80]} is not an exact "
                            f"rational at {assignment}")
                    replacements[table[key]] = specialised
            memo = {}
            a = dag_xreplace(left, replacements, memo)
            b = dag_xreplace(right, replacements, memo)
            if not engine.equal(a, b):
                label = ", ".join(f"{c}_star = {v}" for c, v in assignment.items())
                # A decided inequality: the exact difference is a nonzero
                # rational function at this support point.
                return SupportSplitOutcome(
                    False, cases=cases, cases_decided=decided,
                    detail=(f"bounded rational DAG ({RATIONAL_DAG_METHOD}): "
                            f"phi_auto - phi_ref is a nonzero rational function at "
                            f"{label}; NOT_ESTABLISHED"))
            decided += 1
    except RationalDAGLimit as exc:
        return declined(str(exc))
    assumptions = [f"{c} takes values in {_levels(support[c])}" for c in split_on]
    if used:
        assumptions.append("definitions substituted: " + ", ".join(used))
    assumptions.append("all denominators in the original compared expressions "
                       "are nonzero (the declared positivity domain)")
    return SupportSplitOutcome(
        True, cases=cases, cases_decided=decided,
        coordinates=list(split_on), definitions_used=list(used), assumptions=assumptions,
        detail=(f"phi_auto - phi_ref is the zero rational function over QQ in each of "
                f"the {cases} case(s) of the declared discrete support ("
                + ", ".join(f"{c}_star in {_levels(support[c])}" for c in split_on)
                + ")" + (f", after substituting the case-declared definitions of "
                         f"{', '.join(used)}" if used else "")
                + f", by exact memoised rational arithmetic ({RATIONAL_DAG_METHOD}; "
                  f"the per-case cancel was above SPLIT_WORK_LIMIT). Equality holds ON "
                  f"the declared support and where the denominators are nonzero."),
        certificate={"method": RATIONAL_DAG_METHOD, "arithmetic": "QQ",
                     "cases": cases, "zero_differences": decided,
                     "generators": len(table), "memo_nodes": len(engine.memo),
                     "field_operations": engine.operations,
                     "term_products": engine.products, "max_terms": engine.max_terms,
                     "limits": dict(vars(limits))})


def support_case_split(
    auto: sp.Expr,
    reference: sp.Expr,
    *,
    notation_map: Optional[Mapping[str, sp.Expr]] = None,
    discrete_support: Optional[Mapping[str, Sequence[object]]] = None,
    definitions: Optional[Mapping[str, str]] = None,
    reference_centered: bool = True,
    psi: Optional[sp.Symbol] = None,
    auto_centered: bool = True,
    deadline: Optional[float] = None,
) -> SupportSplitOutcome:
    """Layer 3d: decide ``phi_auto = phi_ref`` on the declared discrete support.

    (a) the reference is rewritten into AutoEIF's printed alphabet
    (:func:`reference_in_printed_alphabet`); (b) for every assignment of the
    declared coordinates whose observation symbol occurs, ``C_star := c`` on
    both sides -- ``KroneckerDelta`` evaluates, an inverted indicator symbol
    becomes 0/1 and an inverted ``C_star`` symbol becomes ``c``; (c) a case that
    does not cancel is retried modulo pmf normalisation; (d) equality iff every
    case cancels exactly (:func:`_case_cancels`, i.e. :func:`_zero_by_algebra`
    with its decisive normaliser first). A case difference already decided in
    this call (two assignments can leave the same difference) is not decided
    again.

    Before (b) the work is estimated -- cases x operations of the difference --
    and a split above :data:`SPLIT_WORK_LIMIT` uses the bounded rational-DAG
    fallback instead of whole-difference cancellation. ``deadline``
    (``time.monotonic()`` seconds, ``None`` for none) is checked before the
    setup, before the estimate and between and within cases; when it has
    passed the stage stops undecided. Both return ``proven=False`` with
    ``skipped`` set -- never a pass, and never a claimed failure of a case.
    """
    budget = _Budget(deadline)
    budget.stage = SUPPORT_CASE_SPLIT
    if budget.exhausted():
        return SupportSplitOutcome(
            False, skipped=SYMBOLIC_BUDGET_EXHAUSTED,
            detail=f"{SYMBOLIC_BUDGET_EXHAUSTED}: the deadline passed before the "
                   f"support case split started; no case was decided")
    try:
        support = normalise_discrete_support(discrete_support)
        if not support:
            raise SupportDeclarationError(
                "no discrete_support is declared; definitions are consumed only by "
                "the support case split, which needs one")
        auto_e = sp.sympify(auto)
        psi = psi if psi is not None else sp.Symbol("Psi")
        ref_e = sp.sympify(reference)
        if not reference_centered:
            ref_e = ref_e - psi
        ref_t, used, forward = reference_in_printed_alphabet(
            ref_e, notation_map=notation_map, definitions=definitions)
        _check_definition_alphabet(parse_definitions(definitions), auto_e, support)
        if not auto_centered:
            psi_t, used_psi, _ = reference_in_printed_alphabet(
                psi, notation_map=notation_map, definitions=definitions)
            auto_e = auto_e - psi_t
            used = sorted(set(used) | set(used_psi))
        auto_t = apply_notation_map(auto_e, forward)
    except SupportDeclarationError as exc:
        return SupportSplitOutcome(False, error=str(exc))

    present = _symbol_names(auto_t) | _symbol_names(ref_t)
    split_on = [c for c in support if f"{c}_star" in present]
    n_cases = 1
    for c in split_on:
        n_cases *= len(support[c])
    if n_cases > MAX_SUPPORT_CASES:
        return SupportSplitOutcome(
            False, cases=n_cases,
            error=f"{n_cases} support cases exceed the limit of {MAX_SUPPORT_CASES}")

    decided = 0
    work: Dict[str, int] = {}

    def stopped() -> SupportSplitOutcome:
        estimate = (f" (estimated work {work['cases']} case(s) x {work['ops']} "
                    f"operations = {work['estimate']})" if work else "")
        return SupportSplitOutcome(
            False, cases=n_cases, skipped=SYMBOLIC_BUDGET_EXHAUSTED,
            cases_decided=decided, work=dict(work),
            detail=(f"{SYMBOLIC_BUDGET_EXHAUSTED}: the deadline passed during the "
                    f"support case split after {decided} of {n_cases} case(s) "
                    f"cancelled{estimate}; the remaining cases were not decided"))

    if budget.exhausted():
        return stopped()
    ops = _size(auto_t) + _size(ref_t)
    work = {"cases": n_cases, "ops": ops, "estimate": n_cases * ops,
            "limit": SPLIT_WORK_LIMIT}
    if n_cases * ops > SPLIT_WORK_LIMIT:
        # Too large for per-case cancel(together(.)): the exact memoised
        # rational fallback decides it, or says why it could not.
        bounded = _bounded_support_rational(
            auto_t, ref_t, support, split_on, used, budget)
        if bounded.proven or not bounded.skipped:
            return bounded
        if bounded.skipped == SYMBOLIC_BUDGET_EXHAUSTED:
            bounded.work = dict(work)
            bounded.detail = f"{SYMBOLIC_BUDGET_EXHAUSTED}: {bounded.detail}"
            return bounded
        return SupportSplitOutcome(
            False, cases=n_cases, skipped=SPLIT_SKIPPED_WORK_LIMIT, work=work,
            detail=(f"{SPLIT_SKIPPED_WORK_LIMIT}: the support case split was not "
                    f"attempted; estimated work {n_cases} case(s) x {ops} operations "
                    f"of the difference = {n_cases * ops} exceeds SPLIT_WORK_LIMIT = "
                    f"{SPLIT_WORK_LIMIT}; then {bounded.detail}"))

    # One atom table for every case, so the same printed atom is the same
    # variable in each and two cases that leave the same difference are the
    # same expression: decided once (``decisions``).
    table: Dict[str, sp.Symbol] = {}
    decisions: Dict[sp.Basic, bool] = {}

    def cancels(expr: sp.Basic) -> Optional[bool]:
        try:
            if expr in decisions:
                return decisions[expr]
        except TypeError:  # an unhashable expression is decided, not memoised
            return _case_cancels(expr, budget)
        verdict = _case_cancels(expr, budget)
        if verdict is not None:
            decisions[expr] = verdict
        return verdict

    normalised: Dict[str, Tuple[Tuple[str, ...], str]] = {}
    for values in itertools.product(*(support[c] for c in split_on)):
        if budget.exhausted():
            return stopped()
        assignment = dict(zip(split_on, values))
        label = (", ".join(f"{c}_star = {v}" for c, v in assignment.items())
                 or "the single case (no declared coordinate's observation symbol occurs)")
        seen: Dict[str, sp.Basic] = {}
        diff = (_atomise(_substitute_stars(auto_t, assignment), table, seen)
                - _atomise(_substitute_stars(ref_t, assignment), table, seen))
        if diff.has(*_NOT_FINITE):
            return SupportSplitOutcome(
                False, cases=n_cases,
                detail=f"at {label} the difference is not finite (a division by "
                       f"zero on the declared support)")
        verdict = cancels(diff)
        if verdict is None:
            return stopped()
        if verdict:
            decided += 1
            continue
        reduced, statements = _normalise_pmf(diff, seen, table, support)
        if statements:
            verdict = cancels(reduced)
            if verdict is None:
                return stopped()
            if verdict:
                normalised.update(statements)
                decided += 1
                continue
        names = {v: sp.Symbol(k) for k, v in table.items()}
        residual = str(diff.xreplace(names))
        if len(residual) > 400:
            residual = residual[:400] + " ...[truncated]"
        return SupportSplitOutcome(
            False, cases=n_cases,
            detail=(f"phi_auto - phi_ref does not cancel at {label}"
                    + (" (not even modulo pmf normalisation)" if statements else "")
                    + f"; residual before normalisation: {residual}"))

    norm_coords = {c for coords, _ in normalised.values() for c in coords}
    coordinates = [c for c in support if c in split_on or c in norm_coords]
    assumptions = [f"{c} takes values in {_levels(support[c])}" for c in coordinates]
    if used:
        assumptions.append("definitions substituted: " + ", ".join(used))
    norm_text = [normalised[h][1] for h in sorted(normalised)]
    assumptions.extend(norm_text)
    detail = (f"phi_auto - phi_ref reduces to 0 by algebra in each of the {n_cases} "
              f"case(s) of the declared discrete support"
              + (f" ({', '.join(f'{c}_star in {_levels(support[c])}' for c in split_on)})"
                 if split_on else "")
              + (f", after substituting the case-declared definitions of "
                 f"{', '.join(used)}" if used else "")
              + (f", modulo pmf normalisation of {', '.join(sorted(normalised))}"
                 if normalised else "")
              + ". Equality holds ON the declared support only.")
    return SupportSplitOutcome(
        True, detail=detail, cases=n_cases, coordinates=coordinates,
        definitions_used=list(used), normalisation=norm_text, assumptions=assumptions)


def _budget_detail(stage: str) -> str:
    return (f"{SYMBOLIC_BUDGET_EXHAUSTED}: the soft deadline of the symbolic comparison "
            f"passed at stage {stage}; that stage and the ones after it were not "
            f"completed, so phi_auto - phi_ref was neither shown to be 0 nor shown "
            f"to differ; see the numerical layer")


def _oversized_detail(record: Mapping[str, object]) -> str:
    return (f"φ_auto − φ_ref was not reduced: {WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT}: "
            f"under a deadline the whole-difference layers (algebra, generic "
            f"identities, iterated expectations) are not attempted above "
            f"WHOLE_DIFFERENCE_OPS_LIMIT = {record.get('limit')} operations, and "
            f"this difference has {record.get('ops')}; neither equality nor a "
            f"difference was established, see the numerical layer")


def _late_difference_text(expr: Optional[sp.Basic],
                          reason: str = SYMBOLIC_BUDGET_EXHAUSTED) -> str:
    """``difference`` of a comparison that stopped before deciding (``reason``):
    printed only when small, since printing is display-only and on a candidate
    of a few hundred thousand operations costs as much as a layer."""
    if expr is None:
        return ""
    try:
        nodes = sum(1 for _ in itertools.islice(sp.preorder_traversal(expr),
                                                _LATE_PRINT_NODES + 1))
    except (TypeError, RecursionError):
        nodes = _LATE_PRINT_NODES + 1
    if nodes > _LATE_PRINT_NODES:
        return (f"<not printed: {reason}; more than "
                f"{_LATE_PRINT_NODES} expression nodes>")
    text = str(expr)
    return text if len(text) <= 4000 else text[:4000] + " …[truncated]"


def compare_symbolic(
    auto: Optional[sp.Expr],
    reference: Optional[sp.Expr],
    *,
    notation_map: Mapping[str, sp.Expr] = (),
    alphabet: Iterable[sp.Basic] = (),
    reference_centered: bool = True,
    psi: Optional[sp.Symbol] = None,
    identities: Sequence[Identity] = GENERIC_IDENTITIES,
    auto_centered: bool = True,
    discrete_support: Optional[Mapping[str, Sequence[object]]] = None,
    definitions: Optional[Mapping[str, str]] = None,
    deadline: Optional[float] = None,
) -> ComparisonResult:
    """Run layers 1-3 and report the strongest level actually established.

    ``discrete_support`` / ``definitions`` are the case's declarations for
    Layer 3d (:func:`support_case_split`), which runs only when they are
    declared and every earlier layer failed. ``status.py`` defines level A as
    exact equality after notation alignment only, so a Layer 3d closure that
    needed the split -- non-empty ``assumptions_used``: a split coordinate's
    declared support, a definition, a pmf normalisation -- is level B
    (``SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD``); level A
    (``EXACT_REFERENCE_FORM``) only when ``assumptions_used`` is empty.

    ``deadline`` is a soft deadline in ``time.monotonic()`` seconds (module
    docstring, "Budget"); ``None`` -- the default -- is the unbounded
    behaviour. It is checked between layers and inside them between pieces of
    work, never inside a SymPy call. When it has passed the comparison stops
    and returns ``INCORRECT`` at level E with :data:`SYMBOLIC_BUDGET_EXHAUSTED`
    and the stage in ``detail`` and ``budget`` (``stage`` is
    :data:`SUPPORT_CASE_SPLIT` when it stopped there). A level reached before
    the deadline is returned as usual; nothing is promoted, and nothing raises.
    With a deadline, a difference above :data:`WHOLE_DIFFERENCE_OPS_LIMIT`
    operations skips layers 3a-3c (``budget`` then starts with
    :data:`WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT`; a later stop of the split or
    of the deadline is nested under ``"then"``).
    """
    if auto is None:
        return ComparisonResult(ComparisonStatus.NOT_ATTEMPTED, EquivalenceLevel.E,
                                detail="AutoEIF produced no expression")
    if reference is None:
        return ComparisonResult(
            ComparisonStatus.REFERENCE_NOT_MACHINE_READABLE, EquivalenceLevel.E,
            detail="no machine-comparable reference expression was transcribed; "
                   "the report carries the human-auditable side-by-side only",
        )

    psi = psi if psi is not None else sp.Symbol("Psi")
    budget = _Budget(deadline)
    memo = _AlgebraMemo(budget) if _ALGEBRA_MEMO else None

    def zero(expr: sp.Expr) -> bool:
        return (_zero_by_algebra(expr, budget=budget) if memo is None
                else memo.zero_by_algebra(expr))

    def size(expr: sp.Expr) -> int:
        return _cached_size(expr, memo.sizes if memo is not None else None)

    def reached(stage: str) -> bool:
        """Enter ``stage``; True when the deadline has passed (here or before)."""
        budget.stage = stage
        return budget.exhausted()

    #: Set when layers 3a-3c were skipped for size (below); kept as the first
    #: event of ``ComparisonResult.budget``, a later stop nested as "then".
    oversized: Dict[str, object] = {}

    def record(event: Dict[str, object]) -> Dict[str, object]:
        if not oversized:
            return dict(event)
        return {**oversized, "then": dict(event)} if event else dict(oversized)

    def stopped(remaining: Optional[sp.Basic], used_ids: Sequence[str],
                unmapped_ids: Sequence[str], note: str) -> ComparisonResult:
        where = budget.exhausted_at
        return ComparisonResult(
            ComparisonStatus.INCORRECT, EquivalenceLevel.E,
            difference=_late_difference_text(remaining),
            identities_used=list(used_ids), unmapped=list(unmapped_ids),
            centering_note=note,
            detail=(_oversized_detail(oversized) + "; " if oversized else "")
            + _budget_detail(where),
            stage=SUPPORT_CASE_SPLIT if where == SUPPORT_CASE_SPLIT else "",
            budget=record({"reason": SYMBOLIC_BUDGET_EXHAUSTED, "stage": where}),
        )

    if reached(_STAGE_NOTATION):
        return stopped(None, [], [], "")

    # Layer 1
    auto_n = apply_notation_map(sp.sympify(auto), dict(notation_map))
    ref_n = sp.sympify(reference)
    alphabet = list(alphabet)
    unmapped = unmapped_atoms(auto_n, alphabet) if alphabet else []

    # Layer 2
    auto_n, ref_n, centering_note = align_centering(
        auto_n, ref_n, reference_centered, psi, auto_centered
    )

    # Layer 3a — algebra alone
    diff = auto_n - ref_n
    if reached(_STAGE_ALGEBRA):
        return stopped(diff, [], unmapped, centering_note)
    # With a deadline, a difference above WHOLE_DIFFERENCE_OPS_LIMIT does not go
    # through the whole-difference layers 3a-3c: each is one SymPy call over the
    # whole difference that the deadline cannot interrupt. It goes straight to
    # the split decision (layer 3d), whose own work limit applies; undecided, the
    # result is INCORRECT at level E with the reason. Without a deadline nothing
    # is skipped.
    if deadline is not None:
        diff_size = size(diff)
        if diff_size > WHOLE_DIFFERENCE_OPS_LIMIT:
            oversized.update({"reason": WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT,
                              "stage": _STAGE_ALGEBRA, "ops": diff_size,
                              "limit": WHOLE_DIFFERENCE_OPS_LIMIT})
    rewritten: sp.Expr = diff
    used: List[str] = []
    if not oversized:
        if zero(diff):
            return ComparisonResult(
                ComparisonStatus.EXACT_REFERENCE_FORM, EquivalenceLevel.A,
                difference="0", unmapped=unmapped, centering_note=centering_note,
                detail="φ_auto − φ_ref reduces to 0 by algebraic normalisation alone",
            )

        # Layer 3b — under declared generic identities
        if reached(_STAGE_IDENTITIES):
            return stopped(diff, [], unmapped, centering_note)
        rewritten, used = _fixed_point(diff, identities, budget=budget)
        if zero(rewritten):
            assumptions: List[str] = []
            for ident in identities:
                if ident.name in used:
                    assumptions.extend(ident.assumptions)
            return ComparisonResult(
                ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD,
                EquivalenceLevel.B, difference="0", identities_used=used,
                assumptions_used=sorted(set(assumptions)), unmapped=unmapped,
                centering_note=centering_note,
                detail="φ_auto − φ_ref reduces to 0 after the listed generic identities",
            )

        # Layer 3c -- the definitional identity for ITERATED expectations. The
        # engine may spell a product-measure integral one coordinate at a time
        # (``E[E[m(A, L); L held]]`` for ``∫∫ m f_A f_L``); the papers write the
        # integral. Unfolding those atoms -- and only those: leaf conditional means
        # are the shared vocabulary and stay -- then mapping again is a generic
        # rewrite licensed by the definition of a conditional expectation, so
        # equality found this way is level B, and it is named in the record.
        if reached(_STAGE_ITERATED):
            return stopped(rewritten, used, unmapped, centering_note)
        if _UNFOLD_ITERATED is not None:
            try:
                auto_u = apply_notation_map(
                    _UNFOLD_ITERATED(apply_notation_map(sp.sympify(auto), dict(notation_map))),
                    dict(notation_map))
                auto_u, ref_u, _ = align_centering(
                    auto_u, sp.sympify(reference), reference_centered, psi, auto_centered)
                diff_u = auto_u - ref_u
                # Nothing was unfolded: this is the difference layers 3a/3b already
                # decided (not zero, and not zero after the same identities), so
                # the retry could only repeat their answer.
                already_decided = memo is not None and diff_u == diff
                rewritten_u, used_u = ((diff_u, []) if already_decided
                                       else _fixed_point(diff_u, identities, budget=budget))
                if not already_decided and (zero(diff_u) or zero(rewritten_u)):
                    used_all = ["unfold_iterated_expectations"] + list(used_u)
                    assumptions_u = ["definition of a conditional expectation as an "
                                     "integral against the conditional density"]
                    for ident in identities:
                        if ident.name in used_u:
                            assumptions_u.extend(ident.assumptions)
                    return ComparisonResult(
                        ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD,
                        EquivalenceLevel.B, difference="0", identities_used=used_all,
                        assumptions_used=sorted(set(assumptions_u)), unmapped=unmapped,
                        centering_note=centering_note,
                        detail="φ_auto − φ_ref reduces to 0 once the iterated expectation "
                               "atoms are written as integrals against marginal densities "
                               "(definitional) and the notation map is applied again",
                    )
            except Exception:  # the retry must never turn a comparison into a crash
                pass
        if budget.exhausted_at:  # the deadline passed inside layer 3c: it is undecided
            return stopped(rewritten, used, unmapped, centering_note)

    # Layer 3d -- the declared discrete support (see ``support_case_split``).
    split_error = ""
    split_note = ""
    split_budget: Dict[str, object] = {}
    if discrete_support or definitions:
        if reached(SUPPORT_CASE_SPLIT):
            return stopped(rewritten, used, unmapped, centering_note)
        try:
            outcome = support_case_split(
                auto, reference, notation_map=notation_map,
                discrete_support=discrete_support, definitions=definitions,
                reference_centered=reference_centered, psi=psi,
                auto_centered=auto_centered, deadline=deadline)
        except Exception as exc:  # noqa: BLE001 -- never turn a comparison into a crash
            outcome = SupportSplitOutcome(
                False, detail=f"the stage raised {type(exc).__name__}: {exc}"[:400])
        if outcome.proven:
            # status.py defines level A as exact equality after notation
            # alignment ONLY. A closure that needed the split rests on the
            # declared support of a split coordinate -- an assumption, recorded
            # in assumptions_used like a definition or a normalisation -- so it
            # is level B. Level A only when assumptions_used is empty: no
            # coordinate was split on and nothing was substituted, i.e. the
            # two sides matched by printed form alone.
            plain = not outcome.assumptions
            return ComparisonResult(
                (ComparisonStatus.EXACT_REFERENCE_FORM if plain
                 else ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD),
                EquivalenceLevel.A if plain else EquivalenceLevel.B,
                difference="0",
                identities_used=([SUPPORT_CASE_SPLIT]
                                 + (["case_definitions"] if outcome.definitions_used else [])
                                 + (["pmf_normalisation"] if outcome.normalisation else [])),
                assumptions_used=list(outcome.assumptions), unmapped=unmapped,
                centering_note=centering_note, detail=outcome.detail,
                stage=SUPPORT_CASE_SPLIT,
                certificate=outcome.certificate,
            )
        split_error = outcome.error
        split_note = outcome.detail
        # A split that stopped WITHOUT deciding (work above SPLIT_WORK_LIMIT,
        # or the deadline) leaves the result of layers 1-3c, INCORRECT at level
        # E, with the reason; never a pass and never a claimed case failure.
        split_budget = outcome.budget_record()
    # The residual is display-only. After the deadline it is neither simplified
    # nor, when large, printed: the time belongs to the numerical layer. Nor is
    # it printed when large after a stage skipped for its size.
    late = reached(_STAGE_RESIDUAL)
    residual = rewritten
    if not late and not oversized and size(rewritten) <= SIMPLIFY_OPS_LIMIT:
        # Layer 3b's ``_zero_by_algebra(rewritten)`` already ran this exact
        # ``sp.simplify(rewritten)`` (same size guard); reuse it when it returned.
        cached = memo.simplified_of(rewritten) if memo is not None else None
        if cached is not None:
            residual = cached
        else:
            try:
                residual = sp.simplify(rewritten)
            except (TypeError, ValueError, RecursionError, NotImplementedError):
                pass
    if late or split_budget or oversized:
        reason = (SYMBOLIC_BUDGET_EXHAUSTED if late
                  else str((split_budget or oversized)["reason"]))
        difference = _late_difference_text(residual, reason)
    else:
        text = str(residual)
        difference = text if len(text) <= 4000 else text[:4000] + " …[truncated]"
    if oversized:
        detail = _oversized_detail(oversized)
    else:
        diff_ops = size(diff)
        detail = ("φ_auto − φ_ref did not reduce to 0; see the numerical layer "
                  "before concluding the mathematics differs"
                  + ("" if diff_ops <= SIMPLIFY_OPS_LIMIT else
                     f" (above {SIMPLIFY_OPS_LIMIT} operations only expand and "
                     f"cancel/together were attempted)"))
    if split_error:
        # A declaration the stage could not use is reported, never repaired: the
        # comparison is UNSUPPORTED, not a pass and not a claimed mismatch.
        return ComparisonResult(
            ComparisonStatus.UNSUPPORTED, EquivalenceLevel.E,
            difference=difference,
            identities_used=used, unmapped=unmapped, centering_note=centering_note,
            detail=(f"{SUPPORT_CASE_SPLIT} could not use the case's declaration: "
                    f"{split_error}. {detail}"),
            stage=SUPPORT_CASE_SPLIT,
            budget=record({}),
        )
    if split_note:
        detail += f"; {SUPPORT_CASE_SPLIT}: {split_note}"
    return ComparisonResult(
        ComparisonStatus.INCORRECT, EquivalenceLevel.E,
        difference=difference,
        identities_used=used, unmapped=unmapped, centering_note=centering_note,
        detail=detail,
        stage=SUPPORT_CASE_SPLIT if split_budget else "",
        budget=record(split_budget),
    )
