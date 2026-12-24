"""Adjudication of the TARGET before any candidate is built.

:func:`adjudicate` (typed specifications) and :func:`adjudicate_dsl` (explicit
DSL estimands with a :class:`~autoeif.dsl_report.DSLModelDeclaration`) read the
declared model and the target only. They never read, build or inspect a
candidate. Adjudication issues one of three verdicts:

``NOT_IDENTIFIED``
    The declared full-data model ``M`` (finite support ``F``, polyhedral
    restrictions) contains two laws ``p1, p2`` with the same observed law,
    ``K p1 = K p2``, and different target values ``psi(p1) != psi(p2)``. Then
    no map ``g`` satisfies ``psi(p) = g(K p)`` on ``M``. The pair is a rational
    vertex of the exact LP ``max c.(p1 - p2)`` over ``p1, p2 in M, K p1 = K p2``
    and the refusal stands only after :func:`replay_witness` recomputed the
    target with the TARGET EVALUATOR (never the LP's ``c``), recomputed ``K p``
    and re-checked membership exactly.
``WITNESS_REPLAY_FAILED``
    A witness was produced but did not replay. Fail-closed: neither a refusal
    nor a positive result, and no candidate is built.
``REGULAR_CANDIDATE_PROCEEDS``
    Everything else, with every open condition recorded: an identification
    question that was not decided (bilinear restrictions, a target that is not
    linear or linear-fractional, a resource limit), identification that rests
    on prose (typed causal kinds without a declared full-data model; "identification
    assumed as declared in prose; not checked"), and denominators/positivity conditions.

"No witness found" NEVER refuses. Linear targets and linear-fractional targets
whose denominator is identified are decided completely; other
linear-fractional targets are searched (pair LPs and Charnes-Cooper fibre
bounds) and recorded as ``search_complete: false`` when no witness is found.
Exact rationals only. The record is not a Lean certificate (``certified:
false``).
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .exact_lp import OPTIMAL, LPResourceLimit, LPResult, maximize
from .full_data import FullDataModel
from .nonregular_target import NonregularTargetError

__all__ = [
    "ADJUDICATOR_VERSION", "NOT_IDENTIFIED", "REGULAR_CANDIDATE_PROCEEDS",
    "WITNESS_REPLAY_FAILED", "EXIT_CODES", "STOPPING_VERDICTS", "PROSE_IDENTIFICATION",
    "AdjudicationRecord", "AdjudicatedRefusal", "AdjudicationReplayFailed", "ReplayResult",
    "IdentifiedSet", "adjudicate", "adjudicate_dsl", "replay_witness", "identified_set",
    "witness_digest", "candidate_route_limitation",
    "derivation_open_conditions", "expression_open_conditions", "merge_open_conditions",
    "open_condition_sink", "attach_open_conditions", "raise_for_stopping_verdict",
    "IDENTIFIED", "NOT_DECIDED", "ASSUMED_IN_PROSE", "OBSERVED_DATA_TARGET",
]

ADJUDICATOR_VERSION = "autoeif.adjudication.v1"
WITNESS_SCHEMA = "autoeif.adjudication.identification_witness.v1"

NOT_IDENTIFIED = "NOT_IDENTIFIED"
REGULAR_CANDIDATE_PROCEEDS = "REGULAR_CANDIDATE_PROCEEDS"
WITNESS_REPLAY_FAILED = "WITNESS_REPLAY_FAILED"

#: Command-line exit codes for adjudicated outcomes (band 40-49).
EXIT_CODES: Dict[str, int] = {
    NOT_IDENTIFIED: 40,
    WITNESS_REPLAY_FAILED: 44,
}
#: Verdicts after which no candidate is constructed.
STOPPING_VERDICTS = (NOT_IDENTIFIED, WITNESS_REPLAY_FAILED)

# identification status
IDENTIFIED = "IDENTIFIED"
NOT_DECIDED = "NOT_DECIDED"
ASSUMED_IN_PROSE = "ASSUMED_IN_PROSE"
OBSERVED_DATA_TARGET = "OBSERVED_DATA_TARGET"

PROSE_IDENTIFICATION = "identification assumed as declared in prose; not checked"

#: Typed estimand kinds whose public definition (``spec.SUPPORTED_ESTIMANDS``)
#: is the identifying formula of an interventional, counterfactual,
#: missing-data or transported quantity. Without a declared full-data model
#: their identification rests on declarations that are not checked. A
#: classification of KINDS, never of cases.
PROSE_IDENTIFIED_KINDS = frozenset({
    "potential_outcome_mean", "ate", "mar_mean", "optimal_rule_value",
    "fixed_reference_selected_mean", "incremental_propensity_mean",
    "incremental_propensity_longitudinal", "modified_treatment_policy_mean",
    "modified_treatment_policy_longitudinal", "shifted_policy_mean",
    "stochastic_dose_response", "stochastic_mediation_tilt", "transported_mediation",
    "trajectory_policy_value", "discounted_policy_value",
})

#: Exact-LP resource limit on the full-data support (cells); beyond it the
#: identification question is recorded as not decided, never refused.
MAX_LP_CELLS = 64
#: Bound on the number of recorded derivation open conditions.
MAX_OPEN_CONDITIONS = 64

THEOREM_REFERENCE = (
    "If p1 and p2 lie in the declared model M, K p1 = K p2 and psi(p1) != psi(p2), then no "
    "map g satisfies psi(p) = g(K p) for every p in M: the target is not a function of the "
    "observed law on M. Checked by exact rational replay; not a Lean certificate.")

Vector = Tuple[Fraction, ...]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def witness_digest(request_sha256: str, witness: Mapping[str, Any]) -> str:
    """``sha256(request_sha256 || canonical(witness))``; the request hash is the
    64-character hex string, so the concatenation is unambiguous."""
    return hashlib.sha256((str(request_sha256) + _canonical(witness)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# record and errors
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class AdjudicationRecord:
    verdict: str
    identification: str
    mechanism: str
    scope: str
    structural_reason: str
    theorem_reference: str
    open_conditions: Tuple[Dict[str, Any], ...]
    search_complete: bool
    witness: Dict[str, Any]
    controls: Dict[str, Any]
    request_sha256: str
    target_sha256: str
    model_sha256: str
    adjudicator_version: str = ADJUDICATOR_VERSION
    witness_sha256: str = ""
    certified: bool = False
    selected_by: str = "the declared model and the target; no candidate is read"

    @property
    def established(self) -> bool:
        """Compatibility with :class:`NonregularTargetError` consumers."""
        return self.verdict == NOT_IDENTIFIED

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(_canonical({
            "verdict": self.verdict, "identification": self.identification,
            "mechanism": self.mechanism, "scope": self.scope,
            "structural_reason": self.structural_reason,
            "theorem_reference": self.theorem_reference,
            "open_conditions": list(self.open_conditions),
            "search_complete": self.search_complete, "witness": self.witness,
            "controls": self.controls, "request_sha256": self.request_sha256,
            "target_sha256": self.target_sha256, "model_sha256": self.model_sha256,
            "adjudicator_version": self.adjudicator_version,
            "witness_sha256": self.witness_sha256, "certified": self.certified,
            "selected_by": self.selected_by}))

    def summary(self) -> str:
        return f"{self.verdict}: {self.structural_reason}"


class AdjudicatedRefusal(NonregularTargetError):
    """``derive(..., model=M)`` declines: the adjudicator refused the TARGET on
    the declared model with a replayed witness. ``.record`` (also
    ``.obstruction``) is the :class:`AdjudicationRecord`."""

    def __init__(self, record: AdjudicationRecord):
        self.record = record
        super().__init__(record)  # type: ignore[arg-type]


class AdjudicationReplayFailed(ValueError):
    """A witness did not replay: fail-closed, neither a refusal nor a result."""

    def __init__(self, record: AdjudicationRecord):
        self.record = record
        super().__init__(record.summary())


@dataclass(frozen=True)
class ReplayResult:
    ok: bool
    checks: Dict[str, bool]
    target_values: Dict[str, str]
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "checks": dict(self.checks),
                "target_values": dict(self.target_values), "reason": self.reason}


@dataclass(frozen=True)
class IdentifiedSet:
    """``[lower, upper]`` of the target over ``{p in M : K p = q}``; ``sharp`` is
    False when a bilinear restriction made the LP a relaxation (outer bounds)."""

    lower: Fraction
    upper: Fraction
    sharp: bool
    lower_law: Vector
    upper_law: Vector


# ---------------------------------------------------------------------------
# targets on the full-data law
# ---------------------------------------------------------------------------
class _Undecided(Exception):
    """The identification question cannot be decided here (never a verdict)."""


@dataclass(frozen=True)
class _Law:
    """A finite law in the :class:`autoeif.target_eval.FiniteLaw` protocol."""

    coords: Tuple[str, ...]
    support: Tuple[Tuple[Fraction, ...], ...]
    probs: Tuple[Fraction, ...]


class _Target:
    """The target as a function of a full-data law given by its cell masses."""

    structure = "unknown"   # "linear" | "linear_fractional" | "unknown"
    reason = ""

    def value(self, masses: Sequence[Fraction]) -> Fraction:
        raise NotImplementedError

    def coefficients(self) -> Tuple[Vector, Optional[Vector]]:
        """``(n, d)``: ``psi(p) = n.p`` (``d is None``) or ``n.p / d.p``."""
        raise _Undecided(self.reason or "target structure not recognised")


def _program_structure(program) -> Tuple[str, Any, Any, str]:
    """Syntactic affinity in P of an expression program (sound, not complete)."""
    definitions = dict(program.definitions)

    def resolve(node):
        while node.op == "ref":
            node = definitions[node.name]
        return node

    def p_free(node) -> bool:
        node = resolve(node)
        if node.op in ("conditional_expectation", "root", "parameter", "stack", "transpose",
                       "outer", "matmul", "trace", "linear_solve"):
            return False
        if node.op == "expectation":
            return node.law != "P" and p_free(node.args[0])
        return all(p_free(arg) for arg in node.args)

    def affine(node) -> bool:
        node = resolve(node)
        if p_free(node):
            return True
        if node.op == "expectation":
            return node.law == "P" and p_free(node.args[0])
        if node.op in ("add", "sub"):
            return all(affine(arg) for arg in node.args)
        if node.op == "mul":
            return (all(affine(arg) for arg in node.args)
                    and sum(1 for arg in node.args if not p_free(arg)) <= 1)
        if node.op == "div":
            return affine(node.args[0]) and p_free(node.args[1])
        if node.op == "pow":
            return node.power == 1 and affine(node.args[0])
        return False

    def unsupported(node) -> str:
        node = resolve(node)
        if node.op in ("root", "parameter"):
            return f"the target contains a '{node.op}' node"
        for arg in node.args:
            found = unsupported(arg)
            if found:
                return found
        return ""

    body = resolve(program.body)
    blocked = unsupported(body)
    if blocked:
        return "unknown", None, None, blocked
    if affine(body):
        return "linear", body, None, ""
    if body.op == "div" and affine(body.args[0]) and affine(body.args[1]):
        return "linear_fractional", body.args[0], body.args[1], ""
    return "unknown", None, None, ("the target is neither affine nor linear-fractional in the "
                                   "full-data law (syntactic analysis)")


class _ProgramTarget(_Target):
    def __init__(self, program, full: FullDataModel):
        from .target import TargetProgram

        self.program = program
        self.full = full
        structure, num, den, reason = _program_structure(program)
        self.structure, self.reason = structure, reason
        self._parts = tuple(
            TargetProgram(program.version, program.definitions, node, program.laws)
            for node in (num, den) if node is not None)

    def _evaluate(self, program, masses: Sequence[Fraction]) -> Fraction:
        from .target_eval import evaluate_target

        cells = self.full.cells
        support = tuple(c for c, m in zip(cells, masses) if m != 0)
        probs = tuple(Fraction(m) for m in masses if m != 0)
        return evaluate_target(program, _Law(self.full.coordinates, support, probs))

    def value(self, masses: Sequence[Fraction]) -> Fraction:
        return self._evaluate(self.program, masses)

    def coefficients(self) -> Tuple[Vector, Optional[Vector]]:
        if self.structure == "unknown":
            raise _Undecided(self.reason)
        n = len(self.full.cells)
        vectors = []
        for part in self._parts:
            try:
                vec = tuple(self._evaluate(part, [Fraction(int(i == f)) for i in range(n)])
                            for f in range(n))
            except (ZeroDivisionError, ValueError, ArithmeticError) as exc:
                raise _Undecided(f"the target is undefined at a unit mass: {exc}") from exc
            # Defence in depth: the affine form must reproduce the evaluator at
            # interior laws; a disagreement is "not decided", never a verdict.
            for law in _interior_laws(n):
                try:
                    if self._evaluate(part, law) != _dot(vec, law):
                        raise _Undecided("the target did not evaluate as the affine form its "
                                         "syntax suggests")
                except (ZeroDivisionError, ValueError, ArithmeticError) as exc:
                    raise _Undecided(f"the target is undefined at an interior law: {exc}") \
                        from exc
            vectors.append(vec)
        return vectors[0], (vectors[1] if len(vectors) > 1 else None)


class _DSLTarget(_Target):
    """Exact evaluation of a closed DSL subset on full-data laws.

    Supported: ``Estimand(E(g))`` and ``Estimand(E(g | Eq(V, c), ...))`` where
    ``g`` is a polynomial/rational expression in the full-data coordinates'
    symbols and every condition is an equality of one coordinate to an exact
    constant. ``E(g)`` is linear; a conditioned one is linear-fractional with
    denominator ``P(event)``. Anything else is "not decided"."""

    def __init__(self, estimand, full: FullDataModel):
        self.full = full
        self.body: Any = None
        self.events: Tuple[Tuple[int, Fraction], ...] = ()
        try:
            self._parse(estimand)
        except _Undecided as exc:
            self.structure, self.reason = "unknown", str(exc)

    def _parse(self, estimand) -> None:
        import sympy as sp

        from .dsl import RV, Estimand, Expectation

        if type(estimand) is not Estimand or not isinstance(estimand.expr, Expectation):
            raise _Undecided("the adjudicator's DSL subset covers Estimand(E(...)) only")
        expr = estimand.expr
        target = expr.target
        body = target.symbol() if isinstance(target, RV) else target
        if not isinstance(body, sp.Expr):
            raise _Undecided("the expectation body is not an expression in the coordinates")
        names = self.full.coordinates
        allowed = (sp.Add, sp.Mul, sp.Pow, sp.Symbol, sp.Integer, sp.Rational)
        for node in sp.preorder_traversal(body):
            if not isinstance(node, allowed):
                raise _Undecided(f"unsupported construct {type(node).__name__} in the target")
            if isinstance(node, sp.Pow) and not node.exp.is_Integer:
                raise _Undecided("only integer powers are supported in the target")
            if isinstance(node, sp.Symbol) and node.name not in names:
                raise _Undecided(f"the target reads {node.name!r}, not a full-data coordinate")
        over = tuple(getattr(v, "name", None) for v in expr.over)
        free = {s.name for s in body.free_symbols}
        events = []
        for condition in expr.given:
            if not isinstance(condition, sp.Eq):
                raise _Undecided("only equality events Eq(coordinate, constant) are supported")
            lhs, rhs = condition.lhs, condition.rhs
            if isinstance(rhs, sp.Symbol) and not isinstance(lhs, sp.Symbol):
                lhs, rhs = rhs, lhs
            if (not isinstance(lhs, sp.Symbol) or lhs.name not in names
                    or not isinstance(rhs, sp.Rational)):
                raise _Undecided("only equality events Eq(coordinate, constant) are supported")
            events.append((names.index(lhs.name), Fraction(int(rhs.p), int(rhs.q))))
        if over and (events or not free <= set(over)):
            raise _Undecided("an 'over' declaration must cover the body and carry no events")
        self.body, self.events = body, tuple(events)
        self.symbols = {s.name: s for s in body.free_symbols}
        self.structure = "linear_fractional" if events else "linear"

    def _g(self, cell) -> Fraction:
        import sympy as sp

        position = self.full.coordinates.index
        value = self.body.xreplace({
            sym: sp.Rational(cell[position(name)].numerator, cell[position(name)].denominator)
            for name, sym in self.symbols.items()})
        if value.has(sp.zoo, sp.nan, sp.oo) or not isinstance(value, sp.Rational):
            raise ZeroDivisionError("the target body is undefined at a full-data cell")
        return Fraction(int(value.p), int(value.q))

    def _in_event(self, cell) -> bool:
        return all(cell[i] == level for i, level in self.events)

    def value(self, masses: Sequence[Fraction]) -> Fraction:
        num = sum((m * self._g(c) for c, m in zip(self.full.cells, masses)
                   if m and self._in_event(c)), Fraction(0))
        if not self.events:
            return num
        den = sum((m for c, m in zip(self.full.cells, masses) if m and self._in_event(c)),
                  Fraction(0))
        return num / den

    def coefficients(self) -> Tuple[Vector, Optional[Vector]]:
        if self.structure == "unknown":
            raise _Undecided(self.reason)
        try:
            n = tuple(self._g(c) if self._in_event(c) else Fraction(0) for c in self.full.cells)
        except ZeroDivisionError as exc:
            raise _Undecided(str(exc)) from exc
        if not self.events:
            return n, None
        return n, tuple(Fraction(int(self._in_event(c))) for c in self.full.cells)


def _interior_laws(n: int) -> Tuple[Vector, ...]:
    uniform = tuple(Fraction(1, n) for _ in range(n))
    total = n * (n + 1) // 2
    weighted = tuple(Fraction(i + 1, total) for i in range(n))
    return (uniform, weighted)


def _dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b) if x and y), Fraction(0))


# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------
@dataclass
class _Problem:
    request_sha256: str
    target_sha256: str
    model_sha256: str
    full: Optional[FullDataModel]
    target: Optional[_Target]
    prose: Tuple[str, ...] = ()
    prose_kind: bool = False
    target_conditions: Tuple[Dict[str, Any], ...] = ()
    notes: Tuple[str, ...] = field(default_factory=tuple)


def _identification_prose(texts: Sequence[str]) -> List[str]:
    from .assumptions import IDENTIFICATION, normalise

    return [a.text for a in normalise(texts) if a.kind == IDENTIFICATION]


def _typed_problem(spec) -> _Problem:
    from .bundle import spec_record

    record = spec_record(spec)
    full = spec.model.full_data
    target: Optional[_Target] = None
    conditions: Tuple[Dict[str, Any], ...] = ()
    if spec.estimand.kind == "expression":
        program = spec.estimand.params["program"]
        conditions = _program_conditions(program)
        if full is not None:
            target = _ProgramTarget(program, full)
    try:
        estimand_texts = list(spec.estimand.assumptions())
    except Exception:  # noqa: BLE001 -- a display helper must not block adjudication
        estimand_texts = []
    prose = _identification_prose(list(spec.model.assumptions) + estimand_texts)
    prose += [a.describe() for a in spec.model.structured_assumptions
              if a.discharge == "identification"]
    return _Problem(
        request_sha256=_sha(record), target_sha256=_sha(record["estimand"]),
        model_sha256=_sha(record["model"]), full=full, target=target,
        prose=tuple(dict.fromkeys(prose)),
        prose_kind=spec.estimand.kind in PROSE_IDENTIFIED_KINDS,
        target_conditions=conditions)


def _dsl_problem(estimand, model) -> _Problem:
    from .dsl_report import _ast, model_record

    model_rec = model_record(model)
    try:
        estimand_rec = _ast(estimand)
    except Exception:  # noqa: BLE001 -- uncanonicalisable inputs still adjudicate
        estimand_rec = {"estimand_type": type(estimand).__name__, "canonicalisable": False}
    full = getattr(model, "full_data", None)
    return _Problem(
        request_sha256=_sha({"estimand": estimand_rec, "declared_model": model_rec}),
        target_sha256=_sha(estimand_rec), model_sha256=_sha(model_rec), full=full,
        target=_DSLTarget(estimand, full) if full is not None else None,
        prose=tuple(dict.fromkeys(_identification_prose(model.assumptions))))


def _problem_for(source, model=None) -> _Problem:
    from .spec import ProblemSpec

    if isinstance(source, ProblemSpec):
        return _typed_problem(source)
    if model is None:
        raise TypeError("replaying a DSL record requires the DSLModelDeclaration")
    return _dsl_problem(source, model)


# ---------------------------------------------------------------------------
# exact LPs over the declared model
# ---------------------------------------------------------------------------
def _law_rows(full: FullDataModel, offset: int, width: int, scale_col: Optional[int] = None):
    """Rows of ``p in M`` for one law block; with ``scale_col`` the rows are
    homogenised (``y = t p``, Charnes-Cooper) with ``t`` in that column."""
    n = len(full.cells)
    eq: List[Tuple[List[Fraction], Fraction]] = []
    le: List[Tuple[List[Fraction], Fraction]] = []

    def embed(coefficients, rhs):
        row = [Fraction(0)] * width
        row[offset:offset + n] = list(coefficients)
        if scale_col is None:
            return row, Fraction(rhs)
        row[scale_col] = -Fraction(rhs)
        return row, Fraction(0)

    eq.append(embed((Fraction(1),) * n, Fraction(1)))
    for lr in full.linear_rows():
        (eq if lr.relation == "==" else le).append(embed(lr.coefficients, lr.rhs))
    return eq, le


def _pair_lp(full: FullDataModel, obj1: Sequence[Fraction], obj2: Sequence[Fraction],
             extra_le: Sequence[Tuple[Sequence[Fraction], Fraction]] = ()) -> LPResult:
    n = len(full.cells)
    width = 2 * n
    eq1, le1 = _law_rows(full, 0, width)
    eq2, le2 = _law_rows(full, n, width)
    eq = eq1 + eq2
    for _, k in full.kernel_rows():
        eq.append((list(k) + [-v for v in k], Fraction(0)))
    return maximize(list(obj1) + list(obj2), eq=eq, le=le1 + le2 + list(extra_le))


def _single_lp(full: FullDataModel, obj: Sequence[Fraction],
               q: Optional[Mapping[Tuple[Fraction, ...], Fraction]] = None) -> LPResult:
    n = len(full.cells)
    eq, le = _law_rows(full, 0, n)
    if q is not None:
        for cell, k in full.kernel_rows():
            eq.append((list(k), q.get(cell, Fraction(0))))
    return maximize(list(obj), eq=eq, le=le)


def _charnes_cooper(full: FullDataModel, num: Vector, den: Vector,
                    q: Mapping[Tuple[Fraction, ...], Fraction], sign: int
                    ) -> Optional[Tuple[Fraction, Vector]]:
    """``max sign * (num.p)/(den.p)`` over ``p in M, K p = q, den.p > 0`` via the
    Charnes-Cooper substitution ``y = t p``, ``t = 1/den.p``."""
    n = len(full.cells)
    width = n + 1
    eq, le = _law_rows(full, 0, width, scale_col=n)
    eq.append((list(den) + [Fraction(0)], Fraction(1)))
    for cell, k in full.kernel_rows():
        eq.append((list(k) + [-q.get(cell, Fraction(0))], Fraction(0)))
    res = maximize([sign * v for v in num] + [Fraction(0)], eq=eq, le=le)
    if res.status != OPTIMAL or res.value is None or res.x[n] <= 0:
        return None
    t = res.x[n]
    law = tuple(v / t for v in res.x[:n])
    return Fraction(sign) * res.value, law


def _split(x: Sequence[Fraction], n: int) -> Tuple[Vector, Vector]:
    return tuple(x[:n]), tuple(x[n:2 * n])


@dataclass
class _Decision:
    identification: str
    search_complete: bool
    reason: str
    pair: Optional[Tuple[Vector, Vector]] = None
    search: Dict[str, Any] = field(default_factory=dict)
    conditions: List[Dict[str, Any]] = field(default_factory=list)


def _condition(kind: str, statement: str, origin: str, **extra: Any) -> Dict[str, Any]:
    return {"kind": kind, "statement": statement, "origin": origin, "discharged": False,
            **extra}


def _decide(problem: _Problem) -> _Decision:
    full, target = problem.full, problem.target
    assert full is not None and target is not None
    if full.is_injective():
        # Structural and complete for ANY target: an injective deterministic
        # mechanism makes the full-data law a function of the observed law.
        return _Decision(IDENTIFIED, True, (
            "the observation mechanism is deterministic and injective on the declared "
            "full-data support, so the full-data law, and with it every target, is a "
            "function of the observed law"), search={"structure": "injective_mechanism"})
    n = len(full.cells)
    if n > MAX_LP_CELLS:
        return _Decision(NOT_DECIDED, False, f"the full-data support has {n} cells, above the "
                         f"exact-LP resource limit of {MAX_LP_CELLS}")
    try:
        num, den = target.coefficients()
        if den is None:
            return _decide_linear(full, num)
        return _decide_fractional(full, target, num, den)
    except _Undecided as exc:
        return _Decision(NOT_DECIDED, False, str(exc))
    except LPResourceLimit as exc:
        return _Decision(NOT_DECIDED, False, f"exact LP resource limit: {exc}")


def _member(full: FullDataModel, pair: Tuple[Vector, Vector]) -> bool:
    return not full.membership_failures(pair[0]) and not full.membership_failures(pair[1])


def _decide_linear(full: FullDataModel, c: Vector) -> _Decision:
    res = _pair_lp(full, c, [-v for v in c])
    relaxation = full.has_bilinear
    search = {"structure": "linear", "lp_status": res.status, "relaxation": relaxation}
    if res.status != OPTIMAL or res.value is None:
        return _Decision(NOT_DECIDED, False, f"identification LP status {res.status}",
                         search=search)
    search["lp_value"] = str(res.value)
    if res.value == 0:
        return _Decision(IDENTIFIED, True, (
            "exact LP over the declared polyhedral full-data model"
            + (" (linear relaxation of the bilinear restrictions, which only enlarges it)"
               if relaxation else "")
            + ": max psi(p1) - psi(p2) subject to K p1 = K p2 is 0, so the target is "
              "identified"), search=search)
    pair = _split(res.x, len(full.cells))
    if relaxation and not _member(full, pair):
        return _Decision(NOT_DECIDED, False, (
            "the LP over the linear relaxation found observationally equivalent laws with "
            "different targets, but they violate a declared bilinear restriction; no "
            "witness inside the declared model was found"), search=search)
    return _Decision(NOT_IDENTIFIED, True, (
        f"exact LP value {res.value} > 0 over the declared full-data model"), pair, search)


def _decide_fractional(full: FullDataModel, target: _Target, num: Vector,
                       den: Vector) -> _Decision:
    n = len(full.cells)
    relaxation = full.has_bilinear
    search: Dict[str, Any] = {"structure": "linear_fractional", "relaxation": relaxation}
    conditions: List[Dict[str, Any]] = []
    top = _single_lp(full, den)
    bottom = _single_lp(full, [-v for v in den])
    if top.status != OPTIMAL or bottom.status != OPTIMAL or top.value is None \
            or bottom.value is None:
        raise _Undecided("the denominator's range over the declared model was not computed")
    dmax, dmin = top.value, -bottom.value
    search.update(denominator_min=str(dmin), denominator_max=str(dmax))
    if dmax <= 0:
        raise _Undecided("the target's denominator is never positive on the declared model")
    extra: List[Tuple[List[Fraction], Fraction]] = []
    if dmin <= 0:
        # Search on M_eta = {p in M : den.p >= eta} with eta = dmax / 2. For a
        # LINEAR functional this decides identification on all of M: M_eta
        # contains a relative-interior point of M (between a relative-interior
        # point and the maximiser of den), so M_eta - M_eta spans the same
        # directions ker K ∩ lin(aff M) as M - M. Every pair returned lies in
        # M_eta, where the target is defined.
        conditions.append(_condition(
            "positivity", "the target's denominator is positive (it vanishes or is "
            "negative on part of the declared full-data model, where the target is undefined)",
            "adjudication"))
        eta = dmax / 2
        extra = [([-v for v in den] + [Fraction(0)] * n, -eta),
                 ([Fraction(0)] * n + [-v for v in den], -eta)]
    d_res = _pair_lp(full, den, [-v for v in den], extra)
    if d_res.status != OPTIMAL or d_res.value is None:
        raise _Undecided(f"denominator identification LP status {d_res.status}")
    if d_res.value == 0:
        # The denominator is identified, so psi(p1) - psi(p2) has the sign of
        # num.(p1 - p2) on the positive part: one more LP decides completely.
        res = _pair_lp(full, num, [-v for v in num], extra)
        if res.status != OPTIMAL or res.value is None:
            raise _Undecided(f"identification LP status {res.status}")
        search["lp_value"] = str(res.value)
        if res.value == 0:
            return _Decision(IDENTIFIED, True, (
                "linear-fractional target with an identified, positive denominator: the exact "
                "LP over the declared model gives max num(p1) - num(p2) = 0 subject to "
                "K p1 = K p2, so the target is identified"), search=search,
                conditions=conditions)
        pair = _split(res.x, n)
        if relaxation and not _member(full, pair):
            return _Decision(NOT_DECIDED, False, (
                "the relaxation LP found a pair violating a declared bilinear restriction; "
                "no witness inside the declared model was found"), search=search,
                conditions=conditions)
        return _Decision(NOT_IDENTIFIED, True, (
            f"linear-fractional target with an identified positive denominator; exact LP value "
            f"{res.value} > 0"), pair, search, conditions)
    # Denominator not identified: bounded search. Candidate pairs from the two
    # pair LPs, then Charnes-Cooper extreme values on the fibres they reach.
    candidates: List[Tuple[Vector, Vector]] = []
    for obj in (num, den):
        res = _pair_lp(full, obj, [-v for v in obj], extra)
        if res.status == OPTIMAL:
            candidates.append(_split(res.x, n))
    laws = [p for pair in candidates for p in pair]
    top_law = top.x
    if top_law:
        laws.append(tuple(top_law))
    for law in laws:
        q = full.observe(law)
        hi = _charnes_cooper(full, num, den, q, +1)
        lo = _charnes_cooper(full, num, den, q, -1)
        if hi is not None and lo is not None and hi[0] != lo[0]:
            candidates.append((hi[1], lo[1]))
    for pair in candidates:
        if relaxation and not _member(full, pair):
            continue
        try:
            if target.value(pair[0]) != target.value(pair[1]):
                return _Decision(NOT_IDENTIFIED, True, (
                    "linear-fractional target: a bounded search (pair LPs and Charnes-Cooper "
                    "fibre bounds) exhibited observationally equivalent laws with different "
                    "targets"), pair, search, conditions)
        except (ZeroDivisionError, ValueError, ArithmeticError):
            continue
    return _Decision(NOT_DECIDED, False, (
        "linear-fractional target whose denominator is not identified: the bounded search "
        "found no witness, so identification is not decided"), search=search,
        conditions=conditions)


# ---------------------------------------------------------------------------
# witness and replay
# ---------------------------------------------------------------------------
def _table(full: FullDataModel, masses: Sequence[Fraction]) -> List[Dict[str, Any]]:
    return [{"cell": [str(v) for v in cell], "mass": str(m)}
            for cell, m in zip(full.cells, masses) if m != 0]


def _witness(problem: _Problem, decision: _Decision) -> Dict[str, Any]:
    full, target = problem.full, problem.target
    assert full is not None and target is not None and decision.pair is not None
    p1, p2 = decision.pair
    values = {}
    for name, law in (("p1", p1), ("p2", p2)):
        try:
            values[name] = str(target.value(law))
        except (ZeroDivisionError, ValueError, ArithmeticError):
            values[name] = "UNDEFINED"
    return {
        "schema": WITNESS_SCHEMA,
        "full_data_coordinates": list(full.coordinates),
        "observed_coordinates": list(full.observation.coordinates),
        "laws": {"p1": _table(full, p1), "p2": _table(full, p2)},
        "observed_law": [{"cell": [str(v) for v in cell], "mass": str(m)}
                         for cell, m in full.observe(p1).items()],
        "target_values": values,
        "search": decision.search,
    }


def _parse_law(full: FullDataModel, table: Any) -> Optional[Vector]:
    if not isinstance(table, list):
        return None
    index = {cell: i for i, cell in enumerate(full.cells)}
    masses = [Fraction(0)] * len(full.cells)
    seen = set()
    for row in table:
        if not isinstance(row, dict) or set(row) != {"cell", "mass"}:
            return None
        try:
            cell = tuple(Fraction(str(v)) for v in row["cell"])
            mass = Fraction(str(row["mass"]))
        except (ValueError, ZeroDivisionError, TypeError):
            return None
        if cell not in index or cell in seen:
            return None
        seen.add(cell)
        masses[index[cell]] = mass
    return tuple(masses)


def _parse_observed(full: FullDataModel, table: Any) -> Optional[Dict[Tuple[Fraction, ...],
                                                                       Fraction]]:
    if not isinstance(table, list):
        return None
    out: Dict[Tuple[Fraction, ...], Fraction] = {}
    width = len(full.observation.coordinates)
    for row in table:
        if not isinstance(row, dict) or set(row) != {"cell", "mass"}:
            return None
        try:
            cell = tuple(Fraction(str(v)) for v in row["cell"])
            mass = Fraction(str(row["mass"]))
        except (ValueError, ZeroDivisionError, TypeError):
            return None
        if len(cell) != width or cell in out:
            return None
        out[cell] = mass
    return {cell: mass for cell, mass in sorted(out.items()) if mass != 0}


def _replay(problem: _Problem, rec: Mapping[str, Any]) -> ReplayResult:
    """Recompute everything; never trust a stored value."""
    checks: Dict[str, bool] = {}
    values: Dict[str, str] = {}
    checks["adjudicator_version"] = rec.get("adjudicator_version") == ADJUDICATOR_VERSION
    checks["request_binding"] = rec.get("request_sha256") == problem.request_sha256
    checks["target_binding"] = rec.get("target_sha256") == problem.target_sha256
    checks["model_binding"] = rec.get("model_sha256") == problem.model_sha256
    witness = rec.get("witness")
    ok_witness = isinstance(witness, dict) and witness.get("schema") == WITNESS_SCHEMA
    checks["witness_schema"] = ok_witness
    checks["witness_binding"] = bool(ok_witness) and rec.get("witness_sha256") == witness_digest(
        str(rec.get("request_sha256")), witness)  # type: ignore[arg-type]
    full, target = problem.full, problem.target
    checks["full_data_declared"] = full is not None and target is not None
    p1 = p2 = None
    if ok_witness and full is not None:
        checks["coordinates_match"] = (
            witness.get("full_data_coordinates") == list(full.coordinates)  # type: ignore[union-attr]
            and witness.get("observed_coordinates")  # type: ignore[union-attr]
            == list(full.observation.coordinates))
        laws = witness.get("laws") if isinstance(witness.get("laws"), dict) else {}  # type: ignore[union-attr]
        p1, p2 = _parse_law(full, laws.get("p1")), _parse_law(full, laws.get("p2"))
    checks["cells_valid"] = p1 is not None and p2 is not None
    if p1 is None or p2 is None or full is None or target is None:
        for name in ("masses_nonnegative", "masses_sum_to_one", "laws_in_model",
                     "same_observed_law", "observed_law_matches_record",
                     "target_values_recomputed", "target_values_differ"):
            checks[name] = False
    else:
        checks["masses_nonnegative"] = all(m >= 0 for m in (*p1, *p2))
        checks["masses_sum_to_one"] = sum(p1, Fraction(0)) == 1 and sum(p2, Fraction(0)) == 1
        checks["laws_in_model"] = (not full.membership_failures(p1)
                                   and not full.membership_failures(p2))
        k1, k2 = full.observe(p1), full.observe(p2)
        checks["same_observed_law"] = k1 == k2
        checks["observed_law_matches_record"] = _parse_observed(
            full, witness.get("observed_law")) == k1  # type: ignore[union-attr]
        well_formed = checks["masses_nonnegative"] and checks["masses_sum_to_one"]
        recomputed: List[Optional[Fraction]] = []
        for name, law in (("p1", p1), ("p2", p2)):
            value: Optional[Fraction] = None
            if well_formed:
                try:
                    value = target.value(law)
                except (ZeroDivisionError, ValueError, ArithmeticError):
                    value = None
            values[name] = "UNDEFINED" if value is None else str(value)
            recomputed.append(value)
        recorded = witness.get("target_values")  # type: ignore[union-attr]
        checks["target_values_recomputed"] = (
            None not in recomputed and isinstance(recorded, dict)
            and recorded.get("p1") == values["p1"] and recorded.get("p2") == values["p2"])
        checks["target_values_differ"] = None not in recomputed and recomputed[0] != recomputed[1]
    ok = all(checks.values())
    failed = [name for name, passed in checks.items() if not passed]
    return ReplayResult(ok, checks, values, "" if ok else "failed: " + ", ".join(failed))


def replay_witness(source, record, *, model=None) -> ReplayResult:
    """Replay a NOT_IDENTIFIED witness against ``source`` (a ``ProblemSpec``, or a
    DSL ``Estimand`` together with its ``model``). Recomputes the request,
    target and model hashes, the witness digest, both laws' membership in the
    declared model, ``K p1 = K p2`` and the two target values with the target
    evaluator. ``ok`` only if every check passes."""
    rec = record.to_dict() if isinstance(record, AdjudicationRecord) else dict(record)
    return _replay(_problem_for(source, model), rec)


# ---------------------------------------------------------------------------
# adjudication
# ---------------------------------------------------------------------------
def _record(problem: _Problem, **fields: Any) -> AdjudicationRecord:
    base: Dict[str, Any] = dict(
        mechanism="NONE", scope="NONE", theorem_reference="", witness={}, controls={},
        request_sha256=problem.request_sha256, target_sha256=problem.target_sha256,
        model_sha256=problem.model_sha256)
    base.update(fields)
    return AdjudicationRecord(**base)


def _without_full_data(problem: _Problem) -> AdjudicationRecord:
    conditions = list(problem.target_conditions)
    if problem.prose or problem.prose_kind:
        conditions.insert(0, _condition(
            "identification", PROSE_IDENTIFICATION, "declared_prose",
            assumptions=list(problem.prose),
            note=("" if problem.prose else
                  "the estimand kind is defined by an identification formula and no "
                  "identification assumption is declared")))
        return _record(
            problem, verdict=REGULAR_CANDIDATE_PROCEEDS, identification=ASSUMED_IN_PROSE,
            structural_reason=(
                "no full-data model is declared: the target is derived as a functional of "
                "the observed-data law, and its identification with any other quantity rests "
                "on declarations that are not checked"),
            open_conditions=tuple(conditions), search_complete=False)
    return _record(
        problem, verdict=REGULAR_CANDIDATE_PROCEEDS, identification=OBSERVED_DATA_TARGET,
        structural_reason=("no full-data model is declared: the target is a functional of the "
                           "observed-data law"),
        open_conditions=tuple(conditions), search_complete=True)


def _adjudicate(problem: _Problem) -> AdjudicationRecord:
    if problem.full is None:
        return _without_full_data(problem)
    decision = _decide(problem)
    conditions = list(problem.target_conditions) + decision.conditions
    if decision.identification == IDENTIFIED:
        return _record(problem, verdict=REGULAR_CANDIDATE_PROCEEDS, identification=IDENTIFIED,
                       structural_reason=decision.reason, open_conditions=tuple(conditions),
                       search_complete=True, controls={"search": decision.search})
    if decision.identification == NOT_DECIDED:
        conditions.insert(0, _condition(
            "identification_undecided",
            "identification on the declared full-data model was not decided: "
            + decision.reason + "; no witness is claimed", "adjudication"))
        return _record(problem, verdict=REGULAR_CANDIDATE_PROCEEDS, identification=NOT_DECIDED,
                       structural_reason=decision.reason, open_conditions=tuple(conditions),
                       search_complete=False, controls={"search": decision.search})
    witness = _witness(problem, decision)
    values = witness["target_values"]
    candidate = _record(
        problem, verdict=NOT_IDENTIFIED, identification=NOT_IDENTIFIED,
        mechanism="OBSERVATIONALLY_EQUIVALENT_LAWS", scope="DECLARED_MODEL",
        structural_reason=(
            "two laws of the declared full-data model induce the same observed law but give "
            f"target values {values['p1']} and {values['p2']} ({decision.reason})"),
        theorem_reference=THEOREM_REFERENCE, open_conditions=tuple(conditions),
        search_complete=decision.search_complete, witness=witness,
        witness_sha256=witness_digest(problem.request_sha256, witness))
    replay = _replay(problem, candidate.to_dict())
    controls = {"replay": replay.to_dict()}
    if replay.ok:
        return _record(problem, **{**_fields(candidate), "controls": controls})
    # Fail-closed: nothing is claimed about identification; the unreplayed
    # witness is kept only so the failure can be diagnosed.
    return _record(problem, **{**_fields(candidate), "verdict": WITNESS_REPLAY_FAILED,
                               "identification": NOT_DECIDED, "mechanism": "NONE",
                               "scope": "NONE", "search_complete": False,
                               "theorem_reference": "", "controls": controls,
                               "structural_reason": "the identification witness did not "
                               f"replay ({replay.reason}); fail-closed"})


def _fields(record: AdjudicationRecord) -> Dict[str, Any]:
    names = ("verdict", "identification", "mechanism", "scope", "structural_reason",
             "theorem_reference", "open_conditions", "search_complete", "witness",
             "controls", "witness_sha256")
    return {name: getattr(record, name) for name in names}


def _unreadable(kind: str, exc: Exception) -> AdjudicationRecord:
    """An input without a full-data model whose adjudication record could not
    be assembled: it proceeds as it would without adjudication, with that fact
    recorded. Never used for a declared full-data model, where the error
    propagates."""
    empty = _sha({"uncanonicalisable": kind})
    problem = _Problem(empty, empty, empty, None, None)
    record = _without_full_data(problem)
    return _record(problem, **{**_fields(record), "open_conditions": record.open_conditions
                               + (_condition("adjudication_incomplete",
                                             f"the adjudication input could not be read: "
                                             f"{type(exc).__name__}", "adjudication"),)})


def adjudicate(spec) -> AdjudicationRecord:
    """Adjudicate a validated typed :class:`~autoeif.spec.ProblemSpec`.

    Without ``model.full_data`` the record is informational only (the run
    proceeds unchanged); with it, errors are not swallowed."""
    if getattr(spec.model, "full_data", None) is None:
        try:
            problem = _typed_problem(spec)
        except Exception as exc:  # noqa: BLE001 -- inputs without a full-data model proceed unchanged
            return _unreadable(type(spec).__name__, exc)
        return _adjudicate(problem)
    return _adjudicate(_typed_problem(spec))


def adjudicate_dsl(estimand, model) -> AdjudicationRecord:
    """Adjudicate an explicit DSL estimand under its declared model. Never
    raises for a model without full_data; a refusal is returned, not raised."""
    if getattr(model, "full_data", None) is not None:
        return _adjudicate(_dsl_problem(estimand, model))
    try:
        problem = _dsl_problem(estimand, model)
    except Exception as exc:  # noqa: BLE001 -- inputs without a full-data model proceed unchanged
        return _unreadable(type(estimand).__name__, exc)
    return _adjudicate(problem)


def raise_for_stopping_verdict(record: AdjudicationRecord) -> None:
    if record.verdict == NOT_IDENTIFIED:
        raise AdjudicatedRefusal(record)
    if record.verdict == WITNESS_REPLAY_FAILED:
        raise AdjudicationReplayFailed(record)


def candidate_route_limitation(record: AdjudicationRecord,
                               full: Optional[FullDataModel]) -> str:
    """Why no candidate may be built although the adjudicator did not stop.

    With a declared full-data model, the ordinary derivation differentiates the
    target over the OBSERVED coordinates in an unrestricted model. That is the
    right object only for an unrestricted identity observation; otherwise the
    observed-data identifying functional and the induced observed model's
    tangent space are not constructed."""
    if full is None or record.verdict in STOPPING_VERDICTS:
        return ""
    if full.is_identity() and not full.restrictions:
        return ""
    status = ("identified" if record.identification == IDENTIFIED
              else "not decided (identification open)")
    return (f"full-data target {status} on the declared model; the observed-data identifying "
            "functional and the induced observed model's tangent space are not constructed, "
            "so no candidate is derived")


# ---------------------------------------------------------------------------
# sharp identified set at a declared observed law
# ---------------------------------------------------------------------------
def _observed_vector(full: FullDataModel, observed) -> Dict[Tuple[Fraction, ...], Fraction]:
    coords = tuple(observed.coords)
    if set(coords) != set(full.observation.coordinates) or len(coords) != len(set(coords)):
        raise ValueError("the observed law must be over exactly the observed coordinates")
    order = [coords.index(name) for name in full.observation.coordinates]
    probs = [Fraction(p) for p in observed.probs]
    if any(p < 0 for p in probs) or sum(probs, Fraction(0)) != 1:
        raise ValueError("the observed law must be an exact probability vector")
    q: Dict[Tuple[Fraction, ...], Fraction] = {}
    for point, p in zip(observed.support, probs):
        cell = tuple(Fraction(point[i]) for i in order)
        q[cell] = q.get(cell, Fraction(0)) + p
    image = set(full.image_cells())
    if any(p and cell not in image for cell, p in q.items()):
        raise ValueError("the observed law charges a cell outside the image of the mechanism")
    return q


def identified_set(spec, observed) -> IdentifiedSet:
    """Sharp bounds ``min/max psi(p)`` over ``{p in M : K p = q}`` at a declared
    observed law ``q`` (exact LP; Charnes-Cooper for a linear-fractional
    target). Raises ``ValueError`` when ``q`` is not an observed law of ``M``."""
    problem = _typed_problem(spec)
    full, target = problem.full, problem.target
    if full is None or target is None:
        raise ValueError("an identified set needs a declared full-data model")
    q = _observed_vector(full, observed)
    try:
        num, den = target.coefficients()
    except _Undecided as exc:
        raise ValueError(f"identified set unavailable: {exc}") from exc
    if den is None:
        hi = _single_lp(full, num, q)
        lo = _single_lp(full, [-v for v in num], q)
        if hi.status != OPTIMAL or lo.status != OPTIMAL or hi.value is None or lo.value is None:
            raise ValueError("the observed law is not attained by the declared model")
        return IdentifiedSet(-lo.value, hi.value, not full.has_bilinear, tuple(lo.x), tuple(hi.x))
    up = _charnes_cooper(full, num, den, q, +1)
    down = _charnes_cooper(full, num, den, q, -1)
    if up is None or down is None:
        raise ValueError("the observed law is not attained with a positive denominator")
    return IdentifiedSet(down[0], up[0], not full.has_bilinear, down[1], up[1])


# ---------------------------------------------------------------------------
# open conditions (denominators, positivity, domains)
# ---------------------------------------------------------------------------
def _render(node, definitions: Mapping[str, Any]) -> str:
    if node.op == "const":
        return str(node.value)
    if node.op in ("coord", "ref", "parameter"):
        return node.name
    if node.op == "pow":
        return f"({_render(node.args[0], definitions)})^{node.power}"
    if node.op == "expectation":
        return f"E_{node.law}[{_render(node.args[0], definitions)}; over {', '.join(node.over)}]"
    if node.op == "conditional_expectation":
        return f"E_P[{_render(node.args[0], definitions)} | {', '.join(node.given)}]"
    sign = {"add": " + ", "sub": " - ", "mul": " * ", "div": " / "}.get(node.op)
    if sign is None:
        return node.op + "(" + ", ".join(_render(a, definitions) for a in node.args) + ")"
    return "(" + sign.join(_render(a, definitions) for a in node.args) + ")"


def _program_conditions(program) -> Tuple[Dict[str, Any], ...]:
    """Target-level open conditions read off the program (never a candidate)."""
    definitions = dict(program.definitions)
    out: List[Dict[str, Any]] = []
    seen = set()
    for root in (program.body, *definitions.values()):
        stack = [root]
        while stack:
            node = stack.pop()
            if node.op == "div":
                statement = (f"{_render(node.args[1], definitions)} != 0 wherever the target "
                             "evaluates it (quotient denominator)")
                kind = "nonzero_denominator"
            elif node.op == "conditional_expectation":
                statement = (f"P({', '.join(node.given)} = the conditioning values) > 0 for "
                             "every conditioning cell the target reaches (positivity)")
                kind = "positivity"
            elif node.op == "pow" and node.power < 0:
                statement = (f"{_render(node.args[0], definitions)} != 0 wherever the target "
                             "evaluates it (negative power)")
                kind = "nonzero_denominator"
            else:
                statement = ""
                kind = ""
            if statement and statement not in seen:
                seen.add(statement)
                out.append(_condition(kind, statement, "target_program"))
            stack.extend(reversed(node.args))
    return tuple(out)


_SINK: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar(
    "autoeif_adjudication_open_condition_sink", default=None)


@contextmanager
def open_condition_sink() -> Iterator[List[Dict[str, Any]]]:
    """Collect the open conditions of every :func:`autoeif.derive` call inside."""
    sink: List[Dict[str, Any]] = []
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


def merge_open_conditions(*groups: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], ...]:
    out: List[Dict[str, Any]] = []
    index: Dict[Tuple[str, str], int] = {}
    for group in groups:
        for condition in group or ():
            key = (str(condition.get("kind")), str(condition.get("statement")))
            if key in index:
                existing = out[index[key]]
                origins = existing.get("origins") or [existing.get("origin")]
                new = condition.get("origin")
                if new not in origins:
                    existing = {**existing, "origins": [*origins, new]}
                    out[index[key]] = existing
                continue
            index[key] = len(out)
            out.append(dict(condition))
    return tuple(out)


def _density_like(base, density_names: frozenset) -> bool:
    """Whether ``base`` IS a density or probability head (or a positive multiple
    or product of such heads), so that being a valid denominator means being
    positive. An expression merely CONTAINING a density -- the lowered ``E[Z]``
    is an integral of ``z f_Z(z)`` -- is only required to be nonzero."""
    import sympy as sp

    from .dsl import Density, Prob
    from .symbols import all_nuisance_atoms

    registry = all_nuisance_atoms()

    def head(factor) -> bool:
        if not isinstance(factor, sp.Function):
            return False
        name = getattr(factor.func, "__name__", "")
        if name == "f" or name.startswith("f_") or name in density_names:
            return True
        nuisance = registry.get(type(factor))
        return nuisance is not None and isinstance(getattr(nuisance, "expr", None),
                                                   (Prob, Density))

    for factor in (base.args if isinstance(base, sp.Mul) else (base,)):
        if factor.is_number:
            if factor.is_positive:
                continue
            return False
        if isinstance(factor, sp.Pow) and factor.exp.is_number:
            factor = factor.base
        if not head(factor):
            return False
    return True


def expression_open_conditions(expr, *, origin: str,
                               density_names: Sequence[str] = ()) -> Tuple[Dict[str, Any], ...]:
    """Every quotient denominator / fractional-power base in ``expr``: a
    positivity condition when it is a density or probability head (or when a
    negative fractional power needs it), a nonzero-denominator condition
    otherwise, and a domain condition for a positive fractional power.
    Recorded, never discharged."""
    import sympy as sp

    if expr is None or not isinstance(expr, sp.Basic):
        return ()
    names = frozenset(density_names)
    out: List[Dict[str, Any]] = []
    seen = set()
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Pow) or not node.exp.is_number:
            continue
        base = node.base
        if node.exp.is_negative:
            if not node.exp.is_integer or _density_like(base, names):
                kind, statement = "positivity", f"{sp.sstr(base)} > 0"
            else:
                kind, statement = "nonzero_denominator", f"{sp.sstr(base)} != 0"
        elif not node.exp.is_integer:
            kind, statement = "domain", f"{sp.sstr(base)} >= 0 (fractional power)"
        else:
            continue
        if statement in seen:
            continue
        seen.add(statement)
        out.append(_condition(kind, statement, origin))
        if len(out) >= MAX_OPEN_CONDITIONS:
            out.append(_condition("collection_truncated", "further denominators were not "
                                  "recorded (resource limit)", origin))
            break
    return tuple(out)


def derivation_open_conditions(result) -> Tuple[Dict[str, Any], ...]:
    """Denominator/positivity conditions of a derivation: its lowered target,
    compiled derivative and returned expression. Unconditional reporting
    (see docs/trust-model.md); verdicts are unchanged."""
    names = tuple(str(n) for n in (getattr(result, "density_bindings", None) or {}))
    groups = []
    for origin, attr in (("lowered_target", "lowered"), ("compiled_derivative", "derivative"),
                         ("compiled_derivative", "compiled_derivative"), ("candidate", "raw")):
        groups.append(expression_open_conditions(getattr(result, attr, None), origin=origin,
                                                 density_names=names))
    return merge_open_conditions(*groups)


def attach_open_conditions(result, record: Optional[AdjudicationRecord] = None):
    """Set ``result.open_condition_records`` (and ``result.adjudication``) and publish
    the conditions to an active :func:`open_condition_sink`."""
    try:
        collected = derivation_open_conditions(result)
    except Exception as exc:  # noqa: BLE001 -- reporting must never change a result
        collected = (_condition("collection_incomplete",
                                f"denominator collection failed: {type(exc).__name__}",
                                "derivation"),)
    pre = tuple(record.open_conditions) if record is not None else ()
    conditions = merge_open_conditions(pre, collected)
    try:
        result.open_condition_records = conditions
        if record is not None:
            result.adjudication = record
    except (AttributeError, TypeError):  # a result type without these fields
        pass
    sink = _SINK.get()
    if sink is not None:
        sink.extend(conditions)
    return result
