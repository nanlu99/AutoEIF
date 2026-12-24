"""Conditional (DECLARED) certificate for a declared-DAG blockwise projection.

A factorised model that declares conditional independences compiles to the DAG
tangent ``T = span ⋃_j B(v_j | pa_j)`` over its free factors, and the pipeline's
closed-form projection (``project_symbolic.project_factorized``) returns

    Σ_j (E[φ | σ(pa_j, v_j)] − E[φ | σ(pa_j)]).

This module binds that exact candidate IR and the SEPARATELY retained compiled
derivative ``h`` to ``AutoEIF.DAGTangent.dag_projection_isEIF``
(``lean/proofs/DAGTangent.lean``). The certificate:

* recomputes nothing from the candidate: ``hRepr`` is rendered from the retained
  derivative node, the block σ-algebras from the compiled factorisation, and the
  kernel must prove that the displayed candidate EQUALS the blockwise projection
  of ``hRepr`` (``candidate_raw_eq``); a candidate that is not that projection
  (for example the unprojected ``IF_np``) has no proof;
* takes every declared independence the proof needs as an explicit hypothesis
  (``MarkovClause``: for every event B of v_k, ``P(B | v₀…v_{k−1}) = P(B | pa_k)``),
  never as something proved or checked;
* takes coordinate measurability, square integrability of ``hRepr`` and the
  non-vanishing of closed or observation-dependent denominators as explicit
  hypotheses; support positivity for denominators under counting binders and
  well-definedness/absolute summability of the source expressions remain reported
  domain obligations, not consequences of ``MemLp hRepr`` or the geometric proof;
* proves every σ-algebra containment it needs from the coordinate tuples
  (``comap_le_comap_of_comp``, ``comap_pair_le_sup``); none is assumed.

The scope is CONDITIONAL: ``tangent_connection = DECLARED``. The tangent is the
declared geometric span of the conditional-mean-zero blocks; that its elements are
model scores (attainability) and that their closure is this span are not proved,
and the declared independences are hypotheses. A certificate here is therefore
never a full-model efficiency claim (``failure_taxonomy``/``execution`` classify a
DECLARED scope as CONDITIONAL).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from ..density_binding import JOINT
from ..ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    candidate_hash,
)
from ..model_compiler import FactorizedTangent
from ..project_symbolic import project_factorized
from ..spec import ProblemSpec
from .config import STATLEAN_REV
from .functional_codegen import proof_source, proof_sources_available
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_expr, lean_lambda, provenance_block
from .prelude_pin import inline_prelude
from .routes import GeneratedArtifact, Route
from .scope import ProofScope

_PROOFS = ("Projection.lean", "FactorizedTangent.lean", "DAGTangent.lean")
_NAMESPACE = "AutoEIF.Generated"
_LIB = "AutoEIF.DAGTangent"
_UNIVERSALS = "∀ {Ω : Type*} [m₀ : MeasurableSpace Ω]"
_LAW = "(P : Measure Ω) [IsProbabilityMeasure P]"
ROUTE_NAME = "dag_block_projection"


# ---------------------------------------------------------------------------
# Applicability
# ---------------------------------------------------------------------------
def _model_reason(spec: ProblemSpec) -> str:
    if spec.model.kind != "factorized":
        return "the DAG route requires a compiled factorized model"
    if spec.estimand.kind != "expression":
        return ("the DAG route is wired for typed expression estimands only; "
                f"estimand kind {spec.estimand.kind!r} keeps its own route")
    tangent = spec.model.tangent
    if not isinstance(tangent, FactorizedTangent):
        return "the DAG route requires a compiled factorized tangent"
    if not tangent.independences:
        return ("the factorisation declares no conditional independence; a full "
                "conditioning chain belongs to the retained-chain route")
    if any(f.status not in {"known", "unrestricted"} for f in tangent.factors):
        return "parametric factor blocks (finite score spans) have no DAG-block proof"
    if not any(f.status == "unrestricted" for f in tangent.factors):
        return "no factor is free: the declared tangent is {0}"
    return ""


_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _discrete(spec: ProblemSpec) -> frozenset:
    try:
        return frozenset(spec.model.discrete_coordinates)
    except Exception:  # noqa: BLE001 -- a model without the record has no discrete coordinate
        return frozenset()


def _ir_reason(spec: ProblemSpec, node: IRNode, label: str, *, conditional: bool) -> str:
    """The IR the certificate can render: arithmetic over coordinates, indicators of
    coordinate levels, expectations, elementary event-conditional expectations of
    declared-discrete coordinates, and (for the candidate) conditional expectations
    given declared coordinates."""
    observation = set(spec.model.observation)
    discrete = _discrete(spec)
    joint: List[object] = []
    stack: List[Tuple[IRNode, Tuple[str, ...]]] = [(node, ())]
    while stack:
        current, scope = stack.pop()
        if isinstance(current, RawIntegral):
            if (current.reference_measure != "counting" or current.lower is not None
                    or current.upper is not None or current.finite_domain is not None
                    or current.domain != "declared_coordinate_domain"):
                return (f"{label} has a raw integral that is not an unbounded counting sum "
                        "over a declared coordinate's domain")
            if current.coordinate not in observation or current.coordinate not in discrete:
                return f"{label} sums over a coordinate not declared discrete"
            if not _IDENT.fullmatch(current.binder) or current.binder in scope:
                return f"{label} has a raw binder that is not a fresh plain identifier"
            stack.append((current.body, scope + (current.binder,)))
            continue
        if isinstance(current, RawBound):
            if current.binder not in scope:
                return f"{label} has a raw bound variable outside its binder"
            continue
        if isinstance(current, RawDensity):
            binding = current.binding
            if (current.source_law != "P" or binding != current.source_binding
                    or binding.role != JOINT
                    or set(binding.coordinates) != observation
                    or len(binding.coordinates) != len(observation)
                    or any(m != "discrete" for m in binding.modality)
                    or any(m != "counting" for m in binding.reference_measure())
                    or not _IDENT.fullmatch(binding.name)):
                return (f"{label} reads a raw density other than the current-law joint pmf "
                        "over every declared-discrete coordinate")
            if joint and joint[0] != binding:
                return f"{label} mixes more than one raw density binding"
            joint[:] = [binding]
            stack.extend((arg, scope) for arg in current.args)
            continue
        if isinstance(current, (Const, Obs, Add, Mul, Expectation)):
            if isinstance(current, Obs) and current.name not in observation:
                return f"{label} mentions an undeclared observation coordinate"
            stack.extend((child, scope) for child in current.children())
            continue
        if isinstance(current, Pow):
            if current.exp < 0 and not isinstance(current.base,
                                                  (Expectation, EventCondExp, RawIntegral)):
                return (f"{label} has a negative power of a term other than an expectation "
                        "or a counting sum; only those are divided by, with their "
                        "non-vanishing stated as a hypothesis")
            stack.extend((child, scope) for child in current.children())
            continue
        if isinstance(current, Indicator):
            if not isinstance(current.target, Obs) or current.target.name not in observation:
                return f"{label} has an indicator of something other than a declared coordinate"
            continue
        if isinstance(current, EventCondExp):
            if current.given:
                return (f"{label} has an event-conditional expectation that also conditions "
                        "on coordinates; only the elementary E[body | events] is rendered")
            for coord, value in current.events:
                if coord not in observation or coord not in discrete:
                    return (f"{label} conditions on the event {coord} = … of a coordinate not "
                            "declared discrete; the elementary ratio is that conditional "
                            "expectation only for a positive-mass level")
                if not isinstance(value, Const):
                    return f"{label} has an event level that is not a constant"
            stack.append((current.body, scope))
            continue
        if conditional and isinstance(current, CondExp):
            if not set(current.given) <= observation:
                return f"{label} conditions on an undeclared observation coordinate"
            stack.append((current.body, scope))
            continue
        return f"{label} contains unsupported IR {type(current).__name__}"
    return ""


def _projected_body(spec: ProblemSpec, candidate: IRNode) -> Tuple[Optional[IRNode], str]:
    """The ``h`` of a candidate of the blockwise form Σ_j (E[h | K_j] − E[h | G_j]).

    This is a SHAPE condition, read from the compiled factorisation: the candidate
    must be exactly the closed form ``project_factorized`` emits for some single
    ``h``. Whether ``h`` is the compiled derivative is not decided here; the kernel
    decides it (``candidate_raw_eq`` folds the independently rendered derivative).
    An unprojected influence function is not of this form and is refused.
    """
    bodies: List[IRNode] = []
    stack = [candidate]
    while stack:
        node = stack.pop()
        if isinstance(node, (CondExp, Expectation)):
            if node.body not in bodies:
                bodies.append(node.body)
            continue
        if isinstance(node, (Add, Mul)):
            stack.extend(node.children())
    if len(bodies) != 1:
        return None, ("the candidate is not of the blockwise-projection form "
                      "Σ_j (E[h | σ(pa_j, v_j)] − E[h | σ(pa_j)]) for a single h "
                      f"({len(bodies)} distinct averaged bodies at top level); an "
                      "unprojected influence function is not in the declared DAG tangent")
    projection = project_factorized(spec.model.tangent, bodies[0])
    if projection.node is None or projection.node != candidate:
        return None, ("the candidate is not exactly the blockwise projection the compiled "
                      "factorisation emits for its averaged body (block sets, signs or "
                      "terms differ)")
    return bodies[0], ""


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _level(value: IRNode) -> Fraction:
    """An event level; admission (``_ir_reason``) guarantees it is a constant."""
    if not isinstance(value, Const):
        raise LeanRenderError(f"event level {value} is not a constant")
    return value.value


#: The Lean name of the joint pmf a raw counting derivative reads (bound by `hpmf`).
PMF = "fjoint"


class _DAGCoords(CoordMap):
    """Coordinates as stable aliases ``c0 c1 …``; an elementary event-conditional
    expectation ``E[body | X = x, …]`` (declared-discrete levels, no conditioning
    coordinates) as the ratio ``E[1{X = x}·body] / P(X = x)``; raw counting IR
    literally: ``∫ g d(counting)`` over a declared-discrete coordinate as the `tsum`
    ``∑' b, g b`` and the joint pmf ``f`` as the function parameter ``fjoint``,
    which the theorem binds to ``P`` by ``hpmf``."""

    def __init__(self, obs: Dict[str, str]):
        super().__init__(obs=obs, event=self._event)
        self.raw = self._raw

    def _raw(self, node: IRNode, omega: str) -> str:
        if isinstance(node, RawBound):
            return node.binder
        if isinstance(node, RawIntegral):
            body = lean_expr(node.body, omega=omega, coords=self)
            return f"(∑' ({node.binder} : ℝ), {body})"
        if isinstance(node, RawDensity):
            args = " ".join(lean_expr(a, omega=omega, coords=self) for a in node.args)
            return f"({PMF} {args})"
        raise LeanRenderError(f"no raw rendering for {type(node).__name__}")

    def _indicator(self, coord: str, value: Fraction, omega: str) -> str:
        return f"(if {self.render_obs(coord, omega)} = {_rat(value)} then (1 : ℝ) else (0 : ℝ))"

    def _event(self, node: EventCondExp, omega: str) -> str:
        inner = omega + "'"
        ind = " * ".join(self._indicator(c, _level(v), inner) for c, v in node.events)
        body = lean_expr(node.body, omega=inner, coords=self)
        return f"((∫ {inner}, {ind} * {body} ∂P) / (∫ {inner}, {ind} ∂P))"


@dataclass(frozen=True)
class _Layout:
    names: Tuple[str, ...]          # observation coordinates, sorted
    alias: Dict[str, str]           # name -> c<i>
    order: Tuple[str, ...]          # topological (factor) order
    parents: Tuple[Tuple[str, ...], ...]   # G_j coordinates (sorted)
    reads: Tuple[Tuple[str, ...], ...]     # K_j coordinates (sorted)
    retained: Tuple[int, ...]       # free factor indices
    clauses: Tuple[int, ...]        # retained indices whose pa_j ≠ predecessors
    hterm: str
    denominators: Tuple[str, ...]
    mapping: CoordMap
    pmf: Tuple[str, ...] = ()      # joint pmf coordinates, in its argument order

    @property
    def coords(self) -> str:
        return " ".join(self.alias[n] for n in self.names)

    @property
    def hcoords(self) -> str:
        """Arguments of ``hRepr``: the coordinates and, for raw counting IR, the pmf."""
        return self.coords + (f" {PMF}" if self.pmf else "")

    @property
    def hbase(self) -> str:
        if not self.pmf:
            return self.base
        arrow = " → ".join(["ℝ"] * (len(self.pmf) + 1))
        return f"{self.base} ({PMF} : {arrow})"

    @property
    def pmf_binder(self) -> str:
        """``hpmf``: the pmf the raw IR reads IS the joint pmf of the coordinates under P."""
        xs = [f"x{i}" for i in range(len(self.pmf))]
        point = "(" + ", ".join(xs) + ")" if len(xs) > 1 else xs[0]
        ptype = " × ".join(["ℝ"] * len(xs))
        tup = self.tuple_body_ordered(self.pmf)
        return (f"(hpmf : ∀ {' '.join(xs)} : ℝ, {PMF} {' '.join(xs)} = "
                f"(P ((fun ω => {tup}) ⁻¹' ({{{point}}} : Set ({ptype})))).toReal)")

    def tuple_body_ordered(self, coords: Sequence[str], binder: str = "ω") -> str:
        parts = [self.mapping.render_obs(c, binder) for c in coords]
        return parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")"

    @property
    def size(self) -> int:
        return len(self.order)

    def history(self, j: int) -> Tuple[str, ...]:
        return tuple(sorted(self.order[:j]))

    def var(self, j: int) -> Tuple[str, ...]:
        return (self.order[j],)

    # -- σ-algebras -------------------------------------------------------
    def tuple_body(self, coords: Sequence[str], binder: str = "ω") -> str:
        """The coordinate tuple exactly as ``CoordMap.render_sigma`` spells it."""
        parts = [self.mapping.render_obs(c, binder) for c in sorted(coords)]
        return parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")"

    def tuple_fn(self, coords: Sequence[str]) -> str:
        return f"(fun ω => {self.tuple_body(coords)})"

    def sigma(self, coords: Sequence[str], binder: str = "ω") -> str:
        if not coords:
            return "(⊥ : MeasurableSpace Ω)"
        return self.mapping.render_sigma(tuple(sorted(coords)), binder)

    def family(self, sets: Sequence[Tuple[str, ...]]) -> str:
        body = "(⊥ : MeasurableSpace Ω)"
        for j in range(len(sets) - 1, -1, -1):
            body = f"if j = {j} then {self.sigma(sets[j])} else {body}"
        return f"fun j => {body}"

    @property
    def histories(self) -> Tuple[Tuple[str, ...], ...]:
        return tuple(self.history(j) for j in range(self.size))

    @property
    def variables(self) -> Tuple[Tuple[str, ...], ...]:
        return tuple(self.var(j) for j in range(self.size))

    @property
    def retained_set(self) -> str:
        return "{" + ", ".join(str(j) for j in self.retained) + "}"

    # -- binders ----------------------------------------------------------
    @property
    def base(self) -> str:
        return f"{_LAW} ({self.coords} : Ω → ℝ)"

    @property
    def measurability(self) -> str:
        return " ".join(f"(h{self.alias[n]} : Measurable {self.alias[n]})" for n in self.names)

    @property
    def meas_args(self) -> str:
        return " ".join(f"h{self.alias[n]}" for n in self.names)

    def clause_type(self, k: int) -> str:
        return (f"{_LIB}.MarkovClause P {self.sigma(self.parents[k])} "
                f"{self.sigma(self.history(k))} {self.sigma(self.var(k))}")

    @property
    def clause_binders(self) -> str:
        return " ".join(f"(hci{k} : {self.clause_type(k)})" for k in self.clauses)

    @property
    def clause_args(self) -> str:
        return " ".join(f"hci{k}" for k in self.clauses)

    @property
    def denominator_binders(self) -> str:
        return " ".join(f"(hden{i} : {d})" for i, d in enumerate(self.denominators))

    @property
    def binders(self) -> str:
        parts = [self.hbase, f"(hh : MemLp (hRepr P {self.hcoords}) 2 P)", self.measurability]
        if self.clauses:
            parts.append(self.clause_binders)
        if self.pmf:
            parts.append(self.pmf_binder)
        if self.denominators:
            parts.append(self.denominator_binders)
        return "\n    ".join(parts)

    @property
    def cand_args(self) -> str:
        return f"P {self.hcoords} hh {self.meas_args}"


def _sorted_names(spec: ProblemSpec) -> Tuple[str, ...]:
    return tuple(sorted(spec.model.observation))


def _depends_on_observation(node: IRNode) -> bool:
    """Does ``node`` read the current observation (outside a closed average)?"""
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (Expectation, EventCondExp)):
            continue
        if isinstance(current, (Obs, CondExp)):
            return True
        stack.extend(current.children())
    return False


def _bound_inside(node: IRNode) -> bool:
    """Does ``node`` read a counting-sum binder it does not itself bind (one of an
    ENCLOSING sum)?"""
    stack: List[Tuple[IRNode, Tuple[str, ...]]] = [(node, ())]
    while stack:
        current, scope = stack.pop()
        if isinstance(current, RawBound) and current.binder not in scope:
            return True
        if isinstance(current, RawIntegral):
            stack.append((current.body, scope + (current.binder,)))
            continue
        stack.extend((child, scope) for child in current.children())
    return False


def _denominators(derivative: IRNode, mapping: CoordMap) -> Tuple[str, ...]:
    """Every quantity the derivative IR divides by, as the proposition stating it is
    nonzero: ``D ≠ 0`` for a constant (an expectation, an event mass, a closed counting
    sum), ``∀ᵐ ω ∂P, D ω ≠ 0`` for one that reads the observation (a counting sum at
    the observed coordinates). These are the IR's own domain obligations, surfaced in
    the statement and never used by the proof. A denominator that reads a counting-sum
    binder (a cell mass inside an outer sum) has no faithful closed statement here --
    its obligation holds on the support only -- so it is recorded in the assumptions
    instead (``_has_bound_denominator``)."""
    out: List[str] = []
    stack = [derivative]
    while stack:
        node = stack.pop()
        if isinstance(node, Pow) and node.exp < 0 and not _bound_inside(node.base):
            term = lean_expr(node.base, omega="ω", coords=mapping)
            if _depends_on_observation(node.base):
                term = f"∀ᵐ ω ∂P, {term} ≠ 0"
            else:
                term = f"{term} ≠ 0"
            if _alpha_key(term) not in {_alpha_key(t) for t in out}:
                out.append(term)
        if isinstance(node, EventCondExp):
            inner = "ω'"
            ind = " * ".join(
                f"(if {mapping.render_obs(c, inner)} = {_rat(_level(v))} "
                "then (1 : ℝ) else (0 : ℝ))" for c, v in node.events)
            term = f"(∫ ω', {ind} ∂P) ≠ 0"
            if term not in out:
                out.append(term)
        stack.extend(node.children())
    return tuple(out)


def _alpha_key(term: str) -> str:
    """``term`` with counting-sum binder names replaced positionally, so alpha-equivalent
    denominators are stated once."""
    names: Dict[str, str] = {}

    def rename(match: "re.Match[str]") -> str:
        return names.setdefault(match.group(0), f"β{len(names)}")
    return re.sub(r"\bb\d+\b", rename, term)


def _has_bound_denominator(derivative: IRNode) -> bool:
    stack = [derivative]
    while stack:
        node = stack.pop()
        if isinstance(node, Pow) and node.exp < 0 and _bound_inside(node.base):
            return True
        stack.extend(node.children())
    return False


def _layout(spec: ProblemSpec, derivative: IRNode) -> _Layout:
    tangent = spec.model.tangent
    names = _sorted_names(spec)
    alias = {name: f"c{j}" for j, name in enumerate(names)}
    mapping = _DAGCoords({name: f"({a} {{o}})" for name, a in alias.items()})
    hterm = lean_lambda(derivative, coords=mapping)
    parents, reads = [], []
    for j in range(len(tangent.factors)):
        r, g = tangent._block_sets(j)
        parents.append(tuple(sorted(g)))
        reads.append(tuple(sorted(r)))
    retained = tuple(j for j, f in enumerate(tangent.factors) if f.status == "unrestricted")
    order = tuple(tangent.order)
    clauses = tuple(k for k in retained
                    if tuple(sorted(parents[k])) != tuple(sorted(order[:k])))
    pmf: Tuple[str, ...] = ()
    stack = [derivative]
    while stack:
        node = stack.pop()
        if isinstance(node, RawDensity):
            pmf = tuple(node.binding.coordinates)
            break
        stack.extend(node.children())
    return _Layout(names, alias, order, tuple(parents), tuple(reads), retained, clauses,
                   hterm, _denominators(derivative, _DAGCoords(mapping.obs)), mapping, pmf)


# ---------------------------------------------------------------------------
# Generated proof terms for σ-algebra containments
# ---------------------------------------------------------------------------
def _path(n: int, i: int) -> List[str]:
    """Projections reaching component ``i`` of a right-nested ``n``-tuple."""
    out: List[str] = []
    while n > 1:
        if i == 0:
            out.append("1")
            return out
        out.append("2")
        n, i = n - 1, i - 1
    return out


def _tuple_type(n: int) -> str:
    return " × ".join(["ℝ"] * n)


def _proj_lambda(src: Sequence[str], tgt: Sequence[str]) -> Tuple[str, str]:
    """``fun q => (…)`` selecting ``tgt`` from the tuple of ``src`` and its
    measurability term."""
    comps, meas = [], []
    for name in tgt:
        path = _path(len(src), list(src).index(name))
        comps.append("q" + "".join(f".{p}" for p in path))
        meas.append("measurable_id" + "".join(".fst" if p == "1" else ".snd" for p in path))
    lam = comps[0] if len(comps) == 1 else "(" + ", ".join(comps) + ")"
    term = meas[-1]
    for m in reversed(meas[:-1]):
        term = f"({m}.prodMk {term})"
    return f"(fun q : {_tuple_type(len(src))} => {lam})", term


def _le_term(layout: _Layout, small: Sequence[str], big: Sequence[str]) -> str:
    """A proof of ``σ(small) ≤ σ(big)`` for ``small ⊆ big``."""
    small, big = tuple(sorted(small)), tuple(sorted(big))
    if not set(small) <= set(big):
        raise ValueError(f"σ({small}) is not contained in σ({big})")
    if not small:
        return "bot_le"
    if small == big:
        return "le_rfl"
    lam, meas = _proj_lambda(big, small)
    return (f"({_LIB}.comap_le_comap_of_comp {layout.tuple_fn(small)} {layout.tuple_fn(big)} "
            f"{lam} {meas} rfl)")


def _meas_term(layout: _Layout, coords: Sequence[str]) -> str:
    coords = tuple(sorted(coords))
    terms = [f"h{layout.alias[c]}" for c in coords]
    term = terms[-1]
    for t in reversed(terms[:-1]):
        term = f"({t}.prodMk {term})"
    return term


def _le_m0_term(layout: _Layout, coords: Sequence[str]) -> str:
    if not coords:
        return "bot_le"
    return f"(Measurable.comap_le {_meas_term(layout, coords)})"


def _sup_term(layout: _Layout, j: int) -> str:
    """``σ(pa ∪ {v}) ≤ σ(pa) ⊔ σ(v)``."""
    pa, v = layout.parents[j], layout.order[j]
    reads = layout.reads[j]
    if not pa:
        return "le_sup_right"
    # σ(reads) ≤ σ((pa tuple, v)) by projection, then the pair lemma.
    pair = tuple(pa) + (v,)
    comps, meas = [], []
    for name in reads:
        if name == v:
            comps.append("q.2")
            meas.append("measurable_id.snd")
        else:
            path = ["1"] + _path(len(pa), list(pa).index(name))
            comps.append("q" + "".join(f".{p}" for p in path))
            meas.append("measurable_id" + "".join(".fst" if p == "1" else ".snd"
                                                  for p in path))
    lam = comps[0] if len(comps) == 1 else "(" + ", ".join(comps) + ")"
    term = meas[-1]
    for m in reversed(meas[:-1]):
        term = f"({m}.prodMk {term})"
    src_type = f"({_tuple_type(len(pa))}) × ℝ"
    reads_fn = layout.tuple_fn(reads)
    pair_fn = f"(fun ω => ({layout.tuple_body(pa)}, {layout.tuple_body(pair[-1:])}))"
    return (f"(({_LIB}.comap_le_comap_of_comp {reads_fn} {pair_fn} "
            f"(fun q : {src_type} => {lam}) {term} rfl).trans "
            f"({_LIB}.comap_pair_le_sup {layout.tuple_fn(pa)} {layout.tuple_fn((v,))}))")


def _cases(layout: _Layout, var: str, hyp: str) -> str:
    n = len(layout.retained)
    pattern = " | ".join(["rfl"] * n)
    return (f"  simp only [retainedIndices, Finset.mem_insert, Finset.mem_singleton] at {hyp}\n"
            f"  rcases {hyp} with {pattern}")


def _per_index(layout: _Layout, terms: Sequence[str]) -> str:
    return "\n".join(f"  · exact {t}" for t in terms)


def _facts(layout: _Layout) -> str:
    c, ms = layout.coords, layout.measurability
    S = layout.retained
    hist = layout.histories
    out = []

    def block(name: str, stmt: str, terms: Sequence[str], binders: str = ms) -> None:
        out.append(
            f"theorem {name} ({c} : Ω → ℝ) {binders} :\n    {stmt} := by\n"
            f"  intro j hj\n{_cases(layout, 'j', 'hj')}\n{_per_index(layout, terms)}")

    block("parents_le", f"∀ j ∈ retainedIndices, parents {c} j ≤ m₀",
          [_le_m0_term(layout, layout.parents[j]) for j in S])
    block("reads_le", f"∀ j ∈ retainedIndices, reads {c} j ≤ m₀",
          [_le_m0_term(layout, layout.reads[j]) for j in S])
    block("history_le", f"∀ j ∈ retainedIndices, history {c} j ≤ m₀",
          [_le_m0_term(layout, hist[j]) for j in S])
    block("vars_le", f"∀ j ∈ retainedIndices, vars {c} j ≤ m₀",
          [_le_m0_term(layout, layout.var(j)) for j in S])
    block("parents_le_reads", f"∀ j ∈ retainedIndices, parents {c} j ≤ reads {c} j",
          [_le_term(layout, layout.parents[j], layout.reads[j]) for j in S], binders="")
    block("parents_le_history", f"∀ j ∈ retainedIndices, parents {c} j ≤ history {c} j",
          [_le_term(layout, layout.parents[j], hist[j]) for j in S], binders="")
    block("reads_le_sup",
          f"∀ j ∈ retainedIndices, reads {c} j ≤ parents {c} j ⊔ vars {c} j",
          [_sup_term(layout, j) for j in S], binders="")
    pairs = [(j, k) for j in S for k in S if j < k]
    n = len(S)
    pattern = " | ".join(["rfl"] * n)
    pair_terms = "\n".join(f"  · exact {_le_term(layout, layout.reads[j], hist[k])}"
                           for j, k in pairs)
    out.append(
        f"theorem reads_le_history ({c} : Ω → ℝ) :\n"
        f"    ∀ j ∈ retainedIndices, ∀ k ∈ retainedIndices, j < k → "
        f"reads {c} j ≤ history {c} k := by\n"
        f"  intro j hj k hk hjk\n"
        f"  simp only [retainedIndices, Finset.mem_insert, Finset.mem_singleton] at hj hk\n"
        f"  rcases hj with {pattern} <;> rcases hk with {pattern} <;> (try omega)"
        + (f"\n{pair_terms}" if pairs else ""))
    clause_terms = [f"hci{k}" if k in layout.clauses else
                    f"({_LIB}.markovClause_of_eq rfl)" for k in S]
    out.append(
        f"theorem markov_clauses {layout.base} {layout.clause_binders} :\n"
        f"    ∀ k ∈ retainedIndices, {_LIB}.MarkovClause P (parents {c} k) "
        f"(history {c} k) (vars {c} k) := by\n"
        f"  intro k hk\n{_cases(layout, 'k', 'hk')}\n{_per_index(layout, clause_terms)}")
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# Statement and bindings
# ---------------------------------------------------------------------------
def expected_type(spec: ProblemSpec, derivative: IRNode) -> str:
    """Independently render the declared statement from the model and compiler IR."""
    layout = _layout(spec, derivative)
    c = layout.coords
    return (
        f"{_UNIVERSALS} {layout.binders},\n"
        "  _root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (tangent P {c})\n"
        f"    (deriv P {layout.hcoords} hh (tangent P {c}))\n"
        f"    (candidate {layout.cand_args}).toL2ZeroMean"
    )


def bindings(spec: ProblemSpec, candidate: IRNode, derivative: IRNode) -> Tuple[str, ...]:
    """External equations pin candidate, derivative, block σ-algebras and the span."""
    layout = _layout(spec, derivative)
    c, hc = layout.coords, layout.hcoords
    raw = lean_lambda(candidate, coords=_layout(spec, derivative).mapping)
    return (
        f"{_UNIVERSALS} {layout.binders}, (candidate {layout.cand_args}).raw = {raw}",
        f"{_UNIVERSALS} {layout.hbase} (hh : MemLp (hRepr P {hc}) 2 P) "
        f"(T : Submodule ℝ ↥(L2ZeroMean P)), deriv P {hc} hh T = "
        f"(_root_.innerSL ℝ (hh.toLp (hRepr P {hc}))).comp "
        "((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        f"{_UNIVERSALS} {layout.hbase}, hRepr P {hc} = {layout.hterm}",
        f"{_UNIVERSALS} ({c} : Ω → ℝ), parents {c} = ({layout.family(layout.parents)})",
        f"{_UNIVERSALS} ({c} : Ω → ℝ), reads {c} = ({layout.family(layout.reads)})",
        f"retainedIndices = ({layout.retained_set} : Finset ℕ)",
        f"{_UNIVERSALS} {layout.base}, tangent P {c} = "
        f"Submodule.span ℝ ({_LIB}.dagGenerators (P := P) (parents {c}) (reads {c}) "
        "retainedIndices)",
    )


def _independence_text(spec: ProblemSpec) -> Tuple[str, ...]:
    tangent = spec.model.tangent
    text = getattr(tangent, "_independence_text", str)
    return tuple(text(r) for r in tangent.independences)


class DAGBlockProjection(Route):
    """Conditional certificate for the blockwise projection onto a declared DAG tangent."""

    name = ROUTE_NAME
    takes_compiled_derivative = True
    #: The route renders raw counting IR itself (``_DAGCoords._raw``), so the pipeline
    #: may hand it a raw candidate with no compact-form normalization.
    renders_raw_ir = True
    description = ("Declared-DAG blockwise projection relative to a frozen compiler "
                   "derivative, conditional on the declared independences.")
    proof_latex = (
        r"For each free factor $j$ of the declared factorisation, let $G_j=\sigma(\mathrm{pa}_j)$, "
        r"$K_j=\sigma(\mathrm{pa}_j,v_j)$ and $H_j=\sigma(v_1,\dots,v_{j-1})$. Under the declared "
        r"independences $P(B\mid H_k)=P(B\mid G_k)$ for every event $B$ of $v_k$ (hypotheses), "
        r"every $u\in B_k=\{u(\mathrm{pa}_k,v_k):E[u\mid G_k]=0\}$ satisfies $E[u\mid H_k]=0$, "
        r"and every element of $B_j$, $j<k$, is $H_k$-measurable, so the blocks are orthogonal. "
        r"Lean proves the emitted candidate equals $\sum_j(E[h\mid K_j]-E[h\mid G_j])$, that it "
        r"lies in $\operatorname{span}\bigcup_j B_j$, and the normal equations against every "
        r"element of every block; it is the EIF relative to that declared span. Score "
        r"attainability is not proved."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return not self.why_not(spec, candidate)

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        reason = _model_reason(spec) or _ir_reason(spec, candidate, "candidate", conditional=True)
        if reason:
            return reason
        reason = _projected_body(spec, candidate)[1]
        if reason:
            return reason
        if not proof_sources_available(*_PROOFS):
            return ("the Lean proof sources " + ", ".join(_PROOFS)
                    + " are not available in this installation")
        return ""

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise ValueError("a separately retained compiled derivative is required")

    def compiled_derivative_unsupported_reason(
            self, spec: ProblemSpec, candidate: IRNode, derivative: Optional[IRNode]) -> str:
        reason = self.why_not(spec, candidate)
        if reason:
            return reason
        if derivative is None:
            return "no compiled derivative was retained; the candidate is never a fallback"
        reason = _ir_reason(spec, derivative, "compiled derivative", conditional=False)
        if reason:
            return reason
        try:
            _layout(spec, derivative)
            lean_lambda(candidate, coords=_layout(spec, derivative).mapping)
        except LeanRenderError as exc:
            return f"no Lean rendering: {exc}"
        return ""

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        reason = self.compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if reason:
            raise ValueError(reason)
        if derivative is None:
            raise ValueError("a compiled derivative is required")
        return dag_artifact(spec, candidate, derivative, route=self.name)


def dag_artifact(spec: ProblemSpec, candidate: IRNode, derivative: IRNode, *,
                 route: str = ROUTE_NAME) -> GeneratedArtifact:
    """The certificate source. Applicability is NOT re-checked here (tests use this
    to hand the kernel candidates that are not the projection)."""
    layout = _layout(spec, derivative)
    c, hc = layout.coords, layout.hcoords
    imports = dict.fromkeys(line for name in _PROOFS
                            for line in proof_source(name).splitlines()
                            if line.startswith("import "))
    preludes = "\n\n".join(inline_prelude(name, "strip_imports_and_axiom_prints")
                           for name in _PROOFS)
    raw = lean_lambda(candidate, coords=_layout(spec, derivative).mapping)
    hterm = layout.hterm
    hist = layout.histories
    projected = (f"{_LIB}.dagCandidate (P := P) (parents {c}) (reads {c}) retainedIndices "
                 f"(parents_le {c} {layout.meas_args}) (reads_le {c} {layout.meas_args}) hh")
    provenance = provenance_block(candidate, estimand=spec.estimand.describe(),
                                  model=spec.model.describe(), route=route,
                                  statlean_rev=STATLEAN_REV)
    families = "\n\n".join(
        f"def {fname} ({c} : Ω → ℝ) : ℕ → MeasurableSpace Ω :=\n  {layout.family(sets)}"
        for fname, sets in (("parents", layout.parents), ("reads", layout.reads),
                            ("history", hist), ("vars", layout.variables)))
    source = "\n".join(imports) + f'''
{provenance}
{preludes}
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped InnerProductSpace ENNReal
namespace {_NAMESPACE}
variable {{Ω : Type*}} [m₀ : MeasurableSpace Ω]

noncomputable def hRepr {layout.hbase} : Ω → ℝ := {hterm}

{families}

def retainedIndices : Finset ℕ := {layout.retained_set}

noncomputable def tangent {layout.base} : Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ ({_LIB}.dagGenerators (P := P) (parents {c}) (reads {c}) retainedIndices)

{_facts(layout)}

theorem candidate_raw_eq {layout.hbase} (hh : MemLp (hRepr P {hc}) 2 P) {layout.measurability} :
    ({raw}) = ({projected}).raw := by
  -- Fold the independently rendered derivative before simplifying, so each
  -- conditional expectation of it is one atom on both sides.
  have hrepr : ({hterm}) = hRepr P {hc} := rfl
  funext ω
  try simp only [hrepr]
  simp [{_LIB}.dagCandidate, retainedIndices, parents, reads, condExp_bot]
  all_goals
    ring

noncomputable def candidate {layout.hbase} (hh : MemLp (hRepr P {hc}) 2 P)
    {layout.measurability} : CandidateIF P where
  raw := {raw}
  memLp2 := by
    rw [candidate_raw_eq {layout.cand_args}]
    exact ({projected}).memLp2
  mean_zero := by
    rw [candidate_raw_eq {layout.cand_args}]
    exact ({projected}).mean_zero

noncomputable def deriv {layout.hbase}
    (hh : MemLp (hRepr P {hc}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) :
    ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {hc}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- EIF relative to the DECLARED DAG tangent geometry, conditional on the declared
independences (hypotheses `hci…`). -/
theorem autoeif_certificate {layout.binders} :
    Pathwise.IsEfficientInfluenceFunction P (tangent P {c})
      (deriv P {hc} hh (tangent P {c})) (candidate {layout.cand_args}).toL2ZeroMean := by
  have heq : (candidate {layout.cand_args}).toL2ZeroMean = ({projected}).toL2ZeroMean := by
    apply CandidateIF.toL2ZeroMean_eq_of_aeEq
    exact Filter.Eventually.of_forall (congrFun (candidate_raw_eq {layout.cand_args}))
  rw [heq]
  exact {_LIB}.dag_projection_isEIF (parents {c}) (reads {c}) (history {c}) (vars {c})
    retainedIndices (parents_le {c} {layout.meas_args}) (reads_le {c} {layout.meas_args})
    (history_le {c} {layout.meas_args}) (vars_le {c} {layout.meas_args})
    (parents_le_reads {c}) (parents_le_history {c}) (reads_le_sup {c})
    (reads_le_history {c}) (markov_clauses P {c} {layout.clause_args}) hh
    (deriv P {hc} hh (tangent P {c})) (by intro g; rfl)

#print axioms autoeif_certificate
end {_NAMESPACE}
'''
    independences = _independence_text(spec)
    assumptions: Tuple[str, ...] = (
        "P is a probability measure; every observation coordinate is measurable; the "
        "separately bound compiled derivative is square-integrable (hypotheses of the "
        "Lean theorem).",
        "DECLARED conditional independences, taken as Lean hypotheses and never checked: "
        + ("; ".join(independences) if independences else "none")
        + ". Each retained factor whose parents are a strict subset of its predecessors "
          "contributes one MarkovClause hypothesis (P(B | predecessors) = P(B | parents) "
          "a.s. for every event B of the factor's variable).",
        "Assumed tangent geometry: the model's tangent space is the declared span of the "
        "free factors' conditional-mean-zero blocks B(v | pa(v)), omitting known factors. "
        "Lean proves membership and representation on this span; model-score attainability "
        "and its closure are not Lean-proved. The certificate is CONDITIONAL, never a "
        "full-model efficiency claim.",
    )
    if layout.pmf:
        assumptions += (
            "Raw counting IR is rendered literally: a counting integral over a declared-"
            "discrete coordinate as the sum over ℝ (`tsum`) and the joint pmf f as the "
            f"function `{PMF}`, which the theorem's hypothesis `hpmf` binds to P "
            "(f(x) = P(coordinates = x)). No raw-to-compact normalization is used; the "
            "retained raw derivative itself is the certificate's hRepr. The declared model "
            "is purely atomic (every coordinate discrete, counting reference measure); the "
            "source-domain interpretation requires well-defined intermediate expressions "
            "and absolute summability of every counting integrand, including inner sums "
            "at the relevant support points. These are separate domain obligations, not "
            "Lean Summable hypotheses or consequences of hh : MemLp hRepr 2 P. Lean's "
            "tsum and inverse are totalized; square integrability of the final hRepr "
            "alone does not discharge those obligations for infinite support.",)
    if _has_bound_denominator(derivative):
        assumptions += (
            "Some denominators of the compiled derivative are cell masses inside counting "
            "sums (for example P(Z = z, A = a) summed over z); their positivity on the "
            "support is the derivative's domain obligation (declared positivity), stated "
            "here and not in the Lean theorem. No global positivity over off-support "
            "real values is required. The transport from these support conditions to "
            "the original functional's domain is not proved by the geometric theorem.",)
    if layout.denominators:
        assumptions += (
            "The hden binders state nonzero denominators that can be rendered without "
            "enclosing counting binders: closed event masses/expectations/counting sums "
            "are nonzero, and observation-dependent denominators are nonzero P-a.e. "
            "These explicit Lean hypotheses record part of the derivative IR's domain "
            "obligations and are unused by the geometric proof; they do not assert "
            "positivity for every bound value inside counting sums.",)
    return GeneratedArtifact(
        route=route, source=source, theorem_name=f"{_NAMESPACE}.autoeif_certificate",
        module_name="AutoEIFDAGProjection", assumptions=assumptions,
        candidate_sha=candidate_hash(candidate),
        candidate_binding=bindings(spec, candidate, derivative),
        expected_type=expected_type(spec, derivative),
        scope=ProofScope(
            candidate_representation="PROVED", candidate_membership="PROVED",
            tangent_connection="DECLARED", functional_derivative_lean="NONE",
            notes=("CONDITIONAL certificate: EIF relative to the DECLARED DAG tangent geometry "
                   "(span of the free factors' blocks B(v | pa(v))) and conditional on the "
                   "declared independences, which are hypotheses of the Lean theorem. Not a "
                   "full-model efficiency claim: score attainability is not proved. The "
                   "compiler's Ψ → DΨ step is not proved in Lean here.",)),
    )


__all__ = ["DAGBlockProjection", "ROUTE_NAME", "bindings", "dag_artifact", "expected_type"]

