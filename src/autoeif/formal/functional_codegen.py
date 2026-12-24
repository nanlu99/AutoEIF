"""Ψ as a Lean definition, compiled from the ESTIMAND — not from the candidate.

WHERE THIS SITS IN THE TRUST MODEL. `docs/trust-model.md` is the canonical
statement: the symbolic compiler computes Ψ → DΨ (equivalently Ψ → the
representer `hRepr`), and the core certificate's Lean verification begins at the
compiled derivative. Nothing in this module is required for the core verdict;
everything in it serves the TARGET-DERIVATIVE CERTIFICATE that
`scope.functional_derivative_lean` records, which licenses the words "Lean
verified the derivation from the input estimand".

What the representer routes prove by default is that the candidate represents
`dψ := ⟪hRepr, ·⟫` on the declared tangent space, and lies in it. That `hRepr`
is the representer of the DECLARED estimand is not proved by the core certificate
(the end-to-end certificate proves it where obtained); it is checked by the
corpus and mutation tests, the canonical IR, the provenance hash and the
independent numerical falsifier.

WHAT THIS MODULE DOES. It emits, for an estimand it covers,

    psiFun Q coords          := <Ψ, written as a function OF THE MEASURE Q>
    psiFun_hasDerivAt        : HasDerivAt (t ↦ psiFun (affinePath P s t)) dΨ(s) 0
    psiFun_representer       : dΨ(s) = ∫ hRepr·s ∂P
    psiFun_derivative_is_hRepr_inner
                             : HasDerivAt (t ↦ psiFun (affinePath P s t))
                                          (∫ hRepr·s ∂P) 0

Ψ and `dΨ(s)` are built from the SPECIFICATION alone. The last theorem is the
bridge: it is the only place `hRepr` enters, and it is a proof obligation, so a
representer belonging to a different functional makes the BLOCK fail to
elaborate.

WHERE THE BRIDGE SITS IN THE HEADLINE. By default the bridge is a
declaration of the certificate — it elaborates, and `#print axioms` audits it —
but the HEADLINE theorem's type does not quote it. Deleting
the entire block from a generated `mean` certificate leaves a file that still
compiles with only the three standard axioms; this is the designed boundary.
`routes.STRONG_BRIDGE_HEADLINE` puts the derivative
clause into the headline's own ∀-type through :func:`headline_conjunct`, at
which point deleting the block is a compile error (`psiFun` unknown in the
statement) — see :class:`BridgeSpec`.

THE FAMILIES, AND HOW THEIR DERIVATIVES ARE OBTAINED.

* LINEAR (`constant`, `mean`, `moment`, `cdf`): Ψ(Q) = ∫ g dQ for a kernel `g`
  readable off the estimand. One instantiation of `psiMean_hasDerivAt_affine`.
  Here the bridge is definitional: `psiFun Q = ∫ g ∂Q` and `psiMean (hRepr ..) Q
  = ∫ hRepr ∂Q` are defeq exactly when `g` and `hRepr` agree.
* MOMENT POLYNOMIALS (`variance`, `covariance`, `polynomial_moment`):
  Ψ(Q) = Σ_t c_t Π_j ∫ k_tj dQ. Derivative by `HasDerivAt.fun_mul` /
  `.fun_add` / `.const_mul` over one `psiMean_hasDerivAt_affine` per kernel.
  EVERY factor is rendered at the path measure; `affinePath_zero` is what turns
  the product rule's base-point factors into baseline moments, so no moment is
  ever frozen.
* RATIOS (`ratio_of_means`, `ratio_of_polynomials`): Ψ(Q) = A(Q)/B(Q) via
  Mathlib's `HasDerivAt.fun_div`, with `B(P) ≠ 0` a hypothesis of the LEAN
  statement — not a Python-side assumption.
* ITERATED MEAN (`iterated_mean`): Ψ(Q) = ∫ E_Q[Y | σ(Z)] dQ, differentiated by
  transporting the linear result across the TOWER PROPERTY
  (`MeasureTheory.integral_condExp`), applied at the path measure at every
  admissible `t`. The equality Ψ = E[Y] is proved, not substituted in Python.

WHAT IT DOES NOT DO.

* It covers **one path class**: bounded affine paths `dP_t/dP = 1 + t·s`. That
  is why the scope it licenses is `PROVED_NAMED_PATH_CLASS`, strictly weaker
  than `PROVED_DECLARED_MODEL`. StatLean's `derivative_spec` quantifies over
  every QMD path; nothing here bridges the two.
* The bridge pins `hRepr` only up to an additive ω-free constant, because the
  score is mean-zero and ⟪1, s⟫ = 0. The representer of a functional on L²₀(P)
  is determined only modulo constants, so the bridge rejects a wrong kernel,
  not a wrong centring.
* The ratios and the iterated mean need Mathlib modules beyond the base
  template (`DERIV_INV_IMPORT`, `CONDEXP_IMPORT`); both are in
  `HOST_EXTRA_IMPORTS` and spliced into the certificate's imports. A family
  whose modules are not there is refused.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from ..ir import Add, Const, Expectation, IRNode, Mul, Obs, Pow, Step
from ..spec import ProblemSpec
from ..target import Node, TargetProgram
from .integral_linearity import (
    ATOM_PREFIX,
    LinearityError,
    atom_var,
    atoms_as_variables,
    balanced_sum,
    decompose,
)
from .lean_codegen import lean_expr
from .lean_names import lean_derived, lean_name
from .scope import ProofScope

__all__ = [
    "LinearFunctional",
    "MomentPolynomial",
    "FunctionalBlock",
    "linear_kernel_for",
    "moment_polynomial_for",
    "ratio_polynomials_for",
    "iterated_mean_for",
    "functional_block_for",
    "ExpressionSource",
    "expression_source_for",
    "expression_unsupported_reason",
    "BridgeSpec",
    "headline_conjunct",
    "proof_source",
    "proof_sources_available",
    "why_not_covered",
    "psideriv_prelude",
    "LINEAR_KINDS",
    "MOMENT_POLYNOMIAL_KINDS",
    "RATIO_KINDS",
    "CONDITIONAL_KINDS",
    "COVERED_KINDS",
    "ATTACKS",
    "DERIV_INV_IMPORT",
    "DERIV_POW_IMPORT",
    "CONDEXP_IMPORT",
    "HOST_EXTRA_IMPORTS",
]

#: Estimand kinds whose Ψ is literally `∫ g dP` for a kernel `g` readable off
#: the specification.
LINEAR_KINDS: Tuple[str, ...] = ("constant", "mean", "moment", "cdf")

#: Kinds whose Ψ is `Σ_t c_t Π_j ∫ k_tj dP` — a polynomial in moments.
MOMENT_POLYNOMIAL_KINDS: Tuple[str, ...] = (
    "variance", "covariance", "polynomial_moment",
)

#: Kinds whose Ψ is a quotient of two moment polynomials.
RATIO_KINDS: Tuple[str, ...] = ("ratio_of_means", "ratio_of_polynomials")

#: Kinds whose Ψ integrates a conditional expectation.
CONDITIONAL_KINDS: Tuple[str, ...] = ("iterated_mean",)

COVERED_KINDS: Tuple[str, ...] = (
    LINEAR_KINDS + MOMENT_POLYNOMIAL_KINDS + RATIO_KINDS + CONDITIONAL_KINDS
)

#: Mathlib modules some families' proofs need.
DERIV_INV_IMPORT = "Mathlib.Analysis.Calculus.Deriv.Inv"          # HasDerivAt.div
DERIV_POW_IMPORT = "Mathlib.Analysis.Calculus.Deriv.Pow"          # HasDerivAt.pow
CONDEXP_IMPORT = "Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic"

#: What the certificate TEMPLATES import beyond `StatLean...EIF` — i.e. what a
#: block emitted from here may rely on.
#:
#: WHY THIS IS A GATE AND NOT A WISH. A module that is not in the environment
#: the generated file elaborates in produces `Unknown constant` — a BUILD
#: failure dressed up as a mathematical verdict. Both hosts splice
#: `FunctionalBlock.extra_imports` into the import list ahead of the `open`s
#: (`routes._header_with`, `span_codegen._header`). The tuple stays a gate: a
#: family declares what it needs via `_required_imports`, and
#: `functional_block_for` refuses any family whose requirements are not a subset
#: of this tuple. A family that needs a further module is refused until the
#: module is added here, not mis-verified.
HOST_EXTRA_IMPORTS: Tuple[str, ...] = (DERIV_INV_IMPORT, CONDEXP_IMPORT)

# Estimand kinds served by the opt-in source macros.
NAMED_SOURCE_KINDS = (
    "mean", "moment", "variance", "covariance", "cdf", "ratio_of_means", "iterated_mean",
)

#: Deliberate miscompilations. These exist ONLY for the adversarial tests, and
#: every one of them must make the emitted
#: certificate FAIL to elaborate. Production callers never pass `attack`.
ATTACKS: Tuple[str, ...] = ("freeze_baseline_mean", "drop_denominator_nonzero")


# ---------------------------------------------------------------------------
# Reading Ψ off the specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinearFunctional:
    """`Ψ(P) = ∫ kernel dP`, with the kernel built from the estimand alone."""

    kernel: IRNode
    #: True when the kernel is bounded by inspection. `psiMean_hasDerivAt_affine`
    #: needs a bounded SCORE, not a bounded kernel, so this is informational —
    #: but a bounded kernel is also integrable under any probability measure,
    #: which is what lets the generated theorem discharge its side conditions
    #: by proof rather than by hypothesis.
    bounded_kernel: bool


@dataclass(frozen=True)
class MomentPolynomial:
    """`Ψ(Q) = Σ_t c_t · Π_j ∫ k_tj dQ`, built from the estimand alone.

    A term with no kernels is a constant; a term with one kernel is a plain
    moment. Nothing here mentions the candidate or `representer_for`.
    """

    terms: Tuple[Tuple[Fraction, Tuple[IRNode, ...]], ...]

    def kernels(self) -> List[IRNode]:
        """Every distinct kernel, in first-appearance order."""
        seen, out = set(), []
        for _, moments in self.terms:
            for k in moments:
                key = k.serialize()
                if key not in seen:
                    seen.add(key)
                    out.append(k)
        return out


@dataclass(frozen=True)
class ExpressionSource:
    """Source-only Lean definition and provenance for one bounded expression.

    Constructing this value never receives the compiler derivative or candidate.
    The binding proposition is a useful route input, but the external statement
    builder must independently render the frozen source when constructing its
    expected theorem type.
    """

    definition: str
    binding_type: str
    source_sha256: str
    constructor_paths: Tuple[str, ...]


def _target_kernel(node: Node) -> IRNode:
    """An observation-only polynomial kernel; no law-dependent child."""
    if node.op == "const":
        return Const(node.value)
    if node.op == "coord":
        return Obs(node.name)
    if node.op == "add":
        return Add(tuple(_target_kernel(arg) for arg in node.args))
    if node.op == "sub":
        return Add((_target_kernel(node.args[0]),
                    Mul((Const(Fraction(-1)), _target_kernel(node.args[1])))))
    if node.op == "mul":
        return Mul(tuple(_target_kernel(arg) for arg in node.args))
    if node.op == "pow" and node.power >= 0:
        return Pow(_target_kernel(node.args[0]), node.power)
    raise ValueError("moving integrand or unsupported observation kernel")


def _expression_shape_reason(spec: ProblemSpec) -> str:
    if spec.estimand.kind != "expression":
        return "the estimand is not an expression TargetProgram"
    if spec.model.kind != "nonparametric":
        return "expression derivative proof requires the nonparametric model"
    program: TargetProgram = spec.estimand.params["program"]
    if program.laws:
        return "fixed Q law requires a separate change-of-measure proof"
    definitions = dict(program.definitions)
    full = set(spec.model.observation)

    def visit(node: Node, inside_moment: bool = False) -> str:
        if node.op == "conditional_expectation":
            return "conditional expectation requires its separate path theorem"
        if node.op in {"root", "parameter"}:
            return "root selection and its nonzero Jacobian have no source-binding theorem"
        if node.op == "pow" and node.power < 0:
            return "negative power requires a target-domain obligation"
        if node.op == "div" and inside_moment:
            return "division inside a moment kernel requires an integrability/domain theorem"
        if node.op == "ref":
            if inside_moment:
                return "moving integrand through a P-dependent reference is unsupported"
            return visit(definitions[node.name])
        if node.op == "expectation":
            if inside_moment:
                return "moving integrand or nested expectation requires a dominated integral theorem"
            if node.law != "P":
                return "fixed Q law requires a separate change-of-measure proof"
            if set(node.over) != full:
                return "moment expectation must redraw the full observation in the source-binding calculus"
            try:
                _target_kernel(node.args[0])
            except ValueError:
                return "moving integrand inside a moment requires a dominated integral theorem"
            return ""
        if node.op == "coord" and not inside_moment:
            return "free observation coordinate cannot define a scalar functional"
        for arg in node.args:
            reason = visit(arg, inside_moment)
            if reason:
                return reason
        return ""

    for body in definitions.values():
        reason = visit(body)
        if reason:
            return reason
    return visit(program.body)


def expression_unsupported_reason(
    spec: ProblemSpec, compiled_derivative: Optional[IRNode] = None,
    candidate: Optional[IRNode] = None,
) -> str:
    """Exact refusal for the first expression proof slice, or an empty string."""
    reason = _expression_shape_reason(spec)
    if reason:
        return reason
    return _compiled_bridge_reason(compiled_derivative, candidate)


def _compiled_bridge_reason(compiled_derivative: Optional[IRNode],
                            candidate: Optional[IRNode]) -> str:
    """Admission only; equality with the source remains a Lean obligation."""
    if compiled_derivative is None:
        return "a separately retained compiled derivative is required"
    if candidate is None:
        return "a separately retained candidate is required"
    try:
        decompose(_expanded_representer(compiled_derivative))
    except (LinearityError, ValueError) as exc:
        return f"compiled derivative cannot be integrated by the current bridge: {exc}"
    return ""


def _expanded_representer(node: IRNode) -> IRNode:
    """Expose additive observation kernels for integral linearity.

    This is only a proposed pointwise split. The generated `hsplit` equation
    proves the split against the *original* hRepr with `ring`, so this helper
    cannot authenticate a false derivative by rewriting it in Python.
    """
    def terms(current: IRNode) -> List[Tuple[IRNode, ...]]:
        if isinstance(current, Add):
            return [term for child in current.args for term in terms(child)]
        if isinstance(current, Mul):
            products: List[Tuple[IRNode, ...]] = [()]
            for factor in current.args:
                next_terms = terms(factor)
                if len(products) * len(next_terms) > 128:
                    raise ValueError("additive bridge expansion exceeds 128 summands")
                products = [a + b for a in products for b in next_terms]
            return products
        return [(current,)]

    pieces: List[IRNode] = []
    for factors in terms(node):
        pieces.append(factors[0] if len(factors) == 1 else Mul(factors))
    return pieces[0] if len(pieces) == 1 else Add(tuple(pieces))


def _source_node(node: Node, definitions: Dict[str, Node], measure: str,
                 *, coord: str, expand_refs: bool = False) -> str:
    """Render original target syntax, without accepting either supplied IR."""
    if node.op == "const":
        return _num(node.value)
    if node.op == "ref":
        return (_source_node(definitions[node.name], definitions, measure,
                             coord=coord, expand_refs=True) if expand_refs
                else f"(psiRef_{node.name} {measure} {coord})")
    if node.op == "expectation":
        kernel = _target_kernel(node.args[0])
        return _moment_at(kernel, measure)
    if node.op == "pow":
        return (f"({_source_node(node.args[0], definitions, measure, coord=coord, expand_refs=expand_refs)}"
                f" ^ {node.power})")
    if node.op in {"add", "mul", "sub", "div"}:
        args = [_source_node(arg, definitions, measure, coord=coord, expand_refs=expand_refs)
                for arg in node.args]
        op = {"add": " + ", "mul": " * ", "sub": " - ", "div": " / "}[node.op]
        return "(" + op.join(args) + ")"
    raise ValueError(f"the source-binding renderer cannot render target operator {node.op!r}")


def expression_source_for(spec: ProblemSpec, coord: str) -> Optional[ExpressionSource]:
    """Build the actual measure-dependent Lean target from frozen source only."""
    if _expression_shape_reason(spec):
        return None
    program: TargetProgram = spec.estimand.params["program"]
    definitions = dict(program.definitions)
    paths: List[str] = []

    def record(node: Node, path: str) -> None:
        paths.append(f"{path}.{node.op}")
        for i, child in enumerate(node.args):
            record(child, f"{path}.{i}")

    for name, body in program.definitions:
        record(body, f"definitions.{name}")
    record(program.body, "body")

    # TargetProgram permits forward references in its checked acyclic DAG.
    # Lean definitions must appear after the definitions they reference.
    ordered: List[Tuple[str, Node]] = []
    emitted: set[str] = set()

    def emit(name: str) -> None:
        if name in emitted:
            return
        body = definitions[name]

        def visit(node: Node) -> None:
            if node.op == "ref":
                emit(node.name)
            for child in node.args:
                visit(child)

        visit(body)
        emitted.add(name)
        ordered.append((name, body))

    for name, _ in program.definitions:
        emit(name)
    lines = []
    for name, body in ordered:
        lines.append(f"noncomputable def psiRef_{name} (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
                     f"  {_source_node(body, definitions, 'Q', coord=coord)}\n")
    lines.append(f"noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
                 f"  {_source_node(program.body, definitions, 'Q', coord=coord)}\n")
    canonical = json.dumps(program.to_dict(), sort_keys=True, separators=(",", ":"))
    return ExpressionSource(
        definition="\n".join(lines),
        binding_type=(f"∀ (Q : Measure Ω) ({coord} : Ω → ℝ), psiFun Q {coord} = "
                      + _source_node(program.body, definitions, "Q", coord=coord,
                                     expand_refs=True)),
        source_sha256=sha256(canonical.encode("utf-8")).hexdigest(),
        constructor_paths=tuple(paths),
    )


def _monomial_node(mono) -> IRNode:
    """``(("Y", 2), ("Z", 1))`` → the IR for ``Y²·Z``.

    Duplicated from `routes._monomial_node` rather than imported:
    this module must be able to say what Ψ is without depending on the module
    that produces representers. The Lean kernel checks that the two agree.
    """
    factors = [Obs(c) if e == 1 else Pow(Obs(c), e) for c, e in mono]
    return factors[0] if len(factors) == 1 else Mul(tuple(factors))


def _poly_from_terms(terms) -> MomentPolynomial:
    return MomentPolynomial(tuple(
        (coeff, tuple(_monomial_node(m) for m in moments))
        for coeff, moments in terms
    ))


def linear_kernel_for(spec: ProblemSpec) -> Optional[LinearFunctional]:
    """The `g` with `Ψ(P) = ∫ g dP`, or ``None`` if the estimand is not linear.

    Built from the ESTIMAND. Nothing here looks at the candidate or at
    `representer_for` — that independence is the whole point, because it is
    what makes the resulting theorem a statement about the declared Ψ.
    """
    kind = spec.estimand.kind
    p = spec.estimand.params
    if kind == "constant":
        # Ψ(P) = ∫ c dP = c for a probability measure. Bounded trivially.
        return LinearFunctional(Const(p["value"]), bounded_kernel=True)
    if kind == "mean":
        return LinearFunctional(Obs(p["of"]), bounded_kernel=False)
    if kind == "moment":
        return LinearFunctional(Pow(Obs(p["of"]), p["power"]), bounded_kernel=False)
    if kind == "cdf":
        # 1{Y ≤ q}, written as the Step the IR already uses, so the kernel here
        # is literally the one the candidate is built from.
        at = p["at"]
        return LinearFunctional(
            Step(Add((Const(at), Mul((Const(Fraction(-1)), Obs(p["of"])))))),
            bounded_kernel=True,
        )
    return None


def moment_polynomial_for(spec: ProblemSpec) -> Optional[MomentPolynomial]:
    """`Ψ(Q) = Σ_t c_t Π_j ∫ k_tj dQ`, or ``None``.

    The variance is written in the SECOND-MOMENT form `∫Y² dQ − (∫Y dQ)²`.
    That agrees with `∫(Y − ∫Y)² dQ`
    exactly when `Q` has total mass one, which the affine path does on its
    admissible interval — the two are not interchangeable at an arbitrary
    measure, and the scope note says so.
    """
    kind = spec.estimand.kind
    p = spec.estimand.params
    one, minus_one = Fraction(1), Fraction(-1)
    if kind == "variance":
        c = Obs(p["of"])
        return MomentPolynomial((
            (one, (Pow(c, 2),)),
            (minus_one, (c, c)),
        ))
    if kind == "covariance":
        a, b = Obs(p["of"]), Obs(p["other"])
        return MomentPolynomial((
            (one, (Mul((a, b)),)),
            (minus_one, (a, b)),
        ))
    if kind == "polynomial_moment":
        return _poly_from_terms(p["terms"])
    return None


def named_source_expression(spec: ProblemSpec) -> ProblemSpec:
    """Internal source-only moment-arithmetic macro; never replace the public spec.

    The centered original remains the source for variance/covariance. This
    polynomial is only a helper, related to that source by a generated Lean
    equality at probability measures, not by Python algebra.
    """
    if spec.estimand.kind not in NAMED_SOURCE_KINDS:
        raise ValueError("no opt-in named source macro for this estimand")

    def kernel(node: IRNode) -> Node:
        if isinstance(node, Obs):
            return Node("coord", name=node.name)
        if isinstance(node, Const):
            return Node("const", value=node.value)
        if isinstance(node, Pow) and 0 <= node.exp <= 8:
            return Node("pow", args=(kernel(node.base),), power=node.exp)
        if isinstance(node, (Add, Mul)):
            return Node("add" if isinstance(node, Add) else "mul",
                        args=tuple(kernel(child) for child in node.args))
        raise ValueError("named source kernel is outside bounded polynomial syntax")

    def moment(node: IRNode) -> Node:
        return Node("expectation", args=(kernel(node),), over=spec.model.observation)

    linear = linear_kernel_for(spec)
    if spec.estimand.kind == "ratio_of_means":
        body = Node("div", args=(
            moment(Obs(spec.estimand.params["numerator"])),
            moment(Obs(spec.estimand.params["denominator"])),
        ))
    elif linear is not None:
        body = moment(linear.kernel)
    else:
        polynomial = moment_polynomial_for(spec)
        if polynomial is None:
            raise ValueError("no source-only moment polynomial")
        terms: List[Node] = []
        for coefficient, kernels in polynomial.terms:
            factors = tuple(moment(k) for k in kernels)
            value = factors[0] if len(factors) == 1 else Node("mul", args=factors)
            if coefficient != 1:
                value = Node("mul", args=(Node("const", value=coefficient), value))
            terms.append(value)
        body = terms[0] if len(terms) == 1 else Node("add", args=tuple(terms))
    program = TargetProgram(version=1, definitions=(), body=body)
    return replace(
        spec, estimand=replace(spec.estimand, kind="expression", params={"program": program}))


def named_source_reason(spec: ProblemSpec) -> str:
    if spec.model.kind != "nonparametric":
        return "named source derivative proof requires the nonparametric model"
    if spec.estimand.kind == "iterated_mean":
        return ("iterated source derivative proof requires exactly one conditioning coordinate"
                if iterated_mean_for(spec) is None else "")
    linear = linear_kernel_for(spec)
    if linear is not None and isinstance(linear.kernel, Step):
        return fixed_observation_kernel_reason(linear.kernel, spec.model.observation)
    try:
        return _expression_shape_reason(named_source_expression(spec))
    except (ValueError, TypeError) as exc:
        return str(exc)


def fixed_observation_kernel_reason(kernel: IRNode, observation: Sequence[str]) -> str:
    """Bounded typed arithmetic/closed-threshold syntax, independent of any law.

    No expectation, unknown function, strict threshold, or negative power is
    admitted inside the fixed kernel. Integrability remains explicit in Lean.
    """
    stack = [kernel]
    while stack:
        node = stack.pop()
        if not isinstance(node, (Const, Obs, Add, Mul, Pow, Step)):
            return f"fixed observation kernel contains unsupported IR {type(node).__name__}"
        if isinstance(node, Pow) and not 0 <= node.exp <= 8:
            return "fixed observation kernel power is outside the bounded nonnegative grammar"
        if isinstance(node, Obs) and node.name not in observation:
            return f"fixed observation kernel mentions undeclared coordinate {node.name!r}"
        stack.extend(node.children())
    return ""


def named_source_unsupported_reason(spec: ProblemSpec, derivative: Optional[IRNode],
                                    candidate: Optional[IRNode]) -> str:
    return named_source_reason(spec) or _compiled_bridge_reason(derivative, candidate)


def ratio_polynomials_for(
    spec: ProblemSpec,
) -> Optional[Tuple[MomentPolynomial, MomentPolynomial]]:
    """`(A, B)` with `Ψ(Q) = A(Q)/B(Q)`, or ``None``."""
    kind = spec.estimand.kind
    p = spec.estimand.params
    one = Fraction(1)
    if kind == "ratio_of_means":
        return (
            MomentPolynomial(((one, (Obs(p["numerator"]),)),)),
            MomentPolynomial(((one, (Obs(p["denominator"]),)),)),
        )
    if kind == "ratio_of_polynomials":
        return (_poly_from_terms(p["numerator"]), _poly_from_terms(p["denominator"]))
    return None


def iterated_mean_for(spec: ProblemSpec) -> Optional[Tuple[str, str]]:
    """`(outcome, conditioning coordinate)` for `Ψ(Q) = E_Q[E_Q[Y|Z]]`.

    Only a SINGLE conditioning coordinate is encoded. σ(Z, W) would be the
    comap of the pair map and needs `Measurable.prodMk` plumbing that is not
    written, so a multi-coordinate `given` is refused rather than approximated
    by conditioning on one of them.
    """
    if spec.estimand.kind != "iterated_mean":
        return None
    given = spec.estimand.params["given"]
    if len(given) != 1:
        return None
    return (spec.estimand.params["of"], given[0])


# ---------------------------------------------------------------------------
# Lean rendering primitives
# ---------------------------------------------------------------------------
def _k(node: IRNode) -> str:
    """A kernel as a Lean term in the bound observation `ω`."""
    return lean_expr(node, omega="ω")


def _num(c: Fraction) -> str:
    return lean_expr(Const(c))


def _moment_at(node: IRNode, measure: str) -> str:
    """`∫ k dQ`, ALWAYS at the measure it is being evaluated at.

    Every call site passes the bound measure of `psiFun`, never `P`. Rendering
    one of these at the baseline while differentiating is the error the
    adversarial test fires, and `tests/test_nonlinear_family_compilation.py` fires exactly that
    mutation at the kernel to show it is rejected.
    """
    return f"(AutoEIF.PsiDeriv.psiMean (fun ω => {_k(node)}) {measure})"


def _baseline(node: IRNode) -> str:
    """`∫ k dP` — legitimate ONLY in a derivative's *value*, never inside Ψ."""
    return f"(∫ ω, {_k(node)} ∂P)"


def _weighted(node: IRNode) -> str:
    """`∫ k·s dP`, the score-weighted moment a derivative is built from."""
    return f"(∫ ω, {_k(node)} * s ω ∂P)"


def _right_sum(parts: Sequence[str]) -> str:
    """`a + (b + c)`, right-nested to match a `HasDerivAt.fun_add` chain."""
    out = parts[-1]
    for p in reversed(parts[:-1]):
        out = f"({p} + {out})"
    return out


def _poly_body(poly: MomentPolynomial, measure: str) -> str:
    """Ψ's body at `measure`, with every moment taken AT that measure."""
    parts = []
    for coeff, moments in poly.terms:
        if not moments:
            parts.append(_num(coeff))
            continue
        prod = _moment_at(moments[0], measure)
        for m in moments[1:]:
            prod = f"({prod} * {_moment_at(m, measure)})"
        parts.append(prod if coeff == 1 else f"({_num(coeff)} * {prod})")
    return _right_sum(parts)


def _poly_rate(poly: MomentPolynomial, *, freeze_baseline: bool = False) -> str:
    """`dΨ(s) = Σ_t c_t Σ_j (Π_{k≠j} ∫k_tk dP) · ∫k_tj·s dP`.

    `freeze_baseline` keeps only the `j = 0` summand of each product, which is
    precisely the rate one gets by treating the remaining factors as constants
    frozen at the baseline `P`. It is an ATTACK, never a code path: the emitted
    theorem then claims a false derivative for the real Ψ and must be rejected
    by the kernel.
    """
    parts = []
    for coeff, moments in poly.terms:
        if not moments:
            continue
        inner = []
        for j, m in enumerate(moments):
            if freeze_baseline and j > 0:
                continue
            factors = [_baseline(k) for i, k in enumerate(moments) if i != j]
            factors.append(_weighted(m))
            inner.append(" * ".join(factors))
        body = _right_sum([f"({x})" for x in inner])
        parts.append(body if coeff == 1 else f"({_num(coeff)} * {body})")
    if not parts:
        return "(0 : ℝ)"
    return _right_sum(parts)


def _poly_deriv_term(coeff: Fraction, moments: Sequence[IRNode],
                     idx: Dict[str, int]) -> str:
    """The `HasDerivAt` term for one `c_t Π_j ∫k_tj` summand."""
    if not moments:
        return f"(hasDerivAt_const (0 : ℝ) ({_num(coeff)} : ℝ))"
    d = f"d{idx[moments[0].serialize()]}"
    for m in moments[1:]:
        d = f"({d}.fun_mul d{idx[m.serialize()]})"
    if coeff != 1:
        d = f"({d}.const_mul ({_num(coeff)} : ℝ))"
    return d


def _poly_deriv(poly: MomentPolynomial, idx: Dict[str, int]) -> str:
    terms = [_poly_deriv_term(c, m, idx) for c, m in poly.terms]
    out = terms[-1]
    for t in reversed(terms[:-1]):
        out = f"({t}.fun_add {out})"
    return out


def _kernel_hyps(kernels: Sequence[IRNode]) -> Tuple[str, str]:
    """`(binders, arguments)` for the per-kernel integrability side conditions.

    These are REGULARITY hypotheses of the generated theorem, surfaced to the
    reader, not assumptions about the candidate.
    """
    binders, args = [], []
    for i, k in enumerate(kernels):
        binders.append(f"\n    (hk{i} : Integrable (fun ω => {_k(k)}) P)")
        binders.append(f"\n    (hk{i}s : Integrable (fun ω => {_k(k)} * s ω) P)")
        args.append(f"hk{i}")
        args.append(f"hk{i}s")
    return "".join(binders), " ".join(args)


def _score_binders() -> str:
    return ("(s : Ω → ℝ) {M : ℝ} (hM : 0 < M)\n"
            "    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)")


# ---------------------------------------------------------------------------
# The headline conjunct: what makes the bridge load-bearing
# ---------------------------------------------------------------------------
#: Binder names used INSIDE the headline's functional-derivative clause.
#:
#: Deliberately disjoint from every name the surrounding certificate binds —
#: `hh`, the `hk…` from `integral_linearity`, and the ratio route's own `hden`
#: (which is a condition on the IR-rendered denominator, NOT on `psiDen`). A
#: colliding name would be *shadowed* rather than rejected, so the clause would
#: silently quantify over the inner hypothesis while reading like the outer one.
_C_M = "cM"
_C_MPOS = "hcMpos"
_C_BDD = "hcbdd"
_C_MEAS = "hcmeas"
_C_SINT = "hcsint"
_C_SZERO = "hcszero"
_C_H = "hch"
_C_HS = "hchs"
_C_DEN = "hcden"
_C_Z = "hcZ"


def _conjunct_score_binders() -> Tuple[str, str]:
    """`(binders, intro names)` for the score and its boundedness conditions."""
    binders = (f" ({_C_M} : ℝ) ({_C_MPOS} : 0 < {_C_M})\n"
               f"      ({_C_BDD} : ∀ ω, |s ω| ≤ {_C_M}) ({_C_MEAS} : Measurable s)")
    return binders, f"{_C_M} {_C_MPOS} {_C_BDD} {_C_MEAS}"


def _conjunct_kernel_binders(kernels: Sequence[IRNode]) -> Tuple[str, str, str]:
    """`(binders, intro names, argument list)` for the per-kernel integrability."""
    binders, names = [], []
    for i, k in enumerate(kernels):
        binders.append(f"\n      (hck{i} : Integrable (fun ω => {_k(k)}) P)")
        binders.append(f"\n      (hck{i}s : Integrable (fun ω => {_k(k)} * s ω) P)")
        names.append(f"hck{i}")
        names.append(f"hck{i}s")
    return "".join(binders), " ".join(names), " ".join(names)


@dataclass(frozen=True)
class BridgeSpec:
    """How the headline theorem quotes this block's Ψ-derivative theorem.

    THE POINT OF THIS OBJECT. Without it, the functional block proves
    `psiFun_derivative_is_hRepr_inner` and the headline theorem never mentions
    it: deleting the ENTIRE block from a generated `mean` certificate leaves a
    file that still compiles and reports only the three standard axioms, so the
    bridge would be decorative in the statement the kernel checks.

    These fields let the host route splice the bridge into the headline's own
    ∀-type. Deleting the block then makes `psiFun` an unknown identifier *in the
    headline's statement*, which is a compile error, not a silently weaker
    certificate.
    """

    #: Extra binders the HEADLINE must carry before the clause can be stated —
    #: the iterated mean's conditioning coordinate, for instance.
    headline_binders: str = ""
    #: Binders inside the clause's `∀`, after `g`, `s` and the representative
    #: hypothesis.
    binders: str = ""
    #: The same names, for `intro`.
    intro: str = ""
    #: The complete proof term for the `HasDerivAt` goal.
    term: str = ""
    #: Extra arguments `psiFun` takes beyond the measure and `coord`.
    psi_app: str = ""


def headline_conjunct(blk: "FunctionalBlock", coord: str, *, tangent: str,
                      deriv_app: str, deriv_int: str) -> Tuple[str, str]:
    """`(proposition, tactic block)` for the headline's derivative clause.

    ``tangent``   Lean term for `T` (`(⊤ : Submodule ℝ ↥(L2ZeroMean P))`, or the
                  span route's `T P Y hZ`).
    ``deriv_app`` the derivative, applied down to a function on `↥T` — the SAME
                  term the `IsEfficientInfluenceFunction` clause is stated
                  against. That identity is the whole point: the clause says the
                  declared Ψ's derivative along the path with score `s` IS the
                  number `dψ g`, not merely some number that looks like it.
    ``deriv_int`` the route's `deriv_apply_eq_integral`, applied down to its
                  `g` argument.

    The clause quantifies over a tangent vector `g` and a pointwise
    representative `s` of it. The representative is explicit because `affinePath`
    needs a pointwise function while `g` is an a.e. class; `hrep` is what ties the
    two, and it is a hypothesis about `s`, never about the candidate.
    """
    b = blk.bridge
    nl = chr(10)
    prop = (
        f"\u2200 (g : \u21a5{tangent}) (s : \u03a9 \u2192 \u211d)" + nl
        + "      (hrep : (((g : \u21a5(L2ZeroMean P)) : Lp \u211d 2 P) : \u03a9 \u2192 \u211d) =\u1d50[P] s)"
        + f"{b.binders}," + nl
        + "      HasDerivAt" + nl
        + f"        (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord}{b.psi_app})" + nl
        + f"        ({deriv_app} g) 0"
    )
    # Unindented, one tactic per line. Lean 4 sequences tactics by COLUMN: a
    # line indented further than its predecessor is a CONTINUATION, not the
    # next tactic. The caller owns the indentation, so it can only be wrong
    # in one place.
    proof = nl.join([
        f"intro g s hrep {b.intro}",
        f"rw [{deriv_int} g hrep]",
        f"exact {b.term}",
    ])
    return prop, proof


# ---------------------------------------------------------------------------
# Closing a rational identity over integral atoms
# ---------------------------------------------------------------------------
#: A certificate closes several rational identities in the moments of the law,
#: by `field_simp` and `ring`. Both tactics compare their atoms up to
#: definitional equality, and an atom here is a Bochner integral of a lambda
#: term, so their cost grows with the number and the size of the atoms, not
#: with the algebra alone. The structural size of these identities is that of
#: the representer they are built from: the number of integral-atom
#: occurrences in its rendering (`identity_weight`). Above `GENERALISE_ABOVE`
#: the generated proof first replaces every distinct integral atom by a free
#: real variable (`generalise_atoms`), so that the same tactics close the same
#: equation over variables, and a proof that would otherwise be pasted twice is
#: stated once as a lemma (`candidate_form` in `routes.RepresenterFullTangent`).
#: At or below it the text is the plain single-pass form.
#:
#: The limit is the largest representer size of a ratio certificate that was
#: measured to compile in the plain form inside Lean's default heartbeat limit
#: and lies below the smallest measured size at which the plain form exceeds it.
GENERALISE_ABOVE = 276


def identity_weight(*statements: str) -> int:
    """Integral-atom occurrences in the rendered statement(s) of an identity.

    A structural size, read off the text that is about to be proved: every
    `∫`, and every `psiMean` (the same integral before it is unfolded), is one
    atom occurrence for `field_simp` and `ring`.
    """
    return sum(text.count("∫") + text.count("psiMean") for text in statements)


def generalise_atoms(atoms: Sequence[str], locations: Sequence[str] = (),
                     clear: Sequence[str] = ()) -> str:
    """Tactic lines abstracting each integral atom to a fresh real variable.

    ``atoms`` are the distinct integral terms of the identity; one `generalize`
    is emitted per atom, by one uniform rule, in the order given, each at the
    named hypotheses and at the goal. ``clear`` names the facts (integrability
    of the pieces, say) whose statements still mention the atoms and are no
    longer needed.
    """
    lines = []
    if clear:
        lines.append("  clear " + " ".join(clear))
    where = " at " + " ".join([*locations, "⊢"])
    for i, atom in enumerate(atoms):
        lines.append(f"  generalize {atom} = ιa{i}{where}")
    return "\n".join(lines)


def _moment_atoms(kernels: Sequence[IRNode]) -> List[str]:
    """`∫ k` and `∫ k·s` for every kernel: the atoms of a moment identity."""
    return [_weighted(k) for k in kernels] + [_baseline(k) for k in kernels]


def _ir_poly(node: IRNode, atom_index: Dict[str, int]) -> Optional[sp.Expr]:
    """``node`` as a polynomial in the atom variables, or ``None`` outside that form."""
    if isinstance(node, Const):
        return sp.Rational(node.value.numerator, node.value.denominator)
    if isinstance(node, Expectation):
        i = atom_index.get(node.body.serialize())
        return None if i is None else sp.Symbol(atom_var(i))
    if isinstance(node, (Add, Mul)):
        parts = [_ir_poly(a, atom_index) for a in node.args]
        if any(p is None for p in parts):
            return None
        return sp.Add(*parts) if isinstance(node, Add) else sp.Mul(*parts)
    if isinstance(node, Pow) and node.exp >= 0:
        base = _ir_poly(node.base, atom_index)
        return None if base is None else base ** node.exp
    return None


def inverted_bases(*nodes: IRNode) -> List[IRNode]:
    """Every distinct base raised to a negative power inside ``nodes``."""
    seen, out = set(), []

    def walk(n: IRNode) -> None:
        if isinstance(n, Pow) and n.exp < 0 and n.base.serialize() not in seen:
            seen.add(n.base.serialize())
            out.append(n.base)
        for c in n.children():
            walk(c)

    for node in nodes:
        walk(node)
    return out


def _lean_poly(p: sp.Expr) -> str:
    return "(" + str(p).replace("**", "^") + ")"


def _factor_form(p: sp.Expr) -> Tuple[sp.Rational, List[Tuple[sp.Expr, int]]]:
    """``p = c · Π fᵢ^mᵢ`` over the rationals, each ``fᵢ`` irreducible."""
    c, factors = sp.factor_list(sp.expand(p))
    return c, [(sp.expand(f), int(m)) for f, m in factors]


@dataclass(frozen=True)
class DenominatorPlan:
    """Tactic text that gives `field_simp` a non-zero variable for every inverse."""

    before: str      # facts and generalizations, placed before `field_simp`
    after: str       # the substitutions that restore the bases, placed after it


def denominator_plan(
    denominators: Sequence[Tuple[str, sp.Expr, str]],
    bases: Sequence[Tuple[sp.Expr, str]],
    *,
    exact: bool = False,
    forced: bool = False,
) -> Optional[DenominatorPlan]:
    """Give every inverted base of an identity a variable and a proof it is non-zero.

    ``field_simp`` clears an inverse only if it can prove the base non-zero, and
    it looks for that fact in the base's normal form. The declared denominator
    ``D`` is a hypothesis, but the compiler and the candidate often carry the
    inverse of an expansion of a power or a factor of ``D``, whose non-zero fact
    the tactic cannot derive. Each ``denominators`` entry is ``(hypothesis, D as
    a polynomial in the atom variables, D as the Lean term of the goal)``; each
    ``bases`` entry is a base polynomial and the Lean term as it occurs in the
    goal. Structure decides everything: ``D`` is factored over the integers,
    each irreducible factor is proved non-zero from the hypothesis, and each
    base is shown to be a constant times a product of those factors, so its
    non-zero fact follows by ``pow_ne_zero`` and ``mul_ne_zero``. The tactic
    text is returned only when some base is not already ``D`` itself (``exact``)
    or a power of ``D``, or when ``forced`` (the target's own inverses were
    cancelled, so only the representer's remain); otherwise, and whenever a
    base is not built from the factors of ``D``, ``None``.
    """
    if not denominators or not bases:
        return None
    dens = []
    for hyp, poly_d, text in denominators:
        c, factors = _factor_form(poly_d)
        dens.append((hyp, poly_d, text, c, factors))
    keys = {str(f): f for _, _, _, _, fs in dens for f, _ in fs}

    def exponents(p: sp.Expr) -> Optional[Tuple[sp.Rational, Dict[str, int]]]:
        c, fs = _factor_form(p)
        out: Dict[str, int] = {}
        for f, m in fs:
            if str(f) not in keys:
                return None
            out[str(f)] = out.get(str(f), 0) + m
        return c, out

    def is_power_of(b_exp: Dict[str, int], d_exp: Dict[str, int]) -> bool:
        if set(b_exp) != set(d_exp) or not d_exp:
            return False
        ratios = {Fraction(b_exp[f], d_exp[f]) for f in d_exp}
        if len(ratios) != 1:
            return False
        k = next(iter(ratios))
        return k.denominator == 1 and k >= 1 and (k == 1 or not exact)

    needs = forced
    shapes = []
    for poly_b, _ in bases:
        shape = exponents(poly_b)
        if shape is None:
            return None
        shapes.append(shape)
        if not any(is_power_of(shape[1], {str(f): m for f, m in fs})
                   for _, _, _, _, fs in dens):
            needs = True
    if not needs:
        return None

    before: List[str] = []
    names = {key: f"hfac{j}" for j, key in enumerate(sorted(keys))}
    done = set()
    for hyp, poly_d, text, c, factors in dens:
        product = " * ".join([_num(Fraction(int(c.p), int(c.q)))]
                             + [f"{_lean_poly(f)} ^ {m}" for f, m in factors])
        for f, _ in factors:
            key = str(f)
            if key in done:
                continue
            done.add(key)
            before += [
                f"  have {names[key]} : {_lean_poly(f)} ≠ 0 := by",
                "    intro h0",
                f"    have e : {text} = {product} := by ring",
                f"    exact {hyp} (e.trans (by rw [h0]; ring))",
            ]
    order = sorted(range(len(bases)), key=lambda i: -len(bases[i][1]))
    after: List[str] = []
    for n, i in enumerate(order):
        poly_b, text = bases[i]
        c, exps = shapes[i]
        terms = [(f"{_lean_poly(keys[key])} ^ {m}", f"(pow_ne_zero {m} {names[key]})")
                 for key, m in sorted(exps.items())]
        product = " * ".join([_num(Fraction(int(c.p), int(c.q)))] + [t for t, _ in terms])
        proof = "(by norm_num)"
        for _, p in terms:
            proof = f"(mul_ne_zero {proof} {p})"
        before += [
            f"  generalize hbase{n} : {text} = ιb{n}",
            f"  have hbnz{n} : ιb{n} ≠ 0 := by",
            f"    have e : ιb{n} = {product} := by rw [← hbase{n}]; ring",
            "    rw [e]",
            f"    exact {proof}",
        ]
        after.append(f"  try subst hbase{n}")
    return DenominatorPlan("\n".join(before), "\n".join(after))


# ---------------------------------------------------------------------------
# The representer bridge: `dΨ(s) = ∫ hRepr·s dP`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Bridge:
    """How `hRepr·s` is split into a linear combination of `∫k·s dP` and `∫s dP`.

    The decomposition is computed HERE, from the representer the certificate
    actually defines, and then CHECKED by the kernel: the pointwise rewriting is
    only an algebraic restatement of whatever `hRepr` happens to be, so an
    injected representer survives that step and fails at the closing `ring`,
    where the estimand-derived rate and the injected representer's integral
    differ. Either way the certificate does not elaborate.
    """

    rhs: str            # the right-hand side of the pointwise rewriting
    haves: str          # the `have hA… : Integrable …` block
    rw_chain: str       # the `integral_add …` rewrites, comma separated
    needs_mean_zero: bool
    fact_names: Tuple[str, ...] = ()   # the integrability facts `haves` introduces
    #: With coefficients abstracted: the `generalize` lines that give each
    #: coefficient mentioning an atom a variable, the `haves` and `rw_chain`
    #: restated over those variables, and the names to substitute back.
    gamma_lines: str = ""
    gamma_names: Tuple[str, ...] = ()


def _bridge_proof(hrepr: IRNode, kernel_index: Dict[str, int],
                 spellings: Optional[Sequence[str]] = None) -> _Bridge:
    """Everything the representer identity's proof needs, as Lean text.

    With ``spellings`` (the integral atoms as the representer renders them, in
    atom order) the integrability statements are written over a variable for
    each coefficient that mentions an atom: they repeat every coefficient, so
    their size, not the algebra, bounds a long representer.
    """
    summands = decompose(hrepr)
    n = len(summands)
    pieces, short, int_proofs = [], [], []
    gamma: Dict[str, str] = {}
    for summand in summands:
        c = lean_expr(summand.coeff, omega="ω")
        cs = c
        if spellings is not None:
            c_var = atoms_as_variables(c, spellings)
            if ATOM_PREFIX in c_var:
                gamma.setdefault(c_var, f"ιg{len(gamma)}")
                cs = gamma[c_var]
            else:
                cs = c_var
        if summand.kernel is None:
            # An ω-free summand contributes `c·∫s dP`, which vanishes only
            # because the score is mean-zero. That is why `hsmean` becomes a
            # hypothesis exactly when such a summand is present.
            pieces.append(f"({c}) * (s ω)")
            short.append(f"({cs}) * (s ω)")
            int_proofs.append("hsint.const_mul _")
        else:
            pieces.append(f"({c}) * ({_k(summand.kernel)} * s ω)")
            short.append(f"({cs}) * ({_k(summand.kernel)} * s ω)")
            int_proofs.append(
                f"hk{kernel_index[summand.kernel.serialize()]}s.const_mul _")
    lines = [f"  have hA{i} : Integrable (fun ω => {short[i]}) P := {int_proofs[i]}"
             for i in range(n)]
    leaves = [f"hA{i}" for i in range(n)]
    facts: Tuple[str, ...] = ()
    if spellings is not None and n > 1:
        # A balanced tree of sums, written as proof terms: no statement repeats
        # a prefix, a tail or a coefficient; the rewrites unify them with the goal.
        rhs_text, _, _ = balanced_sum(pieces, leaves, "hT")
        _, _, order = balanced_sum(short, [f"({p})" for p in int_proofs], "hT", inline=True)
        lines = []
        rws = [f"integral_add {left} {right}" for left, right in order]
        facts = ()
    else:
        rhs_text = _right_sum(pieces)
        # Tails, so every `integral_add` is applied to an explicit lambda: passing
        # `Integrable (f + g)` instead makes `rw` fail to find the pattern, because
        # `Pi.add` is not beta-reduced in the rewrite target.
        def _tail_name(i: int) -> str:
            return f"hA{i}" if i == n - 1 else f"hT{i}"

        for i in range(n - 2, 0, -1):
            lines.append(
                f"  have hT{i} : Integrable (fun ω => {_right_sum(short[i:])}) P := "
                f"hA{i}.add {_tail_name(i + 1)}")
        rws = [f"integral_add hA{i} {_tail_name(i + 1)}" for i in range(n - 1)]
        facts = tuple(leaves + [f"hT{i}" for i in range(1, n - 1)])
    ordered = sorted(gamma, key=len, reverse=True)
    return _Bridge(
        rhs=rhs_text,
        haves="\n".join(lines),
        rw_chain=", ".join(rws),
        needs_mean_zero=any(x.kernel is None for x in summands),
        fact_names=facts,
        gamma_lines="\n".join(f"  generalize hg{gamma[t][2:]} : {t} = {gamma[t]}" for t in ordered),
        gamma_names=tuple(f"hg{gamma[t][2:]}" for t in ordered),
    )


# ---------------------------------------------------------------------------
# Scopes
# ---------------------------------------------------------------------------
_PATH_CLASS_NOTES = (
    "Ψ is defined in Lean from the estimand and its derivative is proved, "
    "but only along BOUNDED AFFINE paths dP_t/dP = 1 + t·s. StatLean's "
    "`derivative_spec` quantifies over every QMD path with score in T; no "
    "theorem here bridges the two, so this is not a model-valid "
    "pathwise derivative.",
    "The score must be bounded. An unbounded score in the tangent space is "
    "not covered.",
    "WHERE THE BRIDGE SITS IN THE FILE. By default the bridge theorem "
    "`psiFun_derivative_is_hRepr_inner` is a declaration of the certificate — "
    "it elaborates, and `#print axioms` audits it — but the HEADLINE theorem's "
    "type does not quote it, so deleting the whole functional block leaves a "
    "file that still compiles. This is the designed boundary: "
    "the core verdict is the representation statement. Setting "
    "`routes.STRONG_BRIDGE_HEADLINE` puts the derivative clause into the "
    "headline's own type, at which point deleting the block is a compile error; "
    "that headline has no independently rendered expected type, so it reports "
    "lean_typechecked=False.",
)


def _scope(*extra: str) -> ProofScope:
    """The scope a certificate carrying this block may claim.

    `functional_derivative_lean` is the target-derivative row of
    `docs/trust-model.md`, and it is `PROVED_NAMED_PATH_CLASS`, never
    `PROVED_DECLARED_MODEL`: bounded affine paths are one family, not every
    model-valid path.

    `tangent_connection="STRUCTURAL"` is the value for the nonparametric host.
    The span route hosts the same block over a tangent space the USER declared
    and overrides it to `DECLARED`, which is the weaker reading.
    """
    return ProofScope(
        candidate_representation="PROVED",
        tangent_connection="STRUCTURAL",
        candidate_membership="PROVED",
        functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
        notes=_PATH_CLASS_NOTES + extra,
    )


LINEAR_SCOPE = _scope()

_REPRESENTER_MODULO_CONSTANTS = (
    "The bridge identifies the representer only up to an additive ω-free "
    "constant: the proof uses ∫s dP = 0, so a representer differing from the "
    "declared functional's by a constant would also satisfy it. This is a "
    "property of L²₀(P): the bridge rejects a wrong KERNEL, not a wrong "
    "centring."
)

_VARIANCE_FORM = (
    "Ψ is encoded in the second-moment form ∫Y²dQ − (∫YdQ)², with every moment "
    "taken at Q. It coincides with ∫(Y − ∫Y)²dQ only where Q has total mass "
    "one, which holds along the path on its admissible interval |t| < 1/M."
)

POLYNOMIAL_SCOPE = _scope(_REPRESENTER_MODULO_CONSTANTS)
VARIANCE_SCOPE = _scope(_REPRESENTER_MODULO_CONSTANTS, _VARIANCE_FORM)
RATIO_SCOPE = _scope(
    _REPRESENTER_MODULO_CONSTANTS,
    "B(P) ≠ 0 is a HYPOTHESIS of the generated Lean statement, not a Python "
    "side condition. The derivative is asserted only where the functional is "
    "defined; nothing here proves that a given P satisfies it.",
)
ITERATED_SCOPE = _scope(
    "Ψ is encoded as ∫ E_Q[Y | σ(Z)] dQ with σ(Z) the comap of the declared "
    "conditioning coordinate, and its equality with ∫Y dQ is PROVED at the "
    "path measure by Mathlib's `integral_condExp` (the tower property). It is "
    "not substituted in Python.",
    "The conditioning coordinate must be measurable; that is a hypothesis of "
    "the generated theorem.",
)


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------
_PSI_DOC = """/-! ### Ψ itself, compiled from the estimand

Ψ as a function of the MEASURE, written from the specification and not from
the candidate. -/
"""

_PSI_DEF_DOC = """/-- `Ψ(Q)` for this estimand.

Does not require `[IsProbabilityMeasure Q]`: the integral is defined
for any measure, and along the path `P_t` the probability-measure property holds
only on the admissible interval `|t| < 1/M`. Demanding it here would make
`psiFun (affinePath P s t)` fail to elaborate — the definition must be total so
that the THEOREMS can carry the admissibility hypothesis where it belongs. -/"""

_BRIDGE_DOC = """/-- **The bridge**: a wrong representer fails to compile.

This states the derivative of the DECLARED Ψ with the rate written against
THIS certificate's `hRepr`. Substitute the representer of a different
functional and the statement stops being provable from the estimand-derived
derivative, so this declaration fails to elaborate: the wrong-Ψ substitution is
a COMPILE ERROR rather than something only the numerical layers catch. -/"""


def _linear_source(spec: ProblemSpec, coord: str) -> str:
    lin = linear_kernel_for(spec)
    if lin is None:
        # Unreachable while LINEAR_KINDS and `linear_kernel_for`'s branches
        # agree, which is exactly the invariant worth enforcing: adding a kind
        # to LINEAR_KINDS without a kernel would otherwise surface as an
        # AttributeError on None deep inside string rendering.
        raise ValueError(
            f"estimand kind {spec.estimand.kind!r} is listed in LINEAR_KINDS "
            f"but linear_kernel_for returned no kernel for it; the linear "
            f"Ψ-block cannot be written without one"
        )
    g = _k(lin.kernel)
    gs = f"({g}) * s ω"
    return f'''
{_PSI_DOC}
{_PSI_DEF_DOC}
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  ∫ ω, {g} ∂Q

/-- **The derivative of THAT Ψ**, along bounded affine paths.

Instantiates `AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine`, which is generic in
its integrand. The representer of a linear functional is therefore the kernel
itself — proved here, not asserted by Python.

SCOPE: bounded affine paths only. This is not `PathwiseDifferentiableAt`. -/
theorem psiFun_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}
    (hg : Integrable (fun ω => {g}) P)
    (hgs : Integrable (fun ω => {gs}) P) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, {gs} ∂P) 0 :=
  AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (fun ω => {g}) s hM hb hs hg hgs

/-- The kernel IS the representer: `dψ(s) = ∫ g·s dP`. Stated separately so the
certificate below can cite it, which is what makes the certificate a statement
about the declared Ψ rather than about a representer handed to it. -/
theorem psiFun_representer (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (s : Ω → ℝ) :
    (∫ ω, {gs} ∂P) = ∫ ω, ({g}) * s ω ∂P := rfl
'''


def _linear_bridge(coord: str) -> str:
    return _BRIDGE_DOC + f"""
theorem psiFun_derivative_is_hRepr_inner
    (P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ) {_score_binders()}
    (hg : Integrable (hRepr P {coord}) P)
    (hgs : Integrable (fun ω => hRepr P {coord} ω * s ω) P) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 :=
  AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (hRepr P {coord}) s hM hb hs hg hgs

#print axioms psiFun_derivative_is_hRepr_inner
"""


def _needs_mean_zero(hrepr: IRNode) -> bool:
    """Whether the representer carries an ω-free summand.

    Mirrors `_bridge_proof`'s own test rather than re-deriving it, so the clause
    asks for `∫s dP = 0` exactly where the bridge theorem it cites does.
    """
    return any(x.kernel is None for x in decompose(hrepr))


def _linear_bridge_spec(coord: str) -> BridgeSpec:
    """The linear family's clause: the score's bounds plus two integrabilities."""
    sb, sn = _conjunct_score_binders()
    binders = (sb
               + f"\n      ({_C_H} : Integrable (hRepr P {coord}) P)"
               + f"\n      ({_C_HS} : Integrable (fun ω => hRepr P {coord} ω * s ω) P)")
    return BridgeSpec(
        binders=binders,
        intro=f"{sn} {_C_H} {_C_HS}",
        term=(f"psiFun_derivative_is_hRepr_inner P {coord} s "
              f"{_C_MPOS} {_C_BDD} {_C_MEAS} {_C_H} {_C_HS}"),
    )


def _poly_bridge_spec(kernels: Sequence[IRNode], coord: str, *,
                      needs_mean_zero: bool, den: bool) -> BridgeSpec:
    """The moment-polynomial and ratio clause.

    ``needs_mean_zero`` mirrors `_score_integrability`: `∫s dP = 0` is demanded
    exactly where the representer carries an ω-free summand, so the clause asks
    for no more than the bridge theorem it discharges itself with.
    """
    sb, sn = _conjunct_score_binders()
    kb, kn, ka = _conjunct_kernel_binders(kernels)
    mz_b = f"\n      ({_C_SINT} : Integrable s P)"
    mz_n = _C_SINT
    mz_a = f" {_C_SINT}"
    if needs_mean_zero:
        mz_b += f"\n      ({_C_SZERO} : ∫ ω, s ω ∂P = 0)"
        mz_n += f" {_C_SZERO}"
        mz_a += f" {_C_SZERO}"
    den_b = f"\n      ({_C_DEN} : psiDen P {coord} ≠ 0)" if den else ""
    den_n = f" {_C_DEN}" if den else ""
    den_a = f" {_C_DEN}" if den else ""
    return BridgeSpec(
        binders=sb + mz_b + kb + den_b,
        intro=f"{sn} {mz_n} {kn}{den_n}",
        term=(f"psiFun_derivative_is_hRepr_inner P {coord} s "
              f"{_C_MPOS} {_C_BDD} {_C_MEAS}{mz_a} {ka}{den_a}"),
    )


def _iterated_bridge_spec(given: str, coord: str) -> BridgeSpec:
    """The iterated mean's clause.

    The conditioning coordinate is bound by the HEADLINE rather than by the
    clause, because `psiFun` takes it as an argument and the clause's conclusion
    mentions `psiFun`. Its measurability stays inside the clause: it is a side
    condition of the derivative, not of the functional's definition.
    """
    given = lean_name(given)
    extra = "" if given in coord.split() else f" ({given} : Ω → ℝ)"
    apply_z = "" if given in coord.split() else f" {given}"
    sb, sn = _conjunct_score_binders()
    binders = (f"\n      ({_C_Z} : Measurable {given})" + sb
               + f"\n      ({_C_SINT} : Integrable s P)"
               + f"\n      ({_C_SZERO} : ∫ ω, s ω ∂P = 0)"
               + f"\n      ({_C_H} : Integrable (hRepr P {coord}) P)"
               + f"\n      ({_C_HS} : Integrable (fun ω => hRepr P {coord} ω * s ω) P)")
    return BridgeSpec(
        headline_binders=extra,
        binders=binders,
        intro=f"{_C_Z} {sn} {_C_SINT} {_C_SZERO} {_C_H} {_C_HS}",
        term=(f"psiFun_derivative_is_hRepr_inner P {coord}{apply_z} {_C_Z} s "
              f"{_C_MPOS} {_C_BDD} {_C_MEAS} {_C_SINT} {_C_SZERO} {_C_H} {_C_HS}"),
        psi_app=apply_z,
    )


def _all_kernels(polys: Sequence["MomentPolynomial"], hrepr: IRNode) -> List[IRNode]:
    """Every kernel that needs an integrability hypothesis, Ψ's first.

    A representer may mention a kernel Ψ does not — which is exactly what an
    INJECTED representer looks like. Including it keeps the generated theorem's
    side conditions well-formed, so the injection is caught by the
    mathematics at the closing `ring` rather than by an unbound identifier.
    """
    out: List[IRNode] = []
    seen = set()
    for poly in polys:
        for k in poly.kernels():
            if k.serialize() not in seen:
                seen.add(k.serialize())
                out.append(k)
    for summand in decompose(hrepr):
        if summand.kernel is not None and summand.kernel.serialize() not in seen:
            seen.add(summand.kernel.serialize())
            out.append(summand.kernel)
    return out


def _deriv_haves(kernels: Sequence[IRNode]) -> str:
    """One `psiMean_hasDerivAt_affine` instance per kernel, named `d0`, `d1`, …"""
    return "\n".join(
        f"  have d{i} := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P "
        f"(fun ω => {_k(k)}) s hM hb hs hk{i} hk{i}s"
        for i, k in enumerate(kernels)
    )


def _score_integrability(needs_mean_zero: bool) -> Tuple[str, str]:
    """`(binders, arguments)` for the score's own side conditions.

    `∫s dP = 0` is demanded exactly when the representer carries an ω-free
    summand, whose contribution `c·∫s dP` vanishes for no other reason. It is
    not a convenience: it is what makes the affine path a submodel at all
    (`affinePath_isProbabilityMeasure`), and it is why the bridge pins the
    representer only modulo constants.
    """
    if needs_mean_zero:
        return ("\n    (hsint : Integrable s P) (hsmean : ∫ ω, s ω ∂P = 0)",
                " hsint hsmean")
    return "\n    (hsint : Integrable s P)", " hsint"


def _polynomial_block(poly: MomentPolynomial, hrepr: IRNode, coord: str,
                      *, scope_note: str, attack: Optional[str]) -> str:
    """Ψ, its derivative, the representer identity and the bridge."""
    kernels = _all_kernels((poly,), hrepr)
    idx = {k.serialize(): i for i, k in enumerate(kernels)}
    binders, args = _kernel_hyps(kernels)
    rate = _poly_rate(poly, freeze_baseline=(attack == "freeze_baseline_mean"))
    bridge = _bridge_proof(hrepr, idx)
    haves, rw_chain = bridge.haves, bridge.rw_chain
    mz_binders, mz_args = _score_integrability(bridge.needs_mean_zero)
    deriv_haves = _deriv_haves(kernels)
    split_rhs = bridge.rhs
    rw_step = f"rw [hsplit, {rw_chain}]" if rw_chain else "rw [hsplit]"
    mz_step = "\n  rw [hsmean]" if bridge.needs_mean_zero else ""
    return f'''
{_PSI_DOC}
{_PSI_DEF_DOC}
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {_poly_body(poly, "Q")}

/-- **The derivative of THAT Ψ**, along bounded affine paths.

Every factor of every product is differentiated AT THE PATH MEASURE; the
base-point factors the product rule leaves behind are collapsed by
`affinePath_zero`, so no moment is frozen at the baseline.

SCOPE: bounded affine paths only. This is not `PathwiseDifferentiableAt`. -/
theorem psiFun_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{binders} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      ({rate}) 0 := by
{deriv_haves}
  simp only [psiFun]
  refine HasDerivAt.congr_deriv {_poly_deriv(poly, idx)} ?_
  try simp only [AutoEIF.PsiDeriv.affinePath_zero, AutoEIF.PsiDeriv.psiMean]
  try ring

/-- **The representer identity.** `dψ(s) = ⟪hRepr, s⟫`.

{scope_note} -/
theorem psiFun_representer (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (s : Ω → ℝ){mz_binders}{binders} :
    ({rate}) = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
{haves}
  have hsplit : (fun ω => hRepr P {coord} ω * s ω)
      = fun ω => {split_rhs} := by
    funext ω
    simp only [hRepr]
    ring
  {rw_step}
  try simp only [integral_const_mul]{mz_step}
  try ring

{_BRIDGE_DOC}
theorem psiFun_derivative_is_hRepr_inner (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{mz_binders}{binders} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  rw [← psiFun_representer P {coord} s{mz_args} {args}]
  exact psiFun_hasDerivAt P {coord} s hM hb hs {args}

#print axioms psiFun_derivative_is_hRepr_inner
'''


def _ratio_block(num: MomentPolynomial, den: MomentPolynomial, hrepr: IRNode,
                 coord: str, *, attack: Optional[str]) -> str:
    kernels = _all_kernels((num, den), hrepr)
    idx = {k.serialize(): i for i, k in enumerate(kernels)}
    binders, args = _kernel_hyps(kernels)
    rate_n = _poly_rate(num)
    rate_d = _poly_rate(den)
    rate = (f"((({rate_n}) * psiDen P {coord} - psiNum P {coord} * ({rate_d}))"
            f" / (psiDen P {coord}) ^ 2)")
    # Past the structural limit the identity is closed over free variables, and
    # the integral is split over variable coefficients.
    heavy = identity_weight(_bridge_proof(hrepr, idx).rhs) > GENERALISE_ABOVE
    k_count = len(kernels)
    spellings = ([""] * k_count + [lean_expr(Expectation(k)) for k in kernels]) if heavy else None
    bridge = _bridge_proof(hrepr, idx, spellings)
    haves, rw_chain = bridge.haves, bridge.rw_chain
    mz_binders, mz_args = _score_integrability(bridge.needs_mean_zero)
    deriv_haves = _deriv_haves(kernels)
    split_rhs = bridge.rhs
    rw_step = f"rw [hsplit, {rw_chain}]" if rw_chain else "rw [hsplit]"
    mz_step = "\n  rw [hsmean]" if bridge.needs_mean_zero else ""
    split_gen = ""
    atom_step = ""
    if heavy:
        atoms = _moment_atoms(kernels)
        split_gen = "\n" + "\n".join(
            f"    generalize {a} = {atom_var(n)}" for n, a in enumerate(atoms) if n >= k_count)
        eq = "\n".join(f"  generalize ha{n} : {a} = {atom_var(n)} at hd ⊢"
                        for n, a in enumerate(atoms))
        rw_step = "\n".join(filter(None, [
            "rw [hsplit]", eq, bridge.gamma_lines, haves,
            f"  rw [{rw_chain}]" if rw_chain else ""]))
        haves = ""
        restore = ", ".join(f"ha{n}" for n in range(len(atoms)))
        atom_step = (f"\n  try simp only [{restore}]"
                     + (f"\n  clear {' '.join(bridge.fact_names)}" if bridge.fact_names else "")
                     + "".join(f"\n  try subst {g}" for g in bridge.gamma_names))
    if attack == "drop_denominator_nonzero":
        den_binder = ""
        den_arg = ""
        den_proof = "by simp [AutoEIF.PsiDeriv.affinePath_zero]"
    else:
        den_binder = f"\n    (hden : psiDen P {coord} ≠ 0)"
        den_arg = " hden"
        den_proof = "by simpa [AutoEIF.PsiDeriv.affinePath_zero] using hden"
    return f'''
{_PSI_DOC}
/-- The numerator functional, at the measure it is evaluated at. -/
noncomputable def psiNum (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {_poly_body(num, "Q")}

/-- The denominator functional, at the measure it is evaluated at. -/
noncomputable def psiDen (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {_poly_body(den, "Q")}

{_PSI_DEF_DOC}
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  psiNum Q {coord} / psiDen Q {coord}

theorem psiNum_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{binders} :
    HasDerivAt (fun t => psiNum (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      ({rate_n}) 0 := by
{deriv_haves}
  simp only [psiNum]
  refine HasDerivAt.congr_deriv {_poly_deriv(num, idx)} ?_
  try simp only [AutoEIF.PsiDeriv.affinePath_zero, AutoEIF.PsiDeriv.psiMean]
  try ring

theorem psiDen_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{binders} :
    HasDerivAt (fun t => psiDen (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      ({rate_d}) 0 := by
{deriv_haves}
  simp only [psiDen]
  refine HasDerivAt.congr_deriv {_poly_deriv(den, idx)} ?_
  try simp only [AutoEIF.PsiDeriv.affinePath_zero, AutoEIF.PsiDeriv.psiMean]
  try ring

/-- **The derivative of Ψ = A/B**, by Mathlib's quotient rule.

`B(P) ≠ 0` is a hypothesis of THIS statement. The functional is defined and
pathwise differentiable only where it holds, and nothing here claims it holds
at a particular `P`. -/
theorem psiFun_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{binders}{den_binder} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      {rate} 0 := by
  have dA := psiNum_hasDerivAt P {coord} s hM hb hs {args}
  have dB := psiDen_hasDerivAt P {coord} s hM hb hs {args}
  have h0 : (fun t => psiDen (AutoEIF.PsiDeriv.affinePath P s t) {coord}) 0 ≠ 0 :=
    {den_proof}
  have H := dA.fun_div dB h0
  simpa [psiFun, AutoEIF.PsiDeriv.affinePath_zero] using H

/-- **The representer identity** for the ratio. -/
theorem psiFun_representer (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (s : Ω → ℝ){mz_binders}{binders}
    (hden : psiDen P {coord} ≠ 0) :
    {rate} = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
  have hd : psiDen P {coord} ≠ 0 := hden
  simp only [psiNum, psiDen, AutoEIF.PsiDeriv.psiMean] at hd ⊢
{haves}
  have hsplit : (fun ω => hRepr P {coord} ω * s ω)
      = fun ω => {split_rhs} := by
    funext ω
    simp only [hRepr]{split_gen}
    ring
  {rw_step}
  try simp only [integral_const_mul]{mz_step}{atom_step}
  field_simp
  try ring

{_BRIDGE_DOC}
theorem psiFun_derivative_is_hRepr_inner (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{mz_binders}{binders}
    (hden : psiDen P {coord} ≠ 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  rw [← psiFun_representer P {coord} s{mz_args} {args} hden]
  exact psiFun_hasDerivAt P {coord} s hM hb hs {args}{den_arg}

#print axioms psiFun_derivative_is_hRepr_inner
'''


def _iterated_block(outcome: str, given: str, coord: str) -> str:
    """Ψ = E[E[Y|Z]], differentiated through the tower property.

    `Z` is bound as a coordinate, not as a sub-σ-algebra, which is also how
    `psiIterated` takes it: a `MeasurableSpace Ω` binder is a local instance and
    would silently capture every later `Measure Ω` in the same statement.
    """
    outcome, given = lean_name(outcome), lean_name(given)
    hgiven = lean_derived("h", given)
    extra = "" if given in coord.split() else f" ({given} : Ω → ℝ)"
    apply_z = "" if given in coord.split() else f" {given}"
    return f'''
{_PSI_DOC}
/-- `Ψ(Q) = E_Q[ E_Q[{outcome} | σ({given})] ]`, conditioning on the σ-algebra
generated by the declared coordinate `{given}`.

This is the DECLARED functional. That it equals `E_Q[{outcome}]` is the TOWER
PROPERTY, proved in the prelude as `psiIterated_eq_psiMean` and applied below at
the PATH measure — not a substitution performed in Python. -/
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ){extra} : ℝ :=
  AutoEIF.PsiDeriv.psiIterated Q {given} (fun ω => {outcome} ω)

{_BRIDGE_DOC}
theorem psiFun_derivative_is_hRepr_inner (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ){extra} ({hgiven} : Measurable {given}) {_score_binders()}
    (hsint : Integrable s P) (hsmean : ∫ ω, s ω ∂P = 0)
    (hg : Integrable (hRepr P {coord}) P)
    (hgs : Integrable (fun ω => hRepr P {coord} ω * s ω) P) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord}{apply_z})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 :=
  AutoEIF.PsiDeriv.psiIterated_hasDerivAt_affine P {given} {hgiven}
    (hRepr P {coord}) s hM hb hs hsint hsmean hg hgs

#print axioms psiFun_derivative_is_hRepr_inner
'''


@dataclass(frozen=True)
class _ExpressionJet:
    """A scalar source expression's value and affine-path rate at the baseline."""

    value: str
    rate: str
    proof: str


def _expression_kernels(program: TargetProgram, hrepr: IRNode) -> List[IRNode]:
    out: List[IRNode] = []
    seen = set()

    def add(kernel: IRNode) -> None:
        key = kernel.serialize()
        if key not in seen:
            seen.add(key)
            out.append(kernel)

    def visit(node: Node) -> None:
        if node.op == "expectation":
            add(_target_kernel(node.args[0]))
        else:
            for child in node.args:
                visit(child)

    for _, body in program.definitions:
        visit(body)
    visit(program.body)
    for summand in decompose(_expanded_representer(hrepr)):
        if summand.kernel is not None:
            add(summand.kernel)
    return out


def expression_regularity_kernels(spec: ProblemSpec, derivative: IRNode) -> Tuple[IRNode, ...]:
    """Typed regularity obligations, not a proposed theorem or proof string.

    Both the proof and its independent statement renderer enumerate these
    observation kernels. Their integrability is an explicit hypothesis; no
    source/derivative equality is inferred from this enumeration.
    """
    if spec.estimand.kind == "iterated_mean":
        return tuple(_fixed_kernel_regularity(Obs(spec.estimand.params["of"]), derivative))
    linear = linear_kernel_for(spec) if spec.estimand.kind in NAMED_SOURCE_KINDS else None
    if linear is not None and isinstance(linear.kernel, Step):
        return tuple(_fixed_kernel_regularity(linear.kernel, derivative))
    source = named_source_expression(spec) if spec.estimand.kind in NAMED_SOURCE_KINDS else spec
    return tuple(_expression_kernels(source.estimand.params["program"], derivative))


def _fixed_kernel_regularity(kernel: IRNode, derivative: IRNode) -> List[IRNode]:
    # One fixed integral is a one-term moment polynomial. Reuse its stable
    # source-first obligation enumeration, including actual derivative kernels.
    source = MomentPolynomial(((Fraction(1), (kernel,)),))
    return _all_kernels((source,), _expanded_representer(derivative))


def legal_affine_headline_conjunct(
    blk: "FunctionalBlock", spec: ProblemSpec, derivative: IRNode, coord: str,
    *, deriv_app: str, deriv_int: str,
) -> Tuple[str, str]:
    """Proposer for the bounded-score affine-path clause.

    Mean zero is required even if the algebraic bridge does not need it: the
    path must remain a probability measure on an open neighbourhood of 0.
    The independently rendered external type lives in ``routes.py``.
    """
    kernels = expression_regularity_kernels(spec, derivative)
    sb, sn = _conjunct_score_binders()
    kb, kn, _ = _conjunct_kernel_binders(kernels)
    conditioning_binder, conditioning_name = "", ""
    if spec.estimand.kind == "iterated_mean":
        pair = iterated_mean_for(spec)
        if pair is None:
            raise ValueError("the source path requires exactly one conditioning coordinate")
        conditioning_binder = f"\n      ({_C_Z} : Measurable {pair[1]})"
        conditioning_name = f" {_C_Z}"
    source_denominator_count = (blk.denominator_count
                                if spec.estimand.kind == "expression" else 0)
    db = "".join(
        f"\n      (hcden{i} : psiDen{i} P {coord} ≠ 0)"
        for i in range(source_denominator_count)
    )
    dn = " ".join(f"hcden{i}" for i in range(source_denominator_count))
    path = "AutoEIF.PsiDeriv.affinePath P s"
    prop = (
        "∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)\n"
        "      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)"
        + sb + "\n      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0)"
        + kb + conditioning_binder + db + ",\n"
        + f"      {path} 0 = P ∧ 0 < 1 / cM ∧\n"
        + "      (∀ t : ℝ, |t| < 1 / cM →\n"
        + f"        IsProbabilityMeasure ({path} t) ∧\n"
        + f"        Measure.AbsolutelyContinuous ({path} t) P) ∧\n"
        + f"      HasDerivAt (fun t => psiFun ({path} t) {coord})\n"
        + f"        ({deriv_app} g) 0"
    )
    proof = "\n".join([
        f"intro g s hrep {sn} hcsint hcszero {kn}{conditioning_name} {dn}",
        "refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hcMpos, ?_, ?_⟩",
        "· intro t ht",
        "  refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure",
        "    hcmeas hcsint hcszero hcMpos hcbdd ht, ?_⟩",
        "  exact withDensity_absolutelyContinuous P _",
        f"· rw [{deriv_int} g hrep]",
        f"  exact {blk.bridge.term}",
    ])
    return prop, proof


def _expression_jet(node: Node, definitions: Dict[str, Node],
                    idx: Dict[str, int], denominators: List[Node],
                    leaf_jets: Optional[Dict[Node, _ExpressionJet]] = None) -> _ExpressionJet:
    # A source theorem can supply a checked leaf without inventing another
    # arithmetic language. All scalar operators still use this same calculus.
    if leaf_jets is not None and node in leaf_jets:
        return leaf_jets[node]
    if node.op == "ref":
        return _expression_jet(definitions[node.name], definitions, idx, denominators, leaf_jets)
    if node.op == "const":
        value = _num(node.value)
        return _ExpressionJet(value, "(0 : ℝ)",
                              f"(hasDerivAt_const (0 : ℝ) ({value} : ℝ))")
    if node.op == "expectation":
        kernel = _target_kernel(node.args[0])
        i = idx[kernel.serialize()]
        return _ExpressionJet(_moment_at(kernel, "P"), _weighted(kernel), f"d{i}")
    if node.op == "pow":
        child = _expression_jet(node.args[0], definitions, idx, denominators, leaf_jets)
        value = f"({child.value} ^ {node.power})"
        rate = ("(0 : ℝ)" if node.power == 0 else
                f"(({node.power} : ℝ) * ({child.value} ^ {node.power - 1}) * ({child.rate}))")
        return _ExpressionJet(value, rate, f"({child.proof}.pow {node.power})")
    children = [_expression_jet(child, definitions, idx, denominators, leaf_jets)
                for child in node.args]
    if node.op == "sub":
        a, b = children
        return _ExpressionJet(f"({a.value} - {b.value})",
                              f"({a.rate} - {b.rate})",
                              f"({a.proof}.fun_sub {b.proof})")
    if node.op == "div":
        a, b = children
        index = len(denominators)
        # The hypothesis is about the actual source denominator at P, not a
        # Python-evaluated nonzero guess. Its expanded spelling is what the
        # derivative proof and representer algebra both see after unfolding.
        denominators.append(node.args[1])
        proof = (f"({a.proof}.fun_div {b.proof} "
                 f"(by simpa only [psiDen{index}, AutoEIF.PsiDeriv.affinePath_zero, "
                 f"AutoEIF.PsiDeriv.psiMean] using hden{index}))")
        rate = (f"((({a.rate}) * ({b.value}) - ({a.value}) * ({b.rate})) "
                f"/ ({b.value}) ^ 2)")
        return _ExpressionJet(f"({a.value} / {b.value})", rate, proof)
    value, rate, proof = children[0].value, children[0].rate, children[0].proof
    for child in children[1:]:
        if node.op == "add":
            value = f"({value} + {child.value})"
            rate = f"({rate} + {child.rate})"
            proof = f"({proof}.fun_add {child.proof})"
        elif node.op == "mul":
            new_rate = f"(({rate}) * ({child.value}) + ({value}) * ({child.rate}))"
            value = f"({value} * {child.value})"
            rate = new_rate
            proof = f"({proof}.fun_mul {child.proof})"
        else:
            raise ValueError(f"unsupported scalar operator {node.op!r}")
    return _ExpressionJet(value, rate, proof)


def _expression_bridge_spec(kernels: Sequence[IRNode], coord: str, *,
                            mean_zero: bool, nden: int,
                            denominator_proofs: Optional[Sequence[str]] = None) -> BridgeSpec:
    sb, sn = _conjunct_score_binders()
    kb, kn, ka = _conjunct_kernel_binders(kernels)
    mz_b, mz_a = _score_integrability(mean_zero)
    # Generic bridge clauses can quantify denominator hypotheses. A named
    # adapter can instead supply existing outer proof arguments; neither route
    # infers nonzero from a Python-side numerical baseline.
    if denominator_proofs is None:
        db = "".join(f"\n      (hcden{i} : psiDen{i} P {coord} ≠ 0)"
                     for i in range(nden))
        dn = " ".join(f"hcden{i}" for i in range(nden))
        da = dn
    else:
        if len(denominator_proofs) != nden:
            raise ValueError("each source denominator needs an explicit proof argument")
        # A named quotient already has its source-domain hden in the outer
        # headline. Reuse that proof, rather than assume another nonzero fact.
        db, dn = "", ""
        da = " ".join(denominator_proofs)
    return BridgeSpec(
        binders=sb + mz_b.replace("hsint", "hcsint").replace("hsmean", "hcszero") + kb + db,
        intro=f"{sn} hcsint" + (" hcszero" if mean_zero else "")
              + f" {kn}" + (f" {dn}" if dn else ""),
        term=(f"psiFun_derivative_is_hRepr_inner P {coord} s "
              f"{_C_MPOS} {_C_BDD} {_C_MEAS} hcsint"
              + (" hcszero" if mean_zero else "")
              + (f" {ka}" if ka else "")
              + (f" {da}" if da else "")),
    )


def _node_poly(node: Node, definitions: Dict[str, Node],
               atom_index: Dict[str, int]) -> Optional[sp.Expr]:
    """A target expression as a polynomial in the atom variables, or ``None``."""
    if node.op == "const":
        return sp.Rational(node.value.numerator, node.value.denominator)
    if node.op == "ref":
        return _node_poly(definitions[node.name], definitions, atom_index)
    if node.op == "expectation":
        i = atom_index.get(_target_kernel(node.args[0]).serialize())
        return None if i is None else sp.Symbol(atom_var(i))
    parts: List[sp.Expr] = []
    for arg in node.args:
        part = _node_poly(arg, definitions, atom_index)
        if part is None:
            return None
        parts.append(part)
    if node.op == "pow":
        return parts[0] ** node.power if node.power >= 0 else None
    if node.op == "add":
        return sp.Add(*parts)
    if node.op == "mul":
        return sp.Mul(*parts)
    if node.op == "sub" and len(parts) == 2:
        return parts[0] - parts[1]
    return None


def _expression_denominator_plan(
    denominators: Sequence[Node], definitions: Dict[str, Node], kernels: Sequence[IRNode],
    hrepr: IRNode, coord: str,
) -> Optional[DenominatorPlan]:
    """`denominator_plan` for the representer identity of an expression with quotients."""
    k = len(kernels)
    atom_index = {kern.serialize(): k + i for i, kern in enumerate(kernels)}
    ir_atoms = [""] * k + [lean_expr(Expectation(kern)) for kern in kernels]
    psi_atoms = [""] * k + [_moment_at(kern, "P") for kern in kernels]
    dens = []
    texts: List[str] = []
    for i, den in enumerate(denominators):
        poly = _node_poly(den, definitions, atom_index)
        if poly is None:
            return None
        text = atoms_as_variables(
            _source_node(den, definitions, "P", coord=coord, expand_refs=True), psi_atoms)
        dens.append((f"hden{i}", poly, text))
        texts.append(text)
        jet = _expression_jet(den, definitions, {kern.serialize(): j for j, kern in enumerate(kernels)}, [])
        texts.append(atoms_as_variables(jet.value, psi_atoms))
    bases: List[Tuple[sp.Expr, str]] = []
    seen = set()
    for den, text in zip([d for d in denominators for _ in (0, 1)], texts):
        if text not in seen:
            seen.add(text)
            bases.append((_node_poly(den, definitions, atom_index), text))  # type: ignore[arg-type]
    for b in inverted_bases(_expanded_representer(hrepr)):
        poly = _ir_poly(b, atom_index)
        if poly is None:
            return None
        if poly.free_symbols:
            text = atoms_as_variables(lean_expr(b), ir_atoms)
            if text not in seen:
                seen.add(text)
                bases.append((poly, text))
    return denominator_plan(dens, bases, exact=True)


def _expression_block(
    spec: ProblemSpec, hrepr: IRNode, candidate: IRNode, coord: str, *,
    fixed_source: Optional[Tuple[ExpressionSource, IRNode]] = None,
    conditioning: str = "",
) -> FunctionalBlock:
    if conditioning and fixed_source is None:
        raise ValueError("a tower path needs its original source and outcome kernel")
    denominators: List[Node] = []
    if fixed_source is None:
        program: TargetProgram = spec.estimand.params["program"]
        source = expression_source_for(spec, coord)
        assert source is not None  # caller checked the bounded grammar
        definitions = dict(program.definitions)
        kernels = _expression_kernels(program, hrepr)
        idx = {k.serialize(): i for i, k in enumerate(kernels)}
        jet = _expression_jet(program.body, definitions, idx, denominators)
    else:
        # Typed source-kernel data needs no new TargetProgram op. The original
        # definition stays separate; a tower primitive can supply its path
        # derivative. Neither supplied IR is used to construct the source.
        source, kernel = fixed_source
        definitions = {}
        kernels = _fixed_kernel_regularity(kernel, hrepr)
        idx = {k.serialize(): i for i, k in enumerate(kernels)}
        jet = _ExpressionJet(_moment_at(kernel, "P"), _weighted(kernel),
                             f"d{idx[kernel.serialize()]}")
        if conditioning:
            i = idx[kernel.serialize()]
            jet = replace(jet, proof=(
                f"(AutoEIF.PsiDeriv.psiIterated_hasDerivAt_affine P {lean_name(conditioning)} "
                f"hsource_given (fun ω => {_k(kernel)}) s hM hb hs hsint hsmean hk{i} hk{i}s)"
            ))
    binders, args = _kernel_hyps(kernels)
    bridge = _bridge_proof(_expanded_representer(hrepr), idx)
    # A long representer is split over variable coefficients; see `_ratio_block`.
    heavy = (not conditioning
             and identity_weight(bridge.rhs, jet.rate) > GENERALISE_ABOVE)
    if heavy:
        bridge = _bridge_proof(
            _expanded_representer(hrepr), idx,
            [""] * len(kernels) + [lean_expr(Expectation(k)) for k in kernels])
    mz_b, mz_args = _score_integrability(bridge.needs_mean_zero)
    # A tower step needs a probability path even when the supplied representer
    # has no constant term. Keep source legality separate from bridge algebra.
    source_score_b, source_score_args = (
        _score_integrability(True) if conditioning else ("", ""))
    source_mz_b, _ = _score_integrability(bridge.needs_mean_zero or bool(conditioning))
    conditioning_binder = (f"\n    (hsource_given : Measurable {lean_name(conditioning)})"
                           if conditioning else "")
    conditioning_arg = " hsource_given" if conditioning else ""
    den_defs = "\n".join(
        f"noncomputable def psiDen{i} (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
        f"  {_source_node(den, definitions, 'Q', coord=coord, expand_refs=True)}"
        for i, den in enumerate(denominators)
    )
    den_b = "".join(f"\n    (hden{i} : psiDen{i} P {coord} ≠ 0)" for i in range(len(denominators)))
    den_a = "".join(f" hden{i}" for i in range(len(denominators)))
    den_simp = "" if not denominators else ("\n  simp only [" + ", ".join(
        f"psiDen{i}" for i in range(len(denominators))
    ) + ", AutoEIF.PsiDeriv.psiMean] at *")
    split_rw = (f"rw [hsplit, {bridge.rw_chain}]" if bridge.rw_chain else "rw [hsplit]")
    mean_zero_rw = "\n  rw [hsmean]" if bridge.needs_mean_zero else ""
    field_step = "\n  field_simp" if denominators else ""
    haves_pre, split_gen, restore = bridge.haves, "", ""
    if heavy:
        atoms = _moment_atoms(kernels)
        where = " at " + " ".join([*(f"hden{i}" for i in range(len(denominators))), "⊢"])
        split_gen = "\n" + "\n".join(
            f"    generalize {a} = {atom_var(n)}" for n, a in enumerate(atoms)
            if n >= len(kernels))
        haves_pre = ((den_simp[1:] + "\n" if den_simp else "")
                     + "  try simp only [AutoEIF.PsiDeriv.psiMean]")
        split_rw = "\n".join(filter(None, [
            "rw [hsplit]",
            "\n".join(f"  generalize ha{n} : {a} = {atom_var(n)}{where}"
                      for n, a in enumerate(atoms)),
            bridge.gamma_lines, bridge.haves,
            f"  rw [{bridge.rw_chain}]" if bridge.rw_chain else ""]))
        restore = (f"\n  try simp only [{', '.join(f'ha{n}' for n in range(len(atoms)))}]"
                   + "".join(f"\n  try subst {g}" for g in bridge.gamma_names))
        den_simp = ""
    # Past the structural limit the identity is closed over free variables.
    clear_step, atom_step, plan_before, plan_after = "", "", "", ""
    plan = _expression_denominator_plan(
        denominators, definitions, kernels, hrepr, coord) if denominators else None
    if plan is not None:
        plan_before, plan_after = "\n" + plan.before, "\n" + plan.after
    if heavy:
        pass
    elif plan is not None or identity_weight(bridge.rhs, jet.rate) > GENERALISE_ABOVE:
        clear_step = ("\n  clear " + " ".join(bridge.fact_names)
                      if bridge.fact_names else "")
        atom_step = "\n" + generalise_atoms(
            _moment_atoms(kernels),
            locations=tuple(f"hden{i}" for i in range(len(denominators))))
    extra_defs = [f"psiRef_{name}" for name in definitions]
    unfold = ", ".join(["psiFun", *extra_defs])
    source_binding = (f"theorem psiFun_source_binding : {source.binding_type} := by\n"
                      f"  intro Q {coord}\n  rfl\n")
    text = f'''
{_PSI_DOC}
{source.definition}

{source_binding}
{den_defs}

/-- Every moment leaf is differentiated at the moving affine measure. -/
theorem psiFun_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{source_score_b}{binders}{den_b}{conditioning_binder} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      ({jet.rate}) 0 := by
{_deriv_haves(kernels)}
  simp only [{unfold}]
  refine HasDerivAt.congr_deriv {jet.proof} ?_
  try simp [AutoEIF.PsiDeriv.affinePath_zero, AutoEIF.PsiDeriv.psiMean]
  try field_simp
  try ring

/-- The source rate equals the separately supplied compiled representer's
score action. This is a kernel-checked bridge obligation. -/
theorem psiFun_representer (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (s : Ω → ℝ){mz_b}{binders}{den_b} :
    ({jet.rate}) = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
{haves_pre}
  have hsplit : (fun ω => hRepr P {coord} ω * s ω)
      = fun ω => {bridge.rhs} := by
    funext ω
    simp only [hRepr]{split_gen}
    ring
  {split_rw}
  try simp only [integral_const_mul]{mean_zero_rw}{restore}{clear_step}{den_simp}
  try simp only [AutoEIF.PsiDeriv.psiMean]{atom_step}{plan_before}
  {field_step if field_step else 'skip'}{plan_after}
  try ring

{_BRIDGE_DOC}
theorem psiFun_derivative_is_hRepr_inner (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}{source_mz_b}{binders}{den_b}{conditioning_binder} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  rw [← psiFun_representer P {coord} s{mz_args} {args}{den_a}]
  exact psiFun_hasDerivAt P {coord} s hM hb hs{source_score_args} {args}{den_a}{conditioning_arg}

#print axioms psiFun_derivative_is_hRepr_inner
'''
    source_bridge = _expression_bridge_spec(
        kernels, coord, mean_zero=bridge.needs_mean_zero or bool(conditioning),
        nden=len(denominators))
    if conditioning:
        source_bridge = replace(
            source_bridge,
            binders=source_bridge.binders + f"\n      ({_C_Z} : Measurable {conditioning})",
            intro=source_bridge.intro + f" {_C_Z}",
            term=source_bridge.term + f" {_C_Z}",
        )
    imports = ((DERIV_INV_IMPORT, DERIV_POW_IMPORT) if denominators else (DERIV_POW_IMPORT,))
    return FunctionalBlock(
        source=text,
        scope=RATIO_SCOPE if denominators else POLYNOMIAL_SCOPE,
        extra_imports=imports + ((CONDEXP_IMPORT,) if conditioning else ()),
        bridge=source_bridge,
        source_definition=source.definition,
        source_binding_type=source.binding_type,
        source_sha256=source.source_sha256,
        constructor_paths=source.constructor_paths,
        denominator_count=len(denominators),
    )


_RATIO_NUMERATOR_ZERO = r'''
/-- A moment-balanced numerator has zero integral. Its constituent L1
obligations follow from the existing numerator integrability and nonzero mean;
neither centering nor correctness of a derivative is assumed. -/
theorem source_ratio_numerator_integral_zero
    (P : Measure Ω) [IsProbabilityMeasure P] (Y Z N : Ω → ℝ)
    (hN : Integrable N P) (hden : (∫ ω, Z ω ∂P) ≠ 0)
    (hform : ∀ ω, N ω = (∫ ω', Z ω' ∂P) * Y ω - (∫ ω', Y ω' ∂P) * Z ω) :
    (∫ ω, N ω ∂P) = 0 := by
  have hZ : Integrable Z P := Integrable.of_integral_ne_zero hden
  have hN' : Integrable
      (fun ω => (∫ ω', Z ω' ∂P) * Y ω - (∫ ω', Y ω' ∂P) * Z ω) P :=
    hN.congr (Filter.Eventually.of_forall hform)
  have hprod : Integrable (fun ω => (∫ ω', Z ω' ∂P) * Y ω) P := by
    refine (hN'.add (hZ.const_mul (∫ ω', Y ω' ∂P))).congr ?_
    filter_upwards [] with ω
    simp only [Pi.add_apply]
    ring
  have hY : Integrable Y P := by
    refine (hprod.const_mul ((∫ ω', Z ω' ∂P)⁻¹)).congr ?_
    filter_upwards [] with ω
    field_simp [hden] <;> ring
  calc
    (∫ ω, N ω ∂P) =
        ∫ ω, (∫ ω', Z ω' ∂P) * Y ω - (∫ ω', Y ω' ∂P) * Z ω ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall hform)
    _ = (∫ ω, Z ω ∂P) * (∫ ω, Y ω ∂P) -
        (∫ ω, Y ω ∂P) * (∫ ω, Z ω ∂P) := by
      rw [integral_sub (hY.const_mul (∫ ω, Z ω ∂P))
        (hZ.const_mul (∫ ω, Y ω ∂P))]
      simp only [integral_const_mul]
    _ = 0 := by ring
'''


def ratio_centering_rewrite(spec: ProblemSpec, derivative: IRNode) -> str:
    """Propose an exact zero-integral rewrite; Lean checks its algebraic shape.

    The integral's kernel and hk0 come from the centering linearity
    contract, not from a reference EIF or candidate. No new premise is exposed.
    """
    from .integral_linearity import distinct_kernels

    if spec.estimand.kind != "ratio_of_means":
        return ""
    kernels = distinct_kernels(derivative)
    if not kernels:
        return ""  # the existing centering obligation still has to close
    p = spec.estimand.params
    return (
        f"have hsource_num_zero := source_ratio_numerator_integral_zero P "
        f"{p['numerator']} {p['denominator']} (fun ω => {_k(kernels[0])}) hk0 hden "
        "(by intro ω; ring)\n"
        "rw [hsource_num_zero]"
    )


_NAMED_NORMALIZATION = r'''
/-- Source kernels stay integrable at an admissible affine measure. -/
theorem source_integrable_affine (P : Measure Ω) (f s : Ω → ℝ) (t : ℝ)
    (hs : Measurable s) (hf : Integrable f P)
    (hfs : Integrable (fun ω => f ω * s ω) P)
    (hpos : ∀ ω, 0 ≤ 1 + t * s ω) :
    Integrable f (AutoEIF.PsiDeriv.affinePath P s t) := by
  change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
  refine (integrable_withDensity_iff_integrable_smul'
    ((measurable_const.add (measurable_const.mul hs)).ennreal_ofReal)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
  refine (hf.add (hfs.const_mul t)).congr ?_
  filter_upwards [] with ω
  simp only [Pi.add_apply, smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]
  ring

/-- Normalization is a probability-measure theorem, not an arbitrary-Q rewrite. -/
theorem source_centered_eq_moments (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y Z : Ω → ℝ) (hY : Integrable Y Q) (hZ : Integrable Z Q)
    (hYZ : Integrable (fun ω => Y ω * Z ω) Q) :
    (∫ ω, (Y ω - ∫ ω', Y ω' ∂Q) * (Z ω - ∫ ω', Z ω' ∂Q) ∂Q) =
      (∫ ω, Y ω * Z ω ∂Q) - (∫ ω, Y ω ∂Q) * (∫ ω, Z ω ∂Q) := by
  have hsplit : (fun ω => (Y ω - ∫ ω', Y ω' ∂Q) * (Z ω - ∫ ω', Z ω' ∂Q)) =
      (fun ω => Y ω * Z ω - (∫ ω', Z ω' ∂Q) * Y ω -
        (∫ ω', Y ω' ∂Q) * Z ω + (∫ ω', Y ω' ∂Q) * (∫ ω', Z ω' ∂Q)) := by
    funext ω
    ring
  have hZY : Integrable (fun ω => (∫ ω', Z ω' ∂Q) * Y ω) Q :=
    hY.const_mul (∫ ω', Z ω' ∂Q)
  have hYZ' : Integrable (fun ω => (∫ ω', Y ω' ∂Q) * Z ω) Q :=
    hZ.const_mul (∫ ω', Y ω' ∂Q)
  have hsub1 : Integrable
      (fun ω => Y ω * Z ω - (∫ ω', Z ω' ∂Q) * Y ω) Q := hYZ.sub hZY
  have hsub2 : Integrable
      (fun ω => Y ω * Z ω - (∫ ω', Z ω' ∂Q) * Y ω -
        (∫ ω', Y ω' ∂Q) * Z ω) Q := hsub1.sub hYZ'
  have hc : Integrable (fun _ : Ω => (∫ ω', Y ω' ∂Q) * (∫ ω', Z ω' ∂Q)) Q :=
    integrable_const _
  rw [hsplit, integral_add hsub2 hc, integral_sub hsub1 hYZ', integral_sub hYZ hZY]
  simp only [integral_const_mul, integral_const, probReal_univ, smul_eq_mul]
  ring
'''


def _named_centered_source(spec: ProblemSpec, measure: str) -> str:
    p = spec.estimand.params
    y = lean_name(p["of"])
    left = f"({y} ω - (∫ ω', {y} ω' ∂({measure})))"
    if spec.estimand.kind == "variance":
        body = f"{left} ^ 2"
    else:
        z = lean_name(p["other"])
        body = f"{left} * ({z} ω - (∫ ω', {z} ω' ∂({measure})))"
    return f"(∫ ω, {body} ∂({measure}))"


def _named_iterated_source(spec: ProblemSpec, measure: str) -> str:
    outcome = lean_name(spec.estimand.params["of"])
    (given,) = (lean_name(g) for g in spec.estimand.params["given"])
    sigma = f"(MeasurableSpace.comap {given} (inferInstance : MeasurableSpace ℝ))"
    return (f"(∫ ω, ((({measure})[fun ω' => ({outcome} ω') | {sigma}]) ω) "
            f"∂({measure}))")


def _named_source_block(spec: ProblemSpec, hrepr: IRNode, candidate: IRNode,
                        coord: str) -> FunctionalBlock:
    """Reuse the expression calculus on source-only macros and actual hRepr.

    In particular, never call the named representer constructor
    (`routes.representer_for`) here.
    The source/probability normalization is itself load-bearing Lean work.
    """
    from ..bundle import spec_record

    identity = sha256(json.dumps(
        spec_record(spec), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if spec.estimand.kind == "iterated_mean":
        pair = iterated_mean_for(spec)
        if pair is None:
            raise ValueError("the source path requires exactly one conditioning coordinate")
        outcome, given = pair
        source = ExpressionSource(
            definition=(f"noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
                        f"  AutoEIF.PsiDeriv.psiIterated Q {lean_name(given)} "
                        f"(fun ω => {lean_name(outcome)} ω)\n"),
            binding_type=(f"∀ (Q : Measure Ω) ({coord} : Ω → ℝ), psiFun Q {coord} = "
                          + _named_iterated_source(spec, "Q")),
            source_sha256=identity,
            constructor_paths=("estimand.kind", "estimand.of", "estimand.given"),
        )
        block = _expression_block(spec, hrepr, candidate, coord,
                                  fixed_source=(source, Obs(outcome)), conditioning=given)
        return replace(block, scope=ITERATED_SCOPE)
    linear = linear_kernel_for(spec)
    if linear is not None and isinstance(linear.kernel, Step):
        body = _moment_at(linear.kernel, "Q")
        source = ExpressionSource(
            definition=(f"noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
                        f"  {body}\n"),
            binding_type=f"∀ (Q : Measure Ω) ({coord} : Ω → ℝ), psiFun Q {coord} = {body}",
            source_sha256=identity,
            constructor_paths=("estimand.kind", "estimand.of", "estimand.at"),
        )
        return _expression_block(spec, hrepr, candidate, coord,
                                 fixed_source=(source, linear.kernel))
    normalized = named_source_expression(spec)
    block = _expression_block(normalized, hrepr, candidate, coord)
    if spec.estimand.kind == "ratio_of_means":
        kernels = expression_regularity_kernels(spec, hrepr)
        indices = {kernel.serialize(): i for i, kernel in enumerate(kernels)}
        mean_zero = _bridge_proof(_expanded_representer(hrepr), indices).needs_mean_zero
        bridge = _expression_bridge_spec(
            kernels, coord, mean_zero=mean_zero, nden=1,
            denominator_proofs=(
                "(by simpa only [psiDen0, AutoEIF.PsiDeriv.psiMean] using hden)",),
        )
        return replace(block, source=block.source + _RATIO_NUMERATOR_ZERO,
                       bridge=bridge, source_sha256=identity,
                       constructor_paths=("estimand.kind", "estimand.numerator",
                                          "estimand.denominator"))
    if spec.estimand.kind not in ("variance", "covariance"):
        return replace(block, source_sha256=identity,
                       constructor_paths=("estimand.kind", "estimand.of", "estimand.power"))

    kernels = expression_regularity_kernels(spec, hrepr)
    indices = {kernel.serialize(): i for i, kernel in enumerate(kernels)}
    y = spec.estimand.params["of"]
    z = y if spec.estimand.kind == "variance" else spec.estimand.params["other"]
    yi, zi = indices[Obs(y).serialize()], indices[Obs(z).serialize()]
    product_kernel = (Pow(Obs(y), 2) if spec.estimand.kind == "variance"
                      else Mul((Obs(y), Obs(z))))
    pi = indices[product_kernel.serialize()]
    binders, args = _kernel_hyps(kernels)
    needs_zero = _bridge_proof(_expanded_representer(hrepr), indices).needs_mean_zero
    normal_args = " hsint" + (" hsmean" if needs_zero else "")
    definition = (f"noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=\n"
                  f"  {_named_centered_source(spec, 'Q')}\n")
    binding = (f"∀ (Q : Measure Ω) ({coord} : Ω → ℝ), psiFun Q {coord} = "
               + _named_centered_source(spec, "Q"))
    text = block.source.replace("psiFun", "psiNormal") + _NAMED_NORMALIZATION + f'''
{definition}
theorem psiFun_source_binding : {binding} := by
  intro Q {coord}
  rfl

/-- Differentiate the ORIGINAL centered source, using normalization only on
the neighbourhood |t| < 1/M, where the path is a probability measure. No equality at arbitrary measures is assumed. -/
theorem psiFun_derivative_is_hRepr_inner (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {_score_binders()}
    (hsint : Integrable s P) (hsmean : ∫ ω, s ω ∂P = 0){binders} :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  have hd := psiNormal_derivative_is_hRepr_inner P {coord} s hM hb hs{normal_args} {args}
  refine hd.congr_of_eventuallyEq ?_
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ nhds (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  letI : IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) :=
    AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hs hsint hsmean hM hb ht'
  have hpos : ∀ ω, 0 ≤ 1 + t * s ω :=
    fun ω => (AutoEIF.PsiDeriv.affine_density_pos hM hb ht' ω).le
  have hy := source_integrable_affine P (fun ω => {y} ω) s t hs hk{yi} hk{yi}s hpos
  have hz := source_integrable_affine P (fun ω => {z} ω) s t hs hk{zi} hk{zi}s hpos
  have hp := source_integrable_affine P (fun ω => {_k(product_kernel)}) s t
    hs hk{pi} hk{pi}s hpos
  have hp' : Integrable (fun ω => {y} ω * {z} ω)
      (AutoEIF.PsiDeriv.affinePath P s t) := by simpa only [pow_two, mul_comm] using hp
  have heq := source_centered_eq_moments (AutoEIF.PsiDeriv.affinePath P s t)
    {y} {z} hy hz hp'
  simpa only [psiFun, psiNormal, AutoEIF.PsiDeriv.psiMean, pow_two,
    sub_eq_add_neg, one_mul, neg_one_mul, mul_comm] using heq

#print axioms psiFun_derivative_is_hRepr_inner
'''
    return replace(block, source=text,
                   bridge=_expression_bridge_spec(kernels, coord, mean_zero=True, nden=0),
                   source_definition=definition, source_binding_type=binding,
                   source_sha256=identity,
                   constructor_paths=("estimand.kind", "estimand.of", "estimand.other"))


# ---------------------------------------------------------------------------
# The PsiDeriv prelude, inlined
# ---------------------------------------------------------------------------
#: Generated certificates are compiled standalone with `lean` and a LEAN_PATH
#: pointing at StatLean/Mathlib oleans. `AutoEIF.PsiDeriv` is not on that path,
#: so the lemmas it provides must travel *inside* the certificate.
#:
#: A reproduction bundle must carry its own proof dependencies rather than rely
#: on a module that exists only in the generating checkout. The text is read from `lean/proofs/PsiDeriv.lean` at generation time so
#: there is exactly one source of truth and the inlined copy cannot drift from
#: the file the hand-proof tests compile.
#: The inlined region runs from the first definition to the worked example,
#: which a certificate does not need. Everything from `_CONDEXP_START` onwards
#: needs `CONDEXP_IMPORT` and therefore travels only when the host template
#: carries that import; splitting the FILE rather than duplicating the PROOF
#: keeps one source of truth for both halves.
#: The markers (`PSIDERIV_*`) and the block's wrapper text live in
#: `prelude_pin.psideriv_block`, beside the transform the runner re-derives the
#: inlined block with, so generation and checking share one definition.


#: Where the hand-written Lean proofs live once the package is INSTALLED.
#:
#: The certificates inline these files, so a route cannot generate anything
#: without them. A checkout path such as `Path(__file__).parents[3]/lean/proofs`
#: exists in a source checkout and in no wheel, so the files are read from the
#: packaged resource first. An installed `autoeif` outside the checkout would
#: otherwise raise `FileNotFoundError` BEFORE the Lean-unavailable downgrade
#: could fire: a packaging problem reported as a crash rather than as "formal
#: verification is not available here".
#:
#: `pyproject.toml` force-includes `lean/proofs` into the wheel at
#: `autoeif/formal/lean_proofs`, so each proof has ONE copy in the repository —
#: the build copies it, nobody retypes it — and the checkout path is the
#: fallback for developing in-tree, where the resource directory does not exist.
_PROOF_RESOURCE = "lean_proofs"


def _checkout_proofs() -> Path:
    return Path(__file__).resolve().parents[3] / "lean" / "proofs"


def _noted(name: str, text: str) -> str:
    """Tell the prelude recorder what certificate generation read (see
    `prelude_pin`): a proof file pasted into a certificate is pinned from this."""
    from .prelude_pin import note_read, proof_path

    note_read(proof_path(name), text)
    return text


def proof_source(name: str) -> str:
    """The text of one hand-written proof file, installed layout or checkout.

    Resource first: an installed wheel must not silently prefer a checkout that
    happens to be on the same machine. The checkout is the fallback, which is
    what makes in-tree development work without a build step.
    """
    from importlib.resources import files

    try:
        # One descendant per call: `Traversable.joinpath` only accepts
        # several positional arguments from Python 3.11, and this package
        # supports 3.10, where the multi-argument form raises TypeError —
        # which the except clause below does not catch.
        res = files("autoeif.formal").joinpath(_PROOF_RESOURCE).joinpath(name)
        if res.is_file():
            return _noted(name, res.read_text(encoding="utf-8"))
    except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError):
        pass
    local = _checkout_proofs() / name
    if local.is_file():
        return _noted(name, local.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"the Lean proof source {name!r} is not available: it was found "
        f"neither as the package resource autoeif/formal/{_PROOF_RESOURCE}/{name} "
        f"nor at {local}. A generated certificate inlines this file, so no "
        f"certificate can be produced without it. Reinstall autoeif from a "
        f"wheel built with the `lean/proofs` force-include, or run from a "
        f"source checkout."
    )


def proof_sources_available(*names: str) -> bool:
    """Whether every named proof file can be read.

    Routes consult this in `applies()` so that a packaging problem downgrades to
    a FORMAL_VERIFICATION_UNSUPPORTED with a reason, instead of raising
    out of certificate generation.
    """
    for name in names or ("PsiDeriv.lean",):
        try:
            proof_source(name)
        except FileNotFoundError:
            return False
    return True


def psideriv_prelude(extra_imports: Sequence[str] = ()) -> str:
    """The affine-path lemmas, lifted verbatim from `lean/proofs/PsiDeriv.lean`.

    Everything from the `affinePath` definition through `inner_toLp_eq_integral`
    (and the iterated-mean section when the certificate imports
    `CONDEXP_IMPORT`), excluding the worked `Example` namespace (which the
    certificate does not need and which would only slow elaboration).

    ``extra_imports`` is **this certificate's** import list — normally
    ``FunctionalBlock.extra_imports``. The conditional-expectation section is
    inlined only when this certificate actually imports `CONDEXP_IMPORT`.

    The module-level `HOST_EXTRA_IMPORTS` must NOT be consulted instead. The
    import is emitted **per certificate**, from the block, while that gate is
    **global**: inlining the `condExp` section into a certificate that does not
    import `CONDEXP_IMPORT` makes it fail to elaborate.
    """
    from .prelude_pin import inline_prelude

    # Pasted through the shared pinning mechanism: the runner re-derives this
    # exact block from the repository file and refuses a certificate whose copy
    # differs (`prelude_pin`).
    return inline_prelude(
        "PsiDeriv.lean",
        "psideriv_condexp" if CONDEXP_IMPORT in tuple(extra_imports) else "psideriv")


# ---------------------------------------------------------------------------
# The whole functional block, bridge included
# ---------------------------------------------------------------------------
#: `routes.py` asks for ONE thing — the Lean text that defines Ψ, differentiates
#: it, and ties the certificate's representer to it — plus the scope that text
#: licenses. Keeping the bridge here rather than in `routes.py` is what lets a
#: new estimand family be added by extending this module alone: the route does
#: not know, and must not know, which families are covered.


@dataclass(frozen=True)
class FunctionalBlock:
    """Lean defining Ψ, differentiating it, and bridging to `hRepr`."""

    #: Ψ's definition, its derivative theorem, and the bridge, in that order.
    source: str
    #: What a certificate carrying this block may claim. Never
    #: `PROVED_DECLARED_MODEL` while the derivative is path-class-bounded.
    scope: ProofScope
    #: Mathlib modules this block's proofs need beyond the certificate
    #: template's own imports. A caller that cannot add them must not emit the
    #: block. Named-family imports are gated by `HOST_EXTRA_IMPORTS`;
    #: expression blocks declare their own additional Pow import explicitly.
    extra_imports: Tuple[str, ...] = ()
    #: How the HEADLINE theorem quotes this block's bridge. Without it the block
    #: sits in the file and the headline never names it, which is exactly the
    #: state in which deleting the whole block leaves the certificate compiling
    #: and clean. See `headline_conjunct`.
    bridge: BridgeSpec = field(default_factory=BridgeSpec)
    #: Optional source-binding material; the external statement builder
    #: independently checks it against frozen TargetProgram input before a
    #: stronger status is claimed.
    source_definition: str = ""
    source_binding_type: str = ""
    source_sha256: str = ""
    constructor_paths: Tuple[str, ...] = ()
    #: Number of source denominators, in the same postorder as `psiDen*`.
    #: The public affine headline must bind every nonzero condition that its
    #: source derivative and representer bridge consume.
    denominator_count: int = 0


def _representer_for(spec: ProblemSpec) -> Optional[IRNode]:
    """The certificate's `hRepr`, read at call time.

    Imported lazily because `routes` imports this module. Read through the
    module attribute rather than bound at import time, so that an adversarial
    test which replaces `routes.representer_for` is seen here too — that is what
    makes "inject a different functional's representer" reach the Lean bridge
    instead of being quietly routed around.
    """
    from . import routes

    return routes.representer_for(spec)


def why_not_covered(spec: ProblemSpec) -> str:
    """Why this estimand gets no functional block.

    A blocked family is a first-class result: the report should be able to say
    exactly what is missing rather than fall back to silence.
    """
    kind = spec.estimand.kind
    if kind == "expression":
        return (expression_unsupported_reason(spec)
                or "expression source is covered only with explicit derivative and candidate inputs")
    if kind not in COVERED_KINDS:
        return (f"no Lean definition of Ψ is encoded for estimand kind "
                f"{kind!r}; the certificate can only be about a representer "
                f"supplied to it")
    if kind in CONDITIONAL_KINDS and iterated_mean_for(spec) is None:
        return ("`iterated_mean` with more than one conditioning coordinate is "
                "not encoded: σ(Z, W) is the comap of the pair map and needs "
                "`Measurable.prodMk` plumbing that is not written")
    missing = sorted(set(_required_imports(kind)) - set(HOST_EXTRA_IMPORTS))
    if missing:
        return (
            f"Ψ for {kind!r} is defined and its derivative proved — see "
            f"`lean/proofs/PsiDeriv.lean` and the compiled cases in "
            f"`tests/test_nonlinear_family_compilation.py` — but the certificate template does "
            f"not import {missing}, so the block would elaborate to `Unknown "
            f"constant`. The family is refused and the representer-only scope "
            f"is kept; this is a build constraint, not a mathematical one"
        )
    if _representer_for(spec) is None:
        return (f"no Riesz representer is encoded for {kind!r}, so there is "
                f"nothing for the bridge theorem to tie Ψ to")
    if not proof_sources_available("PsiDeriv.lean"):
        return ("the hand-written Lean proof `PsiDeriv.lean` is not available in "
                "this installation, and a certificate inlines it; the family is "
                "refused rather than emitted into a file that cannot elaborate")
    return "covered"


def _required_imports(kind: str) -> Tuple[str, ...]:
    if kind in RATIO_KINDS:
        return (DERIV_INV_IMPORT,)
    if kind in CONDITIONAL_KINDS:
        return (CONDEXP_IMPORT,)
    return ()


def _check_attack(attack: Optional[str], spec: ProblemSpec) -> None:
    """Refuse an attack that would be a silent no-op on this estimand.

    An adversarial test whose mutation does not actually change the emitted
    Lean would PASS by accident — it would observe a rejection that has nothing
    to do with the attack, or, worse, observe none and conclude the defence
    held. So each attack states the shape it needs and raises otherwise.
    """
    if attack is None:
        return
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r}; expected one of {ATTACKS}")
    kind = spec.estimand.kind
    if attack == "drop_denominator_nonzero" and kind not in RATIO_KINDS:
        raise ValueError(
            f"attack 'drop_denominator_nonzero' needs a ratio estimand; "
            f"{kind!r} has no denominator condition to remove")
    if attack == "freeze_baseline_mean":
        poly = moment_polynomial_for(spec)
        if poly is None or not any(len(m) > 1 for _, m in poly.terms):
            raise ValueError(
                f"attack 'freeze_baseline_mean' needs a moment POLYNOMIAL with "
                f"a product of at least two moments — freezing a baseline is "
                f"only observable where the product rule has more than one "
                f"branch; {kind!r} has none")


def functional_block_for(spec: ProblemSpec, coord: str, *,
                         attack: Optional[str] = None,
                         compiled_derivative: Optional[IRNode] = None,
                         candidate: Optional[IRNode] = None) -> Optional[FunctionalBlock]:
    """Ψ, its derivative, and the bridge to `hRepr` — or ``None``.

    ``None`` means this module cannot say what Ψ *is* in Lean for this
    estimand, or cannot say it in a file the template can compile. The caller
    must then keep the representer-only scope. Returning a block that does not
    actually pin the declared functional would defeat the entire point of the
    module, so a family is added here only together with a bridge that fails to
    elaborate on the wrong representer.

    ``attack`` deliberately miscompiles the block and exists only for the
    adversarial tests. It is never passed by `routes.py`.
    """
    kind = spec.estimand.kind
    _check_attack(attack, spec)
    if kind in NAMED_SOURCE_KINDS and (compiled_derivative is not None or candidate is not None):
        if (attack is not None or compiled_derivative is None or candidate is None
                or named_source_unsupported_reason(spec, compiled_derivative, candidate)
                or not proof_sources_available("PsiDeriv.lean")):
            return None
        return _named_source_block(spec, compiled_derivative, candidate, coord)
    if kind == "expression":
        if attack is not None:
            raise ValueError("named-family attacks are not expression mutations")
        if expression_unsupported_reason(spec, compiled_derivative, candidate):
            return None
        if not proof_sources_available("PsiDeriv.lean"):
            return None
        if compiled_derivative is None or candidate is None:
            return None
        return _expression_block(spec, compiled_derivative, candidate, coord)
    if kind not in COVERED_KINDS:
        return None
    if set(_required_imports(kind)) - set(HOST_EXTRA_IMPORTS):
        return None
    # The block's theorems cite `AutoEIF.PsiDeriv`, which travels INSIDE the
    # certificate. No prelude, no block — declined here so the caller keeps the
    # representer-only scope rather than raising out of generation.
    if not proof_sources_available("PsiDeriv.lean"):
        return None

    if kind in LINEAR_KINDS:
        return FunctionalBlock(
            source=_linear_source(spec, coord) + _linear_bridge(coord),
            scope=LINEAR_SCOPE,
            bridge=_linear_bridge_spec(coord),
        )

    hrepr = _representer_for(spec)
    if hrepr is None:
        return None
    try:
        decompose(hrepr)
    except LinearityError:
        return None

    if kind in MOMENT_POLYNOMIAL_KINDS:
        poly = moment_polynomial_for(spec)
        if poly is None:
            return None
        note = ("Proved by splitting the integral of `hRepr·s` into the "
                "estimand's own moments; the split is checked by the kernel, "
                "so a representer belonging to a different functional makes "
                "this fail.")
        return FunctionalBlock(
            source=_polynomial_block(poly, hrepr, coord, scope_note=note,
                                     attack=attack),
            scope=VARIANCE_SCOPE if kind == "variance" else POLYNOMIAL_SCOPE,
            bridge=_poly_bridge_spec(
                _all_kernels((poly,), hrepr), coord,
                needs_mean_zero=_needs_mean_zero(hrepr), den=False),
        )

    if kind in RATIO_KINDS:
        pair = ratio_polynomials_for(spec)
        if pair is None:
            return None
        return FunctionalBlock(
            source=_ratio_block(pair[0], pair[1], hrepr, coord, attack=attack),
            scope=RATIO_SCOPE,
            extra_imports=(DERIV_INV_IMPORT,),
            bridge=_poly_bridge_spec(
                _all_kernels(pair, hrepr), coord,
                needs_mean_zero=_needs_mean_zero(hrepr), den=True),
        )

    pair2 = iterated_mean_for(spec)
    if pair2 is None:
        return None
    return FunctionalBlock(
        source=_iterated_block(pair2[0], pair2[1], coord),
        scope=ITERATED_SCOPE,
        extra_imports=(CONDEXP_IMPORT,),
        bridge=_iterated_bridge_spec(pair2[1], coord),
    )
