"""Bounded conditional-square source proof over the actual compiler IR.

The source is a typed current-law or fixed-reference conditional square.
Candidate and derivative definitions are rendered independently from
their supplied IR. Lean must reconcile both with the source theorem; Python
never substitutes the theorem's gradient for either compiler object.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Optional, Tuple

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
    candidate_hash,
)
from ..spec import ProblemSpec
from ..target import FixedLaw, Node
from .config import STATLEAN_REV
from .functional_codegen import proof_source, proof_sources_available, psideriv_prelude
from .lean_codegen import DEFAULT_COORDS, CoordMap, lean_expr, lean_lambda, provenance_block
from .lean_names import lean_name, lean_names, naming_scope
from .prelude_pin import inline_prelude, pin_source, recording
from .scope import NONPARAMETRIC_MODEL_ASSUMPTION, ProofScope

#: The route whose certificate spells names; the independent contract renderers run
#: under the same naming scope when the pipeline calls them outside the route's
#: ``generate``.
_ROUTE = "expression_target_derivative_full_tangent"

if TYPE_CHECKING:
    from .routes import GeneratedArtifact, TargetDerivativeContract


@dataclass(frozen=True)
class ConditionalSquare:
    """Typed source data shared by the proposer and external statement builder."""

    kernel: IRNode
    given: Tuple[str, ...]


def additive_components(shape: ConditionalSquare) -> Tuple[Tuple[Fraction, IRNode], ...]:
    """Source-only polynomial components requiring additional regularity.

    The expansion is a proof proposal, not an authenticated equality: Lean
    proves the original kernel equals this sum with ``ring``. Component bounds
    are explicit hypotheses, never inferred from the bound on their sum.
    A kernel without addition has no components; the result is empty.
    """
    pending = [shape.kernel]
    additive = False
    while pending:
        node = pending.pop()
        additive = additive or isinstance(node, Add)
        pending.extend(node.children())
    if not additive:
        return ()

    def multiply(left, right):
        if len(left) * len(right) > 128:
            raise ValueError("conditional source expansion exceeds 128 component products")
        out = {}
        for lm, lc in left.items():
            for rm, rc in right.items():
                powers = dict(lm)
                for name, exponent in rm:
                    powers[name] = powers.get(name, 0) + exponent
                mono = tuple(sorted(powers.items()))
                out[mono] = out.get(mono, Fraction(0)) + lc * rc
        return {mono: coeff for mono, coeff in out.items() if coeff}

    def expand(node):
        if isinstance(node, Const):
            return {(): node.value}
        if isinstance(node, Obs):
            return {((node.name, 1),): Fraction(1)}
        if isinstance(node, Add):
            out = {}
            for child in node.args:
                for mono, coeff in expand(child).items():
                    out[mono] = out.get(mono, Fraction(0)) + coeff
            if len(out) > 128:
                raise ValueError("conditional source expansion exceeds 128 components")
            return {mono: coeff for mono, coeff in out.items() if coeff}
        if isinstance(node, Mul):
            out = {(): Fraction(1)}
            for child in node.args:
                out = multiply(out, expand(child))
            return out
        if isinstance(node, Pow):
            out, factor, exponent = {(): Fraction(1)}, expand(node.base), node.exp
            while exponent:
                if exponent % 2:
                    out = multiply(out, factor)
                exponent //= 2
                if exponent:
                    factor = multiply(factor, factor)
            return out
        raise ValueError("conditional components must be fixed arithmetic source kernels")

    components = []
    for mono, coeff in sorted(expand(shape.kernel).items()):
        factors = tuple(Obs(name) if exponent == 1 else Pow(Obs(name), exponent)
                        for name, exponent in mono)
        kernel = (Const(Fraction(1)) if not factors else factors[0] if len(factors) == 1
                  else Mul(factors))
        components.append((coeff, kernel))
    return tuple(components) or ((Fraction(0), Const(Fraction(1))),)


def contains_conditional(spec: ProblemSpec) -> bool:
    if spec.estimand.kind != "expression":
        return False
    program = spec.estimand.params["program"]
    pending = [program.body, *(node for _, node in program.definitions)]
    while pending:
        node = pending.pop()
        if node.op == "conditional_expectation":
            return True
        pending.extend(node.args)
    return False


def _kernel(node: Node, definitions: dict[str, Node]) -> IRNode:
    if node.op == "ref":
        return _kernel(definitions[node.name], definitions)
    if node.op == "const":
        return Const(node.value)
    if node.op == "coord":
        return Obs(node.name)
    if node.op == "pow" and node.power >= 0:
        return Pow(_kernel(node.args[0], definitions), node.power)
    if node.op == "add":
        return Add(tuple(_kernel(child, definitions) for child in node.args))
    if node.op == "mul":
        return Mul(tuple(_kernel(child, definitions) for child in node.args))
    if node.op == "sub":
        return Add((_kernel(node.args[0], definitions),
                    Mul((Const(Fraction(-1)), _kernel(node.args[1], definitions)))))
    raise ValueError(
        f"conditional-square kernel {node.op!r} is not supported fixed arithmetic; "
        "moving conditional/expectation children need a separate path theorem")


@dataclass(frozen=True)
class FixedQConditionalSquare:
    """Source-only finite reference data, not a proof or a finite-range claim.

    ``law`` retains every literal row, including zero weights, in source order.
    The original kernel is not evaluated at a level or replaced by a nuisance.
    Values of the conditioning coordinate outside these rows remain possible.
    """

    kernel: IRNode
    coordinate: str
    law: FixedLaw
    observation: Tuple[str, ...]


@dataclass(frozen=True)
class FixedQRendering:
    """A literal IR denotation with OPEN, undischarged positivity obligations."""

    expression: str
    positivity_obligations: Tuple[str, ...]


def fixed_q_source_shape(spec: ProblemSpec) -> FixedQConditionalSquare:
    """Recognize only E_Q[(E_P[g | X])²] with one explicitly discrete X.

    This source recognizer establishes no overlap, conditional-version
    equality, differentiability, or candidate/derivative binding.
    """
    if spec.estimand.kind != "expression" or spec.model.kind != "nonparametric":
        raise ValueError("fixed-Q preparation requires a nonparametric TargetProgram")
    program = spec.estimand.params["program"]
    if program.version != 1 or len(program.laws) != 1:
        raise ValueError("fixed-Q preparation requires version 1 and exactly one literal law")
    law = program.laws[0]
    definitions = dict(program.definitions)

    def expand(node: Node) -> Node:
        while node.op == "ref":
            node = definitions[node.name]
        return node

    outer = expand(program.body)
    if outer.op != "expectation" or outer.law != law.name:
        raise ValueError("fixed-Q preparation requires the declared fixed-law outer expectation")
    square = expand(outer.args[0])
    if square.op != "pow" or square.power != 2:
        raise ValueError("fixed-Q preparation requires a squared conditional mean")
    conditional = expand(square.args[0])
    if conditional.op != "conditional_expectation" or conditional.law != "P":
        raise ValueError("fixed-Q preparation requires a current-P conditional mean")
    if (len(conditional.given) != 1 or conditional.given != outer.over
            or conditional.given != law.coords):
        raise ValueError("fixed-Q law, outer redraw and single conditioning coordinate must match")
    coordinate = conditional.given[0]
    if coordinate not in spec.model.discrete_coordinates:
        raise ValueError("fixed-Q conditioning coordinate must be explicitly discrete")
    return FixedQConditionalSquare(_kernel(conditional.args[0], definitions),
                                   coordinate, law, spec.model.observation)


_FIXED_Q_PROOF_FILES = (
    "PsiDeriv.lean", "CondExpPath.lean", "CondExpFixedWeight.lean",
    "FiniteFixedLawLift.lean", "FiniteConditionalFixedLaw.lean",
    "FiniteReferenceCells.lean", "FiniteReferenceGradient.lean",
)


def uses_fixed_law(spec: ProblemSpec) -> bool:
    """Dispatch from source declarations, never from compiler output."""
    return (spec.estimand.kind == "expression"
            and bool(spec.estimand.params["program"].laws))


def fixed_q_source_reason(spec: ProblemSpec) -> str:
    """Fail closed on unsupported literal-law sources or missing proof inputs."""
    try:
        shape = fixed_q_source_shape(spec)
        if len(shape.law.support) > 8:
            return "the fixed-reference-law proof supports at most 8 literal rows"
        additive_components(ConditionalSquare(shape.kernel, (shape.coordinate,)))
    except ValueError as exc:
        return str(exc)
    if not proof_sources_available(*_FIXED_Q_PROOF_FILES):
        return "the fixed-reference-law source, affine-path and weighted-representer Lean proof files are unavailable in this installation"
    return ""


def fixed_q_ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
    """Use the literal renderer's grammar; do not test candidate correctness."""
    try:
        render_fixed_q_ir(spec, node)
    except ValueError as exc:
        return f"{label}: {exc}"
    return ""


def render_fixed_q_ir(spec: ProblemSpec, node: IRNode, *, omega: str = "ω",
                       coords: CoordMap = DEFAULT_COORDS) -> FixedQRendering:
    """Render supplied compact IR, never recover one compiler object from another.

    Event means denote set integrals divided by real cell masses. This is a
    proposed discrete-event semantics, conditional on the returned positive
    mass obligations; none are assumed or discharged here. Arithmetic signs,
    coefficients and event bodies are read from the supplied IR, not inferred
    from the expected gradient; the Lean proof of the rendered equations checks them.
    Raw/density IR and ordinary global conditional expectations are refused.
    """
    shape = fixed_q_source_shape(spec)
    if omega in shape.observation:
        raise ValueError("fixed-Q observation binder must not shadow a coordinate")
    levels = tuple(row[0] for row in shape.law.support)
    needed = {row[0] for row, weight in zip(shape.law.support, shape.law.probs) if weight > 0}

    def binder(current: str) -> str:
        inner = current + "'"
        while inner in shape.observation:
            inner += "'"
        return inner

    def cell(level: Fraction, inner: str) -> str:
        target = lean_expr(Obs(shape.coordinate), omega=inner, coords=coords)
        value = lean_expr(Const(level), coords=coords)
        return f"{{{inner} | {target} = {value}}}"

    def mass(level: Fraction, current: str) -> str:
        return f"(P {cell(level, binder(current))}).toReal"

    def cell_level(current: IRNode) -> Optional[Fraction]:
        if (isinstance(current, Indicator) and isinstance(current.target, Obs)
                and current.target.name == shape.coordinate and current.value in levels):
            return current.value
        return None

    def render(current: IRNode, at: str, *, arithmetic_only: bool = False) -> str:
        if isinstance(current, Const):
            return lean_expr(current, omega=at, coords=coords)
        if isinstance(current, Obs):
            if current.name not in shape.observation:
                raise ValueError("fixed-Q IR mentions an undeclared coordinate")
            return lean_expr(current, omega=at, coords=coords)
        if isinstance(current, (Add, Mul)):
            operator = " + " if isinstance(current, Add) else " * "
            return "(" + operator.join(render(child, at, arithmetic_only=arithmetic_only)
                                        for child in current.args) + ")"
        if isinstance(current, Pow):
            if current.exp < 0:
                level = (cell_level(current.base.body)
                         if isinstance(current.base, Expectation) else None)
                if arithmetic_only or level is None:
                    raise ValueError("fixed-Q reciprocal requires an approved source cell mass")
                needed.add(level)
            base = render(current.base, at, arithmetic_only=arithmetic_only)
            if current.exp == -1:
                return f"({base})⁻¹"
            exponent_type = "ℤ" if current.exp < 0 else "ℕ"
            return f"(({base}) ^ ({current.exp} : {exponent_type}))"
        if not arithmetic_only and isinstance(current, Indicator):
            level = cell_level(current)
            if level is None:
                raise ValueError("fixed-Q indicator requires an approved source event")
            # Keep literal equality semantics, ignoring optional indicator aliases.
            target = lean_expr(current.target, omega=at, coords=coords)
            value = lean_expr(Const(level), coords=coords)
            return f"(if {target} = {value} then (1 : ℝ) else (0 : ℝ))"
        if not arithmetic_only and isinstance(current, Expectation):
            level = cell_level(current.body)
            if level is not None:
                return mass(level, at)
            inner = binder(at)
            return f"(∫ {inner}, {render(current.body, inner)} ∂P)"
        if not arithmetic_only and isinstance(current, EventCondExp):
            if (current.given or len(current.events) != 1
                    or current.events[0][0] != shape.coordinate
                    or not isinstance(current.events[0][1], Const)
                    or current.events[0][1].value not in levels):
                raise ValueError("fixed-Q event requires one literal source level and empty given")
            level = current.events[0][1].value
            needed.add(level)
            inner = binder(at)
            body = render(current.body, inner, arithmetic_only=True)
            return f"((∫ {inner} in {cell(level, inner)}, {body} ∂P) / {mass(level, at)})"
        raise ValueError(f"unsupported fixed-Q preparation IR {type(current).__name__}")

    expression = render(node, omega)
    obligations = tuple(f"(0 : ℝ) < {mass(level, omega)}" for level in levels if level in needed)
    return FixedQRendering(expression, obligations)


def source_shape(spec: ProblemSpec) -> ConditionalSquare:
    if spec.estimand.kind != "expression" or spec.model.kind != "nonparametric":
        raise ValueError("conditional-square source proof requires a nonparametric TargetProgram")
    program = spec.estimand.params["program"]
    if program.laws:
        raise ValueError("fixed-Q conditional squares require a separate weighted-representer bridge")
    definitions = dict(program.definitions)

    def expand(node: Node) -> Node:
        while node.op == "ref":
            node = definitions[node.name]
        return node

    outer = expand(program.body)
    if outer.op != "expectation" or outer.law != "P":
        raise ValueError("conditional source proof requires a current-P outer expectation")
    square = expand(outer.args[0])
    if square.op != "pow" or square.power != 2:
        raise ValueError("conditional source proof covers only a squared conditional mean")
    conditional = expand(square.args[0])
    if conditional.op != "conditional_expectation" or conditional.law != "P":
        raise ValueError("the square must contain a current-P conditional expectation")
    given = tuple(sorted(conditional.given))
    if not set(given).issubset(outer.over):
        raise ValueError("the outer expectation must redraw every conditioning coordinate")
    return ConditionalSquare(_kernel(conditional.args[0], definitions), given)


def source_reason(spec: ProblemSpec) -> str:
    try:
        additive_components(source_shape(spec))
    except ValueError as exc:
        return str(exc)
    if not proof_sources_available("CondExpPath.lean", "PsiDeriv.lean"):
        return "the conditional-square and affine-path proof sources are unavailable"
    return ""


def ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
    pending = [node]
    while pending:
        current = pending.pop()
        if not isinstance(current, (Const, Obs, Add, Mul, Pow, Expectation, CondExp)):
            return (f"{label} contains unsupported conditional-bridge IR {type(current).__name__}; "
                    "density pull-out and scoped raw bindings are separate obligations")
        if isinstance(current, Pow) and current.exp < 0:
            return f"{label} contains a negative power without a conditional domain proof"
        if isinstance(current, Obs) and current.name not in spec.model.observation:
            return f"{label} mentions undeclared coordinate {current.name!r}"
        if isinstance(current, CondExp) and not set(current.given).issubset(spec.model.observation):
            return f"{label} conditions on undeclared coordinates"
        pending.extend(current.children())
    return ""


def _source_at(spec: ProblemSpec, measure: str) -> str:
    """Expand original source syntax for the external binding, not proof text."""
    program = spec.estimand.params["program"]
    definitions = dict(program.definitions)

    def render(node: Node, omega: str) -> str:
        if node.op == "ref":
            return render(definitions[node.name], omega)
        if node.op == "expectation":
            if node.law != "P":
                raise ValueError("fixed-law source has no current-law conditional bridge")
            inner = omega + "'"
            return f"(∫ {inner}, {render(node.args[0], inner)} ∂({measure}))"
        if node.op == "conditional_expectation":
            inner = omega + "'"
            sigma = DEFAULT_COORDS.render_sigma(tuple(sorted(node.given)), inner)
            body = lean_expr(_kernel(node.args[0], definitions), omega=inner)
            return f"((({measure})[fun {inner} => {body} | {sigma}]) {omega})"
        if node.op == "pow":
            return f"({render(node.args[0], omega)} ^ ({node.power} : ℕ))"
        raise ValueError(f"unsupported conditional source operator {node.op!r}")

    return render(program.body, "ω")


def conditional_contract(spec: ProblemSpec, candidate: IRNode,
                         derivative: IRNode) -> TargetDerivativeContract:
    """Rebuild the full proposition and four equations from frozen input data.

    This function does not call the artifact generator or read any of its
    strings. Only the typed source grammar and ordinary IR renderer are shared.
    """
    with naming_scope(_ROUTE):
        return _conditional_contract(spec, candidate, derivative)


def _conditional_contract(spec: ProblemSpec, candidate: IRNode,
                          derivative: IRNode) -> TargetDerivativeContract:
    from .routes import TargetDerivativeContract

    shape = source_shape(spec)
    components = additive_components(shape)
    coord = lean_names(sorted(spec.model.observation))
    kernel = lean_lambda(shape.kernel)
    measurable = "".join(f"\n    (hcoord{i} : Measurable {lean_name(name)})"
                         for i, name in enumerate(shape.given))
    names = " ".join(f"hcoord{i}" for i in range(len(shape.given)))
    regularity = (f" (M : ℝ) (hM : 0 ≤ M){measurable}\n"
                  f"    (hg : StronglyMeasurable ({kernel}))"
                  f" (hgb : ∀ ω, |({kernel}) ω| ≤ M)")
    for index, (_, child) in enumerate(components):
        term = lean_lambda(child)
        regularity += (f"\n    (κ{index} : ℝ) (hκ{index} : 0 ≤ κ{index})"
                       f" (hg{index} : StronglyMeasurable ({term}))"
                       f" (hgb{index} : ∀ ω, |({term}) ω| ≤ κ{index})")
    prefix = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
              f"[IsProbabilityMeasure P] ({coord} : Ω → ℝ)")
    args = f"P {coord} M hM {names} hg hgb"
    args += "".join(f" κ{i} hκ{i} hg{i} hgb{i}" for i in range(len(components)))
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    expected = (
        prefix + regularity + ",\n"
        f"  Pathwise.IsEfficientInfluenceFunction P {top}\n"
        f"    (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧\n"
        f"  ∀ (g : ↥{top}) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)"
        " (hzero : ∫ ω, s ω ∂P = 0),\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {_source_at(spec, 'AutoEIF.PsiDeriv.affinePath P s t')})\n"
        f"      (deriv {args} {top} g) 0"
    )
    bindings = (
        prefix + regularity + f",\n  (candidate {args}).raw = {lean_lambda(candidate)}",
        prefix + regularity + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ\n"
        + f"    ((hRepr_memLp {args}).toLp (hRepr P {coord}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {coord} = {lean_lambda(derivative)}",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {_source_at(spec, 'Q')}",
    )
    return TargetDerivativeContract(expected, bindings, ("psiFun",))


def _additive_bridge(shape: ConditionalSquare,
                     components: Tuple[Tuple[Fraction, IRNode], ...], derivative: IRNode,
                     *, signature: str, coord: str, sigma: str, gradient: str) -> str:
    """Propose CE linearity and the actual single-center reconciliation a.e."""
    centers: dict[str, Expectation] = {}
    pending = [derivative]
    while pending:
        node = pending.pop()
        if isinstance(node, Expectation):
            centers[node.serialize()] = node
        pending.extend(node.children())
    if len(centers) != 1:
        raise ValueError("the additive conditional bridge requires one retained centering integral; "
                         "split centering integrals require an additional integral-linearity proof")
    center = lean_expr(next(iter(centers.values())))
    # These are local proof expressions, not replacements for either compiler
    # object. Preserve their fold order: IR Add/Mul sort their children, whereas
    # the Mathlib const_mul/add lemmas use the argument order given below.
    weighted = tuple(f"({lean_expr(Const(coefficient))} * ({lean_lambda(child)}) ω)"
                     for coefficient, child in components)
    means = tuple(f"({lean_expr(Const(coefficient))} * (P[{lean_lambda(child)} | {sigma}] ω))"
                  for coefficient, child in components)

    def prefix(terms: Tuple[str, ...], count: int) -> str:
        return "fun ω => (" + " + ".join(terms[:count]) + ")"

    lines = [f"theorem hRepr_ae_source {signature} :",
             f"    hRepr P {coord} =ᵐ[P] {gradient} := by"]
    for index, (coefficient, child) in enumerate(components):
        child_term, constant = lean_lambda(child), lean_expr(Const(coefficient))
        weighted_term, mean_term = f"fun ω => {weighted[index]}", f"fun ω => {means[index]}"
        lines.extend([
            f"  have hkint{index} : Integrable ({child_term}) P :=",
            f"    AutoEIF.CondExpPath.integrable_of_bounded hg{index}.aestronglyMeasurable",
            f"      (Filter.Eventually.of_forall hgb{index})",
            f"  have hwint{index} : Integrable ({weighted_term}) P := by",
            f"    simpa only [Pi.smul_apply, smul_eq_mul] using hkint{index}.const_mul {constant}",
            f"  have hwce{index} : P[{weighted_term} | {sigma}] =ᵐ[P] ({mean_term}) := by",
            "    simpa only [Pi.smul_apply, smul_eq_mul] using",
            f"      (condExp_smul (𝕜 := ℝ) (μ := P) {constant} ({child_term}) {sigma})",
        ])
    previous_int, previous_ce = "hwint0", "hwce0"
    for index in range(1, len(components)):
        total = prefix(weighted, index + 1)
        mean = prefix(means, index + 1)
        lines.extend([
            f"  have hsumint{index} : Integrable ({total}) P := by",
            f"    simpa only [Pi.add_apply] using {previous_int}.add hwint{index}",
            f"  have hsumce{index} : P[{total} | {sigma}] =ᵐ[P] ({mean}) := by",
            f"    have hadd := condExp_add {previous_int} hwint{index} {sigma}",
            f"    filter_upwards [hadd, {previous_ce}, hwce{index}] with ω he hleft hright",
            "    simpa only [Pi.add_apply, hleft, hright] using he",
        ])
        previous_int, previous_ce = f"hsumint{index}", f"hsumce{index}"
    kernel = lean_lambda(shape.kernel)
    expanded = prefix(weighted, len(weighted))
    mean = prefix(means, len(means))
    lines.extend([
        f"  have hsplit : ({kernel}) = ({expanded}) := by",
        "    funext ω",
        "    ring",
        f"  have hlinear : P[{kernel} | {sigma}] =ᵐ[P] ({mean}) := by",
        "    rw [hsplit]",
        f"    exact {previous_ce}",
        f"  have hcenter : {center} = ∫ ω, (P[{kernel} | {sigma}] ω) ^ 2 ∂P := by",
        "    apply integral_congr_ae",
        "    filter_upwards [hlinear] with ω hmean",
        "    simp only [hmean] <;> ring",
        "  filter_upwards [hlinear] with ω hmean",
        "  simp only [hRepr, AutoEIF.CondExpPath.condExpSquareGradient, hcenter, hmean] <;> ring",
    ])
    return "\n".join(lines)


def generate_conditional_artifact(spec: ProblemSpec, candidate: IRNode,
                                  derivative: Optional[IRNode]) -> GeneratedArtifact:
    """Propose the source theorem and reconcile actual candidate/derivative IR."""
    from .routes import GeneratedArtifact

    reason = source_reason(spec) or ir_reason(spec, candidate, "candidate")
    if reason:
        raise ValueError(reason)
    if derivative is None:
        raise ValueError("a separately retained compiled derivative is required")
    reason = ir_reason(spec, derivative, "compiled derivative")
    if reason:
        raise ValueError(reason)
    shape = source_shape(spec)
    components = additive_components(shape)
    coordinates = sorted(spec.model.observation)
    coord = lean_names(coordinates)
    kernel = lean_lambda(shape.kernel)
    # TargetProgram coordinate identifiers are ASCII-only. The ordinary IR
    # renderer's Unicode observation binder cannot capture a coordinate such
    # as the otherwise legal name ``z``.
    sigma = DEFAULT_COORDS.render_sigma(shape.given, "ω")
    bounds = "\n".join(f"    (hcoord{i} : Measurable {lean_name(name)})"
                       for i, name in enumerate(shape.given))
    bound_args = " ".join(f"hcoord{i}" for i in range(len(shape.given)))
    measurable_map = f"hcoord{len(shape.given) - 1}"
    for index in reversed(range(len(shape.given) - 1)):
        measurable_map = f"(hcoord{index}.prodMk {measurable_map})"
    hm = f"({measurable_map}).comap_le"
    signature = (f"(P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ)\n"
                 f"    (M : ℝ) (hM : 0 ≤ M)\n{bounds}\n"
                 f"    (hg : StronglyMeasurable ({kernel}))"
                 f" (hgb : ∀ ω, |({kernel}) ω| ≤ M)")
    for index, (_, child) in enumerate(components):
        term = lean_lambda(child)
        signature += (f"\n    (κ{index} : ℝ) (hκ{index} : 0 ≤ κ{index})"
                      f" (hg{index} : StronglyMeasurable ({term}))"
                      f" (hgb{index} : ∀ ω, |({term}) ω| ≤ κ{index})")
    args = f"P {coord} M hM {bound_args} hg hgb"
    args += "".join(f" κ{i} hκ{i} hg{i} hgb{i}" for i in range(len(components)))
    h_term, raw_term = lean_lambda(derivative), lean_lambda(candidate)
    gradient = f"AutoEIF.CondExpPath.condExpSquareGradient P {sigma} ({kernel})"
    regularity = ("AutoEIF.CondExpPath.condExp_square_gradient_memLp_zero "
                  f"{hm} P hM hg hgb")
    bridge = f'''theorem hRepr_eq_source (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : hRepr P {coord} = {gradient} := by
  funext ω
  simp only [hRepr, AutoEIF.CondExpPath.condExpSquareGradient]
  ring'''
    memlp_proof = f'''  rw [hRepr_eq_source]
  exact ({regularity}).1'''
    zero_proof = f'''    rw [candidate_raw_eq, hRepr_eq_source]
    exact ({regularity}).2'''
    rate_proof = "  rw [hRepr_eq_source]"
    if components:
        bridge = _additive_bridge(shape, components, derivative, signature=signature,
                                  coord=coord, sigma=sigma, gradient=gradient)
        memlp_proof = f"  exact (memLp_congr_ae (hRepr_ae_source {args})).mpr ({regularity}).1"
        zero_proof = f'''    rw [candidate_raw_eq]
    exact (integral_congr_ae (hRepr_ae_source {args})).trans ({regularity}).2'''
        rate_proof = f'''  have hrate : (∫ ω, hRepr P {coord} ω * s ω ∂P) =
      ∫ ω, ({gradient}) ω * s ω ∂P := by
    apply integral_congr_ae
    filter_upwards [hRepr_ae_source {args}] with ω he
    rw [he]
  rw [hrate]'''
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    imports = "import StatLean.AsymptoticStatistics.Core.EIF\n" + "\n".join(
        line for line in proof_source("CondExpPath.lean").splitlines()
        if line.startswith("import "))
    prelude = psideriv_prelude() + "\n" + inline_prelude(
        "CondExpPath.lean", "strip_imports_and_axiom_prints")
    provenance = provenance_block(candidate, estimand=spec.estimand.describe(),
                                  model=spec.model.describe(),
                                  route="expression_target_derivative_full_tangent",
                                  statlean_rev=STATLEAN_REV)
    source = f'''{provenance}
{imports}
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
{prelude}
namespace AutoEIF.Generated
variable {{Ω : Type*}} [MeasurableSpace Ω]

/-- The actual source functional, with every occurrence of its law moving. -/
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  ∫ ω, ((Q[{kernel} | {sigma}]) ω) ^ 2 ∂Q

/-- Separately retained compiler output, never reconstructed from the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : Ω → ℝ := {h_term}

/-- Source-to-compiler reconciliation: a wrong derivative fails this proof. -/
{bridge}

theorem hRepr_memLp {signature} : MemLp (hRepr P {coord}) 2 P := by
{memlp_proof}

/-- The emitted candidate must equal the independent centered derivative. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : ({raw_term}) = hRepr P {coord} := by
  funext ω
  simp only [hRepr] <;> ring

noncomputable def candidate {signature} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq]
    exact hRepr_memLp {args}
  mean_zero := by
{zero_proof}

theorem candidate_coe {signature} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) =
      (hRepr_memLp {args}).toLp (hRepr P {coord}) := by
  have h : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) =
      (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {args}).memLp2.coeFn_toLp
  have h2 := (hRepr_memLp {args}).coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq P {coord}) ω

noncomputable def deriv {signature}
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp {args}).toLp (hRepr P {coord}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem eif_clause {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ) =
      inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
        (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

theorem deriv_apply_eq_integral {signature}
    (g : ↥{top}) {{s : Ω → ℝ}}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv {args} {top} g = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral (hRepr_memLp {args}) _ hrep

theorem psiFun_derivative_is_hRepr_inner {signature}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s)
    (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
{rate_proof}
  simpa only [psiFun, AutoEIF.PsiDeriv.affinePath, AutoEIF.CondExpPath.affinePath] using
    (AutoEIF.CondExpPath.hasDerivAt_condExp_square_centered
      {hm} P hM hpositive hmeas hbound hzero hg hgb)

/-- The actual source derivative on bounded affine probability paths, together
with the separately bound actual candidate's full-tangent EIF statement. -/
theorem autoeif_certificate {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧
    ∀ (g : ↥{top}) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
        (deriv {args} {top} g) 0 := by
  refine ⟨eif_clause {args}, ?_⟩
  intro g s hrep cM hpositive hbound hmeas hintegrable hzero
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
  · intro t ht
    refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure
      hmeas hintegrable hzero hpositive hbound ht, ?_⟩
    exact withDensity_absolutelyContinuous P _
  · rw [deriv_apply_eq_integral {args} g hrep]
    exact psiFun_derivative_is_hRepr_inner {args} s cM hpositive hbound hmeas hzero

#print axioms autoeif_certificate
end AutoEIF.Generated
'''
    contract = conditional_contract(spec, candidate, derivative)
    return GeneratedArtifact(
        route="expression_target_derivative_full_tangent", source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate", module_name="AutoEIFCertificate",
        assumptions=(
            NONPARAMETRIC_MODEL_ASSUMPTION,
            "The conditioning coordinate map is measurable. The source kernel is strongly "
            "measurable and bounded in absolute value by an explicit nonnegative M.",
            "The source derivative is proved on bounded measurable mean-zero affine scores, "
            "with explicit local probability and domination facts, not on every QMD path.",
            "Conditional expectations use Mathlib's almost-everywhere semantics. The scalar "
            "path theorem does not assert a common null set for all path parameters.",
        ) + tuple(
            f"[conditional component regularity] Source component {index}: {child.serialize()} "
            f"is strongly measurable and bounded in absolute value by an explicit κ{index} ≥ 0. "
            "This is an additional conditional hypothesis, not inferred from the bound on "
            "the combined kernel."
            for index, (_, child) in enumerate(components)),
        candidate_sha=candidate_hash(candidate), expected_type=contract.expected_type,
        candidate_binding=contract.bindings, statement_names=contract.statement_names,
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED", functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
            notes=("The bounded conditional-square source theorem is applied to the actual typed "
                   "source. Its centered gradient is reconciled in Lean with the independently "
                   "retained derivative and actual emitted candidate. Raw counting-density IR, "
                   "weighting by a fixed reference law, and conditional sub-expressions whose "
                   "law moves are not covered.",) + (
                       ("The additive bridge additionally assumes explicit boundedness and strong "
                        "measurability of each source-expanded component. Source-to-derivative "
                        "reconciliation is proved almost everywhere, not assumed pointwise.",)
                       if components else ()),
        ),
    )


@dataclass(frozen=True)
class _FixedQCodegenInput:
    shape: FixedQConditionalSquare
    coordinates: str
    coords: CoordMap
    kernel: str
    conditioning: str
    candidate: FixedQRendering
    derivative: FixedQRendering
    cells: Tuple[Tuple[int, str], ...]
    components: Tuple[Tuple[Fraction, IRNode], ...]


def _fixed_q_codegen_input(spec: ProblemSpec, candidate: IRNode,
                            derivative: Optional[IRNode]) -> _FixedQCodegenInput:
    if derivative is None:
        raise ValueError("a separately retained compiled derivative is required")
    shape = fixed_q_source_shape(spec)
    if len(shape.law.support) > 8:
        raise ValueError("the fixed-reference-law proof supports at most 8 literal rows")
    # Fresh Unicode formal parameters cannot capture ASCII source coordinates,
    # even when those coordinates are named P, M, s, candidate or sourceLevels.
    names = tuple(f"χ{i}" for i in range(len(shape.observation)))
    coords = CoordMap(obs={name: f"({formal} {{o}})"
                           for name, formal in zip(shape.observation, names)})
    raw = render_fixed_q_ir(spec, candidate, coords=coords)
    retained = render_fixed_q_ir(spec, derivative, coords=coords)
    required = set(raw.positivity_obligations + retained.positivity_obligations)
    cells = []
    for i, row in enumerate(shape.law.support):
        mass = render_fixed_q_ir(
            spec, Expectation(Indicator(Obs(shape.coordinate), row[0])), coords=coords).expression
        if f"(0 : ℝ) < {mass}" in required:
            cells.append((i, mass))
    return _FixedQCodegenInput(
        shape, " ".join(names), coords, lean_lambda(shape.kernel, coords=coords),
        names[shape.observation.index(shape.coordinate)], raw, retained, tuple(cells),
        additive_components(ConditionalSquare(shape.kernel, (shape.coordinate,))))


def _fixed_q_source_at(spec: ProblemSpec, measure: str, coords: CoordMap) -> str:
    """Expand the ORIGINAL source finite sum, including every zero-Q row.

    Only typed source data enter this denotation. It does not read compiler IR,
    proposed proof text, source-gradient definitions or generated table names.
    """
    shape = fixed_q_source_shape(spec)
    x = lean_expr(Obs(shape.coordinate), omega="ω", coords=coords)
    body = lean_expr(shape.kernel, omega="ω", coords=coords)
    terms = []
    for row, weight in zip(shape.law.support, shape.law.probs):
        level, q = lean_expr(Const(row[0])), lean_expr(Const(weight))
        cell = f"{{ω | {x} = {level}}}"
        mean = f"((∫ ω in {cell}, {body} ∂({measure})) / (({measure}) {cell}).toReal)"
        terms.append(f"({q} * ({mean} ^ (2 : ℕ)))")
    return "(" + " + ".join(terms) + ")"


def fixed_q_conditional_contract(spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> TargetDerivativeContract:
    """Independently rebuild the fixed-Q headline and four external bindings.

    Sharing typed recognition and literal renderers does not share the proposed
    theorem text. No generator, source-gradient expression or proof lemma is
    consulted here. All domain hypotheses come from frozen source/actual IR.
    """
    from .routes import TargetDerivativeContract

    data = _fixed_q_codegen_input(spec, candidate, derivative)
    coord, kernel = data.coordinates, data.kernel
    prefix = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
              f"[IsProbabilityMeasure P] ({coord} : Ω → ℝ)")
    regularity = (f" (M : ℝ) (hM : 0 ≤ M) (hX : Measurable {data.conditioning})\n"
                  f"    (hg : StronglyMeasurable ({kernel}))"
                  f" (hgb : ∀ ω, |({kernel}) ω| ≤ M)")
    regularity += "".join(
        f"\n    (hpart{i} : Integrable ({lean_lambda(child, coords=data.coords)}) P)"
        for i, (_, child) in enumerate(data.components))
    regularity += "".join(f"\n    (hcell{i} : (0 : ℝ) < {mass})" for i, mass in data.cells)
    args = (f"P {coord} M hM hX hg hgb"
            + "".join(f" hpart{i}" for i in range(len(data.components)))
            + "".join(f" hcell{i}" for i, _ in data.cells))
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    expected = (
        prefix + regularity + ",\n"
        f"  Pathwise.IsEfficientInfluenceFunction P {top}\n"
        f"    (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧\n"
        f"  ∀ (g : ↥{top}) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)"
        " (hzero : ∫ ω, s ω ∂P = 0),\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {_fixed_q_source_at(spec, 'AutoEIF.PsiDeriv.affinePath P s t', data.coords)})\n"
        f"      (deriv {args} {top} g) 0"
    )
    bindings = (
        prefix + regularity + f",\n  (candidate {args}).raw = (fun ω => {data.candidate.expression})",
        prefix + regularity + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ\n"
        + f"    ((hRepr_memLp {args}).toLp (hRepr P {coord}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {coord} = (fun ω => {data.derivative.expression})",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {_fixed_q_source_at(spec, 'Q', data.coords)}",
    )
    return TargetDerivativeContract(expected, bindings, ("psiFun",))


def _fixed_q_cell_linearity(data: _FixedQCodegenInput) -> Tuple[str, Tuple[str, ...]]:
    """Propose cell-integral equalities from SOURCE component integrability.

    The source-only expansion is checked by Lean's ring tactic. In particular,
    neither boundedness of the combined kernel nor candidate correctness is
    used to infer integrability of its summands. Restriction does not require
    positive cell mass, so zero-Q rows do not acquire overlap assumptions.
    """
    if not data.components:
        return "", ()
    bodies = [lean_expr(child, omega="ω", coords=data.coords)
              for _, child in data.components]
    coefficients = [lean_expr(Const(coefficient)) for coefficient, _ in data.components]
    terms = [f"({coefficient} * ({body}))"
             for coefficient, body in zip(coefficients, bodies)]
    prefixes = [terms[0]]
    for term in terms[1:]:
        prefixes.append(f"({prefixes[-1]} + {term})")
    lines = [f"  have hsource_split : ({data.kernel}) = (fun ω => {prefixes[-1]}) := by",
             "    funext ω", "    dsimp only", "    ring"]
    names = []
    for cell_index, row in enumerate(data.shape.law.support):
        cell = f"{{ω | {data.conditioning} ω = {lean_expr(Const(row[0]))}}}"
        name = f"hcell_linearity{cell_index}"
        names.append(name)
        integral_terms = [f"({coefficient} * (∫ ω in {cell}, {body} ∂P))"
                          for coefficient, body in zip(coefficients, bodies)]
        rhs = "(" + " + ".join(integral_terms) + ")"
        lines.append(f"  have {name} : (∫ ω in {cell}, ({data.kernel}) ω ∂P) = {rhs} := by")
        for i, (coefficient, term) in enumerate(zip(coefficients, terms)):
            child = lean_lambda(data.components[i][1], coords=data.coords)
            lines.extend([
                f"    have hc{i} : Integrable ({child}) (P.restrict {cell}) := hpart{i}.restrict",
                f"    have hw{i} : Integrable (fun ω => {term}) (P.restrict {cell}) :=",
                f"      hc{i}.const_mul {coefficient}",
            ])
        prefix_names = ["hw0"]
        for i in range(1, len(terms)):
            lines.append(
                f"    have hs{i} : Integrable (fun ω => {prefixes[i]}) (P.restrict {cell}) := "
                f"{prefix_names[-1]}.add hw{i}")
            prefix_names.append(f"hs{i}")
        lines.extend([
            "    calc",
            f"      _ = ∫ ω in {cell}, {prefixes[-1]} ∂P :=",
            "        integral_congr_ae (Filter.Eventually.of_forall (fun ω => congrFun hsource_split ω))",
            "      _ = _ := by",
        ])
        if len(terms) > 1:
            rewrites = ", ".join(f"integral_add {prefix_names[i - 1]} hw{i}"
                                 for i in range(len(terms) - 1, 0, -1))
            lines.append(f"        rw [{rewrites}]")
        lines.append("        simp only [integral_const_mul]")
    return "\n".join(lines) + "\n", tuple(names)


def generate_fixed_q_conditional_artifact(spec: ProblemSpec, candidate: IRNode,
                                         derivative: Optional[IRNode]) -> GeneratedArtifact:
    """Propose a bounded fixed-Q certificate for the explicitly requested target-derivative route.

    This source is unverified until the ordinary kernel/reference/axiom audit
    succeeds. In particular field_simp/ring are proof attempts, not equality
    tests trusted by Python. Candidate correctness is never a hypothesis.
    """
    from .routes import GeneratedArtifact

    data = _fixed_q_codegen_input(spec, candidate, derivative)
    shape, coord, kernel = data.shape, data.coordinates, data.kernel
    x = data.conditioning
    signature = (f"(P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ)\n"
                 f"    (M : ℝ) (hM : 0 ≤ M) (hX : Measurable {x})\n"
                 f"    (hg : StronglyMeasurable ({kernel}))"
                 f" (hgb : ∀ ω, |({kernel}) ω| ≤ M)")
    signature += "".join(
        f"\n    (hpart{i} : Integrable ({lean_lambda(child, coords=data.coords)}) P)"
        for i, (_, child) in enumerate(data.components))
    signature += "".join(f"\n    (hcell{i} : (0 : ℝ) < {mass})" for i, mass in data.cells)
    args = (f"P {coord} M hM hX hg hgb"
            + "".join(f" hpart{i}" for i in range(len(data.components)))
            + "".join(f" hcell{i}" for i, _ in data.cells))
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    raw_term = f"(fun ω => {data.candidate.expression})"
    h_term = f"(fun ω => {data.derivative.expression})"
    gradient = ("AutoEIF.FiniteReferenceGradient.eventGradient P sourceWeights sourceLevels "
                f"{x} ({kernel})")
    regularity = ("AutoEIF.FiniteReferenceGradient.eventGradient_memLp_zero P "
                  "sourceWeights_nonneg sourceLevels_injective hX hM hg hgb")
    weights = "![" + ", ".join(lean_expr(Const(q)) for q in shape.law.probs) + "]"
    levels = "![" + ", ".join(lean_expr(Const(row[0])) for row in shape.law.support) + "]"
    nonzero = ", ".join(f"(ne_of_gt hcell{i})" for i, _ in data.cells)
    linearity, linearity_names = _fixed_q_cell_linearity(data)
    reconciliation = f'''  funext ω
  -- Normalize zero-Q products before cancelling any cell denominators.
  norm_num [hRepr, AutoEIF.FiniteReferenceGradient.eventGradient,
    AutoEIF.FiniteReferenceGradient.eventMean, sourceWeights, sourceLevels,
    Fin.sum_univ_succ, Matrix.cons_val_zero, Matrix.cons_val_succ,
    Set.preimage, Set.mem_singleton_iff] <;>
    (try split_ifs) <;> field_simp [{nonzero}] <;> ring'''
    if linearity_names:
        reconciliation = linearity + f'''  funext ω
  -- Split source integrals before polynomial normalization changes their bodies.
  simp only [hRepr, AutoEIF.FiniteReferenceGradient.eventGradient,
    AutoEIF.FiniteReferenceGradient.eventMean, sourceWeights, sourceLevels,
    Fin.sum_univ_succ, Matrix.cons_val_zero, Matrix.cons_val_succ,
    Set.preimage, Set.mem_singleton_iff, {", ".join(linearity_names)}]
  norm_num <;> (try split_ifs) <;> (try linarith) <;>
    field_simp [{nonzero}] <;> ring'''
    overlap_cases = []
    for i, q in enumerate(shape.law.probs):
        if q > 0:
            overlap_cases.append(f"  · exact (ENNReal.toReal_pos_iff.mp hcell{i}).1")
        else:
            overlap_cases.append("  · norm_num [sourceWeights] at hi")
    proof_files = ("CondExpPath.lean", "CondExpFixedWeight.lean", "FiniteFixedLawLift.lean",
                   "FiniteConditionalFixedLaw.lean", "FiniteReferenceCells.lean",
                   "FiniteReferenceGradient.lean")
    # Replay uses these same repository blocks, with their original namespace
    # and open commands; no shared external tree is modified or imported.
    with recording() as rec:
        library_imports = sorted({line for name in proof_files
                                  for line in proof_source(name).splitlines()
                                  if line.startswith("import ")
                                  and not line.startswith("import AutoEIF.")})
        imports = ("import StatLean.AsymptoticStatistics.Core.EIF\n"
                   "import Mathlib.Data.Fin.VecNotation\nimport Mathlib.Tactic\n"
                   + "\n".join(library_imports))
        prelude = psideriv_prelude() + "\n" + "\n".join(
            inline_prelude(name, "strip_imports_and_axiom_prints") for name in proof_files)
    provenance = provenance_block(candidate, estimand=spec.estimand.describe(),
                                  model=spec.model.describe(),
                                  route="expression_target_derivative_full_tangent",
                                  statlean_rev=STATLEAN_REV)
    source = f'''{provenance}
{imports}
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
{prelude}
namespace AutoEIF.Generated
variable {{Ω : Type*}} [MeasurableSpace Ω]

-- Literal source order, including zero-weight rows; values of X outside these rows are not excluded.
noncomputable def sourceWeights : Fin {len(shape.law.support)} → ℝ := {weights}
noncomputable def sourceLevels : Fin {len(shape.law.support)} → ℝ := {levels}

theorem sourceWeights_nonneg : ∀ i, 0 ≤ sourceWeights i := by
  intro i
  fin_cases i <;> norm_num [sourceWeights]

theorem sourceWeights_sum : (∑ i, sourceWeights i) = 1 := by
  norm_num [sourceWeights, Fin.sum_univ_succ]

theorem sourceLevels_injective : Function.Injective sourceLevels := by
  intro i j he
  fin_cases i <;> fin_cases j <;>
    first | rfl | norm_num [sourceLevels] at he

/-- Original typed source; no candidate or derivative enters this definition. -/
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {_fixed_q_source_at(spec, 'Q', data.coords)}

theorem psiFun_eq_sourceSquare (Q : Measure Ω) ({coord} : Ω → ℝ) :
    psiFun Q {coord} = AutoEIF.FiniteReferenceCells.sourceSquare
      sourceWeights sourceLevels {x} ({kernel}) Q := by
  norm_num [psiFun, AutoEIF.FiniteReferenceCells.sourceSquare,
    sourceWeights, sourceLevels, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ, Set.preimage, Set.mem_singleton_iff] <;> ring

/-- Independently retained compiler output, not recovered from the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : Ω → ℝ := {h_term}

/-- Source-to-compiler reconciliation is a proof obligation, never a premise. -/
theorem hRepr_eq_source {signature} :
    hRepr P {coord} = {gradient} := by
{reconciliation}

theorem hRepr_memLp {signature} : MemLp (hRepr P {coord}) 2 P := by
  rw [hRepr_eq_source {args}]
  exact ({regularity}).1

theorem candidate_raw_eq {signature} :
    {raw_term} = hRepr P {coord} := by
  funext ω
  norm_num [hRepr] <;> field_simp [{nonzero}] <;> ring

noncomputable def candidate {signature} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq {args}]
    exact hRepr_memLp {args}
  mean_zero := by
    rw [candidate_raw_eq {args}, hRepr_eq_source {args}]
    exact ({regularity}).2

theorem candidate_coe {signature} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) =
      (hRepr_memLp {args}).toLp (hRepr P {coord}) := by
  have h : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) =
      (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {args}).memLp2.coeFn_toLp
  have h2 := (hRepr_memLp {args}).coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq {args}) ω

noncomputable def deriv {signature}
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp {args}).toLp (hRepr P {coord}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem eif_clause {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ) =
      inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
        (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

theorem deriv_apply_eq_integral {signature}
    (g : ↥{top}) {{s : Ω → ℝ}}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv {args} {top} g = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral (hRepr_memLp {args}) _ hrep

theorem source_overlap {signature} :
    ∀ i, 0 < sourceWeights i → 0 < P ({x} ⁻¹' {{sourceLevels i}}) := by
  intro i hi
  fin_cases i
{chr(10).join(overlap_cases)}

theorem psiFun_derivative_is_hRepr_inner {signature}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s)
    (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  simp_rw [psiFun_eq_sourceSquare]
  rw [hRepr_eq_source {args}]
  simpa only [AutoEIF.PsiDeriv.affinePath, AutoEIF.CondExpPath.affinePath] using
    (AutoEIF.FiniteReferenceGradient.hasDerivAt_sourceSquare P
      sourceWeights_nonneg sourceWeights_sum sourceLevels_injective hX
      (source_overlap {args}) hM hpositive hmeas hbound hg hgb)

/-- Every bounded measurable mean-zero affine score, not just a chosen score. -/
theorem autoeif_certificate {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧
    ∀ (g : ↥{top}) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
        (deriv {args} {top} g) 0 := by
  refine ⟨eif_clause {args}, ?_⟩
  intro g s hrep cM hpositive hbound hmeas hintegrable hzero
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
  · intro t ht
    refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure
      hmeas hintegrable hzero hpositive hbound ht, ?_⟩
    exact withDensity_absolutelyContinuous P _
  · rw [deriv_apply_eq_integral {args} g hrep]
    exact psiFun_derivative_is_hRepr_inner {args} s cM hpositive hbound hmeas hzero

#print axioms autoeif_certificate
end AutoEIF.Generated
'''
    contract = fixed_q_conditional_contract(spec, candidate, derivative)
    return GeneratedArtifact(
        route="expression_target_derivative_full_tangent", source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate", module_name="AutoEIFCertificate",
        candidate_sha=candidate_hash(candidate), expected_type=contract.expected_type,
        candidate_binding=contract.bindings, statement_names=contract.statement_names,
        prelude_pins=pin_source(source, rec),
        assumptions=(
            "The source derivative is restricted to the named bounded affine path class.",
            NONPARAMETRIC_MODEL_ASSUMPTION,
            "The original conditioning coordinate is measurable and explicitly discrete; "
            "the original fixed arithmetic kernel is strongly measurable and bounded by M ≥ 0.",
            "Every positive-Q source cell has positive P mass; any additional cell used by "
            "the actual candidate/retained derivative has the separately displayed positivity "
            "obligation. Unused zero-Q cells need not have positive P mass.",
            "Literal Q rows, including zero rows, are fixed across affine paths. No finite-range "
            "assumption on X and no global sigma-algebra identification is made.",
            "Source differentiability and local probability/absolute-continuity facts are only "
            "for bounded measurable mean-zero affine scores, not all QMD paths.",
        ) + tuple(f"[OPEN cell domain] (0 : ℝ) < {mass}" for _, mass in data.cells) + tuple(
            f"[conditional component integrability] Source component {i}: {child.serialize()} "
            "is integrable under baseline P. This additional conditional hypothesis is not "
            "inferred from the bound on the combined kernel."
            for i, (_, child) in enumerate(data.components)),
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED", functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
            notes=("Fixed-reference-law source certificate: these declared conclusions require "
                   "the normal successful kernel/reference/axiom audit before being reported. "
                   "Actual derivative and candidate are independently rendered and reconciled "
                   "with the original-event gradient. Raw counting-density IR is not covered, and "
                   "no claim is made about every QMD path.",) + (
                       ("The additive cell-integral bridge additionally assumes baseline "
                        "integrability of each source-expanded component. It does not infer "
                        "component integrability from boundedness of the combined kernel.",)
                       if data.components else ()),
        ),
    )
