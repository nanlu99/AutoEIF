"""Opt-in source derivative for the FINITE fixed-reference SELECTED mean.

The source is the typed ``fixed_reference_selected_mean`` estimand carrying a
DECLARED finite counting-measure reference law. Written out, that source is

    Ψ(Q) = Σ_i q_i · (∫_{X = x_i} 1{R = 1}·Y dQ) / (∫_{X = x_i} 1{R = 1} dQ),

a fixed-weight combination of SELECTED cell means that is LINEAR in each cell
mean. This module is therefore the selected, linear sibling of
:mod:`autoeif.formal.conditional_target_codegen`'s fixed-Q family, which is
squared and whose cell denominators are unselected cell masses. The two are not
interchangeable: substituting one family's representer for the other's is a
different functional, and nothing here reuses the fixed-Q renderers.

The analytic core behind it is ``lean/proofs/SelectedReferenceGradient.lean``
(namespace ``AutoEIF.SelectedReferenceGradient``). Nothing in this module
proves anything: it RENDERS a proposal plus the independent external contract,
and the ordinary kernel/reference/axiom audit decides.

Candidate and compiled derivative are rendered independently from their
supplied IR. Python never substitutes the analytic core's gradient for either compiler
object, and no function here reads a candidate to decide what the source is.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from ..ir import (
    Add,
    Const,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    candidate_hash,
)
from ..spec import ProblemSpec
from .config import STATLEAN_REV
from .functional_codegen import proof_source, proof_sources_available, psideriv_prelude
from .lean_codegen import CoordMap, lean_expr, provenance_block
from .prelude_pin import inline_prelude, pin_source, pinned_generated, recording
from .scope import NONPARAMETRIC_MODEL_ASSUMPTION, ProofScope

if TYPE_CHECKING:
    from .routes import GeneratedArtifact, TargetDerivativeContract


#: The whole transitive AutoEIF chain, in TOPOLOGICAL order, because the
#: ``strip_imports_and_axiom_prints`` transform removes the ``import AutoEIF.*``
#: lines: a certificate that inlined only the head would not elaborate.
#: ``PsiDeriv.lean`` is not in this tuple because it arrives through
#: :func:`~autoeif.formal.functional_codegen.psideriv_prelude`, which pastes its
#: own pinned block; it is still a required dependency and
#: :func:`selected_reference_source_reason` checks for it.
PROOF_FILES: Tuple[str, ...] = (
    "CondExpPath.lean",
    "CondExpFixedWeight.lean",
    "FiniteFixedLawLift.lean",
    "FiniteConditionalFixedLaw.lean",
    "FiniteReferenceCells.lean",
    "FixedSelectedCoordinatePath.lean",
    "LiteralFixedReferenceSource.lean",
    "SelectedReferenceGradient.lean",
)

#: Every proof file the certificate needs, including the affine-path prelude.
_REQUIRED_PROOF_FILES: Tuple[str, ...] = ("PsiDeriv.lean",) + PROOF_FILES

#: Formal-engineering cap, exactly as in the fixed-Q sibling: a bound on how
#: many literal rows the generated tactics are engineered for, never a
#: mathematical restriction on the analytic core, which is general in ``n``.
MAX_REFERENCE_ROWS = 8

#: The selector's level. The estimand kind fixes the selected arm at ``R = 1``;
#: it is written once, here, rather than spelled as a literal in six places.
_SELECTED_LEVEL = Fraction(1)

#: The binder of the generated selector lambda. A fresh Unicode-free name that
#: cannot be an alpha-renamed source coordinate (those are ``χ0``, ``χ1``, …).
_SELECTOR_BINDER = "o"

#: The binder of the generated cell/fiber integrals inside a nuisance
#: denotation. Likewise cannot capture an alpha-renamed source coordinate.
_INNER_BINDER = "ξ"


@dataclass(frozen=True)
class SelectedReferenceSource:
    """Source-only view of the finite fixed-reference selected mean.

    ``table`` keeps every DECLARED row, including zero-weight rows, in the
    order the specification declared them. Nothing here claims selected
    overlap, domination, integrability, or any candidate/derivative binding,
    and no row is dropped because the compiler happened not to use it.
    """

    outcome: str
    indicator: str
    covariate: str
    reference_density: str
    selected_density: str
    regression: str
    table: Tuple[Tuple[Fraction, Fraction], ...]
    observation: Tuple[str, ...]


def selected_reference_source_shape(spec: ProblemSpec) -> SelectedReferenceSource:
    """Recognize only the FINITE counting-measure fixed-reference selected mean.

    This recognizer establishes no overlap, no conditional-version equality, no
    differentiability and no candidate/derivative binding. It reads the frozen
    estimand and model and nothing else.
    """
    if spec.estimand.kind != "fixed_reference_selected_mean":
        raise ValueError(
            "the selected-reference source derivative requires the "
            "fixed-reference selected mean")
    if spec.model.kind != "nonparametric":
        raise ValueError(
            "the selected-reference source derivative requires a nonparametric model")
    if not spec.model.tangent_is_full:
        raise ValueError(
            "the selected-reference source derivative is stated on the full "
            "tangent space L²₀(P); a proper subspace needs a projection this "
            "route does not compute")
    params = spec.estimand.params
    if params["reference_measure"] != "counting":
        raise ValueError(
            "the selected-reference source derivative covers the DISCRETE "
            "instance only: the reference density must be a counting-measure "
            "table, so that the reference weights and the selected cell masses "
            "are the source objects the finite analytic core differentiates")
    table = params.get("reference_law")
    if not table:
        raise ValueError(
            "no finite reference law is declared ('estimand.reference_law'), so "
            "the original source functional has no finite sum to differentiate; "
            "no reference law is assumed when none is declared")
    if len(table) > MAX_REFERENCE_ROWS:
        raise ValueError(
            f"the selected-reference proof supports at most "
            f"{MAX_REFERENCE_ROWS} literal reference rows")
    observation = tuple(spec.model.observation)
    names = (params["outcome"], params["indicator"], params["covariate"])
    if len(set(names)) != 3 or not set(names).issubset(observation):
        raise ValueError(
            "the outcome, selection indicator and covariate must be three "
            "distinct declared observation coordinates")
    return SelectedReferenceSource(
        outcome=params["outcome"],
        indicator=params["indicator"],
        covariate=params["covariate"],
        reference_density=params["reference_density"],
        selected_density=params["selected_density"],
        regression=params["regression"],
        table=tuple((point, weight) for point, weight in table),
        observation=observation,
    )


def uses_selected_reference(spec: ProblemSpec) -> bool:
    """Dispatch from the source DECLARATION, never from compiler output.

    Coarse: it is the estimand kind alone, so that a
    fixed-reference row whose reference law or measure this route does not
    cover gets the explicit refusal from
    :func:`selected_reference_source_reason` instead of falling through to an
    unrelated family's "this is not an expression program".
    """
    return spec.estimand.kind == "fixed_reference_selected_mean"


def selected_reference_source_reason(spec: ProblemSpec) -> str:
    """Fail closed on an unsupported source or on missing proof inputs."""
    try:
        shape = selected_reference_source_shape(spec)
    except ValueError as exc:
        return str(exc)
    # The generated templates alpha-rename every source coordinate to χi, so no
    # observation name can capture a measure, score or helper binder. The three
    # SYMBOL names are a different matter: they are never emitted as Lean
    # binders, only matched against the supplied IR, so they need no guard.
    if len(set(shape.observation)) != len(shape.observation):
        return "the declared observation coordinates are not distinct"
    if not proof_sources_available(*_REQUIRED_PROOF_FILES):
        return ("the selected-reference source, affine-path and "
                "selected-representer proof sources are unavailable")
    return ""


def selected_reference_ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
    """Use the literal renderer's grammar; do not test candidate correctness."""
    try:
        render_selected_reference_ir(spec, node)
    except ValueError as exc:
        return f"{label}: {exc}"
    return ""


# ---------------------------------------------------------------------------
# Rendering the supplied compiler IR
# ---------------------------------------------------------------------------
def _formal_names(shape: SelectedReferenceSource) -> Tuple[str, ...]:
    """Fresh Unicode formal parameters, one per DECLARED observation coordinate.

    They cannot capture an ASCII source coordinate, even one named ``P``, ``s``,
    ``K``, ``candidate`` or ``sourceWeights``.
    """
    return tuple(f"χ{i}" for i in range(len(shape.observation)))


def _selector_lambda(shape: SelectedReferenceSource, names: Tuple[str, ...]) -> str:
    """``fun o => 1{indicator o = 1}``, the source's SELECTOR as a function.

    Rendered through the ordinary indicator renderer so the generated lambda's
    body is literally what the compiler IR's own ``Indicator`` node renders to;
    the two sides of the reconciliation are then the same term after beta.
    """
    base = CoordMap(obs={name: f"({formal} {{o}})"
                         for name, formal in zip(shape.observation, names)})
    body = lean_expr(Indicator(Obs(shape.indicator), _SELECTED_LEVEL),
                     omega=_SELECTOR_BINDER, coords=base)
    return f"(fun {_SELECTOR_BINDER} => {body})"


def _coords_for(shape: SelectedReferenceSource, names: Tuple[str, ...],
                selector: str) -> CoordMap:
    """The alpha-renaming plus the three registered symbols' SOURCE denotations.

    Under a counting reference measure the estimand kind fixes what its three
    declared symbols mean, and these are those meanings and nothing else:

    * ``reference_density`` is the DECLARED table's ordered nested-if lookup,
      zero off its listed points -- the
      ``AutoEIF.LiteralFixedReferenceSource.referenceDensity``;
    * ``selected_density`` at ``(x, 1)`` is the selected mass of the fiber of
      ``x``, ``∫_{X = x} 1{R = 1} dP``, the selected measure with ``P(R = 1)``
      left unrenormalised;
    * ``regression`` at ``x`` is the selected cell mean of the fiber of ``x``.

    These substitutions are a DENOTATION read from the frozen specification,
    not a hypothesis and not a proof: the generated reconciliation theorem
    still has to prove that the rendered compiler object equals the analytic
    core's representer, and it is a proof obligation there rather than a premise.
    """
    obs: Dict[str, str] = {name: f"({formal} {{o}})"
                           for name, formal in zip(shape.observation, names)}
    coords = CoordMap(obs=obs)
    coords.indicator_eq[(shape.indicator, _SELECTED_LEVEL)] = f"({selector} {{o}})"
    cov_at_o = obs[shape.covariate]
    cov_at_inner = obs[shape.covariate].format(o=_INNER_BINDER)
    out_at_inner = obs[shape.outcome].format(o=_INNER_BINDER)
    selector_at_inner = f"({selector} {_INNER_BINDER})"
    # Literal braces are doubled: these are ``str.format`` templates whose only
    # placeholder is the observation binder.
    cell = ("{{" + _INNER_BINDER + " | " + cov_at_inner + " = " + cov_at_o + "}}")
    mass = (f"(∫ {_INNER_BINDER} in " + cell + f", {selector_at_inner} ∂P)")
    coords.nuisance[shape.reference_density] = (
        "(AutoEIF.LiteralFixedReferenceSource.referenceDensity "
        f"{len(shape.table)} sourceWeights sourceLevels " + cov_at_o + ")")
    coords.nuisance[shape.selected_density] = mass
    coords.nuisance[shape.regression] = (
        f"((∫ {_INNER_BINDER} in " + cell
        + f", {selector_at_inner} * {out_at_inner} ∂P) / " + mass + ")")
    return coords


def _validate_selected_reference_ir(shape: SelectedReferenceSource, node: IRNode) -> None:
    """Admit only the shapes whose Lean reading this module actually fixes.

    Every refusal is a refusal, never a silent re-interpretation: an unbound
    symbol head, a wrong argument scope, a raw/density node or an expectation
    the denotations above do not define has no admitted reading here. This is
    not a correctness test of the supplied IR.
    """
    event = Indicator(Obs(shape.indicator), _SELECTED_LEVEL)
    ref = Nuisance(shape.reference_density, (Obs(shape.covariate),))
    reg = Nuisance(shape.regression, (Obs(shape.covariate),))
    sel = Nuisance(shape.selected_density,
                   (Obs(shape.covariate), Const(_SELECTED_LEVEL)))
    if isinstance(node, Const):
        return
    if isinstance(node, Obs):
        if node.name not in shape.observation:
            raise ValueError(f"undeclared observation coordinate {node.name!r}")
        return
    if isinstance(node, Indicator):
        if node != event:
            raise ValueError(
                "the only admitted indicator is the original selection event "
                f"{shape.indicator} = {_SELECTED_LEVEL}")
        return
    if isinstance(node, Nuisance):
        if node not in (ref, reg, sel):
            raise ValueError(
                f"symbol {node.name!r} is not one of the estimand's declared "
                f"reference density, selected density or regression heads at "
                f"their declared argument scope")
        return
    if isinstance(node, Pow):
        if node.exp == -1:
            if node.base != sel:
                raise ValueError(
                    "the only admitted inverse is the original selected density "
                    "at the selected level; any other reciprocal has no source "
                    "domain binding here")
            return
        if node.exp < 0:
            raise ValueError("only a simple inverse of the selected density is admitted")
        _validate_selected_reference_ir(shape, node.base)
        return
    if isinstance(node, (Add, Mul)):
        for child in node.args:
            _validate_selected_reference_ir(shape, child)
        return
    raise ValueError(
        f"unsupported selected-reference IR {type(node).__name__}; raw/density "
        f"bindings and moving expectations are separate obligations")


def render_selected_reference_ir(spec: ProblemSpec, node: IRNode, *, omega: str = "ω",
                                 coords: Optional[CoordMap] = None) -> str:
    """Render the SUPPLIED compiler IR, never recover one object from another.

    The three registered symbols are replaced by their source denotations (see
    :func:`_coords_for`); arithmetic, signs and coefficients are read from the
    supplied IR, not inferred from the expected gradient. The Lean binding
    equations check correctness; this function only fixes a reading.
    """
    shape = selected_reference_source_shape(spec)
    if coords is None:
        names = _formal_names(shape)
        coords = _coords_for(shape, names, _selector_lambda(shape, names))
    _validate_selected_reference_ir(shape, node)
    return lean_expr(node, omega=omega, coords=coords)


# ---------------------------------------------------------------------------
# The shared obligation data
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _SelectedReferenceCodegenInput:
    shape: SelectedReferenceSource
    names: Tuple[str, ...]
    coordinates: str
    coords: CoordMap
    selector: str
    indicator: str
    covariate: str
    outcome: str
    candidate: str
    derivative: str
    cells: Tuple[Tuple[int, Fraction], ...]


def _selected_reference_codegen_input(
        spec: ProblemSpec, candidate: IRNode,
        derivative: Optional[IRNode]) -> _SelectedReferenceCodegenInput:
    if derivative is None:
        raise ValueError("a separately retained compiled derivative is required")
    shape = selected_reference_source_shape(spec)
    names = _formal_names(shape)
    selector = _selector_lambda(shape, names)
    coords = _coords_for(shape, names, selector)
    index = {name: formal for name, formal in zip(shape.observation, names)}
    return _SelectedReferenceCodegenInput(
        shape=shape,
        names=names,
        coordinates=" ".join(names),
        coords=coords,
        selector=selector,
        indicator=index[shape.indicator],
        covariate=index[shape.covariate],
        outcome=index[shape.outcome],
        candidate=render_selected_reference_ir(spec, candidate, coords=coords),
        derivative=render_selected_reference_ir(spec, derivative, coords=coords),
        # Positivity is required ONLY where the declared reference weight is
        # positive. A zero-weight row carries no selected-overlap obligation,
        # exactly as the analytic core's `hpos` is quantified.
        cells=tuple((i, point) for i, (point, weight) in enumerate(shape.table)
                    if weight > 0),
    )


def _cell_at(data: _SelectedReferenceCodegenInput, binder: str, point: Fraction) -> str:
    """The source cell ``{b | X b = point}``, spelled through the renderer."""
    at = lean_expr(Obs(data.shape.covariate), omega=binder, coords=data.coords)
    return "{" + binder + " | " + at + " = " + lean_expr(Const(point)) + "}"


def _selector_at(data: _SelectedReferenceCodegenInput, binder: str) -> str:
    return lean_expr(Indicator(Obs(data.shape.indicator), _SELECTED_LEVEL),
                     omega=binder, coords=data.coords)


def _regularity(data: _SelectedReferenceCodegenInput) -> str:
    """The typed regularity and domain obligations, in one place.

    Shared OBLIGATION DATA, never a proposition or proof string from the
    proposer: the headline ∀-type and the generated theorem's binder list are
    written out separately, and both read this.
    """
    out = (f" (K : ℝ) (hX : Measurable {data.covariate})"
           f"\n    (hI : Measurable {data.selector})"
           f"\n    (hg : Measurable {data.outcome})"
           f" (hgb : ∀ ω, |{data.outcome} ω| ≤ K)")
    for i, point in data.cells:
        cell = _cell_at(data, "ω", point)
        out += (f"\n    (hcell{i} : (∫ ω in {cell}, "
                f"{_selector_at(data, 'ω')} ∂P) ≠ 0)")
    return out


def _args(data: _SelectedReferenceCodegenInput) -> str:
    return (f"P {data.coordinates} K hX hI hg hgb"
            + "".join(f" hcell{i}" for i, _ in data.cells))


def _selected_reference_source_at(spec: ProblemSpec, measure: str,
                                  coords: CoordMap) -> str:
    """Expand the ORIGINAL source finite sum, including every zero-weight row.

    Only typed source data enter this denotation. It does not read compiler IR,
    proposed proof text, source-gradient definitions or generated table names.

    The shape is the one the analytic core accepts and is NOT the fixed-Q family's:
    a finite sum over the DECLARED levels of (fixed reference weight) times a
    SELECTED cell mean, with the selection indicator in BOTH the numerator and
    the denominator, and LINEAR in that cell mean rather than squared. The
    denominators are selected masses under the ARGUMENT measure, not
    unselected cell masses and not a marginal.
    """
    shape = selected_reference_source_shape(spec)
    x_at = lean_expr(Obs(shape.covariate), omega="ω", coords=coords)
    selector_at = lean_expr(Indicator(Obs(shape.indicator), _SELECTED_LEVEL),
                            omega="ω", coords=coords)
    outcome_at = lean_expr(Obs(shape.outcome), omega="ω", coords=coords)
    terms = []
    for point, weight in shape.table:
        cell = "{ω | " + x_at + " = " + lean_expr(Const(point)) + "}"
        numerator = f"(∫ ω in {cell}, {selector_at} * {outcome_at} ∂({measure}))"
        denominator = f"(∫ ω in {cell}, {selector_at} ∂({measure}))"
        terms.append(f"({lean_expr(Const(weight))} * "
                     f"({numerator} / {denominator}))")
    return "(" + " + ".join(terms) + ")"


# ---------------------------------------------------------------------------
# The independent external contract
# ---------------------------------------------------------------------------
def selected_reference_contract(spec: ProblemSpec, candidate: IRNode,
                                derivative: Optional[IRNode]) -> TargetDerivativeContract:
    """Independently rebuild the headline and the four external bindings.

    Sharing typed recognition, the alpha-renaming and the literal renderers
    does not share the proposed theorem text. No generator, source-gradient
    expression or proof lemma is consulted here, and every domain hypothesis
    comes from the frozen source and the actual supplied IR.
    """
    from .routes import TargetDerivativeContract

    data = _selected_reference_codegen_input(spec, candidate, derivative)
    coord = data.coordinates
    prefix = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
              f"[IsProbabilityMeasure P] ({coord} : Ω → ℝ)")
    regularity = _regularity(data)
    args = _args(data)
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    curve = _selected_reference_source_at(
        spec, "AutoEIF.PsiDeriv.affinePath P s t", data.coords)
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
        f"    HasDerivAt (fun t => {curve})\n"
        f"      (deriv {args} {top} g) 0"
    )
    # The final clause: the ORIGINAL finite-table source, at an arbitrary
    # measure, is pathwise differentiable relative to the bounded-score path
    # class, with the candidate as the efficient influence function of that
    # derivative. No per-score premise exists in this family's affine clause.
    from .bounded_path_contract import bounded_path_clause, bridged_statement

    expected = bridged_statement(expected, bounded_path_clause(
        f"fun Q : Measure Ω => {_selected_reference_source_at(spec, 'Q', data.coords)}",
        f"(deriv {args} {top})", f"(candidate {args}).toL2ZeroMean"))
    bindings = (
        prefix + regularity
        + f",\n  (candidate {args}).raw = (fun ω => {data.candidate})",
        prefix + regularity + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ\n"
        + f"    ((hRepr_memLp {args}).toLp (hRepr P {coord}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {coord} = (fun ω => {data.derivative})",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = "
        f"{_selected_reference_source_at(spec, 'Q', data.coords)}",
    )
    return TargetDerivativeContract(expected, bindings, ("psiFun",))


# ---------------------------------------------------------------------------
# The proposal
# ---------------------------------------------------------------------------
def _table_helper(data: _SelectedReferenceCodegenInput) -> str:
    """The DECLARED reference table, as the two helpers the bindings name.

    The hRepr and candidate binding equations' right-hand sides name these, so
    what they are belongs to what those equations mean: the block is recorded
    with :func:`~autoeif.formal.prelude_pin.pinned_generated` and joins the
    trusted reference from THIS text rather than from the certificate.

    Literal declaration order is preserved, zero-weight rows included; no row
    is normalised away and no value of the covariate outside the listed points
    is excluded from the observation model.
    """
    weights = "![" + ", ".join(lean_expr(Const(weight))
                               for _point, weight in data.shape.table) + "]"
    levels = "![" + ", ".join(lean_expr(Const(point))
                              for point, _weight in data.shape.table) + "]"
    rows = len(data.shape.table)
    return f'''/-- The DECLARED finite reference table, in literal declaration order. -/
noncomputable def sourceWeights : Fin {rows} → ℝ := {weights}
noncomputable def sourceLevels : Fin {rows} → ℝ := {levels}
'''


def generate_selected_reference_artifact(
        spec: ProblemSpec, candidate: IRNode,
        derivative: Optional[IRNode]) -> GeneratedArtifact:
    """Propose a finite fixed-reference selected-mean source certificate.

    This source is UNVERIFIED until the ordinary kernel/reference/axiom audit
    succeeds. ``ring``, ``field_simp`` and ``norm_num`` below are proof
    attempts, not equality tests trusted by Python, and candidate correctness is
    never a hypothesis of any theorem emitted here.
    """
    from .routes import GeneratedArtifact

    data = _selected_reference_codegen_input(spec, candidate, derivative)
    shape, coord = data.shape, data.coordinates
    rows = len(shape.table)
    signature = (f"(P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ)"
                 + _regularity(data).replace(" (K : ℝ)", "\n    (K : ℝ)", 1))
    args = _args(data)
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    raw_term = f"(fun ω => {data.candidate})"
    h_term = f"(fun ω => {data.derivative})"
    ns = "AutoEIF.SelectedReferenceGradient"
    literal = "AutoEIF.LiteralFixedReferenceSource"
    gradient = (f"{ns}.selectedEventGradient P sourceWeights sourceLevels "
                f"{data.covariate} {data.selector} {data.outcome}")
    fiber = (f"{ns}.coordinateFiber sourceLevels {data.covariate}")
    injective_cases = " <;> ".join([
        "intro i j he",
        "fin_cases i <;> fin_cases j <;>\n    first | rfl | norm_num [sourceLevels] at he",
    ])
    positivity_cases = []
    for i, (_point, weight) in enumerate(shape.table):
        if weight > 0:
            positivity_cases.append(f"  · exact hcell{i}")
        else:
            positivity_cases.append("  · norm_num [sourceWeights] at hi")
    with recording() as rec:
        from . import bounded_path_codegen

        library_imports = sorted({line for name in PROOF_FILES
                                  for line in proof_source(name).splitlines()
                                  if line.startswith("import ")
                                  and not line.startswith("import AutoEIF.")}
                                 | {f"import {module}"
                                    for module in bounded_path_codegen.IMPORTS})
        imports = ("import StatLean.AsymptoticStatistics.Core.EIF\n"
                   "import Mathlib.Data.Fin.VecNotation\nimport Mathlib.Tactic\n"
                   + "\n".join(library_imports))
        # Replay uses these same repository blocks, with their original
        # namespaces and open commands; no shared external tree is imported.
        prelude = psideriv_prelude() + "\n" + "\n".join(
            inline_prelude(name, "strip_imports_and_axiom_prints") for name in PROOF_FILES)
        prelude += "\n" + bounded_path_codegen.bridge_prelude()
        psi_fn = f"fun Q : Measure Ω => psiFun Q {coord}"
        cand_l2 = f"(candidate {args}).toL2ZeroMean"
        final_prop = bounded_path_codegen.final_clause(
            psi_fn, f"(deriv {args} {top})", cand_l2, pad="    ")
        final_proof = "\n".join(
            "    " + line for line in bounded_path_codegen.final_clause_proof(
                psi_fn, f"deriv {args} {top}", cand_l2, f"eif_clause {args}",
                "hsecond").splitlines())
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

{pinned_generated(_table_helper(data))}
theorem sourceWeights_nonneg : ∀ i, 0 ≤ sourceWeights i := by
  intro i
  fin_cases i <;> norm_num [sourceWeights]

theorem sourceWeights_sum : (∑ i, sourceWeights i) = 1 := by
  norm_num [sourceWeights, Fin.sum_univ_succ]

theorem sourceLevels_injective : Function.Injective sourceLevels := by
  {injective_cases}

/-- The selector is an indicator: bounds, not an assumption. -/
theorem selector_bounds ({data.indicator} : Ω → ℝ) :
    ∀ ω, 0 ≤ {data.selector} ω ∧ {data.selector} ω ≤ 1 := by
  intro ω
  by_cases h : {data.indicator} ω = (1 : ℝ) <;> simp [h]

/-- Original typed source; no candidate or derivative enters this definition. -/
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {_selected_reference_source_at(spec, 'Q', data.coords)}

theorem psiFun_eq_selectedReferenceMean (Q : Measure Ω) ({coord} : Ω → ℝ) :
    psiFun Q {coord} = {ns}.selectedReferenceMean sourceWeights sourceLevels
      {data.covariate} {data.selector} {data.outcome} Q := by
  simp only [psiFun, {ns}.selectedReferenceMean, {ns}.weightedSelectedSetMean,
    {ns}.selectedSetMean, {ns}.coordinateFiber, sourceWeights, sourceLevels,
    Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ, Matrix.cons_val_fin_one, Set.preimage,
    Set.mem_singleton_iff, add_zero]
  ring

/-- Independently retained compiler output, not recovered from the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : Ω → ℝ := {h_term}

/-- Source-to-compiler reconciliation is a proof obligation, never a premise.

Off the listed levels the DECLARED reference weight is zero, so the compiler's
representer vanishes there; on a listed level the literal table lookup is that
level's weight and the two sides are the same rational function of the selected
cell integrals. No selected-overlap hypothesis is used for this pointwise
identity: Lean's totalised division makes both sides zero where a selected mass
vanishes, which is not a claim that the conditional mean is defined there. -/
theorem hRepr_eq_source {signature} :
    hRepr P {coord} = {gradient} := by
  classical
  funext ω
  by_cases hlisted : ∃ i, {data.covariate} ω = sourceLevels i
  · obtain ⟨i, hi⟩ := hlisted
    have hweight : {literal}.referenceDensity {rows}
        sourceWeights sourceLevels (sourceLevels i) = sourceWeights i :=
      {literal}.referenceDensity_at_level {rows} sourceWeights sourceLevels
        sourceLevels_injective i
    rw [{ns}.selectedEventGradient_on_level P sourceWeights sourceLevels_injective
      {data.covariate} {data.selector} {data.outcome} ω i hi]
    simp only [hRepr, hi, hweight, {ns}.selectedSetMean, {ns}.coordinateFiber,
      Set.preimage, Set.mem_singleton_iff]
    ring
  · have hoff : ∀ i, {data.covariate} ω ≠ sourceLevels i := by
      intro i hi
      exact hlisted ⟨i, hi⟩
    rw [{ns}.selectedEventGradient_off_levels P sourceWeights sourceLevels
      {data.covariate} {data.selector} {data.outcome} ω hoff]
    simp only [hRepr, {literal}.referenceDensity_off_levels {rows} sourceWeights
      sourceLevels ({data.covariate} ω) hoff]
    ring

/-- The selected outcome is integrable: derived from the stated bounds, not
assumed. -/
theorem source_integrable {signature} :
    Integrable (fun ω => {data.selector} ω * {data.outcome} ω) P := by
  have hbound : ∀ ω, |{data.selector} ω * {data.outcome} ω| ≤ K := by
    intro ω
    obtain ⟨hlow, hhigh⟩ := selector_bounds {data.indicator} ω
    have hone : |{data.selector} ω| ≤ 1 := by
      rw [abs_of_nonneg hlow]
      exact hhigh
    rw [abs_mul]
    calc |{data.selector} ω| * |{data.outcome} ω| ≤ 1 * |{data.outcome} ω| :=
          mul_le_mul_of_nonneg_right hone (abs_nonneg _)
      _ = |{data.outcome} ω| := one_mul _
      _ ≤ K := hgb ω
  exact AutoEIF.CondExpPath.integrable_of_bounded
    ((hI.mul hg).stronglyMeasurable.aestronglyMeasurable)
    (Filter.Eventually.of_forall hbound)

/-- Selected overlap is required only where the DECLARED weight is positive. -/
theorem source_positivity {signature} :
    ∀ i, 0 < sourceWeights i →
      (∫ ω in {data.covariate} ⁻¹' {{sourceLevels i}}, {data.selector} ω ∂P) ≠ 0 := by
  intro i hi
  fin_cases i
{chr(10).join(positivity_cases)}

theorem hRepr_memLp {signature} : MemLp (hRepr P {coord}) 2 P := by
  rw [hRepr_eq_source {args}]
  show MemLp ({ns}.selectedSetGradient P sourceWeights ({fiber})
    {data.selector} {data.outcome}) 2 P
  exact {ns}.selectedSetGradient_memLp P sourceWeights
    (fun i => {ns}.measurableSet_coordinateFiber hX i) hI
    (selector_bounds {data.indicator}) hg hgb

theorem candidate_raw_eq {signature} :
    {raw_term} = hRepr P {coord} := by
  funext ω
  norm_num [hRepr] <;> ring

noncomputable def candidate {signature} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq {args}]
    exact hRepr_memLp {args}
  mean_zero := by
    rw [candidate_raw_eq {args}, hRepr_eq_source {args}]
    exact {ns}.integral_selectedEventGradient_eq_zero P sourceWeights_nonneg hX hI
      (selector_bounds {data.indicator}) (source_integrable {args})
      (source_positivity {args})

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

theorem psiFun_derivative_is_hRepr_inner {signature}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s)
    (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  simp_rw [psiFun_eq_selectedReferenceMean]
  rw [hRepr_eq_source {args}]
  simpa only [AutoEIF.PsiDeriv.affinePath, AutoEIF.CondExpPath.affinePath] using
    ({ns}.hasDerivAt_selectedReferenceMean P sourceWeights_nonneg hX hI
      (selector_bounds {data.indicator}) (source_integrable {args})
      (source_positivity {args}) hpositive hmeas hbound)

/-- Every bounded measurable mean-zero affine score, not just a chosen score;
and, in StatLean's own vocabulary, pathwise differentiability of the source
RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS `dP_t = (1 + t·g) dP`
(`AutoEIF.BoundedScorePath.boundedScoreCone P`) with the candidate as the
efficient influence function of that derivative. Not a statement about every
QMD path. -/
theorem autoeif_certificate {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧
    (∀ (g : ↥{top}) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
        (deriv {args} {top} g) 0) ∧
    ({final_prop}) := by
  refine ⟨eif_clause {args}, AutoEIF.BoundedScorePath.and_of_imp ?_ ?_⟩
  · intro g s hrep cM hpositive hbound hmeas hintegrable hzero
    refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
    · intro t ht
      refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure
        hmeas hintegrable hzero hpositive hbound ht, ?_⟩
      exact withDensity_absolutelyContinuous P _
    · rw [deriv_apply_eq_integral {args} g hrep]
      exact psiFun_derivative_is_hRepr_inner {args} s cM hpositive hbound hmeas hzero
  · intro hsecond
{final_proof}

#print axioms autoeif_certificate
end AutoEIF.Generated
'''
    contract = selected_reference_contract(spec, candidate, derivative)
    return GeneratedArtifact(
        route="expression_target_derivative_full_tangent", source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate",
        module_name="AutoEIFCertificate",
        candidate_sha=candidate_hash(candidate), expected_type=contract.expected_type,
        candidate_binding=contract.bindings, statement_names=contract.statement_names,
        prelude_pins=pin_source(source, rec),
        assumptions=(
            "The source derivative is restricted to the named bounded affine path "
            "class, not every model-valid or QMD path.",
            NONPARAMETRIC_MODEL_ASSUMPTION,
            "The covariate coordinate is measurable; the selection indicator's selected-arm "
            "event is measurable; the outcome coordinate is measurable and bounded in "
            "absolute value by an explicit K. Boundedness of the outcome is a restriction "
            "of this certificate.",
            "The DECLARED reference law is a FIXED finite probability table on the "
            "covariate, read from 'estimand.reference_law' with 'reference_measure' "
            "counting. Its weights and its listed points do not move with P, and values "
            "of the covariate outside the listed points remain possible.",
            "[discrete denotation] Under the counting reference measure, the estimand's "
            "three registered symbols are read as their source objects: the reference "
            "density is the declared table's nested-if lookup (zero off its points), the "
            "selected density at the selected level is the selected mass of the covariate "
            "fiber with P(selected) left unrenormalised, and the regression is that "
            "fiber's selected cell mean. This is a discrete/counting-table denotation, "
            "not an identity between a continuous density and point masses.",
            "Every POSITIVE-weight reference row has nonzero selected fiber mass under P. "
            "Zero-weight rows carry no overlap obligation, and no uniform lower bound on a "
            "selected overlap is assumed.",
            "Source differentiability and the local probability/absolute-continuity facts "
            "hold for bounded measurable mean-zero affine scores only.",
        ) + tuple(
            f"[OPEN selected cell domain] (∫ ω in {_cell_at(data, 'ω', point)}, "
            f"{_selector_at(data, 'ω')} ∂P) ≠ 0" for _i, point in data.cells),
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED",
            functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS",
            notes=(
                "The headline ends in StatLean's own vocabulary: the declared finite-table "
                "source is pathwise differentiable at P relative to the bounded-score "
                "affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), "
                "and the candidate is the efficient influence function of that pathwise "
                "derivative. Not covered: other paths with the same score, "
                "unbounded-score paths, general QMD paths, restricted models.",
                "Hypotheses of that theorem: the outcome is POINTWISE BOUNDED, |Y| <= K "
                "(stronger than square-integrability); the covariate and "
                "the selection event are measurable; every positive-weight row of the "
                "reference table has non-zero selected mass under P. The theorem is "
                "about the LITERAL declared reference table, not an arbitrary reference "
                "law.",
                "Finite fixed-reference SELECTED-mean source certificate: these declared "
                "conclusions require the normal successful kernel/reference/axiom audit "
                "before being reported. The actual candidate and the separately retained "
                "compiled derivative are rendered independently and reconciled with the "
                "analytic core's selected-event gradient. Raw counting-density IR is not "
                "covered, and no claim is made about every QMD path.",
                "What this does NOT establish: nothing about the CONTINUOUS "
                "(Lebesgue-reference) instance of this parameter, which this module "
                "refuses; no efficiency or tangent-completeness claim beyond the declared "
                "full tangent space; and no identification result.",
                "The counting-measure denotation of the registered reference density, "
                "selected density and regression symbols is a reading of the frozen "
                "specification. A derivation that registered those heads with a different "
                "meaning is outside this route's admitted grammar and is refused rather "
                "than reinterpreted.",
            ),
        ),
    )
