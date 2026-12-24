"""Unregistered, candidate-bound adapter for retained chain-block geometry.

The pipeline's projector (:mod:`autoeif.project_symbolic`) already emits the
conditional-expectation sum. This module binds that exact IR and a separately
retained compiler derivative to the ``RetainedBlockProjection`` theorem. The public route uses the factorized model's
declared retained-block tangent space. Its identification with attainable model
scores is an explicit tangent-geometry assumption, never a Lean-proved claim.

This adapter accepts polynomial compiler derivatives whose centering can be
proved by the integral-linearity generator. Centering, candidate equality,
membership and normal equations are goals, never hypotheses. Coordinate filtration
conditions and L²/measurability are explicit regularity hypotheses. DAG and
parametric blocks require different results and are refused.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..ir import Add, CondExp, Const, Expectation, IRNode, Mul, Obs, Pow, candidate_hash
from ..model_compiler import FactorizedTangent
from ..spec import ProblemSpec
from .config import STATLEAN_REV
from .functional_codegen import proof_source, proof_sources_available
from .integral_linearity import LinearityArtifact, linearity_artifact
from .lean_codegen import CoordMap, lean_expr, lean_lambda, provenance_block
from .prelude_pin import inline_prelude
from .routes import GeneratedArtifact, Route
from .scope import ProofScope

_PROOFS = ("Projection.lean", "FactorizedTangent.lean", "RetainedBlockProjection.lean")
_NAMESPACE = "AutoEIF.Generated"
_UNIVERSALS = "∀ {Ω : Type*} [m₀ : MeasurableSpace Ω]"
_LAW = "(P : Measure Ω) [IsProbabilityMeasure P]"


def _model_reason(spec: ProblemSpec) -> str:
    tangent = spec.model.tangent
    if spec.model.kind != "factorized" or not isinstance(tangent, FactorizedTangent):
        return "the adapter requires a compiled factorized tangent"
    if any(f.status not in {"known", "unrestricted"} for f in tangent.factors):
        return "parametric factor blocks have no retained-chain proof"
    if tangent.independences or any(
            set(f.given) != set(tangent.order[:j]) for j, f in enumerate(tangent.factors)):
        return "only a full conditioning chain has a retained-block proof; DAGs are unsupported"
    if tangent.is_full:
        return ("every factor is unrestricted, so the tangent space is all of L²₀(P) and the "
                "full-tangent route applies, not a retained projection")
    if not tangent.order:
        return "a nonempty observation chain is required"
    return ""


def _ir_reason(spec: ProblemSpec, node: IRNode, label: str, *, conditional: bool) -> str:
    allowed: tuple[type[IRNode], ...] = (Const, Obs, Add, Mul, Pow, Expectation)
    if conditional:
        allowed += (CondExp,)
    stack = [node]
    while stack:
        current = stack.pop()
        if not isinstance(current, allowed):
            return f"{label} contains unsupported IR {type(current).__name__}"
        if isinstance(current, Pow) and current.exp < 0:
            return (f"{label} divides by a term; this route states no non-vanishing hypothesis "
                    "for denominators")
        if isinstance(current, Obs) and current.name not in spec.model.observation:
            return f"{label} mentions an undeclared observation coordinate"
        if isinstance(current, CondExp) and not set(current.given) <= set(spec.model.observation):
            return f"{label} conditions on an undeclared observation coordinate"
        stack.extend(current.children())
    return ""


@dataclass(frozen=True)
class _Layout:
    coords: str
    mapping: CoordMap
    filtration: str
    retained: str
    size: int
    linearity: LinearityArtifact

    @property
    def base(self) -> str:
        return f"{_LAW} ({self.coords} : Ω → ℝ)"

    @property
    def hargs(self) -> str:
        return f"P {self.coords} hh{self.linearity.hyp_args}"

    @property
    def geometry(self) -> str:
        return (
            f"(hmono : Monotone (filtration {self.coords}))\n"
            f"    (hle : ∀ j, filtration {self.coords} j ≤ m₀)\n"
            f"    (htop : filtration {self.coords} {self.size} = m₀)"
        )

    @property
    def binders(self) -> str:
        return (
            f"{self.base}\n    (hh : MemLp (hRepr P {self.coords}) 2 P)"
            f"{self.linearity.hyp_binders}\n"
            f"    (hMeas : StronglyMeasurable (hRepr P {self.coords}))\n"
            f"    {self.geometry}"
        )

    @property
    def args(self) -> str:
        return f"{self.hargs} hMeas hmono hle htop"


def _layout(spec: ProblemSpec, derivative: IRNode) -> _Layout:
    tangent = spec.model.tangent
    # Stable aliases prevent user coordinate names from capturing Lean parameters.
    names = sorted(spec.model.observation)
    aliases = {name: f"c{j}" for j, name in enumerate(names)}
    mapping = CoordMap(obs={name: f"({alias} {{o}})" for name, alias in aliases.items()})
    coords = " ".join(aliases.values())
    sigmas = [mapping.render_sigma(tuple(sorted(tangent.order[:j])), "ω")
              for j in range(1, len(tangent.order) + 1)]
    filtration = sigmas[-1]
    for j in range(len(sigmas) - 1, 0, -1):
        filtration = f"if j = {j} then {sigmas[j - 1]} else {filtration}"
    filtration = f"fun j => if j = 0 then ⊥ else {filtration}"
    indices = [str(j) for j, factor in enumerate(tangent.factors)
               if factor.status == "unrestricted"]
    retained = "{" + ", ".join(indices) + "}" if indices else "∅"
    # An outer coefficient can multiply a centered sum. Request the
    # linearity theorem for that inner sum too; do not assume its integral zero.
    sums, stack = [], list(derivative.children())
    while stack:
        node = stack.pop()
        if isinstance(node, Add):
            sums.append(node)
        stack.extend(node.children())
    linearity = linearity_artifact(derivative, *sums, coord=coords, coords=mapping)
    return _Layout(coords, mapping, filtration, retained, len(tangent.order), linearity)


def _centred_linear_form(spec: ProblemSpec, derivative: IRNode, layout: "_Layout"):
    """``(coord, K)`` when the compiled derivative is ``K + c`` -- a single observed
    coordinate ``c`` with unit coefficient plus a term ``K`` that does not depend on the
    observation (the centred mean, ``Y − E[Y]``), else ``None``. Then
    ``E[h | F_j] = K + E[c | F_j]`` almost surely, which is what lets a candidate that
    writes the retained blocks through ``E[Y | F_j]`` stand for the kernel's
    ``E[Y − E Y | F_j]``. Structural recognition only; Lean proves the equation."""
    if not isinstance(derivative, Add):
        return None
    coords = [a for a in derivative.args if isinstance(a, Obs)]
    rest = [a for a in derivative.args if not isinstance(a, Obs)]
    if len(coords) != 1 or not rest:
        return None

    def constant(node: IRNode) -> bool:
        # An `Expectation` closes over the observation: it is a scalar.
        if isinstance(node, Expectation):
            return True
        if isinstance(node, Obs):
            return False
        return all(constant(c) for c in node.children())

    if not all(constant(a) for a in rest):
        return None
    k_node = rest[0] if len(rest) == 1 else Add(tuple(rest))
    return coords[0], k_node


def _integrable_hyp(lin: "LinearityArtifact", coord: Obs, layout: "_Layout") -> Optional[str]:
    """The name of the generated integrability hypothesis ``hk_i : Integrable (c ω)`` for
    the coordinate ``c`` (``None`` when linearity asked for none)."""
    import re

    text = layout.mapping.render_obs(coord.name, "ω") if hasattr(layout.mapping, "render_obs") \
        else lean_lambda(coord, coords=layout.mapping).replace("fun ω => ", "", 1)
    for m in re.finditer(r"\((hk\d+) : Integrable \(fun ω => (.*?)\) P\)", lin.hyp_binders):
        if m.group(2).strip() == text.strip():
            return m.group(1)
    return None


def _centred_linear_ae_proof(spec: ProblemSpec, layout: "_Layout", form, hk: str,
                             hterm: str, projected: str) -> str:
    """Lean text proving ``candidate =ᵐ retainedCandidate`` for a derivative ``K + c`` from
    the almost-sure identities ``E[h | F_j] = K + E[c | F_j]`` (``condExp_const_add_ae``),
    ``E[h | F_n] = h`` (the top σ-algebra is ambient) and ``E[h | ⊥] = ∫ h = 0``."""
    tangent = spec.model.tangent
    c = layout.coords
    coord, k_node = form
    cl = lean_lambda(coord, coords=layout.mapping).replace("fun ω => ", "", 1)
    k_text = lean_expr(k_node, coords=layout.mapping)
    retained = [j for j, f in enumerate(tangent.factors) if f.status == "unrestricted"]
    touched = sorted({i for j in retained for i in (j, j + 1)})
    size = layout.size
    mid = [i for i in touched if 0 < i < size]
    lines = [
        f"    have hInt : ∫ ω, hRepr P {c} ω ∂P = 0 := (hCandidate {layout.hargs}).mean_zero",
        f"    have hform : hRepr P {c} = fun ω => {k_text} + {cl} := by",
        "      funext ω",
        "      simp only [hRepr]",
        "      try ring1",
        f"    have hrepr : ({hterm}) = hRepr P {c} := rfl",
    ]
    for i in mid:
        sigma = layout.mapping.render_sigma(tuple(sorted(tangent.order[:i])), "ω")
        lines += [
            f"    have h{i} : P[hRepr P {c} | filtration {c} {i}] =ᵐ[P]",
            f"        fun ω => {k_text} + (P[fun ω' => {cl.replace('ω', chr(39).join(['ω', '']))} | filtration {c} {i}]) ω := by",
            "      rw [hform]",
            "      exact AutoEIF.RetainedBlockProjection.condExp_const_add_ae (P := P)",
            f"        (filtration {c}) {i} (hle {i}) ({k_text}) {hk}",
            f"    have F{i} : filtration {c} {i} = {sigma} := by simp [filtration]",
        ]
    if size in touched:
        sigma = layout.mapping.render_sigma(tuple(sorted(tangent.order[:size])), "ω")
        lines += [
            f"    have e{size} : P[hRepr P {c} | filtration {c} {size}] = hRepr P {c} := by",
            "      rw [htop]",
            "      exact condExp_of_stronglyMeasurable le_rfl hMeas (hh.integrable (by norm_num))",
            f"    have F{size} : filtration {c} {size} = {sigma} := by simp [filtration]",
        ]
    names_ = ", ".join(f"h{i}" for i in mid)
    withs = " ".join(f"e{i}'" for i in mid)
    if mid:
        lines += [f"    filter_upwards [{names_}] with ω {withs}"]
        for i in mid:
            lines += [f"    rw [F{i}] at e{i}'"]
    else:
        lines += ["    refine Filter.Eventually.of_forall fun ω => ?_"]
    if size in touched:
        lines += [f"    rw [F{size}] at e{size}"]
    lines += [
        "    try simp only [hrepr]",
        "    dsimp only [AutoEIF.RetainedBlockProjection.retainedCandidate,",
        "      AutoEIF.RetainedBlockProjection.blockCandidate, hCandidate]",
        "    simp [AutoEIF.RetainedBlockProjection.retainedCandidate,",
        "      AutoEIF.RetainedBlockProjection.blockCandidate, filtration,",
        "      retainedIndices, hCandidate, condExp_bot]",
        "    simp only [" + ", ".join([f"e{i}'" for i in mid] + ([f"e{size}"] if size in touched else [])
                                      + ["hInt"]) + "]",
        "    first | (simp only [hRepr]; ring1) | (simp only [hRepr]; done) | ring1",
    ]
    return "\n".join(lines)


def expected_type(spec: ProblemSpec, derivative: IRNode) -> str:
    """Independently render the declared statement from the model and compiler IR."""
    layout = _layout(spec, derivative)
    return (
        f"{_UNIVERSALS} {layout.binders},\n"
        "  _root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (tangent P {layout.coords})\n"
        f"    (deriv P {layout.coords} hh (tangent P {layout.coords}))\n"
        f"    (candidate {layout.args}).toL2ZeroMean"
    )


def bindings(spec: ProblemSpec, candidate: IRNode, derivative: IRNode) -> tuple[str, ...]:
    """External equations pin candidate, derivative, coordinates and retained span."""
    layout = _layout(spec, derivative)
    c = layout.coords
    hterm = lean_lambda(derivative, coords=layout.mapping)
    raw = lean_lambda(candidate, coords=layout.mapping)
    return (
        f"{_UNIVERSALS} {layout.binders}, (candidate {layout.args}).raw = {raw}",
        f"{_UNIVERSALS} {layout.base} (hh : MemLp (hRepr P {c}) 2 P) "
        f"(T : Submodule ℝ ↥(L2ZeroMean P)), deriv P {c} hh T = "
        f"(_root_.innerSL ℝ (hh.toLp (hRepr P {c}))).comp "
        "((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        f"{_UNIVERSALS} {layout.base}, hRepr P {c} = {hterm}",
        f"{_UNIVERSALS} ({c} : Ω → ℝ), filtration {c} = ({layout.filtration})",
        f"retainedIndices = ({layout.retained} : Finset ℕ)",
        f"{_UNIVERSALS} {layout.base}, tangent P {c} = "
        "Submodule.span ℝ (AutoEIF.RetainedBlockProjection.retainedGenerators "
        f"(P := P) ({layout.filtration}) ({layout.retained} : Finset ℕ))",
    )


class RetainedChainProjection(Route):
    """Bound artifact builder for explicitly declared retained-chain geometry."""

    name = "retained_chain_projection_geometry"
    takes_compiled_derivative = True
    description = "Retained-chain geometric projection relative to a frozen compiler derivative."
    proof_latex = (
        r"For the coordinate filtration $F_j$, retain the declared free blocks $S$. "
        r"Lean proves the emitted candidate equals "
        r"$\sum_{j\in S}(E[h\mid F_{j+1}]-E[h\mid F_j])$. "
        r"The retained-block theorem proves membership and normal equations on "
        r"the whole geometric span. Its identification with model scores remains open."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return not self.why_not(spec, candidate)

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        reason = _model_reason(spec) or _ir_reason(spec, candidate, "candidate", conditional=True)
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
        return _ir_reason(spec, derivative, "compiled derivative", conditional=False)

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        reason = self.compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if reason:
            raise ValueError(reason)
        if derivative is None:
            raise ValueError("a compiled derivative is required")
        layout = _layout(spec, derivative)
        c, lin = layout.coords, layout.linearity
        imports = dict.fromkeys(line for name in _PROOFS
                                for line in proof_source(name).splitlines()
                                if line.startswith("import "))
        preludes = "\n\n".join(inline_prelude(name, "strip_imports_and_axiom_prints")
                                for name in _PROOFS)
        hterm = lean_lambda(derivative, coords=layout.mapping)
        raw = lean_lambda(candidate, coords=layout.mapping)
        projected = (
            f"AutoEIF.RetainedBlockProjection.retainedCandidate (filtration {c}) "
            f"hmono hle retainedIndices (hCandidate {layout.hargs})"
        )
        pointwise = f"""    have hp : ({raw}) = ({projected}).raw := by
      -- Fold the independently rendered derivative before simplifying arithmetic
      -- beneath opaque integrals/conditional expectations. This preserves one
      -- function atom on both sides regardless of the order of its summands.
      have hrepr : ({hterm}) = hRepr P {c} := rfl
      funext ω
      -- An empty retained projection has no derivative occurrence to fold.
      try simp only [hrepr]
      dsimp only [AutoEIF.RetainedBlockProjection.retainedCandidate,
        AutoEIF.RetainedBlockProjection.blockCandidate, hCandidate]
      simp [AutoEIF.RetainedBlockProjection.retainedCandidate,
        AutoEIF.RetainedBlockProjection.blockCandidate, filtration,
        retainedIndices, hCandidate, condExp_bot]
      all_goals
        ring1
    exact Filter.Eventually.of_forall (congrFun hp)"""
        form = _centred_linear_form(spec, derivative, layout)
        hk = _integrable_hyp(lin, form[0], layout) if form is not None else None
        if form is None or hk is None:
            ae_proof = ""
        else:
            ae_proof = _centred_linear_ae_proof(spec, layout, form, hk, hterm, projected)
        if ae_proof:
            candidate_ae_block = f"""/-- AutoEIF's candidate IS the retained projection of the derivative, ALMOST SURELY.
Pointwise when the candidate is written in the projection's own arrangement; otherwise
(`E[Y | F_j]` where the projection has `E[Y - E Y | F_j]`) through the almost-sure
linearity of conditional expectation: a constant plus an integrable function. -/
theorem candidate_raw_ae_eq {layout.binders} :
    ({raw}) =ᵐ[P] ({projected}).raw := by
  first
  | (
{pointwise}
    )
  | (
{ae_proof}
    )
"""
        else:
            candidate_ae_block = f"""/-- AutoEIF's candidate IS the retained projection of the derivative, pointwise. -/
theorem candidate_raw_ae_eq {layout.binders} :
    ({raw}) =ᵐ[P] ({projected}).raw := by
{pointwise}
"""

        linearity_step = f"\n    rw [{lin.rw_chain}]" if lin.n_lemmas else ""
        provenance = provenance_block(candidate, estimand=spec.estimand.describe(),
                                      model=spec.model.describe(), route=self.name,
                                      statlean_rev=STATLEAN_REV)
        source = "\n".join(imports) + f'''
{provenance}
{preludes}
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped InnerProductSpace ENNReal
namespace {_NAMESPACE}
variable {{Ω : Type*}} [m₀ : MeasurableSpace Ω]

noncomputable def hRepr {layout.base} : Ω → ℝ := {hterm}

def filtration ({c} : Ω → ℝ) : ℕ → MeasurableSpace Ω :=
  {layout.filtration}

def retainedIndices : Finset ℕ := {layout.retained}

noncomputable def tangent {layout.base} : Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ (AutoEIF.RetainedBlockProjection.retainedGenerators
    (P := P) (filtration {c}) retainedIndices)

{lin.source}
noncomputable def hCandidate {layout.base}
    (hh : MemLp (hRepr P {c}) 2 P){lin.hyp_binders} : CandidateIF P where
  raw := hRepr P {c}
  memLp2 := hh
  mean_zero := by
    simp only [hRepr]{linearity_step}
    ring

{candidate_ae_block}
noncomputable def candidate {layout.binders} : CandidateIF P where
  raw := {raw}
  memLp2 := ({projected}).memLp2.ae_eq (candidate_raw_ae_eq {layout.args}).symm
  mean_zero := (integral_congr_ae (candidate_raw_ae_eq {layout.args})).trans
    ({projected}).mean_zero

noncomputable def deriv {layout.base}
    (hh : MemLp (hRepr P {c}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) :
    ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {c}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- Geometric EIF relative to the declared retained-block tangent space. -/
theorem autoeif_certificate {layout.binders} :
    Pathwise.IsEfficientInfluenceFunction P (tangent P {c})
      (deriv P {c} hh (tangent P {c})) (candidate {layout.args}).toL2ZeroMean := by
  have heq : (candidate {layout.args}).toL2ZeroMean = ({projected}).toL2ZeroMean := by
    exact CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {layout.args})
  rw [heq]
  exact AutoEIF.RetainedBlockProjection.retained_projection_isEIF
    (filtration {c}) hmono hle {layout.size} htop (by simp [filtration])
    retainedIndices (by
      intro j hj
      simp only [Finset.mem_range]
      simp [retainedIndices] at hj <;> omega)
    (hCandidate {layout.hargs}) hMeas
    (deriv P {c} hh (tangent P {c})) (by intro g; rfl)

#print axioms autoeif_certificate
end {_NAMESPACE}
'''
        return GeneratedArtifact(
            route=self.name, source=source, theorem_name=f"{_NAMESPACE}.autoeif_certificate",
            module_name="AutoEIFRetainedProjection", assumptions=(
                "P is a probability measure; the separately bound compiled derivative is L² "
                "and strongly measurable. Its centering is proved, not assumed.",
                "The bound coordinate-generated filtration is monotone, lies below the ambient "
                "sigma algebra, and its final coordinate sigma algebra equals the ambient one.",
                "Assumed tangent geometry: the model's tangent space is the declared span of "
                "exactly the unrestricted chain-score blocks, omitting known factors. Lean "
                "proves membership and representation on this span; model-score attainability "
                "and its closure are not Lean-proved.",
            ) + lin.assumptions,
            candidate_sha=candidate_hash(candidate),
            candidate_binding=bindings(spec, candidate, derivative),
            expected_type=expected_type(spec, derivative),
            scope=ProofScope(candidate_representation="PROVED", candidate_membership="PROVED",
                             tangent_connection="DECLARED", functional_derivative_lean="NONE",
                             notes=("EIF relative to the declared retained-block tangent geometry. "
                                    "The compiler's Ψ → DΨ step is not proved in Lean here; model-score "
                                    "attainability is assumed rather than Lean-proved.",)),
        )
