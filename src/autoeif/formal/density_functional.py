"""Explicit density-functional adapter to the full-tangent proof.

Not registered in ALL_ROUTES: the caller must first choose path="dominated"
and supply the declared univariate nonparametric model. All conclusions are
conditional on the printed density and moment hypotheses.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import sympy as sp

from ..density_functional import DensityFunctional, validate_density_ir
from ..ir import IRNode, RawDensity, candidate_hash, from_sympy
from ..result import EIFResult
from ..spec import ModelSpec, ProblemSpec
from .config import DEFAULT_CONFIG, LeanConfig
from .integral_linearity import linearity_artifact
from .lean_codegen import CoordMap, lean_expr, lean_lambda
from .routes import GeneratedArtifact, RepresenterFullTangent, RepresenterRendering
from .runner import LeanResult, check_artifact
from .scope import ProofScope


def _rendering(bridge: DensityFunctional) -> RepresenterRendering:
    def density(coordinate: str, at: str, omega: str) -> str:
        if coordinate != bridge.coordinate:
            raise ValueError("density coordinate differs from the source declaration")
        return f"(f {at})"

    return RepresenterRendering(
        "f", CoordMap(obs={bridge.coordinate: "{o}"}, density=density), "ℝ")


def _expected_type(bridge: DensityFunctional, candidate: IRNode) -> str:
    """Rebuild the headline type from source/IR, independently of proof text."""
    context = _rendering(bridge)
    lin = linearity_artifact(bridge.representer, scan=(candidate,), coord="f",
                             coords=context.coords, space="ℝ")
    return (
        "∀ (P : Measure ℝ) [IsProbabilityMeasure P] (f : ℝ → ℝ)\n"
        "    (hf : Measurable f) (hnonneg : ∀ z, 0 ≤ f z)\n"
        "    (hdensity : P = volume.withDensity (fun z => ENNReal.ofReal (f z)))\n"
        "    (hsource : Integrable (sourceIntegrand f) volume)\n"
        f"    (hh : MemLp (hRepr P f) 2 P){lin.hyp_binders},\n"
        "  Pathwise.IsEfficientInfluenceFunction\n"
        "    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        "    (deriv P f hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
        f"    (candidate P f hh{lin.hyp_args}).toL2ZeroMean"
    )


class DensityFunctionalFullTangent(RepresenterFullTangent):
    """Reuse centering/L2/representation, with a bound true Lebesgue density."""

    name = "density_functional_full_tangent"
    description = "Explicit dominated density-functional EIF relative to compiled K on full L²₀(P)."
    proof_latex = (
        r"Assume that $P$ has the declared nonnegative Lebesgue density $f$, "
        r"the source integrand $G(f(z),z)$ is integrable, and the independently "
        r"compiled representer $K$ belongs to $L^2(P)$. The tangent space is "
        r"declared to be $L^2_0(P)$. The compiler's source-to-$K$ step is "
        r"not proved here: this certificate does not prove that $K$ differentiates "
        r"the original functional $\int G(f(z),z)\,dz$."
        "\n\n"
        r"Lean proves that the emitted candidate equals $K-E_P[K]$, is "
        r"square-integrable and has mean zero. For every $g\in L^2_0(P)$, "
        r"$\langle K-E_P[K],g\rangle=\langle K,g\rangle$, since "
        r"$E_P[g]=0$. The candidate thus represents the separately bound "
        r"compiled linear derivative and belongs to the declared full tangent "
        r"space. StatLean's full-tangent theorem establishes its efficiency "
        r"relative to that derivative, conditional on the stated hypotheses."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return False

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return "requires an explicit dominated source bridge; use generate_density or certify_dominated"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise ValueError(self.why_not(spec, candidate))

    def generate_density(self, bridge: DensityFunctional, model: ModelSpec, *,
                         candidate: IRNode | None = None) -> GeneratedArtifact:
        if (model.kind != "nonparametric" or not model.tangent_is_full
                or model.observation != (bridge.coordinate,) or model.discrete_coordinates):
            raise ValueError("density-functional certification requires the declared univariate "
                             "continuous nonparametric model")
        bridge.__post_init__()  # fail closed on manually assembled/mutated source records
        node = bridge.candidate if candidate is None else candidate
        validate_density_ir(node, bridge.coordinate, expectations=True)
        context = _rendering(bridge)
        artifact = self._generate_representer(
            None, node, bridge.representer, compiled=True, rendering=context,
            source_description=f"Integral({bridge.integrand.serialize()}, d{bridge.coordinate})",
            model_description=model.describe())
        lin = linearity_artifact(bridge.representer, scan=(node,), coord="f",
                                 coords=context.coords, space="ℝ")
        integrand = lean_lambda(bridge.integrand, binder="z", coords=context.coords)
        # Helper definitions carry the original source separately from hRepr.
        # No HasDerivAt or Ψ→DΨ theorem is emitted or asserted.
        extra = f'''
namespace AutoEIF.Generated

noncomputable def densityLaw (f : ℝ → ℝ) : Measure ℝ :=
  volume.withDensity (fun z => ENNReal.ofReal (f z))

noncomputable def sourceIntegrand (f : ℝ → ℝ) : ℝ → ℝ :=
  {integrand}

noncomputable def sourceFunctional (f : ℝ → ℝ) : ℝ :=
  ∫ z, sourceIntegrand f z ∂volume

/-- Conditional downstream EIF statement at the true density of P.
The full tangent space is declared. The compiled representer K is this
theorem's starting point; the step Ψ→K is the symbolic compiler's and is not
proved here. -/
theorem density_certificate
    (P : Measure ℝ) [IsProbabilityMeasure P] (f : ℝ → ℝ)
    (hf : Measurable f) (hnonneg : ∀ z, 0 ≤ f z)
    (hdensity : P = densityLaw f)
    (hsource : Integrable (sourceIntegrand f) volume)
    (hh : MemLp (hRepr P f) 2 P){lin.hyp_binders} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P f hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P f hh{lin.hyp_args}).toL2ZeroMean :=
  eif_clause P f hh{lin.hyp_args}

#print axioms density_certificate
end AutoEIF.Generated
'''
        source_bindings = (
            "∀ (f : ℝ → ℝ), densityLaw f = "
            "volume.withDensity (fun z => ENNReal.ofReal (f z))",
            f"∀ (f : ℝ → ℝ), sourceIntegrand f = {integrand}",
            "∀ (f : ℝ → ℝ), sourceFunctional f = "
            f"∫ z, {lean_expr(bridge.integrand, omega='z', coords=context.coords)} ∂volume",
        )
        return replace(
            artifact,
            source="import Mathlib.MeasureTheory.Measure.Lebesgue.Basic\n" + artifact.source + extra,
            theorem_name="AutoEIF.Generated.density_certificate",
            module_name="AutoEIFDensityCertificate",
            expected_type=_expected_type(bridge, node),
            candidate_binding=artifact.candidate_binding + source_bindings,
            assumptions=artifact.assumptions + (
                "The declared observation is real and P has measurable nonnegative "
                "Lebesgue density f: P = volume.withDensity(ofReal f).",
                "The original source integrand G(f(z),z) is Lebesgue-integrable "
                "(hsource); target finiteness is an explicit hypothesis, not a numerical conclusion.",
                "The source is the bound integral ∫ G(f(z), z) dz. K is compiled from "
                "that source by the symbolic compiler; no Lean Ψ→K proof is claimed.",
                "For G(p,z)=p², K=2f and the moment condition is 4∫f³ dz<∞; "
                "∫f² dz<∞ alone is insufficient. For G=p³ it requires 9∫f⁵ dz<∞.",
            ),
            scope=replace(artifact.scope, notes=(
                "The full L²₀(P) tangent space is declared by the univariate nonparametric "
                "model. The source, candidate, density law and independently compiled K "
                "are structurally bound. The certificate is conditional on its density, "
                "L² and integral-linearity hypotheses; these are not discharged numerically.",
            )))


@dataclass(frozen=True)
class DominatedFormalResult:
    """Measured evidence; generation alone never promotes a proof-scope row."""

    bridge: DensityFunctional
    candidate_node: IRNode
    artifact: GeneratedArtifact
    formal: LeanResult
    proof_scope: ProofScope

    def to_dict(self) -> dict:
        return {"density_functional": self.bridge.to_dict(),
                "checked_candidate": {"canonical_ir": self.candidate_node.serialize(),
                                      "sha256": candidate_hash(self.candidate_node)},
                "route": self.artifact.route,
                "assumptions": list(self.artifact.assumptions),
                "formal": self.formal.to_dict(), "proof_scope": self.proof_scope.to_dict()}


def certify_dominated(result: EIFResult, model: ModelSpec, *,
                      artifact_dir: Path | str = "artifacts",
                      lean_config: LeanConfig = DEFAULT_CONFIG,
                      candidate_override: IRNode | None = None) -> DominatedFormalResult:
    """Certify an actual explicit dominated derivation, conditionally on its premises.

    This is a separate, explicit public helper, not a ``pipeline.run`` route.
    No numerical PASS or end-to-end functional derivative claim is inferred.
    """
    bridge = result.density_functional
    if bridge is None:
        raise ValueError("no typed dominated source: " + (result.density_functional_reason
                                                        or "derive with path='dominated' first"))
    if sp.srepr(getattr(result.estimand, "expr", None)) != bridge.input_srepr:
        raise ValueError("the source estimand changed after dominated derivation")
    if tuple(sorted(result.density_bindings.values(), key=lambda b: b.name)) != bridge.density_bindings:
        raise ValueError("density declarations changed after source capture")
    stack: list[IRNode] = [bridge.source]
    names = {}
    while stack:
        node = stack.pop()
        if isinstance(node, RawDensity):
            names[node.binding.name] = bridge.coordinate
            names[node.source_binding.name] = bridge.coordinate
        stack.extend(node.children())
    names.update({binding.name: bridge.coordinate for binding in bridge.density_bindings})
    if (from_sympy(result.raw, density_names=names) != bridge.candidate
            or result.compiled_derivative is None
            or from_sympy(result.compiled_derivative, density_names=names) != bridge.representer):
        raise ValueError("candidate or compiled derivative changed after source capture")
    route = DensityFunctionalFullTangent()
    artifact = route.generate_density(bridge, model, candidate=candidate_override)
    formal = check_artifact(
        artifact.source, artifact.theorem_name,
        Path(artifact_dir) / f"{artifact.module_name}_{artifact.candidate_sha[:12]}.lean",
        config=lean_config, expected_type=artifact.expected_type,
        candidate_binding=artifact.candidate_binding,
        required_modules=route.required_statlean_modules,
        prelude_pins=artifact.prelude_pins)
    scope = artifact.scope.resolved(
        kernel_status=formal.status, type_checked=formal.type_checked,
        axioms=formal.axioms, numeric_check="UNSUPPORTED",
        candidate_bound=formal.candidate_bound, derivative_bound=formal.derivative_bound)
    # hRepr is rendered from bridge.representer, which was checked above to be
    # the compiled derivative's IR: the binding is recorded explicitly, never
    # left to a default.
    from dataclasses import replace as _replace

    scope = _replace(scope, retained_derivative_binding="BOUND")
    candidate = bridge.candidate if candidate_override is None else candidate_override
    return DominatedFormalResult(bridge, candidate, artifact, formal, scope)
