"""Formal proof-route selection.

A route is chosen by **mathematical applicability** — what the model's tangent
space is, and what shape the candidate has — not by trying theorem names until
one compiles. Each route knows the obligations it can discharge and declines
otherwise, so an unsupported problem yields
``FORMAL_VERIFICATION_UNSUPPORTED`` rather than a guess.

The reference semantics every route must end at is StatLean's own:

    φ ∈ L²₀(P),   ⟪φ, g⟫ = dψ(g) for all g ∈ T,   φ ∈ T

discharged through `IsEfficientInfluenceFunction`. Routes differ in *how* they
reach that, never in what it means.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from ..ir import (
    Add,
    Const,
    Density,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Step,
    candidate_hash,
)
from ..project_symbolic import project_symbolic
from ..spec import ProblemSpec
from . import request_declarations as _request_declarations
from .bounded_path_contract import bounded_path_clause, bridged_statement
from .config import STATLEAN_REV
from .functional_codegen import (
    GENERALISE_ABOVE,
    _expanded_representer,
    _ir_poly,
    denominator_plan,
    functional_block_for,
    generalise_atoms,
    headline_conjunct,
    identity_weight,
    inverted_bases,
    proof_source,
    proof_sources_available,
    psideriv_prelude,
)
from .integral_linearity import (
    atoms_as_variables,
    distinct_kernels,
    expectation_bodies,
    linearity_artifact,
)
from .lean_codegen import DEFAULT_COORDS, CoordMap, _rat, lean_expr, lean_lambda, provenance_block
from .lean_names import (
    lean_derived,
    lean_function_name,
    lean_name,
    lean_names,
    naming_scope,
    spelling_note,
)
from .prelude_pin import PreludePin, inline_prelude, pin_source, recording
from .scope import ProofScope
from .selected_target_codegen import SelectedBindings, selected_source_supported
from .span_codegen import span_bindings, span_certificate


@dataclass(frozen=True)
class GeneratedArtifact:
    """A Lean source file plus the metadata a report needs to describe it."""

    route: str
    source: str
    theorem_name: str
    module_name: str
    assumptions: tuple
    candidate_sha: str
    #: The candidate's Lean term, rendered from the canonical IR, and the
    #: expression that should equal it inside the certificate.
    #:
    #: WHY THIS IS NOT THE HASH. The candidate SHA-256 and the canonical IR
    #: appear in the certificate only as a COMMENT, and the bundle verifier
    #: greps for that text. What that does and does not buy: the expected statement refers to the certificate's own `candidate`
    #: definition BY NAME, so nothing ties that definition to the formula the
    #: report displays except the generator itself. Under "the tool may
    #: propose but may not certify itself", a comment is not a binding.
    #:
    #: Supplying `(applied, term)` makes the audit elaborate
    #: `<applied>.raw = <term> := rfl` outside the artifact, in the replayed
    #: environment. A `candidate` defined as anything else fails to elaborate.
    candidate_binding: tuple = ()
    #: What this certificate actually establishes, link by link. Required:
    #: a route that does not declare its scope gets the weakest possible
    #: reading (see `ProofScope`'s defaults), never the strongest, and the
    #: reporting gate refuses to print a verdict without one.
    scope: ProofScope = field(default_factory=ProofScope)
    #: The full ∀-type the route declares its headline theorem will have. The
    #: runner appends a kernel-checked typed witness
    #: `theorem …_binds_declared_statement : <this> := @<theorem>`, which
    #: elaborates only if the theorem really has that type. Compilation and a
    #: clean axiom print say something was proved; only the type says WHICH
    #: proposition (a `True := by trivial` source compiles and prints no axioms).
    #:
    #: It must be rendered FROM THE SPECIFICATION, through a function that does
    #: not share text with the proof template. Splicing the template's own
    #: statement string here would make the witness true by construction and
    #: establish nothing beyond name resolution.
    #:
    #: Empty means this route does not bind its statement; the result is then
    #: reported with `type_checked=False` rather than carrying
    #: a weaker witness that looks like a binding.
    expected_type: str = ""
    #: The repository preludes this certificate inlines, pinned OUTSIDE it (see
    #: `prelude_pin`): path, transform, file and block SHA-256, byte offset and
    #: the imports/opens before it. Filled in by `Route`'s generation wrapper for
    #: every route, from what generation actually read and pasted, so a route
    #: cannot forget it; the runner refuses a certificate whose inlined copy is
    #: not the repository's.
    prelude_pins: Tuple[PreludePin, ...] = ()
    #: Additional generated source definitions admitted by the external replay.
    statement_names: Tuple[str, ...] = ()


def _pinning(method):
    """Wrap a route's ``generate`` / ``generate_with_derivative`` so every
    artifact it returns carries the pins of the preludes it inlined."""
    import functools

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with naming_scope(self.name, *args) as renamed, recording() as rec:
            art = method(self, *args, **kwargs)
        if isinstance(art, GeneratedArtifact):
            if renamed:
                art = replace(art, source=spelling_note(art.source, renamed))
            art = replace(art, prelude_pins=pin_source(art.source, rec))
        return art

    wrapper._pins_preludes = True  # type: ignore[attr-defined]
    return wrapper


class Route:
    """Base class for formal proof routes."""

    name: str = "abstract"
    description: str = ""

    #: How the derivative the headline is stated relative to is bound. ``"compiled"``:
    #: a representer (or derivative) the computer algebra compiled, rendered from the IR
    #: and pinned by an outside ``rfl`` equation. ``"estimand_template"``: the route has
    #: no CAS representer; the derivative is a coordinate its template specifies on the
    #: model's generators, and the generators are the estimand's own declarations,
    #: rendered from the IR and pinned the same way.
    derivative_binding: str = "compiled"

    #: The proof, in ordinary mathematics, as LaTeX prose.
    #:
    #: This is what `autoeif.theorem_pdf` typesets under "Proof" — the argument
    #: a statistician would write, not the Lean text. It lives HERE, on the
    #: route, because it describes what this route's certificate proves; a copy
    #: kept elsewhere drifts from the route it claims to describe.
    #:
    #: `tests/test_theorem_pdf.py` asserts every registered route sets it, so
    #: a new route cannot be added without answering the question.
    proof_latex: str = ""

    #: The StatLean modules this route's certificate is STATED AGAINST, which is
    #: not the same list as the modules it literally imports.
    #:
    #: `formal/runner.py` resolves these against the active olean search path
    #: before compiling anything, and a miss returns UNAVAILABLE naming the
    #: module rather than PROOF_FAILED. The distinction matters because an
    #: imported module can resolve to a prebuilt revision that lacks the
    #: identifiers the theorem statement is built from (for
    #: `mar_mean_library_adapter` the import is `…MARMean.EIF`, while the
    #: statement's identifiers live in `…MARMean.Tangent`). So a route declares
    #: what its STATEMENT needs to exist, transitive dependencies included.
    #:
    #: The default is the one module `_HEADER` imports. Every route built from
    #: AutoEIF's own schemas needs exactly that and nothing more.
    required_statlean_modules: tuple = ("StatLean.AsymptoticStatistics.Core.EIF",)

    def __init_subclass__(cls, **kwargs):
        # EVERY route, including any added later, gets its preludes pinned: the
        # registry is this hook, not a list to update.
        super().__init_subclass__(**kwargs)
        for meth in ("generate", "generate_with_derivative"):
            fn = cls.__dict__.get(meth)
            if fn is not None and not getattr(fn, "_pins_preludes", False):
                setattr(cls, meth, _pinning(fn))

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        raise NotImplementedError

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return "route not applicable"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise NotImplementedError


_IMPORTS = "import StatLean.AsymptoticStatistics.Core.EIF\n"

#: `HasDerivAt` is not reachable from the StatLean EIF module, so a certificate
#: that differentiates Ψ must import it explicitly — the same imports
#: `lean/proofs/PsiDeriv.lean` carries.
_DERIV_IMPORTS = (
    "import Mathlib.Analysis.Calculus.Deriv.Mul\n"
    "import Mathlib.Analysis.Calculus.Deriv.Add\n"
)

_OPENS = """
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
"""

_NAMESPACE = """
namespace AutoEIF.Generated

variable {Ω : Type*} [MeasurableSpace Ω]
"""

_HEADER = _IMPORTS + _OPENS + _NAMESPACE


def _header_with(prelude: str, extra_imports: Sequence[str] = ()) -> str:
    """Header for a certificate that inlines the affine-path lemmas.

    The prelude declares `namespace AutoEIF.PsiDeriv`, so it must sit at TOP
    LEVEL: emitted inside `AutoEIF.Generated` it would become
    `AutoEIF.Generated.AutoEIF.PsiDeriv`, and every reference to it in the
    functional block would resolve to a different name than intended.

    ``extra_imports`` carries whatever Mathlib modules the functional block's
    own proofs need — `HasDerivAt.div` for the ratio families, `condExp` for
    the iterated mean. They are spliced with the other imports, BEFORE any
    `open`, because `import` must precede every other command in a Lean file
    and so cannot be appended once the header has been assembled.
    """
    if not prelude:
        return _HEADER
    extra = "".join(f"import {m}\n" for m in extra_imports)
    return _IMPORTS + _DERIV_IMPORTS + extra + _OPENS + "\n" + prelude + _NAMESPACE


#: The binder prefix every generated certificate shares. Written once here,
#: independently of any proof template, because the typed witness must be
#: rendered from the SPECIFICATION: a type spliced from the same f-string that
#: renders the theorem would be true by construction and would establish nothing
#: beyond name resolution.
_TYPE_PREFIX = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
                "[IsProbabilityMeasure P]")


#: Emit the STRONGER headline, whose type also carries the declared Ψ's
#: derivative, in addition to the influence-function statement.
#:
#: OFF BY DEFAULT. The default headline is "the candidate represents
#: dψ = ⟪hRepr,·⟫ on T, and lies in T": this route proves it and its
#: `expected_type` binds it. For the core certificate the symbolic compiler
#: computes Ψ → `hRepr` and Lean verification begins at the compiled
#: derivative; the end-to-end certificate proves that step where it is
#: obtained. See `docs/trust-model.md`.
#:
#: The stronger form compiles and is exercised by
#: `tests/test_functional_codegen.py`. The default headline does not reference
#: the functional block, so deleting the block leaves the certificate
#: compiling; the stronger headline references it, so deleting the block makes
#: the theorem fail to elaborate. Turning it on drops `expected_type` (the stronger
#: type is not rendered independently of the template), so such a certificate
#: reports `type_checked=False`.
STRONG_BRIDGE_HEADLINE = False

#: The proof-scope value of a certificate whose headline ends in the
#: bounded-score path-class clause (`bounded_path_contract`).
_BOUNDED_PATH_SCOPE = "PROVED_BOUNDED_SCORE_PATH_CLASS"

#: Newline, named so the headline can be assembled without embedding literal
#: line breaks inside nested f-strings.
NL = chr(10)

PLAIN_DOC = """/-- **AutoEIF certificate.** The candidate above is the efficient influence
function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent space.

SCOPE. AutoEIF's symbolic compiler maps the declared Ψ to the representer
`hRepr`; that step is a symbolic calculation, checked by numerical falsification
and recorded by the canonical-IR provenance hash, and this theorem does not
prove it. The compiled derivative is this certificate's starting point: what
the kernel checks here is that the candidate represents that derivative on the
declared tangent space, and — where the tangent space is a proper subspace —
that it lies in it. Where the target-derivative certificate is obtained, it
proves in Lean that the compiled derivative is the derivative of Ψ along the
bounded affine score paths. See `docs/trust-model.md`. -/"""

BOUNDED_PATH_DOC = """/-- **AutoEIF certificate, end to end relative to the bounded-score
affine paths.** Three clauses.

1. The candidate is the efficient influence function of `dψ = ⟪hRepr, ·⟫` on the
   full nonparametric tangent space.
2. Along every affine path `dP_t = (1 + t·g) dP` whose score `g` is measurable,
   bounded and mean-zero, the path is a probability measure dominated by `P` on
   a neighbourhood of zero and the derivative of Ψ — defined in Lean from the
   specification, above — is exactly `dψ g`, `g` the tangent vector `s`
   represents.
3. In StatLean's own vocabulary: Ψ is pathwise differentiable at `P` RELATIVE TO
   THE BOUNDED-SCORE AFFINE PATHS `dP_t = (1 + t·g) dP`
   (`NondominatedPathwiseDifferentiableAt` on
   `AutoEIF.BoundedScorePath.boundedScoreCone P`: van der Vaart §25.3 with the
   submodels of his Example 25.16); the closed span of that class's scores is
   all of `L²₀(P)`; and the candidate is the efficient influence function of
   every — hence the — pathwise derivative of Ψ relative to that class, which is
   `dψ`. Its only premises are score-free regularity conditions on `P`.

Clause 3 names its path class. Not covered: other paths with the same score
(exponential tilts, say), unbounded-score paths, general QMD paths, restricted
models. Nothing is said about an efficiency bound. -/"""

STRONG_DOC = """/-- **AutoEIF certificate (strong form).** Two clauses, and the second is what
makes the first a statement about the DECLARED estimand.

1. the candidate is the efficient influence function of `dψ = ⟪hRepr, ·⟫` on the
   full nonparametric tangent space;
2. along every bounded affine path whose score `s` represents a tangent vector
   `g`, the derivative of Ψ — defined in Lean from the specification, above — is
   exactly `dψ g`.

Clause 2 mentions `psiFun`, so deleting the functional block makes this THEOREM
fail to elaborate. It is not emitted by default: see
`routes.STRONG_BRIDGE_HEADLINE`. -/"""



def _representer_coordinates(candidate: IRNode, representer: IRNode) -> str:
    """One binder layout for the proof, its type, and all external equations."""
    names = sorted({n.name for n in _obs_names(candidate) | _obs_names(representer)})
    return lean_names(names) if names else "Y"


@dataclass(frozen=True)
class RepresenterRendering:
    """Route-local spelling; the route must bind any nondefault interpretation.

    This only reuses the centering theorem at a concrete observation space. It
    does not turn a density into a nuisance or authorize a density assumption.
    """

    coord: str
    coords: CoordMap = DEFAULT_COORDS
    space: str = "Ω"

    @property
    def type_prefix(self) -> str:
        if self.space == "Ω":
            return _TYPE_PREFIX
        return f"∀ (P : Measure {self.space}) [IsProbabilityMeasure P]"


def _repr_rendering(candidate: IRNode, representer: IRNode,
                    rendering: Optional[RepresenterRendering]) -> RepresenterRendering:
    return rendering or RepresenterRendering(_representer_coordinates(candidate, representer))


def _representer_linearity_input(spec: Optional[ProblemSpec],
                                 representer: IRNode) -> IRNode:
    """Expose an inverse moment coefficient before integrating a quotient.

    The actual representer remains unchanged. The generated certificate proves
    pointwise equality to this expansion before using integral linearity.
    """
    if (spec is not None and spec.estimand.kind == "expression"
            and _target_derivative_denominators(spec)):
        return _expanded_representer(representer)
    return representer


def representer_expected_type(spec: Optional[ProblemSpec], candidate: IRNode, *,
                              representer: Optional[IRNode] = None,
                              rendering: Optional[RepresenterRendering] = None) -> str:
    """`RepresenterFullTangent`'s headline ∀-type, rebuilt from the problem.

    Every piece is re-derived here: the coordinates from the ESTIMAND's
    representer and the candidate, the integral-linearity hypotheses from
    `linearity_artifact` (the candidate's linearity requirement list, which is
    data — not text copied out of the proof), and the ratio family's denominator
    condition from `denominator_for`. Nothing is spliced from the f-string that
    renders the theorem: a type taken from there would be true by construction
    and would establish nothing beyond name resolution.

    Returns ``""`` when the route cannot bind its statement — currently only
    when no representer is encoded, in which case the route does not apply at
    all.
    """
    repr_ir = representer if representer is not None else representer_for(spec) if spec else None
    if repr_ir is None:
        return ""
    context = _repr_rendering(candidate, repr_ir, rendering)
    coord = context.coord
    lin = linearity_artifact(_representer_linearity_input(spec, repr_ir),
                             scan=(candidate,), coord=coord,
                             coords=context.coords, space=context.space)
    binders = lin.hyp_binders
    args = lin.hyp_args
    den = denominator_for(spec) if spec else None
    if den is not None:
        binders += f"\n    (hden : {lean_expr(den)} ≠ 0)"
        args += " hden"
    return (
        f"{context.type_prefix} ({coord} : {context.space} → ℝ)\n"
        f"    (hh : MemLp (hRepr P {coord}) 2 P){binders},\n"
        f"  Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        f"    (deriv P {coord} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
        f"    (candidate P {coord} hh{args}).toL2ZeroMean"
    )


def representer_hrepr_binding(spec: Optional[ProblemSpec], *,
                              representer: Optional[IRNode] = None,
                              candidate: Optional[IRNode] = None,
                              rendering: Optional[RepresenterRendering] = None) -> str:
    """The ∀-type asserting the certificate's `hRepr` IS the declared representer.

    Why this and not `deriv` itself: the route defines

        deriv P Y hh T := (innerSL ℝ (hh.toLp (hRepr P Y))).comp …

    so the derivative is a fixed formula over `hRepr`. Pinning `hRepr` to the
    representer rendered from the spec pins the derivative the headline is
    stated relative to. Without it, a certificate could keep an externally bound
    candidate, define a different `hRepr`, and prove the headline against that
    -- the expected statement names the artifact's own `deriv`, so it would not
    notice.
    """
    repr_ir = representer if representer is not None else representer_for(spec) if spec else None
    if repr_ir is None:
        return ""
    context = _repr_rendering(candidate if candidate is not None else repr_ir, repr_ir, rendering)
    coord = context.coord
    return (
        f"{context.type_prefix} ({coord} : {context.space} → ℝ),\n"
        f"  hRepr P {coord} = {lean_lambda(repr_ir, coords=context.coords)}"
    )


def representer_deriv_binding(spec: Optional[ProblemSpec], candidate: IRNode,
                              scale: str = "", *,
                              representer: Optional[IRNode] = None,
                              rendering: Optional[RepresenterRendering] = None) -> str:
    """The ∀-type asserting the certificate's `deriv` IS ⟪hRepr, ·⟫ on T.

    :func:`representer_hrepr_binding` pins `hRepr`, but the headline is stated
    relative to the artifact's own `deriv`, whose definition nothing outside
    the artifact checked. A generator defect that defined `deriv` from the
    candidate instead of from `hRepr` would have passed both earlier equations
    while making the headline circular. This equation closes that: `deriv` is
    elaborated against the Riesz map of the bound representer, with Mathlib's
    `innerSL` named from the root so a local redefinition cannot stand in.

    ``scale`` exists only for the refusal test: a non-empty Lean scalar makes
    the equation false, and the audit must refuse it.
    """
    repr_ir = representer if representer is not None else representer_for(spec) if spec else None
    if repr_ir is None:
        return ""
    context = _repr_rendering(candidate, repr_ir, rendering)
    coord = context.coord
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr P {coord}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (
        f"{context.type_prefix} ({coord} : {context.space} → ℝ)\n"
        f"    (hh : MemLp (hRepr P {coord}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        f"  deriv P {coord} hh T = {rhs}"
    )


def constant_candidate_binding(candidate: IRNode) -> str:
    """The constant route's candidate, bound by structure.

    The constant family's `candidate` takes only `P`, so the binder prefix is
    just `_TYPE_PREFIX`. Same purpose as
    :func:`representer_candidate_binding`: the expected statement names
    `candidate`, and only this pins what `candidate` IS.
    """
    return (
        f"{_TYPE_PREFIX},\n"
        f"  (candidate P).raw = {lean_lambda(candidate)}"
    )


def constant_derivative_binding(spec: ProblemSpec) -> str:
    """The constant route's derivative, bound by structure AND by functional.

    The headline is stated relative to
    `(derivative_is_zero P ⊤).derivative`, which is the artifact's own
    definition. Two things have to be pinned for that phrase to mean anything:

    * **which functional** was differentiated. `derivative_is_zero` has type
      `PathwiseDifferentiableAt P T (fun _ => c)`, and the expected type names
      only its `.derivative` projection -- so an artifact that differentiated
      some other functional would satisfy the expected type unnoticed. The
      ascription below forces elaboration to check the definition against the
      functional rendered from the DECLARED estimand value; a mismatch is a type
      error in the external environment, and the binding is refused.
    * **what the derivative is**. `= 0` closes it by `rfl`, which holds only
      because the structure literally carries `derivative := 0`.

    Unlike :func:`representer_hrepr_binding`, this route does not take the
    derivative from the CAS at all: `derivative_spec` proves it in Lean from the
    functional. The binding is what ties that Lean-side proof to the estimand
    AutoEIF was actually given.
    """
    c = spec.estimand.params["value"]
    c_lean = (
        f"({c.numerator} : ℝ)"
        if c.denominator == 1
        else f"(({c.numerator} : ℝ) / ({c.denominator} : ℝ))"
    )
    return (
        f"{_TYPE_PREFIX} (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        f"  (derivative_is_zero P T :\n"
        f"      Pathwise.PathwiseDifferentiableAt P T (fun _ => {c_lean})"
        f").derivative = 0"
    )


def representer_candidate_binding(spec: Optional[ProblemSpec], candidate: IRNode, *,
                                  representer: Optional[IRNode] = None,
                                  rendering: Optional[RepresenterRendering] = None) -> str:
    """The ∀-type asserting the certificate's `candidate` IS the IR term.

    Built from the same pieces as :func:`representer_expected_type`, and for the
    same reason: a statement spliced out of the rendered proof would be true by
    construction. The audit elaborates this OUTSIDE the artifact and proves it
    by `rfl`, so a certificate whose `candidate` is not the formula the report
    displays cannot pass.

    Binders matter. The equation mentions `P`, the coordinate and the
    integrability hypothesis, so stating it bare leaves `[IsProbabilityMeasure
    P]` unsynthesisable -- measured as `failed to synthesize instance`.
    """
    repr_ir = representer if representer is not None else representer_for(spec) if spec else None
    if repr_ir is None:
        return ""
    context = _repr_rendering(candidate, repr_ir, rendering)
    coord = context.coord
    lin = linearity_artifact(_representer_linearity_input(spec, repr_ir),
                             scan=(candidate,), coord=coord,
                             coords=context.coords, space=context.space)
    binders = lin.hyp_binders
    args = lin.hyp_args
    den = denominator_for(spec) if spec else None
    if den is not None:
        binders += f"\n    (hden : {lean_expr(den)} ≠ 0)"
        args += " hden"
    return (
        f"{context.type_prefix} ({coord} : {context.space} → ℝ)\n"
        f"    (hh : MemLp (hRepr P {coord}) 2 P){binders},\n"
        f"  (candidate P {coord} hh{args}).raw = {lean_lambda(candidate, coords=context.coords)}"
    )


def _representer_candidate_term(spec: ProblemSpec, candidate: IRNode,
                                representer: IRNode,
                                rendering: "RepresenterRendering") -> str:
    """The candidate's ``L²₀(P)`` element, as `representer_expected_type` names it."""
    lin = linearity_artifact(_representer_linearity_input(spec, representer),
                             scan=(candidate,), coord=rendering.coord,
                             coords=rendering.coords, space=rendering.space)
    args = lin.hyp_args + (" hden" if denominator_for(spec) is not None else "")
    return f"(candidate P {rendering.coord} hh{args}).toL2ZeroMean"


def bounded_score_bridge_applies(spec: ProblemSpec) -> bool:
    """Whether the opt-in headline for ``spec`` ends in the bounded-score clause.

    Mirrors `ExpressionTargetDerivativeFullTangent.generate_with_derivative`'s
    dispatch, in its order: the trajectory, fixed-reference selected,
    selected/MAR and generic moment-expression families carry the clause; the
    fixed-law and current-law conditional-square families do not and keep the
    named-path statement.
    """
    from .conditional_target_codegen import contains_conditional, uses_fixed_law
    from .selected_reference_codegen import uses_selected_reference
    from .trajectory_source_codegen import is_trajectory_family

    if is_trajectory_family(spec) or uses_selected_reference(spec):
        return True
    if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
        return True
    return not (uses_fixed_law(spec) or contains_conditional(spec))


@dataclass(frozen=True)
class TargetDerivativeContract:
    """External inputs to the existing runner; contains no proposed proof."""

    expected_type: str
    bindings: Tuple[str, ...]
    statement_names: Tuple[str, ...]


def _target_derivative_source_term(spec: ProblemSpec, measure: str,
                                   source_node=None) -> str:
    """Read the original TargetProgram, independently of the proposer.

    In particular this does not read ``ExpressionSource``, ``FunctionalBlock``,
    their statement strings, a candidate, or a compiled derivative. Moment
    kernels use the canonical arithmetic IR renderer only to give the binding
    equation the same definitional normal form (including sorted products).
    """
    # Independently read named source fields. In particular variance/covariance
    # are the original centered integrals, not the proposer's normalized helper.
    kind, params = spec.estimand.kind, spec.estimand.params
    if kind == "iterated_mean":
        outcome = params["of"]
        (given,) = params["given"]
        sigma = f"(MeasurableSpace.comap {given} (inferInstance : MeasurableSpace ℝ))"
        return (f"(∫ ω, ((({measure})[fun ω' => ({outcome} ω') | {sigma}]) ω) "
                f"∂({measure}))")
    if kind == "cdf":
        fixed_kernel: IRNode = Step(Add((Const(params["at"]),
                                 Mul((Const(Fraction(-1)), Obs(params["of"]))))))
        return f"(∫ ω, {lean_expr(fixed_kernel)} ∂({measure}))"
    if kind == "ratio_of_means":
        numerator = f"(∫ ω, {lean_expr(Obs(params['numerator']))} ∂({measure}))"
        denominator = f"(∫ ω, {lean_expr(Obs(params['denominator']))} ∂({measure}))"
        return f"({numerator} / {denominator})"
    if kind in ("mean", "moment", "variance", "covariance"):
        name = params["of"]
        if kind in ("mean", "moment"):
            fixed_kernel = Obs(name) if kind == "mean" else Pow(Obs(name), params["power"])
            return f"(∫ ω, {lean_expr(fixed_kernel)} ∂({measure}))"
        left = f"({name} ω - (∫ ω', {name} ω' ∂({measure})))"
        if kind == "variance":
            body = f"{left} ^ 2"
        else:
            other = params["other"]
            body = f"{left} * ({other} ω - (∫ ω', {other} ω' ∂({measure})))"
        return f"(∫ ω, {body} ∂({measure}))"
    program = params["program"]
    definitions = dict(program.definitions)

    def kernel(node):
        if node.op == "const":
            return Const(node.value)
        if node.op == "coord":
            return Obs(node.name)
        if node.op == "pow" and node.power >= 0:
            return Pow(kernel(node.args[0]), node.power)
        if node.op == "add":
            return Add(tuple(kernel(child) for child in node.args))
        if node.op == "mul":
            return Mul(tuple(kernel(child) for child in node.args))
        if node.op == "sub":
            return Add((kernel(node.args[0]),
                        Mul((Const(Fraction(-1)), kernel(node.args[1])))))
        raise ValueError(f"unsupported target moment kernel {node.op!r}")

    def scalar(node):
        if node.op == "const":
            return _rat(node.value)
        if node.op == "ref":
            return scalar(definitions[node.name])
        if node.op == "expectation":
            if node.law != "P" or set(node.over) != set(spec.model.observation):
                raise ValueError("target moments must be full-observation current-P moments")
            return f"(∫ ω, {lean_expr(kernel(node.args[0]))} ∂({measure}))"
        if node.op == "pow" and node.power >= 0:
            return f"({scalar(node.args[0])} ^ {node.power})"
        if node.op in {"add", "sub", "mul", "div"}:
            op = {"add": " + ", "sub": " - ", "mul": " * ",
                  "div": " / "}[node.op]
            return "(" + op.join(scalar(child) for child in node.args) + ")"
        raise ValueError(f"unsupported target scalar operator {node.op!r}")

    return scalar(program.body if source_node is None else source_node)


def _target_derivative_denominators(spec: ProblemSpec) -> tuple:
    """Name each source quotient in the same postorder as the proof visitor.

    These are source-domain obligations. They are read from the frozen typed
    program, never inferred from a candidate or compiler derivative.
    """
    program = spec.estimand.params["program"]
    definitions = dict(program.definitions)
    denominators = []

    def visit(node):
        if node.op == "ref":
            visit(definitions[node.name])
            return
        for child in node.args:
            visit(child)
        if node.op == "div":
            denominators.append(node.args[1])

    visit(program.body)
    return tuple(denominators)


def target_derivative_contract(spec: ProblemSpec, candidate: IRNode,
                               derivative: IRNode, *,
                               selected_bindings: Optional[SelectedBindings] = None,
                               ) -> TargetDerivativeContract:
    """Independently render the entire opt-in proposition and four bindings.

    The path curve contains the INPUT expression expanded at the moving
    measure, not an unbound ``psiFun``. Typed regularity kernels are shared
    obligation data, never proposition/proof strings from the proposer.
    The pipeline recomputes this contract from its frozen inputs before replay.
    Names are spelled as the target-derivative certificate spells them.
    """
    with naming_scope(ExpressionTargetDerivativeFullTangent.name, candidate, derivative):
        return _target_derivative_contract(spec, candidate, derivative,
                                           selected_bindings=selected_bindings)


def _target_derivative_contract(spec: ProblemSpec, candidate: IRNode,
                                derivative: IRNode, *,
                                selected_bindings: Optional[SelectedBindings] = None,
                                ) -> TargetDerivativeContract:
    """The body of :func:`target_derivative_contract`."""
    from .conditional_target_codegen import (
        conditional_contract,
        contains_conditional,
        fixed_q_conditional_contract,
        uses_fixed_law,
    )
    from .functional_codegen import expression_regularity_kernels
    from .selected_reference_codegen import (
        selected_reference_contract,
        uses_selected_reference,
    )

    # Checked BEFORE the selected-source branch: a finite fixed-reference
    # target has no SelectedBindings, so falling through would refuse it for a
    # missing declaration rather than render its own source.
    if uses_selected_reference(spec):
        return selected_reference_contract(spec, candidate, derivative)
    if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
        from .selected_target_codegen import (
            SelectedSourceUnsupported,
            selected_target_derivative_contract,
        )

        if selected_bindings is None:
            raise SelectedSourceUnsupported(
                "the selected-source contract requires the frozen actual declarations")
        return selected_target_derivative_contract(
            spec, candidate, derivative, selected_bindings)
    if uses_fixed_law(spec):
        return fixed_q_conditional_contract(spec, candidate, derivative)
    if contains_conditional(spec):
        return conditional_contract(spec, candidate, derivative)
    # Ordered after every other branch: it only captures specs none of them
    # handles. The predicate is narrow -- the typed trajectory estimand at a
    # horizon the Lean actually has a differentiation theorem for -- and reads no
    # benchmark identifier. Only the opt-in `prove_target_derivative` path builds
    # this contract at all.
    from .trajectory_source_codegen import (
        trajectory_source_contract,
        uses_trajectory_source,
    )

    if uses_trajectory_source(spec):
        return trajectory_source_contract(spec, candidate, derivative)

    coord = lean_names(sorted(spec.model.observation))
    rendering = RepresenterRendering(coord)
    regularity = "".join(
        f"\n    (dK{i} : Integrable (fun ω => {lean_expr(k)}) P)"
        f"\n    (dKs{i} : Integrable (fun ω => {lean_expr(k)} * s ω) P)"
        for i, k in enumerate(expression_regularity_kernels(spec, derivative)))
    if spec.estimand.kind == "iterated_mean":
        (given,) = spec.estimand.params["given"]
        regularity += f"\n    (hsource_given : Measurable {given})"
    source_denominators = (_target_derivative_denominators(spec)
                           if spec.estimand.kind == "expression" else ())
    domain = "".join(
        f"\n    (hcden{i} : psiDen{i} P {coord} ≠ 0)"
        for i, _ in enumerate(source_denominators))
    curve = _target_derivative_source_term(spec, "AutoEIF.PsiDeriv.affinePath P s t")
    two_clause = representer_expected_type(
        spec, candidate, representer=derivative, rendering=rendering) + (
        " ∧\n  ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)\n"
        "    (hzero : ∫ ω, s ω ∂P = 0)"
        + regularity + domain + ",\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {curve})\n"
        f"      (deriv P {coord} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0"
    )
    # The final clause: the INPUT functional, as a function of the measure, is
    # pathwise differentiable relative to the bounded-score path class and the
    # candidate is the efficient influence function of that derivative. The
    # score-free regularity the affine-path clause carries per score is a
    # premise of this clause; the per-score products with `s` are not, because
    # they follow for every bounded measurable score.
    score_free = tuple(
        (f"dK{i}", f"Integrable (fun ω => {lean_expr(k)}) P")
        for i, k in enumerate(expression_regularity_kernels(spec, derivative)))
    if spec.estimand.kind == "iterated_mean":
        score_free += (("hsource_given", f"Measurable {given}"),)
    score_free += tuple(
        (f"hcden{i}", f"psiDen{i} P {coord} ≠ 0")
        for i, _ in enumerate(source_denominators))
    expected = bridged_statement(two_clause, bounded_path_clause(
        f"fun Q : Measure Ω => {_target_derivative_source_term(spec, 'Q')}",
        f"(deriv P {coord} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))",
        _representer_candidate_term(spec, candidate, derivative, rendering),
        score_free))
    source_binding = (
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {_target_derivative_source_term(spec, 'Q')}"
    )
    denominator_bindings = tuple(
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) "
        f"({coord} : Ω → ℝ),\n"
        f"  psiDen{i} Q {coord} = "
        f"{_target_derivative_source_term(spec, 'Q', den)}"
        for i, den in enumerate(source_denominators))
    bindings = (
        representer_candidate_binding(spec, candidate, representer=derivative, rendering=rendering),
        representer_deriv_binding(spec, candidate, representer=derivative, rendering=rendering),
        representer_hrepr_binding(spec, representer=derivative, candidate=candidate,
                                  rendering=rendering),
        source_binding,
    ) + denominator_bindings
    definitions = (spec.estimand.params["program"].definitions
                   if spec.estimand.kind == "expression" else ())
    names = (("psiFun",) + tuple(f"psiRef_{name}" for name, _ in definitions)
             + tuple(f"psiDen{i}" for i, _ in enumerate(source_denominators)))
    return TargetDerivativeContract(expected, bindings, names)


def constant_expected_type(spec: ProblemSpec) -> str:
    """The constant route's headline ∀-type, from the declared estimand/model.

    Binds the tangent space (⊤, because the model declared itself locally
    nonparametric), the derivative (the one `derivative_is_zero` PROVES, not one
    handed to the theorem) and the exact candidate.
    """
    return (
        f"{_TYPE_PREFIX},\n"
        "  Pathwise.IsEfficientInfluenceFunction\n"
        "    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        "    (derivative_is_zero P (⊤ : Submodule ℝ ↥(L2ZeroMean P))).derivative\n"
        "    (candidate P).toL2ZeroMean"
    )


def spanned_bindings(spec: ProblemSpec, candidate: IRNode, *, gen_scale: str = "") -> tuple:
    """Outside equations for the self-generator restricted route.

    (candidate, derivative, generator, tangent space): the candidate is the IR
    term; `deriv` is ⟪{coord}, ·⟫ on T; the generator is the DECLARED centred
    coordinate; and T is the span of that generator. Pinning `gen` and `T` is
    what makes the tangent space in the headline the model's, not the
    certificate's. ``gen_scale`` exists only for the refusal test.
    """
    coord = lean_name(spec.estimand.params["of"])
    hc = lean_derived("h", coord)
    gcoord = lean_name(str(dict(spec.model.generator).get("of")))
    head = f"{_TYPE_PREFIX} ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P),\n"
    g_rhs = f"fun ω => {gcoord} ω - ∫ ω', {gcoord} ω' ∂P"
    if gen_scale:
        g_rhs = f"fun ω => ({gen_scale} : ℝ) * ({gcoord} ω - ∫ ω', {gcoord} ω' ∂P)"
    return (
        head + f"  (candidate P {coord} {hc}).raw = {lean_lambda(candidate)}",
        head + (f"  deriv P {coord} {hc} = (_root_.innerSL ℝ ({hc}.toLp {coord})).comp\n"
                f"      ((L2ZeroMean P).subtypeL.comp (T P {coord} {hc}).subtypeL)"),
        head + f"  (gen P {coord} {hc}).raw = {g_rhs}",
        head + (f"  T P {coord} {hc} = Submodule.span ℝ "
                f"{{(gen P {coord} {hc}).toL2ZeroMean}}"),
    )


def spanned_expected_type(spec: ProblemSpec) -> str:
    """The self-generator restricted route's headline ∀-type, from the spec.

    The coordinate comes from the ESTIMAND and the span from the MODEL; the
    route applies only where they agree, and this type records that agreement.
    """
    coord = lean_name(spec.estimand.params["of"])
    hc = lean_derived("h", coord)
    return (
        f"{_TYPE_PREFIX} ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P),\n"
        f"  Pathwise.IsEfficientInfluenceFunction P (T P {coord} {hc})\n"
        f"    (deriv P {coord} {hc})\n"
        f"    (candidate P {coord} {hc}).toL2ZeroMean"
    )


class ConstantFunctionalFullTangent(Route):
    """Constant functional on a full tangent space.

    Applicability: the model's tangent space is all of ``L²₀(P)`` and the
    derived candidate is the zero function.

    The derivative is not assumed: the artifact
    *proves* `PathwiseDifferentiableAt P T (fun _ => c)` with `derivative = 0`,
    because the difference quotient `(c - c)/t` is identically zero along every
    QMD path. Only then is `candidate_isEIF_of_full_tangent` applied. Nothing
    about the candidate's correctness enters as a hypothesis.
    """

    name = "constant_functional_full_tangent"
    proof_latex = (
        r"Let $\Psi(P) = c$ for a fixed constant $c$. Along any regular "
        r"parametric submodel $\{P_t\}$ through $P$ with score $g \in T$, the "
        r"map $t \mapsto \Psi(P_t) = c$ is constant, so its difference "
        r"quotient $(c-c)/t$ vanishes identically and $\dot\Psi_P(g) = 0$ for "
        r"every $g$. The candidate is $\varphi \equiv 0$, whose class in "
        r"$L^2_0(P)$ is $0$; hence $\langle \varphi, g\rangle = 0 = "
        r"\dot\Psi_P(g)$ for every $g \in T$, and $\varphi \in T$ trivially. "
        r"Both requirements hold, so $\varphi$ is the efficient influence "
        r"function."
        "\n\n"
        r"\noindent\emph{Remark.} $\dot\Psi_P = 0$ is derived from the "
        r"estimand, not defined from $\varphi$."
    )
    description = (
        "Constant functional: pathwise derivative proved to be 0, then "
        "StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return (
            spec.estimand.kind == "constant"
            and spec.model.tangent_is_full
            and isinstance(candidate, Const)
            and candidate.value == Fraction(0)
        )

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "constant":
            return f"estimand kind {spec.estimand.kind!r} is not 'constant'"
        if not spec.model.tangent_is_full:
            return "model tangent space is not the full L²₀(P)"
        if not (isinstance(candidate, Const) and candidate.value == Fraction(0)):
            return (
                "candidate for a constant functional must be identically zero; "
                f"got {candidate!r}"
            )
        return "route not applicable"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        c = spec.estimand.params["value"]
        c_lean = (
            f"({c.numerator} : ℝ)"
            if c.denominator == 1
            else f"(({c.numerator} : ℝ) / ({c.denominator} : ℝ))"
        )
        raw_term = lean_lambda(candidate)
        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        body = f'''{prov}
{_HEADER}
/-- The AutoEIF candidate, rendered from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P] :
    CandidateIF P where
  raw := {raw_term}
  memLp2 := by simp
  mean_zero := by simp

/-- The candidate lifts to `0` in `L²₀(P)`. -/
theorem candidate_toL2ZeroMean_eq_zero
    (P : Measure Ω) [IsProbabilityMeasure P] :
    (candidate P).toL2ZeroMean = 0 := by
  apply Subtype.ext
  simp [CandidateIF.toL2ZeroMean, candidate]

/-- The estimand's pathwise derivative is **proved** to be the zero functional:
along every QMD path the difference quotient `(c - c)/t` vanishes identically.
This is what keeps the certificate non-circular — `dψ = 0` is established from
the estimand, not assumed to match the candidate. -/
noncomputable def derivative_is_zero
    (P : Measure Ω) [IsProbabilityMeasure P]
    (T : Submodule ℝ ↥(L2ZeroMean P)) :
    Pathwise.PathwiseDifferentiableAt P T (fun _ => {c_lean}) where
  derivative := 0
  derivative_spec := by
    intro γ h
    simp

/-- **AutoEIF certificate.** The candidate above is the efficient influence
function of the constant functional at the zero derivative, on the full
nonparametric tangent space. -/
theorem autoeif_certificate
    (P : Measure Ω) [IsProbabilityMeasure P] :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivative_is_zero P (⊤ : Submodule ℝ ↥(L2ZeroMean P))).derivative
      (candidate P).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  rw [candidate_toL2ZeroMean_eq_zero]
  simp [derivative_is_zero]

#print axioms autoeif_certificate

end AutoEIF.Generated
'''
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=constant_expected_type(spec),
            candidate_binding=(constant_candidate_binding(candidate),
                               constant_derivative_binding(spec)),
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all of L²₀(P).",
            ),
            scope=_request_declarations.ConstantFunctionalFullTangent_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def centred_representer(h: IRNode) -> IRNode:
    """The candidate this route can certify: ``φ = h − E_P[h]``."""
    args = h.args if isinstance(h, Add) else (h,)
    return Add(tuple(args) + (Mul((Const(Fraction(-1)), Expectation(h))),))


def _expectation_atoms(node):
    """Every :class:`Expectation` atom reachable from ``node``."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Expectation):
            yield n
        stack.extend(n.children())


def _obs_names(node) -> set:
    """Every :class:`Obs` atom reachable from ``node``."""
    if node is None:
        return set()
    found = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Obs):
            found.add(n)
        stack.extend(n.children())
    return found


def _monomial_node(mono) -> IRNode:
    """``{"Y": 2, "Z": 1}`` → the IR for ``Y² · Z``."""
    factors = [Obs(c) if e == 1 else Pow(Obs(c), e) for c, e in mono]
    return factors[0] if len(factors) == 1 else Mul(tuple(factors))


def _polynomial_representer(terms) -> IRNode:
    """Riesz representer of ``Ψ = Σ_t c_t Π_j E[g_tj]``.

    Differentiating a product of expectations along a point-mass path gives, by
    the product rule,

        dΨ(g) = Σ_t c_t Σ_j (Π_{k≠j} E[g_tk]) · (g_tj(O) − E[g_tj]),

    so the representer is

        h = Σ_t c_t Σ_j (Π_{k≠j} E[g_tk]) · g_tj.

    The omitted ``−E[g_tj]`` pieces are ω-free and vanish under the centring
    ``h − E[h]``, so they are left out; the Lean proof checks the result either
    way, since it proves the candidate equals ``h − ∫h`` rather than trusting
    this construction.

    Built from the ESTIMAND alone. A term with no expectation factors is a pure
    constant and contributes nothing to the derivative.
    """
    parts = []
    for coeff, moments in terms:
        for j, mono in enumerate(moments):
            others = [Expectation(_monomial_node(m))
                      for k, m in enumerate(moments) if k != j]
            factors: List[IRNode] = [Const(coeff)] if coeff != 1 else []
            factors.extend(others)
            factors.append(_monomial_node(mono))
            parts.append(factors[0] if len(factors) == 1 else Mul(tuple(factors)))
    if not parts:
        # Ψ is constant in P: the derivative is zero, so the representer is zero.
        return Const(Fraction(0))
    return parts[0] if len(parts) == 1 else Add(tuple(parts))


def _polynomial_value(terms) -> IRNode:
    """``Σ_t c_t Π_j E[monomial_j]`` as IR — an ω-free scalar built from P."""
    parts = []
    for coeff, moments in terms:
        factors: List[IRNode] = (
            [Const(coeff)] if (coeff != 1 or not moments) else [])
        factors.extend(Expectation(_monomial_node(m)) for m in moments)
        if not factors:
            factors = [Const(Fraction(1))]
        parts.append(factors[0] if len(factors) == 1 else Mul(tuple(factors)))
    if not parts:
        return Const(Fraction(0))
    return parts[0] if len(parts) == 1 else Add(tuple(parts))


def denominator_for(spec: ProblemSpec):
    """The ω-free quantity a ratio estimand divides by, or ``None``.

    A ratio functional is defined and pathwise differentiable at ``P`` only
    where this is non-zero, so the generated certificate takes it as a
    hypothesis. It is not a convenience: relating the candidate's denominator
    to the representer's needs cancellation, and `ring` cannot cancel `B` — in
    a field `B·B⁻¹ = 1` is FALSE at `B = 0`. Without the hypothesis the proof
    fails for any ratio whose numerator and denominator share a factor, or
    whose denominator SymPy expanded and the representer did not.
    """
    kind = spec.estimand.kind
    if kind == "ratio_of_means":
        return Expectation(Obs(spec.estimand.params["denominator"]))
    if kind == "ratio_of_polynomials":
        return _polynomial_value(spec.estimand.params["denominator"])
    return None


def representer_for(spec: ProblemSpec):
    """The Riesz representer ``h`` of the estimand's derivative, as canonical IR.

    For a full tangent space the pathwise derivative of these functionals is
    ``dψ(g) = ⟪h, g⟫`` for an ``h`` determined by the **estimand alone**::

        Ψ(P) = E_P[Y]     ⟹  h = Y
        Ψ(P) = Var_P(Y)   ⟹  h = (Y − E_P[Y])²

    (For the variance, `d/dt Var(P_t) = E[Y²g] − 2E[Y]E[Yg] = ⟪Y² − 2E[Y]Y, g⟫`,
    and `⟪(Y−E[Y])², g⟫` agrees with it on mean-zero `g` because the constant
    `E[Y]²` is annihilated by `⟪1, g⟫ = 0`.)

    Deriving ``h`` from the estimand is what keeps certificates non-circular. If
    ``h`` were read off the candidate instead, then ``dψ := ⟪h,·⟫`` would be
    defined *from the candidate* and the resulting theorem would be vacuous.

    The efficient influence function is then the centred representer
    ``φ = h − E_P[h]``, and the generated proof checks that the AutoEIF
    candidate really is that — by `ring`, in Lean, not by assumption.

    Returns ``None`` when no representer is encoded for the estimand.
    """
    kind = spec.estimand.kind
    if kind == "iterated_mean":
        # E[E[Y|Z]] = E[Y] for every law (tower property), so the functional is
        # the plain mean and its derivative has the same representer.
        return Obs(spec.estimand.params["of"])
    if kind == "cdf":
        # Psi(P) = E[1{Y <= q}] is LINEAR in P, so its representer is simply the
        # indicator itself and the EIF is `1{Y <= q} - Psi`. Nothing about the
        # density of Y is needed here -- that assumption belongs to the
        # quantile, which inverts this functional, not to the CDF.
        pp = spec.estimand.params
        at = pp["at"]
        return Step(Add((Const(at), Mul((Const(Fraction(-1)), Obs(pp["of"]))))))
    if kind == "polynomial_moment":
        return _polynomial_representer(spec.estimand.params["terms"])
    if kind == "ratio_of_polynomials":
        # Ψ = A/B with A, B polynomials in moments. The quotient rule on two
        # pathwise-differentiable functionals gives, for mean-zero g,
        #     dΨ(g) = dA(g)/B − (A/B²)·dB(g) = ⟪ h_A/B − (A/B²)·h_B , g ⟫,
        # where h_A and h_B are the polynomial representers already used for
        # `polynomial_moment`. A and B themselves are ω-free scalars.
        #
        # B(P) ≠ 0 is the condition under which the functional is defined and
        # pathwise differentiable at P; it is surfaced as an assumption.
        #
        # Written over the COMMON denominator B², i.e. h = (h_A·B − h_B·A)/B²
        # rather than h_A/B − (A/B²)h_B. The two agree whenever B ≠ 0, but only
        # the common-denominator form lets the generated proof close: relating
        # `B⁻¹` to `B·B⁻²` needs `B·B⁻¹ = 1`, which `ring` cannot use. Same
        # reason `ratio_of_means` is written this way.
        #
        # And DISTRIBUTED over the summands of h_A and h_B, so every term is a
        # flat `coefficient × kernel` product. `integral_linearity.decompose`
        # does not expand products of sums, so a nested
        # `Mul((Add(...), …))` would make the whole inner sum one kernel and
        # leave `∫(that sum)` unevaluated in the generated proof — against a
        # candidate SymPy had already expanded. That mismatch is a shape
        # mismatch, not a mathematical obstacle, so the representer is shaped
        # here.
        pp = spec.estimand.params
        h_num = _polynomial_representer(pp["numerator"])
        h_den = _polynomial_representer(pp["denominator"])
        a_val = _polynomial_value(pp["numerator"])
        b_val = _polynomial_value(pp["denominator"])
        inv_b2 = Pow(b_val, -2)

        def _summands(node):
            return node.args if isinstance(node, Add) else (node,)

        def _flat(*factors):
            out = []
            for f in factors:
                out.extend(f.args if isinstance(f, Mul) else (f,))
            return Mul(tuple(out))

        parts = [_flat(t, b_val, inv_b2) for t in _summands(h_num)]
        parts += [_flat(Const(Fraction(-1)), t, a_val, inv_b2)
                  for t in _summands(h_den)]
        return parts[0] if len(parts) == 1 else Add(tuple(parts))
    if kind == "mean":
        return Obs(spec.estimand.params["of"])
    if kind == "moment":
        # Ψ = E[Y^k] is linear in P, so h = Y^k.
        return Pow(Obs(spec.estimand.params["of"]), spec.estimand.params["power"])
    if kind == "ratio_of_means":
        # Ψ = N/D with N = E[Y], D = E[Z]. The quotient rule on two LINEAR
        # functionals gives, for mean-zero g,
        #     dΨ(g) = ⟪Y,g⟫/D − (N/D²)⟪Z,g⟫ = ⟪ Y/D − (N/D²)Z , g ⟫,
        # hence h = (Y·E[Z] − Z·E[Y]) / E[Z]².
        #
        # h is already mean-zero here (E[h] = (ND − DN)/D² = 0), but the route
        # still proves φ = h − ∫h and the generated linearity lemma is what
        # establishes that ∫h vanishes. It is not assumed.
        #
        # The model must supply E[Z] ≠ 0; that is exactly the condition under
        # which the functional is defined and pathwise differentiable, and it is
        # surfaced as an assumption rather than buried.
        num = Obs(spec.estimand.params["numerator"])
        den = Obs(spec.estimand.params["denominator"])
        inv_d2 = Pow(Expectation(den), -2)
        return Add((
            Mul((num, Expectation(den), inv_d2)),
            Mul((Const(Fraction(-1)), den, Expectation(num), inv_d2)),
        ))
    if kind == "covariance":
        # d/dt Cov(P_t) = E[YZ g] − E[Y]E[Z g] − E[Z]E[Y g]
        #              = ⟪ YZ − E[Y]·Z − E[Z]·Y , g ⟫.
        a = Obs(spec.estimand.params["of"])
        b = Obs(spec.estimand.params["other"])
        return Add((
            Mul((a, b)),
            Mul((Const(Fraction(-1)), Expectation(a), b)),
            Mul((Const(Fraction(-1)), Expectation(b), a)),
        ))
    if kind == "variance":
        c = Obs(spec.estimand.params["of"])
        mean_c = Expectation(c)
        # Expanded (Y − E[Y])² = Y² − 2·E[Y]·Y + E[Y]². Written expanded so it
        # renders as the same canonical term the derived candidate centres on,
        # which lets `ring` close the goal without an integral-congruence step.
        return Add((
            Pow(c, 2),
            Mul((Const(Fraction(-2)), mean_c, c)),
            Pow(mean_c, 2),
        ))
    return None


def _level_tag(level: Fraction) -> str:
    """Nuisance-name suffix for a treatment level — must match `pipeline._tag`."""
    if level.denominator == 1:
        return str(level.numerator).replace("-", "neg")
    return f"{level.numerator}_{level.denominator}".replace("-", "neg")


def _arm_representer(out_name: str, trt_name: str, cov_name: str, level: Fraction):
    """``(h_a, ψ_a)`` for one treatment arm.

    ``h_a = 1{X=a}/π_a(Z) · (Y − m_a(Z)) + m_a(Z)``, the AIPW representer, and
    the plug-in scalar ``ψ_a = Ψ_a`` that centres it. Returned as the *summands*
    of ``h_a`` so a contrast can negate them term by term without nesting.
    """
    tag = _level_tag(level)
    ind = Indicator(Obs(trt_name), level)
    pi = Nuisance(f"pi{tag}", (Obs(cov_name),))
    mu = Nuisance(f"m{tag}", (Obs(cov_name),))
    inv = Pow(pi, -1)
    summands = (
        Mul((ind, Obs(out_name), inv)),
        Mul((Const(Fraction(-1)), ind, mu, inv)),
        mu,
    )
    return summands, ScalarParam(f"psi_{tag}")


def nuisance_representer_for(spec: ProblemSpec):
    """``(h, centring)`` for the AIPW family, or ``None``.

    The g-formula arm ``Ψ_a = E_Z E[Y | X=a, Z]`` has representer

        h_a = 1{X=a}/π_a(Z) · (Y − m_a(Z)) + m_a(Z),

    and its efficient influence function is ``h_a − Ψ_a``. Unlike the estimands
    handled by :func:`representer_for`, the centring here is not a bare ``E[h]``
    the template can write down: it is the scalar parameter ``ψ_a`` the
    derivation emitted. So this returns it explicitly, and the generated proof
    carries ``∫h = centring`` as a stated hypothesis rather than deducing it.

    WHY THAT HYPOTHESIS IS NOT THE CONCLUSION IN DISGUISE. ``∫h = ψ`` says the
    centring constant is the mean of the representer. It is what makes the
    candidate mean-zero — without it the candidate is not in ``L²₀(P)`` at all,
    so no influence-function statement could even be formed. It says nothing
    about whether the candidate represents the derivative on the tangent space,
    which is the content being certified and is proved.

    For the contrast (``ate``) the arms are combined with signs ``(+1, −1)``.
    """
    kind = spec.estimand.kind
    if kind not in ("potential_outcome_mean", "ate"):
        return None
    p = spec.estimand.params
    out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]
    levels = p["levels"] if kind == "ate" else (p["level"],)
    signs = (1, -1) if kind == "ate" else (1,)
    parts: List[IRNode] = []
    centring: List[IRNode] = []
    for sign, level in zip(signs, levels):
        summands, psi_a = _arm_representer(out_name, trt_name, cov_name, level)
        if sign == 1:
            parts.extend(summands)
            centring.append(psi_a)
        else:
            neg = Const(Fraction(-1))
            parts.extend(
                Mul((neg,) + (s.args if isinstance(s, Mul) else (s,)))
                for s in summands
            )
            centring.append(Mul((neg, psi_a)))
    h = parts[0] if len(parts) == 1 else Add(tuple(parts))
    c = centring[0] if len(centring) == 1 else Add(tuple(centring))
    return h, c


def _nuisance_atoms(node) -> set:
    """Every :class:`Nuisance` atom reachable from ``node``."""
    if node is None:
        return set()
    found, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Nuisance):
            found.add(n)
        stack.extend(n.children())
    return found


def _param_names(node) -> set:
    """Every :class:`ScalarParam` name reachable from ``node``."""
    if node is None:
        return set()
    found, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ScalarParam):
            found.add(n.name)
        stack.extend(n.children())
    return found


def _inverted_nuisances(node) -> set:
    """Nuisances appearing as the base of a negative power — i.e. divided by."""
    if node is None:
        return set()
    found, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Pow) and n.exp < 0 and isinstance(n.base, Nuisance):
            found.add(n.base)
        stack.extend(n.children())
    return found


def _arm_nuisance_summary(h: IRNode) -> str:
    """The nuisance functions one arm's representer uses, by role, as Lean names.

    A nuisance the representer divides by is that arm's propensity; every other
    nuisance is its outcome regression. Read off the representer itself, so the
    summary names exactly the binders that arm's theorems take, and an arm with
    no nuisance of a role simply omits that role.
    """
    inverted = _inverted_nuisances(h)
    roles = (("regression", _nuisance_atoms(h) - inverted), ("propensity", inverted))
    parts = [f"{role} {', '.join(sorted(lean_function_name(n.name) for n in atoms))}"
             for role, atoms in roles if atoms]
    return ", ".join(parts) if parts else "no nuisance functions"


def _readable(node: IRNode) -> str:
    """Plain-text rendering of an IR term for an assumption sentence.

    Coordinates of the evaluated observation are written by their names (``Y``,
    not the SymPy symbol ``Y_star``), ``E[·]`` is the expectation under P,
    ``1{a ≥ 0}`` (``1{a > 0}``) is the threshold event of ``Heaviside(a, 1)``
    (``Heaviside(a, 0)``) and ``1{a = b}`` the equality event;
    ``·`` is multiplication and ``^`` a power. No Python or SymPy repr reaches
    the sentence.
    """
    try:
        from sympy.printing.str import StrPrinter

        from ..ir import to_sympy

        class _Plain(StrPrinter):
            def _print_Symbol(self, expr):  # noqa: N802 -- SymPy printer protocol
                name = expr.name
                return name[:-len("_star")] if name.endswith("_star") else name

            def _print_Function(self, expr):  # noqa: N802
                if type(expr).__name__ == "Expectation":
                    return "E[" + self._print(expr.args[0]) + "]"
                return super()._print_Function(expr)

            def _print_Heaviside(self, expr):  # noqa: N802
                # Heaviside(a, H0): H0 = 1 is the event a ≥ 0, H0 = 0 the event a > 0;
                # any other value at 0 is not an indicator and keeps SymPy's form.
                at_zero = expr.args[1] if len(expr.args) > 1 else None
                if at_zero == 1:
                    return "1{" + self._print(expr.args[0]) + " ≥ 0}"
                if at_zero == 0:
                    return "1{" + self._print(expr.args[0]) + " > 0}"
                return super()._print_Function(expr)

            def _print_KroneckerDelta(self, expr):  # noqa: N802
                left, right = expr.args[0], expr.args[1]
                if left.is_number and not right.is_number:  # the coordinate first: 1{X = 1}
                    left, right = right, left
                return "1{" + self._print(left) + " = " + self._print(right) + "}"

        text = _Plain().doprint(to_sympy(node))
        return text.replace("**", "^").replace("*", "·")
    except Exception:  # pragma: no cover - rendering must never break a route
        return node.serialize()


def _observation_names(node: IRNode) -> Tuple[str, ...]:
    """The observation coordinates ``node`` is evaluated at, sorted."""
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        if isinstance(current, Obs):
            found.add(current.name)
        stack.extend(current.children())
    return tuple(sorted(found))


class RepresenterFullTangent(Route):
    """Centred-representer functionals on a full tangent space.

    Covers every estimand whose derivative has a Riesz representer ``h``
    computable from the estimand (see :func:`representer_for`): the mean, moments,
    variance, covariance, CDF, ratios and polynomial-moment functionals. One template serves them all, which is
    the point — this is a reusable proof schema, not a per-example theorem.

    The derivative is constructed **from the estimand**::

        dψ(g) = ⟪h, g⟫ = ∫ h·g dP

    as a continuous linear functional (bounded because ``h ∈ L²(P)``). It never
    mentions the candidate. The pathwise-derivative identity is then *proved*:
    writing the candidate's L² class as ``h − (∫h)·1``,

        ⟪h − (∫h)·1, g⟫ = ⟪h, g⟫ − (∫h)·⟪1, g⟫ = ⟪h, g⟫

    because ``⟪1, g⟫ = integralL2 P g = 0`` for every ``g`` in the mean-zero
    subspace — exactly StatLean's ``L2ZeroMean = ker integralL2``. Defining
    ``dψ`` as ``⟪φ, ·⟫`` would have made the theorem vacuous; this does not.

    The candidate's `raw` field is the IR rendering verbatim. The template
    proves it *equal* to ``h − ∫h`` by `ring` rather than substituting a
    textbook formula, so a candidate that is not the centred representer makes
    the generated proof fail instead of silently certifying something else.

    Size. For a ratio of moment polynomials the identities above are closed by
    `field_simp` and `ring` over integral atoms, which both tactics compare up
    to definitional equality; their cost grows with the number of atom
    occurrences, and Lean's default heartbeat limit is reached in a lemma that
    precedes the headline. The structural size of the identities is the number
    of integral-atom occurrences in the rendered representer
    (``functional_codegen.identity_weight``). Up to
    ``functional_codegen.GENERALISE_ABOVE`` the template is the plain
    single-pass text. Above it, every distinct integral atom of an identity is
    first replaced by a free real variable (one rule, applied to each atom) and
    the candidate's pointwise form is proved once, as ``candidate_form``, and
    cited by its three uses. The equation and the closing tactics are the same;
    only the atoms are variables; the integral-linearity lemma is stated the
    same way, with the equations `∫ k = variable` restoring the kernel integrals
    once the integral is split. The limit is fixed from measurement, as the
    largest size at which the plain text was observed to compile below the
    smallest size at which it was observed not to.

    Shape. `field_simp` clears an inverse only if it can prove its base
    non-zero, and the declared denominator ``D`` is the only hypothesis. The
    candidate and the compiled derivative often carry the inverse of the
    expansion of a factor or of a power of ``D`` other than ``D`` itself. When
    some inverted base is not a power of ``D``, the candidate form is proved
    through ``functional_codegen.denominator_plan``: ``D`` is factored over the
    integers, each irreducible factor is proved non-zero from the hypothesis,
    each inverted base is generalised to a variable whose non-zero proof is the
    product of those factors, and the bases are substituted back after the
    clearing. Nothing is emitted when every inverse is a power of ``D``.
    """

    name = "representer_full_tangent"
    proof_latex = (
        r"The model is locally nonparametric, so the tangent space is all of "
        r"$L^2_0(P)$. Differentiating $\Psi$ along a regular submodel with "
        r"score $g$ produces a representer $h \in L^2(P)$ with "
        r"\[ \dot\Psi_P(g) \;=\; \langle h, g\rangle \;=\; \int h\,g\,dP "
        r"\qquad \text{for every } g \in T, \] "
        r"a bounded linear functional because $h$ is square-integrable. Note "
        r"that $h$ is obtained from the estimand alone; it never mentions the "
        r"candidate."
        "\n\n"
        r"The candidate is the centred representer, $\varphi = h - E_P[h]$, "
        r"whose class in $L^2_0(P)$ is $h - (\int h)\cdot 1$. For any "
        r"$g \in T$, "
        r"\[ \langle h - (\textstyle\int h)\cdot 1,\; g\rangle "
        r"= \langle h, g\rangle - (\textstyle\int h)\,\langle 1, g\rangle "
        r"= \langle h, g\rangle = \dot\Psi_P(g), \] "
        r"because $\langle 1, g\rangle = E_P[g] = 0$ for every $g$ in the "
        r"mean-zero subspace. So $\varphi$ represents the derivative; and "
        r"$E_P[\varphi] = 0$ puts $\varphi \in L^2_0(P) = T$. Being both a "
        r"representer and a member of the tangent space, $\varphi$ is the "
        r"efficient influence function."
    )
    description = (
        "Centred-representer functionals: dψ(g) = ⟪h,g⟫ with h built from the "
        "estimand, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if not spec.model.tangent_is_full:
            return False
        # Applicability is a property of the ESTIMAND FAMILY and the model —
        # not of the candidate. Checking `candidate == h − E[h]`
        # here would make Python the arbiter of candidate correctness, which is
        # precisely the self-certification this architecture exists to avoid.
        # The candidate-to-representer relationship is proved in Lean, and a
        # wrong candidate must fail there. See `explain_proof_failure` for the
        # diagnostic attached when it does.
        return representer_for(spec) is not None

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if not spec.model.tangent_is_full:
            return "model tangent space is not the full L²₀(P)"
        h = representer_for(spec)
        if h is None:
            return (
                f"no Riesz representer is encoded for estimand kind "
                f"{spec.estimand.kind!r}; the derivative's representer must be "
                f"derivable from the estimand for this route"
            )
        return "route not applicable"

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        """Why a generated proof for this route may have failed to check.

        Distinguishes the two very different reasons, without ever deciding the
        question itself — Lean has already ruled:

        * the candidate is not the centred representer at all (it is wrong); or
        * it is mathematically right but its centring has been distributed in a
          way the generated integral-linearity lemmas did not cover — e.g. an
          expectation atom whose integrand is not a sum of `coefficient ×
          kernel` terms, which `integral_linearity.decompose` leaves whole.
        """
        h = representer_for(spec)
        if h is None:
            return ""
        if candidate == centred_representer(h):
            return ("the candidate matches `h − E[h]` structurally, so the "
                    "failure is unlikely to be the candidate itself")
        exp_atoms = sum(1 for _ in _expectation_atoms(candidate))
        if exp_atoms > 1:
            return (
                "the candidate is not syntactically `h − E[h]`: its centring is "
                "distributed over several expectation atoms. Generated integral "
                "linearity normally bridges that, so if the proof still failed, "
                "either some expectation integrand is not a sum of `coefficient "
                "× kernel` terms (see `integral_linearity.decompose`) or the "
                "candidate is wrong"
            )
        return ("the candidate is not the centred representer `h − E[h]` for "
                "this estimand, so the candidate is likely wrong")

    @staticmethod
    def _denominator_plan(den: IRNode, nodes: Sequence[IRNode], atom_index: Dict[str, int],
                          atoms: Sequence[str], coords: CoordMap, *, forced: bool = False):
        """The non-zero variables of every inverse in the form, when `field_simp` needs them."""
        d_poly = _ir_poly(den, atom_index)
        if d_poly is None:
            return None
        bases = []
        for b in inverted_bases(*nodes):
            poly = _ir_poly(b, atom_index)
            if poly is None:
                return None
            if not poly.free_symbols:
                continue
            bases.append((poly, atoms_as_variables(lean_expr(b, coords=coords), atoms)))
        d_text = atoms_as_variables(lean_expr(den, coords=coords), atoms)
        # A monomial denominator is matched by the hypothesis as it stands.
        forced = forced and len(sp.Add.make_args(sp.expand(d_poly))) > 1
        return denominator_plan([("hden", d_poly, d_text)], bases, forced=forced)

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        repr_ir = representer_for(spec)
        if repr_ir is None:
            raise ValueError("no estimand representer is available for this route")
        return self._generate_representer(spec, candidate, repr_ir)

    def _generate_representer(self, spec: Optional[ProblemSpec], candidate: IRNode,
                              repr_ir: IRNode, *, compiled: bool = False,
                              prove_target_derivative: bool = False,
                              rendering: Optional[RepresenterRendering] = None,
                              source_description: str = "",
                              model_description: str = "") -> GeneratedArtifact:
        """The centering proof, with an explicitly supplied representer.

        ``compiled`` selects provenance/scope, not a different proof. Its caller
        must supply compiler output retained before candidate mutations.
        """
        # Declare EVERY observation coordinate the candidate or representer
        # mentions, not just one. Cov(Y,Z) needs both; a single-coordinate
        # template would fail with `Unknown identifier Z`. Lean accepts a
        # grouped binder `(Y Z : Ω → ℝ)` and application `hRepr P Y Z`, so the
        # same placeholder serves both roles.
        if spec is None and not compiled:
            raise ValueError("a source-free representer requires separately compiled derivative IR")
        if prove_target_derivative:
            if spec is None:
                raise ValueError("a source derivative proof requires the input specification")
            rendering = RepresenterRendering(lean_names(sorted(spec.model.observation)))
        context = _repr_rendering(candidate, repr_ir, rendering)
        coord, space = context.coord, context.space
        h_term = lean_lambda(repr_ir, coords=context.coords)
        raw_term = lean_lambda(candidate, coords=context.coords)
        # Integral linearity, generated and *proved* rather than assumed. Without
        # it the closing `ring` can only relate the candidate to `∫h` when the
        # centring is a single expectation atom. See
        # `autoeif.formal.integral_linearity`.
        lin_repr = _representer_linearity_input(spec, repr_ir)
        den = denominator_for(spec) if spec else None
        # A ratio whose representer has many integral atoms is closed over free
        # variables, and its candidate form is proved once. See
        # `functional_codegen.GENERALISE_ABOVE`.
        long_repr = identity_weight(
            lean_expr(lin_repr, coords=context.coords)) > GENERALISE_ABOVE
        heavy = den is not None and long_repr
        lin = linearity_artifact(lin_repr, scan=(candidate,), coord=coord,
                                 coords=context.coords, space=space, generalise=long_repr)
        lin_hyps, lin_args = lin.hyp_binders, lin.hyp_args
        lin_source = lin.source
        lin_chain = lin.rw_chain
        if lin_repr != repr_ir:
            # The compiler often returns a single inverse moment times a sum
            # of observation terms. `∫` cannot split that sum until the
            # inverse factor is distributed. This equality is proved in Lean
            # from the immutable representer, then the ordinary linearity
            # lemmas apply to its expanded pointwise form.
            lin_source += f'''
theorem linint_repr (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) :
    (∫ ω, {lean_expr(repr_ir, coords=context.coords)} ∂P) =
      (∫ ω, {lean_expr(lin_repr, coords=context.coords)} ∂P) := by
  congr 1
  funext ω
  ring
'''
            lin_chain = f"linint_repr P {coord}" + (
                f", {lin_chain}" if lin_chain else "")
        # For a LINEAR estimand, Ψ can be defined in Lean from the
        # specification and its derivative proved, rather than the derivative
        # being defined as ⟪h,·⟫ for a representer Python supplied. When that
        # applies, the certificate carries the functional block and a bridge
        # theorem tying `hRepr` to the kernel of the declared Ψ. The bridge
        # typechecks only if they agree, so injecting a different functional's
        # representer becomes a COMPILE failure rather than something only the
        # numerical layers catch.
        if prove_target_derivative and spec is not None:
            blk = functional_block_for(spec, coord, compiled_derivative=repr_ir,
                                       candidate=candidate)
            if blk is None:
                raise ValueError("no source-to-derivative block for this opt-in target")
        else:
            blk = None if compiled or spec is None else functional_block_for(spec, coord)
        prelude = ""
        functional_block = ""
        route_scope = ProofScope(
            candidate_representation="PROVED",
            tangent_connection="STRUCTURAL",
            candidate_membership="PROVED",
            functional_derivative_lean="NONE",
            notes=(
                "No Lean definition of Ψ is encoded for this estimand family, "
                "so this route yields no target-derivative certificate; Ψ → DΨ is the "
                "compiler's symbolic step, checked by AutoEIF's regression and "
                "mutation test suites and by numerical falsification "
                "(docs/trust-model.md). Concretely, "
                "substituting the representer of a DIFFERENT "
                "functional still yields a certificate the kernel accepts. The run "
                "does not certify it: the retained-derivative binding compares the "
                "template representer with the compiled derivative and refuses a "
                "mismatch, and the numerical layers, which evaluate Ψ from the "
                "specification, refute it as well.",
            ),
        )
        if compiled:
            route_scope = replace(route_scope, notes=(
                "The representer is the immutable compiled derivative retained before "
                "candidate overrides or tangent projection. Lean proves candidate "
                "representation and membership relative to that derivative on the "
                "nonparametric tangent space; it does not prove Ψ → DΨ. The compiled "
                "derivative is independently stress-tested numerically.",
            ))
        if blk is not None:
            prelude = psideriv_prelude(blk.extra_imports)
            functional_block = blk.source
            route_scope = blk.scope
        header_imports: Tuple[str, ...] = tuple(blk.extra_imports) if blk is not None else ()
        if prove_target_derivative:
            from . import bounded_path_codegen as _bridge

            # The bounded-score path-class bridge, pasted and pinned like every
            # other prelude; only the opt-in certificate carries it.
            prelude += "\n" + _bridge.bridge_prelude()
            header_imports += tuple(m for m in _bridge.IMPORTS if m not in header_imports)
            route_scope = replace(
                route_scope, functional_derivative_lean=_BOUNDED_PATH_SCOPE, notes=(
                    "The externally bound headline ends in StatLean's own vocabulary: "
                    "the input target is pathwise differentiable at P relative to the "
                    "bounded-score affine paths dP_t = (1 + t g) dP "
                    "(NondominatedPathwiseDifferentiableAt on the bounded-score cone; "
                    "van der Vaart 25.3 with the submodels of Example 25.16), whose "
                    "scores are dense in L2_0(P), and the candidate is the efficient "
                    "influence function of that pathwise derivative. Not covered: "
                    "other paths with the same score, unbounded-score paths, general "
                    "QMD paths, restricted models; not PROVED_DECLARED_MODEL.",
                    "Hypotheses of that theorem (none involves the score): the compiled "
                    "representer is in L2(P); every moment integrand of the target and "
                    "of its derivative is P-integrable; every denominator of the target "
                    "is non-zero at P; for an iterated mean, the conditioning coordinate "
                    "is measurable. The outcome need not be bounded.",))
        if prove_target_derivative:
            route_scope = replace(route_scope, notes=route_scope.notes + (
                "The externally bound headline additionally proves the input target's "
                "derivative along every bounded measurable mean-zero affine score path "
                "in the stated moment domain. Its radius 1/M is positive; at zero the "
                "path equals P and throughout that neighbourhood it is a probability "
                "measure dominated by P. This clause alone is one named path class, "
                "not all QMD paths or PROVED_DECLARED_MODEL.",
                "The candidate's L2 membership and centering are proved from the "
                "separately bound compiled representer's L2 regularity and the explicit "
                "moment-integrability hypotheses. No candidate-correctness hypothesis "
                "is assumed. The compiled derivative itself is AutoEIF's symbolic "
                "calculation (symbolic_derivative = TRUSTED_COMPILER); the headline "
                "proves Ψ → DΨ in Lean only for the stated path class.",
            ))
        # `rw []` is a syntax error, so a problem needing no linearity emits
        # nothing at all and the template degenerates to the original `ring`.
        lin_rw = f"\n      rw [{lin_chain}]" if lin_chain else ""
        lin_rw_coe = f"\n  rw [{lin_chain}]" if lin_chain else ""
        if prove_target_derivative and spec is not None:
            from .functional_codegen import ratio_centering_rewrite

            centering = ratio_centering_rewrite(spec, repr_ir)
            if centering:
                lin_rw += "\n" + "\n".join("      " + line for line in centering.splitlines())
                lin_rw_coe += "\n" + "\n".join("  " + line for line in centering.splitlines())
        # A ratio estimand additionally carries `B ≠ 0`, and the closing tactic
        # becomes `field_simp; ring` rather than `ring` alone. See
        # `denominator_for` for why this is necessary rather than cosmetic. The
        # `try` is safe because `ring` is a CLOSING tactic: if it is unnecessary
        # the goal is already closed, and if it is necessary but fails the goal
        # stays open and the declaration is rejected.
        if den is not None:
            lin_hyps += f"\n    (hden : {lean_expr(den)} ≠ 0)"
            lin_args += " hden"
            close = "\n      field_simp\n      try ring"
            close_coe = "\n  field_simp\n  try ring"
        else:
            close = "\n      ring"
            close_coe = "\n  ring"
        form_lemma = ""
        shared_form = False
        if den is not None:
            atom_kernels: List[IRNode] = list(lin.atom_kernels)
            seen_atoms = {k.serialize() for k in atom_kernels}
            for den_body in expectation_bodies(den):
                for k in distinct_kernels(den_body):
                    if k.serialize() not in seen_atoms:
                        seen_atoms.add(k.serialize())
                        atom_kernels.append(k)
            atoms = [lean_expr(Expectation(k), coords=context.coords) for k in atom_kernels]
            plan = self._denominator_plan(den, (candidate, repr_ir, lin_repr),
                                          {k.serialize(): i for i, k in enumerate(atom_kernels)},
                                          atoms, context.coords,
                                          forced=(not inverted_bases(candidate)
                                                  and bool(inverted_bases(repr_ir))))
            shared_form = heavy or plan is not None
            if shared_form:
                clear = f"{plan.before}\n" if plan is not None else ""
                tail = f"{plan.after}\n" if plan is not None else ""
                form_lemma = f'''
/-- The candidate's pointwise form `h − ∫h`. The integral atoms are abstracted to
free variables before the rational identity is closed, and the result is used
wherever the form is needed. -/
theorem candidate_form (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ){lin_hyps} :
    ({raw_term})
      = fun ω => hRepr P {coord} ω - ∫ ω', hRepr P {coord} ω' ∂P := by
  funext ω
  simp only [hRepr]{lin_rw_coe}
{generalise_atoms(atoms, locations=("hden",))}
{clear}  field_simp
{tail}  try ring
'''
                lin_source += form_lemma
        # The headline theorem must DEPEND on the functional block. Otherwise
        # deleting the `psiFun` block would leave a compiling certificate: the
        # bridge would prove the declared Ψ's derivative and the headline an EIF
        # statement against an independently built `deriv`, and the two would
        # never meet.
        #
        # So the headline is a CONJUNCTION whose second clause states the
        # derivative of the declared Ψ along the affine path with score `s`, at
        # the rate `deriv … g` — the SAME continuous linear functional the
        # influence-function clause is about, applied to the tangent vector `s`
        # represents. Deleting the block makes `psiFun` an unknown identifier in
        # the headline's own type; wiring the headline to a different derivative
        # makes the two clauses inconsistent.
        deriv_top = f"deriv P {coord} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))"
        bridge_block = ""
        headline_extra = ""
        conj_prop = ""
        conj_proof = ""
        strong = False
        if (STRONG_BRIDGE_HEADLINE or prove_target_derivative) and blk is not None:
            strong = True
            headline_extra = blk.bridge.headline_binders
            conj_prop, conj_proof = headline_conjunct(
                blk, coord,
                tangent="(⊤ : Submodule ℝ ↥(L2ZeroMean P))",
                deriv_app=deriv_top,
                deriv_int=f"deriv_apply_eq_integral P {coord} hh",
            )
            if prove_target_derivative and spec is not None:
                from .functional_codegen import legal_affine_headline_conjunct

                conj_prop, conj_proof = legal_affine_headline_conjunct(
                    blk, spec, repr_ir, coord, deriv_app=deriv_top,
                    deriv_int=f"deriv_apply_eq_integral P {coord} hh")
            bridge_block = f'''
/-- The derivative `dψ` evaluated at a tangent direction, as an integral against
`hRepr`.

`s` is a pointwise representative of the tangent vector `g`: the affine path is
built from a pointwise function while `g` is an a.e. class, and this is the only
place the two are tied. It is what lets the certificate below state the declared
Ψ's derivative AT `dψ g` rather than at a separately written integral that
merely looks like it. -/
theorem deriv_apply_eq_integral (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P)
    (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) {{s : {space} → ℝ}}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : {space} → ℝ) =ᵐ[P] s) :
    {deriv_top} g = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep
'''
        eif_stmt = (
            "    Pathwise.IsEfficientInfluenceFunction" + NL
            + "      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))" + NL
            + f"      ({deriv_top})" + NL
            + f"      (candidate P {coord} hh{lin_args}).toL2ZeroMean"
        )
        sig = (f"(P : Measure {space}) [IsProbabilityMeasure P]" + NL
               + f"    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P)"
               + lin_hyps)
        if strong and prove_target_derivative and spec is not None:
            from . import bounded_path_codegen as _bridge
            from .functional_codegen import expression_regularity_kernels, iterated_mean_for

            # Score-free regularity the affine-path clause asks per score, as
            # premises of the final clause; the products with `s` follow for
            # every bounded measurable score and are discharged, not assumed.
            kernels = expression_regularity_kernels(spec, repr_ir)
            premises = [(f"bK{i}", f"Integrable (fun ω => {lean_expr(k)}) P")
                        for i, k in enumerate(kernels)]
            extra = [f"bK{i} " + _bridge.bounded_factor(f"bK{i}", "hmeas", "hbound")
                     for i in range(len(kernels))]
            if spec.estimand.kind == "iterated_mean":
                pair = iterated_mean_for(spec)
                assert pair is not None
                premises.append(("bZ", f"Measurable {pair[1]}"))
                extra.append("bZ")
            assert blk is not None
            den_count = blk.denominator_count if spec.estimand.kind == "expression" else 0
            for i in range(den_count):
                premises.append((f"bden{i}", f"psiDen{i} P {coord} ≠ 0"))
                extra.append(f"bden{i}")
            psi_fn = f"fun Q : Measure {space} => psiFun Q {coord}"
            cand_l2 = f"(candidate P {coord} hh{lin_args}).toL2ZeroMean"
            final_prop = _bridge.final_clause(psi_fn, f"({deriv_top})", cand_l2, premises)
            final_proof = _bridge.final_clause_proof(
                psi_fn, deriv_top, cand_l2, f"eif_clause P {coord} hh{lin_args}",
                "hsecond", [name for name, _ in premises], " ".join(extra))
            headline = (NL + BOUNDED_PATH_DOC + NL
                        + f"theorem autoeif_certificate {sig}{headline_extra} :" + NL
                        + eif_stmt + NL
                        + "    ∧ (" + conj_prop + ")" + NL
                        + "    ∧ (" + final_prop + ") := by" + NL
                        + f"  refine ⟨eif_clause P {coord} hh{lin_args}," + NL
                        + "    AutoEIF.BoundedScorePath.and_of_imp ?_ ?_⟩" + NL
                        + NL.join("  · " + ln if i == 0 else "    " + ln
                                  for i, ln in enumerate(conj_proof.split(NL))) + NL
                        + "  · intro hsecond" + NL
                        + NL.join("    " + ln for ln in final_proof.split(NL)) + NL)
            expected = target_derivative_contract(spec, candidate, repr_ir).expected_type
        elif strong:
            headline = (NL + STRONG_DOC + NL
                        + f"theorem autoeif_certificate {sig}{headline_extra} :" + NL
                        + eif_stmt + NL
                        + "    ∧ " + conj_prop + " := by" + NL
                        + f"  refine ⟨eif_clause P {coord} hh{lin_args}, ?_⟩" + NL
                        + NL.join("  " + ln for ln in conj_proof.split(NL)) + NL)
            expected = (target_derivative_contract(spec, candidate, repr_ir).expected_type
                        if prove_target_derivative and spec is not None else "")
        else:
            headline = (NL + PLAIN_DOC + NL
                        + f"theorem autoeif_certificate {sig} :" + NL
                        + eif_stmt + " :=" + NL
                        + f"  eif_clause P {coord} hh{lin_args}" + NL)
            expected = representer_expected_type(spec, candidate, representer=repr_ir,
                                                 rendering=context)
        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe() if spec else source_description,
            model=spec.model.describe() if spec else model_description,
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        header = _header_with(prelude, header_imports)
        repr_doc = """/-- The Riesz representer `h` of the estimand's derivative, rendered from the
canonical IR. Built from the ESTIMAND, never from the candidate — this is what
keeps `dψ` from being defined in terms of the object it is meant to certify. -/"""
        if strong:
            eif_doc = """/-- The influence-function clause: the candidate represents `dψ` on `T = ⊤`.

Half of the certificate. On its own it is a statement about whatever `hRepr`
happens to be; what makes it a statement about the DECLARED estimand is the
second clause of `autoeif_certificate` below. -/"""
        else:
            # The plain headline is this clause alone: there is no second clause
            # to point to, and what ties `hRepr` to the estimand is the audit's
            # outside binding (`representer_hrepr_binding`).
            eif_doc = """/-- The influence-function clause: the candidate represents `dψ = ⟪hRepr, ·⟫`
on `T = ⊤`. The audit binds `hRepr`, outside this file, to the representer
rendered from the estimand. -/"""
        if compiled:
            repr_doc = """/-- The compiled representer, frozen and rendered from its own canonical IR.
It is retained before candidate overrides or projection. This definition does
not assert or prove that it is the derivative of the input target. -/"""
            eif_doc = """/-- The candidate represents the separately bound compiled derivative on the
full nonparametric tangent space. No Lean proof of Ψ → DΨ is claimed. -/"""
        if prove_target_derivative:
            eif_doc = """/-- The candidate-relative-to-derivative clause. The headline also proves
the INPUT target's derivative along the specified local bounded affine paths. -/"""
        if shared_form:
            hform_have = f"    have hform := candidate_form P {coord}{lin_args}"
            coe_close = ("  rw [mul_one]\n"
                         f"  exact congrFun (candidate_form P {coord}{lin_args}) ω")
        else:
            hform_have = f'''    have hform : ({raw_term})
        = fun ω => hRepr P {coord} ω - ∫ ω', hRepr P {coord} ω' ∂P := by
      funext ω
      simp only [hRepr]{lin_rw}{close}'''
            coe_close = f"  simp only [candidate, hRepr]{lin_rw_coe}{close_coe}"
        body = f'''{prov}
{header}
{repr_doc}
noncomputable def hRepr (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) : {space} → ℝ :=
  {h_term}

{functional_block}
{lin_source}
/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P){lin_hyps} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
{hform_have}
    rw [hform]
    exact hh.sub (memLp_const _)
  mean_zero := by
{hform_have}
    have hint : Integrable (hRepr P {coord}) P := hh.integrable (by norm_num)
    rw [hform, integral_sub hint (integrable_const _)]
    simp

/-- The candidate's L² class is `h − (∫h)·1`. -/
theorem candidate_coe (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P){lin_hyps} :
    ((candidate P {coord} hh{lin_args}).toL2ZeroMean : Lp ℝ 2 P)
      = hh.toLp (hRepr P {coord}) - (∫ ω, hRepr P {coord} ω ∂P) • oneL2 P := by
  have h : ((candidate P {coord} hh{lin_args}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate P {coord} hh{lin_args}).memLp2.toLp
          (candidate P {coord} hh{lin_args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate P {coord} hh{lin_args}).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hh.toLp (hRepr P {coord}))
      ((∫ ω, hRepr P {coord} ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, hRepr P {coord} ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3]
{coe_close}

/-- The pathwise derivative `dψ(g) = ⟪h, g⟫ = ∫ h·g dP`, as a continuous linear
functional on the tangent space. Bounded because `h ∈ L²(P)`. -/
noncomputable def deriv (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {coord}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)
{bridge_block}
{eif_doc}
theorem eif_clause (P : Measure {space}) [IsProbabilityMeasure P]
    ({coord} : {space} → ℝ) (hh : MemLp (hRepr P {coord}) 2 P){lin_hyps} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P {coord} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P {coord} hh{lin_args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe P {coord} hh{lin_args}
  show inner ℝ ((candidate P {coord} hh{lin_args}).toL2ZeroMean)
      ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate P {coord} hh{lin_args}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate P {coord} hh{lin_args}).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring
{headline}
#print axioms autoeif_certificate

end AutoEIF.Generated
'''
        statement_names: Tuple[str, ...] = ()
        if prove_target_derivative and spec is not None:
            contract = target_derivative_contract(spec, candidate, repr_ir)
            bindings = contract.bindings
            statement_names = contract.statement_names
        elif compiled:
            bindings = (
                representer_candidate_binding(spec, candidate, representer=repr_ir,
                                              rendering=context),
                representer_deriv_binding(spec, candidate, representer=repr_ir,
                                          rendering=context),
                representer_hrepr_binding(spec, representer=repr_ir, candidate=candidate,
                                          rendering=context),
            )
        else:
            # Named routes bind the candidate, `hRepr` and `deriv` from the specification.
            bindings = (representer_candidate_binding(spec, candidate),
                        representer_hrepr_binding(spec),
                        representer_deriv_binding(spec, candidate))
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=expected,
            # The candidate, bound by structure rather than by name. The audit
            # elaborates `(candidate …).raw = <this term> := rfl` outside the
            # artifact, so a `candidate` that is not the IR-rendered formula the
            # report displays cannot pass, whatever the comment header says.
            candidate_binding=bindings,
            statement_names=statement_names,
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all of L²₀(P).",
                "The representer h of the estimand's derivative is square-integrable "
                "under P (MemLp h 2 P); this is what makes g ↦ ∫ h·g dP a bounded "
                "linear functional on the tangent space.",
                # The same hypothesis, stated for THIS estimand: the moment
                # order it demands is not visible from "h ∈ L²" alone (the
                # third moment needs E[Y⁶] < ∞, not merely E[|Y|³] < ∞).
                f"For this estimand h(O) = {_readable(repr_ir)}"
                + (f", where {', '.join(_observation_names(repr_ir))} denote the "
                   "coordinates of O" if _observation_names(repr_ir) else "")
                + " and E[·] is the expectation under P; so the hypothesis is "
                f"E_P[({_readable(repr_ir)})²] < ∞.",
            ) + lin.assumptions + ((
                "Target-derivative clause: for every bounded measurable score g with "
                "∫ g dP = 0 and bound M, with the moment integrands of the target and of "
                "its derivative, and their products with g, P-integrable, the path "
                "dP_t = (1 + t g) dP is a probability measure dominated by P for "
                "|t| < 1/M. This covers that path class, not all QMD paths.",
            ) if prove_target_derivative else ()) + (
                ("The denominator is non-zero at P: B(P) ≠ 0. This is the "
                 "condition under which the ratio functional is defined and "
                 "pathwise differentiable at P; the representer divides by it, "
                 "and the generated theorem binds it as the hypothesis `hden` "
                 "because `ring` cannot cancel a denominator without it.",)
                if spec is not None and spec.estimand.kind in ("ratio_of_means",
                                          "ratio_of_polynomials") else ()
            ) + (
                (f"Each of the {blk.denominator_count} original source quotient "
                 "denominators is nonzero at P. The Lean theorem quantifies "
                 "over these conditions explicitly as psiDen0 through "
                 f"psiDen{blk.denominator_count - 1} nonzero at P; no numerical "
                 "baseline value is assumed.",)
                if (prove_target_derivative and blk is not None
                    and spec is not None and spec.estimand.kind == "expression"
                    and blk.denominator_count) else ()
            ),
            # Computed above: `LINEAR_SCOPE` when Ψ was defined in Lean and
            # its derivative proved, otherwise the representer-only scope.
            scope=route_scope,
            candidate_sha=candidate_hash(candidate),
        )


class ExpressionRepresenterFullTangent(RepresenterFullTangent):
    """The centering certificate, relative to a frozen compiler IR.

    Admission checks syntax and model scope only. In particular, it never
    compares the candidate with the representer to decide correctness.
    """

    name = "expression_representer_full_tangent"
    takes_compiled_derivative = True
    description = (
        "Polynomial expression programs on the nonparametric model: candidate "
        "representation and membership relative to the frozen compiled derivative."
    )
    proof_latex = (
        r"Let $h$ be the separately bound, frozen compiler representer, with "
        r"$h\in L^2(P)$. Define $D_h(s)=\langle h,s\rangle$. Integral linearity "
        r"and algebra prove that the rendered candidate is $\varphi=h-E_P[h]$. "
        r"For $s\in L^2_0(P)$, $\langle\varphi,s\rangle=\langle h,s\rangle$; "
        r"also $\varphi\in L^2_0(P)$. StatLean's full-tangent theorem therefore "
        r"certifies the candidate relative to $D_h$. No Lean proof that $D_h$ "
        r"is the derivative of the input target is claimed."
    )

    @staticmethod
    def _target_reason(spec: ProblemSpec) -> str:
        if spec.estimand.kind != "expression":
            return ("this route covers only estimands written as an expression program "
                    f"(estimand kind {spec.estimand.kind!r} is not one)")
        if spec.model.kind != "nonparametric":
            return "expression certificates require the nonparametric model"
        program = spec.estimand.params["program"]
        # Inspect unsimplified syntax, including definitions: a denominator can
        # disappear from compiler output without making the target defined.
        stack = [program.body] + [body for _, body in program.definitions]
        while stack:
            node = stack.pop()
            if node.op in {"root", "parameter"}:
                return "root selection, defining relations and nonzero Jacobians have no encoded proof in this release"
            if node.op == "conditional_expectation":
                return "conditional expectations have no expression centering proof in this release"
            if node.op == "div":
                return "general division needs target-domain obligations not encoded in this release"
            if node.op == "pow" and node.power < 0:
                return "negative powers need target-domain obligations not encoded in this release"
            stack.extend(node.args)
        return ""

    @staticmethod
    def _ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
        return ExpressionRepresenterFullTangent._bounded_ir_reason(spec, node, label)

    @staticmethod
    def _bounded_ir_reason(spec: ProblemSpec, node: IRNode, label: str, *,
                           fixed_step: bool = False,
                           inverse_denominator: Optional[IRNode] = None) -> str:
        stack = [node]
        while stack:
            current = stack.pop()
            if fixed_step and isinstance(current, Step):
                from .functional_codegen import fixed_observation_kernel_reason

                reason = fixed_observation_kernel_reason(current, spec.model.observation)
                if reason:
                    return f"{label}: {reason}"
                continue
            if not isinstance(current, (Const, Obs, Add, Mul, Pow, Expectation)):
                return f"{label} contains unsupported IR {type(current).__name__}"
            if isinstance(current, Pow) and current.exp < 0:
                # Only the declared source mean's two quotient-rule powers
                # are supported, under the outer nonzero condition.
                if (inverse_denominator is None or current.exp not in (-1, -2)
                        or current.base.serialize() != inverse_denominator.serialize()):
                    return f"{label} contains a negative power with no encoded domain obligation"
            if isinstance(current, Obs) and current.name not in spec.model.observation:
                return f"{label} mentions undeclared observation coordinate {current.name!r}"
            stack.extend(current.children())
        return ""

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return not (self._target_reason(spec) or self._ir_reason(spec, candidate, "candidate"))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (self._target_reason(spec) or self._ir_reason(spec, candidate, "candidate")
                or "route not applicable")

    def compiled_derivative_unsupported_reason(
            self, spec: ProblemSpec, candidate: IRNode, derivative: Optional[IRNode]) -> str:
        reason = self._target_reason(spec) or self._ir_reason(spec, candidate, "candidate")
        if reason:
            return reason
        if derivative is None:
            return "no compiled derivative was retained; the candidate is not a fallback representer"
        return self._ir_reason(spec, derivative, "compiled derivative")

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise ValueError("a separately retained compiled derivative is required; "
                         "call generate_with_derivative(spec, candidate, derivative)")

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        reason = self.compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if reason:
            raise ValueError(reason)
        if derivative is None:  # defensive narrowing; no candidate fallback
            raise ValueError("no compiled derivative was supplied")
        return self._generate_representer(spec, candidate, derivative, compiled=True)

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return ("the candidate was not proved to be the centered frozen compiled derivative; "
                "either it is incorrect or the integral-linearity proof does not "
                "cover its algebraic form")


class ExpressionTargetDerivativeFullTangent(ExpressionRepresenterFullTangent):
    """Explicit opt-in only: source derivative plus the EIF clause.

    Absent from the default route registry. This certifies the
    named bounded-score affine path class, not every model/QMD path.
    """

    name = "expression_target_derivative_full_tangent"

    def __init__(self, *, selected_bindings: Optional[SelectedBindings] = None,
                 selected_binding_error: str = "") -> None:
        # A per-invocation immutable snapshot, never a mutable symbol registry
        # or a mathematical interpretation reconstructed from display names.
        self._selected_bindings = selected_bindings
        self._selected_binding_error = selected_binding_error

    description = (
        "Compositions of current-P moments, arithmetic and source-guarded ratios, "
        "plus bounded conditional squares with current-P "
        "or finite fixed-law averaging: source-bound derivative on "
        "legal bounded mean-zero affine paths and candidate EIF relative to it."
    )
    proof_latex = (
        r"The original source $\Psi$ is differentiated along $dP_t=(1+t s)dP$ "
        r"for bounded measurable mean-zero scores. For $|t|<1/M$ this is a "
        r"probability measure dominated by $P$, with $P_0=P$. The headline "
        r"proves $\frac{d}{dt}\Psi(P_t)|_0=D_h(s)$ and, separately, that the "
        r"actual candidate is the centered $L^2$ representer of $D_h$. The "
        r"source, frozen compiler derivative and candidate are independently "
        r"bound. No claim about all QMD paths is made."
    )

    @staticmethod
    def _target_reason(spec: ProblemSpec) -> str:
        from .trajectory_source_codegen import (
            is_trajectory_family,
            trajectory_source_reason,
        )

        # The trajectory policy-value family. `is_trajectory_family` tests the
        # typed estimand kind and nothing else -- no benchmark identifier, no
        # row -- and that kind is exclusive, so no other family's predicate
        # matches it. Supportedness is answered separately by
        # `trajectory_source_reason`, which refuses every horizon whose
        # engine-to-library source equivalence is not proved.
        if is_trajectory_family(spec):
            return trajectory_source_reason(spec)
        from .conditional_target_codegen import (
            contains_conditional,
            fixed_q_source_reason,
            source_reason,
            uses_fixed_law,
        )
        from .functional_codegen import (
            NAMED_SOURCE_KINDS,
            _expression_shape_reason,
            named_source_reason,
        )
        from .selected_reference_codegen import (
            selected_reference_source_reason,
            uses_selected_reference,
        )

        if uses_selected_reference(spec):
            return selected_reference_source_reason(spec)
        if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
            from .selected_target_codegen import (
                SelectedSourceUnsupported,
                selected_source_for,
            )

            try:
                selected_source_for(spec)
            except SelectedSourceUnsupported as exc:
                return str(exc)
            return ""
        # Fixed-Q templates alpha-rename every source coordinate. Return before
        # the current-P template's reserved-name guard below.
        if uses_fixed_law(spec):
            return fixed_q_source_reason(spec)
        if spec.estimand.kind in NAMED_SOURCE_KINDS:
            reason = named_source_reason(spec)
        elif contains_conditional(spec):
            reason = source_reason(spec)
        elif spec.estimand.kind == "expression":
            # Only this opt-in source-derivative route admits scalar quotients.
            # Its source proof supplies one Lean nonzero hypothesis for each
            # original denominator. The representer-only route refuses
            # them, since it does not establish that domain.
            reason = _expression_shape_reason(spec)
        else:
            reason = (ExpressionRepresenterFullTangent._target_reason(spec)
                      or _expression_shape_reason(spec))
        if reason:
            return reason
        return ""

    @staticmethod
    def _ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
        from .trajectory_source_codegen import (
            is_trajectory_family,
            trajectory_ir_reason,
        )

        if is_trajectory_family(spec):
            return trajectory_ir_reason(spec, node, label)
        from .conditional_target_codegen import (
            contains_conditional,
            fixed_q_ir_reason,
            ir_reason,
            uses_fixed_law,
        )
        from .selected_reference_codegen import (
            selected_reference_ir_reason,
            uses_selected_reference,
        )

        if uses_selected_reference(spec):
            return selected_reference_ir_reason(spec, node, label)
        if uses_fixed_law(spec):
            return fixed_q_ir_reason(spec, node, label)
        if contains_conditional(spec):
            return ir_reason(spec, node, label)
        if spec.estimand.kind == "expression":
            def has_free_observation(term: IRNode) -> bool:
                if isinstance(term, Obs):
                    return True
                if isinstance(term, Expectation):
                    return False
                return any(has_free_observation(child) for child in term.children())

            stack = [node]
            while stack:
                current = stack.pop()
                if not isinstance(current, (Const, Obs, Add, Mul, Pow, Expectation)):
                    return f"{label} contains unsupported IR {type(current).__name__}"
                if isinstance(current, Pow) and current.exp < 0:
                    # A source quotient may compile into inverse moment
                    # factors. Observation-dependent inverse kernels need a
                    # separate pointwise domain/integrability theorem.
                    if has_free_observation(current.base):
                        return (f"{label} contains an observation-dependent "
                                "negative power with no encoded domain obligation")
                if isinstance(current, Obs) and current.name not in spec.model.observation:
                    return (f"{label} mentions undeclared observation coordinate "
                            f"{current.name!r}")
                stack.extend(current.children())
            return ""
        from .functional_codegen import NAMED_SOURCE_KINDS, linear_kernel_for

        linear = linear_kernel_for(spec) if spec.estimand.kind in NAMED_SOURCE_KINDS else None
        inverse_denominator = (denominator_for(spec)
                               if spec.estimand.kind == "ratio_of_means" else None)
        return ExpressionRepresenterFullTangent._bounded_ir_reason(
            spec, node, label, fixed_step=linear is not None and isinstance(linear.kernel, Step),
            inverse_denominator=inverse_denominator)

    def _selected_ir_reason(self, node: IRNode, label: str) -> str:
        from .selected_target_codegen import (
            SelectedSourceUnsupported,
            selected_ir_view,
            validate_selected_ir,
        )

        if self._selected_binding_error:
            return f"{label}: {self._selected_binding_error}"
        if self._selected_bindings is None:
            return "the selected-source route requires frozen actual declarations"
        try:
            validate_selected_ir(self._selected_bindings,
                                 selected_ir_view(self._selected_bindings, node))
        except SelectedSourceUnsupported as exc:
            return f"{label}: {exc}"
        return ""

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .selected_reference_codegen import uses_selected_reference

        if uses_selected_reference(spec):
            return not (self._target_reason(spec)
                        or self._ir_reason(spec, candidate, "candidate"))
        if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
            return not (self._target_reason(spec)
                        or self._selected_ir_reason(candidate, "candidate"))
        return super().applies(spec, candidate)

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .selected_reference_codegen import uses_selected_reference

        if uses_selected_reference(spec):
            return (self._target_reason(spec)
                    or self._ir_reason(spec, candidate, "candidate")
                    or "route not applicable")
        if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
            return (self._target_reason(spec)
                    or self._selected_ir_reason(candidate, "candidate")
                    or "route not applicable")
        return super().why_not(spec, candidate)

    def compiled_derivative_unsupported_reason(
            self, spec: ProblemSpec, candidate: IRNode, derivative: Optional[IRNode]) -> str:
        from .conditional_target_codegen import contains_conditional, uses_fixed_law
        from .functional_codegen import (
            NAMED_SOURCE_KINDS,
            expression_unsupported_reason,
            named_source_unsupported_reason,
        )
        from .selected_reference_codegen import uses_selected_reference
        from .trajectory_source_codegen import (
            is_trajectory_family,
            trajectory_ir_reason,
            trajectory_source_reason,
        )

        if is_trajectory_family(spec):
            if derivative is None:
                return ("no compiled derivative was retained; the candidate is not "
                        "a fallback representer")
            return (trajectory_source_reason(spec)
                    or trajectory_ir_reason(spec, candidate, "candidate")
                    or trajectory_ir_reason(spec, derivative, "compiled derivative"))
        if uses_selected_reference(spec):
            if derivative is None:
                return ("no compiled derivative was retained; the candidate is not "
                        "a fallback representer")
            return (self._target_reason(spec)
                    or self._ir_reason(spec, candidate, "candidate")
                    or self._ir_reason(spec, derivative, "compiled derivative"))
        if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
            if derivative is None:
                return "no compiled derivative was retained; the candidate is not a fallback representer"
            return (self._target_reason(spec)
                    or self._selected_ir_reason(candidate, "candidate")
                    or self._selected_ir_reason(derivative, "compiled derivative"))
        reason = super().compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if (reason or spec.estimand.kind == "mar_mean"
                or uses_fixed_law(spec) or contains_conditional(spec)):
            return reason
        if spec.estimand.kind in NAMED_SOURCE_KINDS:
            return named_source_unsupported_reason(spec, derivative, candidate)
        return expression_unsupported_reason(spec, derivative, candidate)

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        reason = self.compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if reason:
            raise ValueError(reason)
        if derivative is None:
            raise ValueError("no compiled derivative was supplied")
        from .trajectory_source_codegen import (
            generate_trajectory_artifact,
            is_trajectory_family,
        )

        # The trajectory family's artifact reuses the one-stage route's own
        # `policy_value_codegen.body` VERBATIM and adds the source clause and a
        # separate conjoined headline, so the trajectory certificate shares the
        # one-stage route's proof body byte for byte.
        if is_trajectory_family(spec):
            return generate_trajectory_artifact(spec, candidate, derivative)
        from .selected_reference_codegen import (
            generate_selected_reference_artifact,
            uses_selected_reference,
        )

        if uses_selected_reference(spec):
            return generate_selected_reference_artifact(spec, candidate, derivative)
        if spec.estimand.kind == "mar_mean" or selected_source_supported(spec):
            from .selected_certificate_codegen import generate_selected_artifact

            if self._selected_bindings is None:
                raise ValueError("the selected-source route requires frozen actual declarations")
            contract = target_derivative_contract(
                spec, candidate, derivative, selected_bindings=self._selected_bindings)
            return generate_selected_artifact(
                spec, candidate, derivative, self._selected_bindings, contract)
        from .conditional_target_codegen import (
            contains_conditional,
            generate_conditional_artifact,
            generate_fixed_q_conditional_artifact,
            uses_fixed_law,
        )

        if uses_fixed_law(spec):
            return generate_fixed_q_conditional_artifact(spec, candidate, derivative)
        if contains_conditional(spec):
            return generate_conditional_artifact(spec, candidate, derivative)
        return self._generate_representer(
            spec, candidate, derivative, compiled=True, prove_target_derivative=True)

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return ("the source-derivative bridge or candidate-centering proof did not "
                "check; the source, immutable derivative and candidate remain "
                "separately bound, and no weaker route is substituted")


#: The observed-data measure the MAR theorem is stated at. Written once: it
#: appears many times in the headline's type and a single typo in one of them
#: would make the witness fail for a reason that has nothing to do with the
#: binding it is supposed to check.
_MAR_P = "(marObsMeasure Q r)"


def _mar_level(spec: ProblemSpec) -> Fraction:
    return (spec.estimand.params["level"]
            if spec.estimand.kind == "potential_outcome_mean" else Fraction(1))


def _mar_coords(params, *, explicit: bool, psi: str = "ψ") -> CoordMap:
    """How the MAR adapter spells AutoEIF's atoms in StatLean's `MARObs X`.

    ``explicit=False`` is the artifact's own spelling, through its named
    `coordOut`/`coordTrt`/`coordCov` definitions. ``explicit=True`` spells the
    same atoms as StatLean's field accessors directly; the outside equations use
    it, so they also pin what those three definitions unfold to.
    """
    out_name, ind_name, cov_name = params
    obs = ({out_name: "({o}.ry)", cov_name: "({o}.x)", ind_name: "(ind {o}.r)"}
           if explicit else
           {out_name: "(coordOut {o})", cov_name: "(coordCov {o})",
            ind_name: "(coordTrt {o})"})
    return CoordMap(
        obs=obs,
        nuisance={"pi": "(π {args})", "mu1": "(m {args})",
                  "pi1": "(π {args})", "m1": "(m {args})"},
        param={"psi_plug": psi, "psi_1": psi},
    )


def mar_representer_for(spec: ProblemSpec, params=None):
    """The compiled derivative's representer for the MAR arm, from the ESTIMAND.

    `h = 1{R=a}/π(Z)·(Y − m(Z)) + m(Z)` at the declared level -- the same
    arm representer the contrast route uses, so it never sees a candidate.
    """
    params = params or MARMeanLibraryAdapter()._arm_params(spec)
    if params is None:
        return None
    out_name, ind_name, cov_name = params
    summands, _psi = _arm_representer(out_name, ind_name, cov_name, _mar_level(spec))
    return Add(summands)


#: The candidate binders of the MAR adapter's `candidate` definition.
_MAR_CAND_BINDERS = (
    "(P : Measure (MARObs X)) [IsProbabilityMeasure P]\n"
    "    (π m : X → ℝ) (hπ : ∀ o : MARObs X, π o.x ≠ 0)\n"
    "    (hProp : MARPropensity π P)\n"
    "    (hLp : MemLp (marMean_eif π m (marMean_Ψ π P)) 2 P)\n"
    "    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π P)) 2 P)\n"
    "    (hLp_coar : MemLp (marMean_coarseningScore π "
    "(fun x => m x - marMean_Ψ π P)) 2 P)\n"
    "    (hm_int : Integrable (fun o : MARObs X => m o.x) P)\n"
    "    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) P)"
)


def mar_candidate_binding(spec: ProblemSpec, candidate: IRNode, params=None) -> str:
    """`(candidate …).raw` IS the IR term, in StatLean's own coordinates.

    Rendered with the field accessors (`o.ry`, `ind o.r`, `o.x`) rather than the
    artifact's `coordOut`/`coordTrt`/`coordCov`, and with the centring scalar as
    StatLean's `marMean_Ψ π P`, so one `rfl` pins the candidate, the coordinate
    correspondence and the centring together.
    """
    params = params or MARMeanLibraryAdapter()._arm_params(spec)
    if params is None:
        return ""
    term = lean_lambda(candidate, binder="o",
                       coords=_mar_coords(params, explicit=True,
                                          psi="(marMean_Ψ π P)"))
    return (
        "∀ {X : Type*} [MeasurableSpace X] " + _MAR_CAND_BINDERS + ",\n"
        "  (candidate P π m hπ hProp hLp hLp_ipw hLp_coar hm_int hInt_weight).raw"
        f"\n    = {term}"
    )


def mar_hrepr_binding(spec: ProblemSpec, scale: str = "", params=None) -> str:
    """`hReprMAR` IS the compiled representer, in StatLean's own coordinates.

    The headline's second conjunct proves the library's derivative is
    `⟪hReprMAR, ·⟫` on the observed tangent space; this equation is what makes
    that the COMPILED derivative rather than whatever the artifact named
    `hReprMAR`. ``scale`` exists only for the refusal test.
    """
    params = params or MARMeanLibraryAdapter()._arm_params(spec)
    h = mar_representer_for(spec, params)
    if h is None:
        return ""
    term = lean_lambda(h, binder="o", coords=_mar_coords(params, explicit=True))
    if scale:
        term = f"fun o => ({scale} : ℝ) * ({term}) o"
    return ("∀ {X : Type*} [MeasurableSpace X] (π m : X → ℝ),\n"
            f"  hReprMAR π m = {term}")


def mar_expected_type(spec: ProblemSpec) -> str:
    """The MAR adapter's headline ∀-type.

    LIMITATION: the witness is weaker here than for other routes. This route's headline binders do not vary with the specification: every
    problem it accepts — `mar_mean`, and `potential_outcome_mean` at level 1 —
    produces the same ∀-type, because the declared coordinate names are bound to
    StatLean's fields by `coordOut`/`coordTrt`/`coordCov` inside the file rather
    than appearing in the theorem's type. So this witness pins the SHAPE (the
    observed-data measure, the coarsening tangent space, the derivative of the
    clipped extension, and AutoEIF's own `candidate`) and catches template drift;
    it does not, by itself, tie the statement to the declared arm. `armIndicator`
    is what does that, and it is a theorem in the certificate that is false at
    any level but 1.

    Written out here rather than spliced from the proof template: name
    resolution is the only thing a self-referential type can establish.

    Fully qualified `ProbabilityTheory.*` because the typed witness is appended
    AFTER the file's `end`, outside the `open ProbabilityTheory in` that scopes
    the theorem itself; `Kernel` alone would not resolve there.
    """
    if MARMeanLibraryAdapter()._arm_params(spec) is None:
        return ""
    return (
        "∀ {X : Type*} [MeasurableSpace X] (Q : Measure (X × ℝ)) "
        "[IsProbabilityMeasure Q]\n"
        "    (r : ProbabilityTheory.Kernel (X × ℝ) Bool) "
        "[ProbabilityTheory.IsMarkovKernel r]\n"
        "    (π m : X → ℝ)\n"
        "    (hπr : MARResponseKernel π r)\n"
        "    (hπ : ∀ o : MARObs X, π o.x ≠ 0)\n"
        f"    (hProp : MARPropensity π {_MAR_P})\n"
        f"    (hReg : MARRegression π m {_MAR_P})\n"
        f"    (hVar : MARVariance π {_MAR_P})\n"
        f"    (hLp : MemLp (marMean_eif π m (marMean_Ψ π {_MAR_P})) 2 {_MAR_P})\n"
        f"    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π {_MAR_P})) 2 {_MAR_P})\n"
        "    (hLp_coar : MemLp\n"
        f"      (marMean_coarseningScore π (fun x => m x - marMean_Ψ π {_MAR_P})) 2\n"
        f"      {_MAR_P})\n"
        f"    (hLp_bm : MemLp (marMean_coarseningScore π m) 2 {_MAR_P})\n"
        f"    (hm_int : Integrable (fun o : MARObs X => m o.x) {_MAR_P})\n"
        "    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) "
        f"{_MAR_P})\n"
        "    (h_ipwMeas : Measurable (fun o : MARObs X => ind o.r * o.ry / π o.x))\n"
        "    (C : ℝ)\n"
        f"    (h_ipwBddAE : ∀ᵐ o ∂{_MAR_P}, |ind o.r * o.ry / π o.x| ≤ C),\n"
        f"  Pathwise.IsEfficientInfluenceFunction {_MAR_P} (marObservedTangent Q r)\n"
        "    (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative\n"
        f"    (candidate {_MAR_P} π m hπ hProp hLp hLp_ipw hLp_coar\n"
        "      hm_int hInt_weight).toL2ZeroMean\n"
        # The library's derivative IS the compiled one on this tangent space.
        f"  ∧ ∀ (hh : MemLp (hReprMAR π m) 2 {_MAR_P}) (g : ↥(marObservedTangent Q r)),\n"
        "    (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative g\n"
        "      = inner ℝ (hh.toLp (hReprMAR π m))\n"
        "          (((g : ↥(AsymptoticStatistics.Core.Hilbert.L2ZeroMean "
        f"{_MAR_P})) : Lp ℝ 2 {_MAR_P}))"
    )


class SelectedCompositionCore(Route):
    """Core EIF certificate for selected-mean expression programs.

    The mandatory core claim of ``docs/trust-model.md``: relative to the
    separately retained compiled derivative (compiled Ψ → DΨ), the actual
    candidate is centered, square integrable through the retained derivative,
    a.e. equal to the selected source gradient, and the efficient influence
    function on the full nonparametric tangent. Lean proves those facts.

    Raw counting compiler IR reaches the proof through the selected
    normalization (:mod:`.selected_raw_normalization`), a symbolic step outside
    Lean; its provenance is
    recorded by the pipeline and never reported as Lean-proved. The optional
    stronger source-derivative claim is ``ExpressionTargetDerivativeFullTangent``
    and is neither required nor attempted here.

    Instantiated by the pipeline with the frozen declaration snapshot; it is not
    in the default registry, because admission needs that snapshot.
    """

    name = "selected_composition_core"
    takes_compiled_derivative = True
    description = (
        "Selected-mean expression programs (constants, +, -, * of fixed-event selected "
        "means): candidate EIF relative to the retained compiled derivative on T = L²₀(P)."
    )
    proof_latex = (
        r"Let $h$ be the separately retained compiled derivative, assumed in $L^2(P)$, "
        r"and $D_h(s)=\langle h,s\rangle$. Each selected leaf's uncentered representer "
        r"has mean equal to the leaf value by conditional-expectation calculus; the "
        r"source gradient is the program's linearization of these leaves and is "
        r"mean zero. Lean proves that $h$ and the candidate equal this gradient "
        r"$P$-a.e., so the candidate is $h$ as an element of $L^2_0(P)$ and is the "
        r"efficient influence function of $D_h$ on the full tangent. No Lean proof "
        r"that $D_h$ is the derivative of $\Psi$ is claimed."
    )

    def __init__(self, *, selected_bindings: Optional[SelectedBindings] = None,
                 selected_binding_error: str = "") -> None:
        self._selected_bindings = selected_bindings
        self._selected_binding_error = selected_binding_error

    def _reason(self, spec: ProblemSpec, node: Optional[IRNode], label: str) -> str:
        from .selected_target_codegen import (
            SelectedSourceUnsupported,
            selected_ir_view,
            validate_selected_ir,
        )

        if spec.estimand.kind != "expression" or spec.model.kind != "nonparametric":
            return "the core selected route covers nonparametric expression programs"
        if not selected_source_supported(spec):
            return "the expression program is not a composition of fixed-event selected means"
        if self._selected_binding_error:
            return f"{label}: {self._selected_binding_error}"
        if self._selected_bindings is None:
            return "the selected-source route requires frozen actual declarations"
        if node is None:
            return "no compiled derivative was retained; the candidate is not a fallback representer"
        try:
            validate_selected_ir(self._selected_bindings,
                                 selected_ir_view(self._selected_bindings, node))
        except SelectedSourceUnsupported as exc:
            return f"{label}: {exc}"
        return ""

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return not self._reason(spec, candidate, "candidate")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return self._reason(spec, candidate, "candidate") or "route not applicable"

    def compiled_derivative_unsupported_reason(
            self, spec: ProblemSpec, candidate: IRNode, derivative: Optional[IRNode]) -> str:
        return (self._reason(spec, candidate, "candidate")
                or self._reason(spec, derivative, "compiled derivative"))

    def contract(self, spec: ProblemSpec, candidate: IRNode,
                 derivative: IRNode) -> TargetDerivativeContract:
        from .selected_target_codegen import selected_core_contract

        if self._selected_bindings is None:
            raise ValueError("the selected-source route requires frozen actual declarations")
        return selected_core_contract(spec, candidate, derivative, self._selected_bindings)

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise ValueError("a separately retained compiled derivative is required; "
                         "call generate_with_derivative(spec, candidate, derivative)")

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        from .selected_certificate_codegen import generate_selected_artifact

        reason = self.compiled_derivative_unsupported_reason(spec, candidate, derivative)
        if reason:
            raise ValueError(reason)
        assert derivative is not None and self._selected_bindings is not None
        return generate_selected_artifact(
            spec, candidate, derivative, self._selected_bindings,
            self.contract(spec, candidate, derivative), core_only=True)

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return ("the candidate or retained derivative was not proved equal, P-a.e., to the "
                "selected source gradient; either it is incorrect or the field algebra "
                "does not cover its form")


class MARMeanLibraryAdapter(Route):
    """Library-theorem adapter for the MAR / AIPW mean.

    StatLean already proves `marMean_isEIF` for this model. This route does NOT
    re-prove it; it *connects* AutoEIF's candidate to it. The mathematical
    content is StatLean's, the candidate is AutoEIF's, and the join between them
    is a **proved** pointwise identity

        autoeifRaw π m ψ = marMean_eif π m ψ

    discharged by `field_simp; ring` under `π(X) ≠ 0`. Nothing is assumed about
    the candidate's correctness: had AutoEIF derived a different expression, that
    equality would simply fail to compile and no certificate would be issued.

    An *adapter*: it certifies the exact generated candidate against an
    existing library theorem, but it is not a
    general proof schema the way `representer_full_tangent` is — it applies only
    where a matching library theorem exists.

    Requires the pinned MARMean modules to be compiled locally
    (`lean/scripts/build_pinned.sh`), because the prebuilt oleans for that part
    of StatLean do not match the pinned revision.
    """

    name = "mar_mean_library_adapter"

    #: THREE modules, for a certificate with ONE import line.
    #:
    #: The certificate imports `…MARMean.EIF`. `Tangent` and `Model` are its
    #: transitive dependencies at the pinned revision, and `Tangent` is the one
    #: that matters: `MARResponseKernel`, `marObsMeasure` and
    #: `marObservedTangent` — the three identifiers the theorem statement is
    #: built from — are defined there and in nothing else. A prebuilt tree
    #: without `Tangent` would let the single import resolve and fail only at the
    #: theorem statement; declaring `Tangent` here turns that into an
    #: environment report instead of a verdict about the candidate.
    required_statlean_modules = (
        "StatLean.AsymptoticStatistics.Examples.MARMean.Model",
        "StatLean.AsymptoticStatistics.Examples.MARMean.Tangent",
        "StatLean.AsymptoticStatistics.Examples.MARMean.EIF",
    )

    proof_latex = (
        r"This case is not proved from first principles: the result is already "
        r"a theorem in the StatLean library, and what is established here is "
        r"that \emph{this} candidate is the object that theorem is about."
        "\n\n"
        r"StatLean proves that its representative is the efficient influence "
        r"function of the MAR mean over the observed-data tangent space. The "
        r"candidate derived here is shown to be pointwise equal to it --- an "
        r"algebraic identity, valid wherever the propensity is non-zero, "
        r"$\pi(X) \neq 0$ (assumed at every point). The square-integrability "
        r"and mean-zero obligations are transported along that equality, and "
        r"the library theorem is applied to the transported element."
    )
    description = (
        "MAR/AIPW mean: AutoEIF candidate proved pointwise equal to StatLean's "
        "marMean_eif, then StatLean's marMean_isEIF transported onto it."
    )

    #: `potential_outcome_mean` at level 1 is the same observed-data functional
    #: as `mar_mean`; only the parameter name for the treatment coordinate
    #: differs. Any other level is a different event and is declined by name.
    def _arm_params(self, spec: ProblemSpec):
        """(outcome, indicator-coordinate, covariate) if this route applies."""
        p = spec.estimand.params
        if spec.estimand.kind == "mar_mean":
            return p["outcome"], p["indicator"], p["covariate"]
        if (spec.estimand.kind == "potential_outcome_mean"
                and p["level"] == 1):
            return p["outcome"], p["treatment"], p["covariate"]
        return None

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return (self._arm_params(spec) is not None
                and spec.model.tangent_is_full)

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        kind = spec.estimand.kind
        if kind == "potential_outcome_mean":
            return (
                f"StatLean's marMean theorem is stated for the event "
                f"{{indicator = 1}}; this arm is at level "
                f"{spec.estimand.params['level']}. The same functional after "
                f"relabelling the indicator to its complement would qualify, "
                f"but that relabelling is not encoded"
            )
        if kind == "ate":
            return (
                "the ATE is a contrast of two arms; it is certified by the "
                "`contrast_of_arms` route, not by this one"
            )
        if kind != "mar_mean":
            return f"estimand kind {kind!r} is not 'mar_mean'"
        return "route not applicable"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        out_name, ind_name, cov_name = self._arm_params(spec)
        level = (spec.estimand.params["level"]
                 if spec.estimand.kind == "potential_outcome_mean"
                 else Fraction(1))
        # The coordinate correspondence is rendered through NAMED Lean
        # definitions rather than substituted away in Python, so the file records
        # that AutoEIF's `Y` means StatLean's `o.ry` — the OBSERVED response R·Y,
        # not the latent outcome.
        #
        # The indicator is rendered generically rather than mapped straight onto
        # `ind o.r` in Python, which would erase the arm's LEVEL from the Lean
        # file: a certificate generated for a different level would have
        # rendered identically. Rendered generically, the level survives into the
        # term and has to be discharged by `armIndicator`, which is false for
        # every level but 1.
        # The route's OWN parameters throughout (a test forces them to probe the
        # level binding; a fresh instance would decline and hide that attack).
        params = (out_name, ind_name, cov_name)
        coords = _mar_coords(params, explicit=False)
        raw_term = lean_lambda(candidate, binder="o", coords=coords)
        repr_term = lean_lambda(mar_representer_for(spec, params), binder="o",
                                coords=coords)
        level_lean = (f"({level.numerator} : ℝ)" if level.denominator == 1
                      else f"(({level.numerator} : ℝ) / ({level.denominator} : ℝ))")
        binding = f'''
/-! ## What this certificate binds

Every correspondence below is either a DEFINITION the candidate is rendered
through, or a THEOREM that has to be discharged.

    declared (AutoEIF)          StatLean `MARObs X`
    ------------------------    --------------------------------------------
    outcome    {out_name:<16}    `o.ry` — the OBSERVED response R·Y, NOT the
                                latent outcome Y
    response   {ind_name:<16}    `ind o.r ∈ {{0,1}}`
    covariate  {cov_name:<16}    `o.x`
    nuisance   π                the propensity, pinned by `MARPropensity π P`
    nuisance   m                the outcome regression, pinned by
                                `MARRegression π m P`
    centring   ψ                `marMean_Ψ π P`
    arm level  a = {str(level):<12}    the response event `{{o.r = true}}`
-/

/-- The declared outcome coordinate. StatLean's `o.ry` is the OBSERVED response
`R·Y`; `coordOut_missing` below is what makes that concrete. -/
def coordOut (o : MARObs X) : ℝ := o.ry

/-- The declared response/treatment coordinate, as a real number. -/
def coordTrt (o : MARObs X) : ℝ := ind o.r

/-- The declared covariate coordinate. -/
def coordCov (o : MARObs X) : X := o.x

/-- The treatment level this arm conditions on, read off the specification. -/
def armLevel : ℝ := {level_lean}

/-- **The arm's level, and why it is load-bearing.** AutoEIF renders its
indicator as `1{{treatment = a}}` with the level as a literal; this says that at
THIS arm's level the indicator IS StatLean's `ind o.r`.

At `a = 1` it holds. At any other level it is FALSE — `ind o.r` is `1` exactly
where the response is observed, and `1{{ind o.r = a}}` is then `0` there — so a
certificate generated for a different arm does not compile. The proof of
`autoeif_eq_statlean` rewrites with this theorem. -/
theorem armIndicator (o : MARObs X) :
    (if coordTrt o = {level_lean} then (1 : ℝ) else (0 : ℝ)) = ind o.r := by
  cases h : o.r <;> simp [coordTrt, h] <;> norm_num

/-- The same statement against the named level, so `armLevel` is not merely
documentation: this typechecks only because `armLevel` really is the level the
candidate's indicator was rendered at. -/
theorem armIndicator_at_armLevel (o : MARObs X) :
    (if coordTrt o = armLevel then (1 : ℝ) else (0 : ℝ)) = ind o.r :=
  armIndicator o

/-- The outcome coordinate is the OBSERVED response: it carries nothing when the
response is missing. This is what makes `MARRegression` a statement about
`E[Y | R = 1, Z]` rather than about the latent outcome, and it is why binding
the declared outcome to a latent `Y` would be a different observation model. -/
theorem coordOut_missing (o : MARObs X) (h : o.r = false) :
    coordTrt o * coordOut o = 0 := by
  simp [coordTrt, h]
'''
        # A declared support {0, 1} for the response indicator: the binary support is a
        # THEOREM here, not a hypothesis -- `ind o.r` is built from a `Bool`, so it takes
        # the values 0 and 1 by construction -- and a candidate that writes 1{R = 0} (or
        # 1 - 1{R = 1}) is rewritten to the canonical form from it. Without the
        # declaration nothing below is emitted.
        mar_binary = declared_binary_support(spec, ind_name)
        binary_declared = (mar_binary is not None
                           and set(mar_binary) == {Fraction(0), Fraction(1)})
        eq_simp = "simp only [autoeifRaw, armIndicator, coordOut, coordCov, marMean_eif]"
        eq_proof = f"  {eq_simp}\n  field_simp\n  ring"
        if binary_declared:
            binding += '''
/-- **Binary support, derived.** The declared response indicator takes the values 0
and 1 everywhere: `ind` is built from a `Bool`, so this is a property of the
observation space, not an assumption about the law. -/
theorem coordTrt_binary (o : MARObs X) : coordTrt o = 0 ∨ coordTrt o = 1 := by
  cases h : o.r <;> simp [coordTrt, h]

/-- The indicator of the level 0 is the complement of `ind o.r`: what lets a candidate
that writes `1{R = 0}` (or `1 - 1{R = 1}`) reach the canonical form. Proved from
`coordTrt_binary`'s case split. -/
theorem armComplement (o : MARObs X) :
    (if coordTrt o = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) = (1 : ℝ) - ind o.r := by
  cases h : o.r <;> simp [coordTrt, h] <;> norm_num
'''
            eq_complement = eq_simp.replace("armIndicator,", "armIndicator, armComplement,")
            eq_proof = (f"  first\n  | ({eq_simp}\n     field_simp\n     ring\n     done)\n"
                        f"  | ({eq_complement}\n     field_simp\n     ring\n     done)")
        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        body = f"""{prov}
import StatLean.AsymptoticStatistics.Examples.MARMean.EIF

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Examples.MARMean

namespace AutoEIF.Generated

variable {{X : Type*}} [MeasurableSpace X]
{binding}
/-- AutoEIF's candidate, rendered verbatim from the canonical IR through the
coordinate bindings above. -/
noncomputable def autoeifRaw (π m : X → ℝ) (ψ : ℝ) : MARObs X → ℝ :=
  {raw_term}

/-- The AutoEIF candidate equals StatLean's `marMean_eif` pointwise. Proved, not
assumed: this is what lets the library theorem certify AutoEIF's own output.

`armIndicator` is rewritten FIRST, and that rewrite is where the declared arm
level has to match the response event StatLean's theorem is about. -/
theorem autoeif_eq_statlean (π m : X → ℝ) (ψ : ℝ)
    (hπ : ∀ o : MARObs X, π o.x ≠ 0) :
    autoeifRaw π m ψ = marMean_eif π m ψ := by
  funext o
  have hπo : π o.x ≠ 0 := hπ o
{eq_proof}

/-- AutoEIF's candidate as a `CandidateIF`; obligations transported along the
proved equality rather than re-assumed. -/
noncomputable def candidate (P : Measure (MARObs X)) [IsProbabilityMeasure P]
    (π m : X → ℝ) (hπ : ∀ o : MARObs X, π o.x ≠ 0)
    (hProp : MARPropensity π P)
    (hLp : MemLp (marMean_eif π m (marMean_Ψ π P)) 2 P)
    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π P)) 2 P)
    (hLp_coar : MemLp (marMean_coarseningScore π (fun x => m x - marMean_Ψ π P)) 2 P)
    (hm_int : Integrable (fun o : MARObs X => m o.x) P)
    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) P) :
    CandidateIF P where
  raw := autoeifRaw π m (marMean_Ψ π P)
  memLp2 := by rw [autoeif_eq_statlean π m _ hπ]; exact hLp
  mean_zero := by
    rw [autoeif_eq_statlean π m _ hπ]
    exact marMean_eif_mean_zero π m hπ hProp hm_int hInt_weight hLp_ipw hLp_coar

theorem autoeif_toL2_eq (P : Measure (MARObs X)) [IsProbabilityMeasure P]
    (π m : X → ℝ) (hπ : ∀ o : MARObs X, π o.x ≠ 0)
    (hProp : MARPropensity π P)
    (hLp : MemLp (marMean_eif π m (marMean_Ψ π P)) 2 P)
    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π P)) 2 P)
    (hLp_coar : MemLp (marMean_coarseningScore π (fun x => m x - marMean_Ψ π P)) 2 P)
    (hm_int : Integrable (fun o : MARObs X => m o.x) P)
    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) P) :
    (candidate P π m hπ hProp hLp hLp_ipw hLp_coar hm_int hInt_weight).toL2ZeroMean
      = (marMean_eifCandidate π m hπ hProp hLp hLp_ipw hLp_coar hm_int
          hInt_weight).toL2ZeroMean := by
  apply Subtype.ext
  simp only [CandidateIF.toL2ZeroMean, candidate, marMean_eifCandidate]
  congr 1
  exact autoeif_eq_statlean π m _ hπ

/-- The COMPILED derivative's representer, rendered from the ESTIMAND -- the
AIPW representer `1{{R=a}}/π(Z)·(Y − m(Z)) + m(Z)` at the declared level --
through the coordinate bindings above. It never sees the candidate; the audit
pins it from outside the artifact. -/
noncomputable def hReprMAR (π m : X → ℝ) : MARObs X → ℝ :=
  {repr_term}

/-- The compiled representer is StatLean's `marMean_eif` plus its centring,
pointwise, wherever the propensity is nonzero. -/
theorem hReprMAR_eq (π m : X → ℝ) (ψ : ℝ) (hπ : ∀ o : MARObs X, π o.x ≠ 0) :
    hReprMAR π m = fun o => marMean_eif π m ψ o + ψ := by
  funext o
  have hπo : π o.x ≠ 0 := hπ o
  simp only [hReprMAR, armIndicator, coordOut, coordCov, marMean_eif]
  field_simp
  ring

open ProbabilityTheory in
/-- The influence-function clause, transported from StatLean's `marMean_isEIF`. -/
theorem eif_clause
    (Q : Measure (X × ℝ)) [IsProbabilityMeasure Q]
    (r : Kernel (X × ℝ) Bool) [IsMarkovKernel r]
    (π m : X → ℝ)
    (hπr : MARResponseKernel π r)
    (hπ : ∀ o : MARObs X, π o.x ≠ 0)
    (hProp : MARPropensity π (marObsMeasure Q r))
    (hReg : MARRegression π m (marObsMeasure Q r))
    (hVar : MARVariance π (marObsMeasure Q r))
    (hLp : MemLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_coar : MemLp
      (marMean_coarseningScore π (fun x => m x - marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_bm : MemLp (marMean_coarseningScore π m) 2 (marObsMeasure Q r))
    (hm_int : Integrable (fun o : MARObs X => m o.x) (marObsMeasure Q r))
    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) (marObsMeasure Q r))
    (h_ipwMeas : Measurable (fun o : MARObs X => ind o.r * o.ry / π o.x))
    (C : ℝ)
    (h_ipwBddAE : ∀ᵐ o ∂(marObsMeasure Q r), |ind o.r * o.ry / π o.x| ≤ C) :
    Pathwise.IsEfficientInfluenceFunction (marObsMeasure Q r) (marObservedTangent Q r)
      (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative
      (candidate (marObsMeasure Q r) π m hπ hProp hLp hLp_ipw hLp_coar
        hm_int hInt_weight).toL2ZeroMean := by
  rw [autoeif_toL2_eq]
  exact marMean_isEIF Q r π m hπr hπ hProp hReg hVar hLp hLp_ipw hLp_coar hLp_bm
    hm_int hInt_weight h_ipwMeas C h_ipwBddAE

open ProbabilityTheory AsymptoticStatistics.Core.Hilbert in
/-- **The library's derivative IS the compiled derivative** on the observed
tangent space: `dψ(g) = ⟪hReprMAR, g⟫`. From `marMean_isEIF`'s representation
clause, `hReprMAR = marMean_eif + ψ` pointwise, and `⟪1, g⟫ = 0` for mean-zero
`g`. This is what makes the certificate relative to AutoEIF's compiled
derivative rather than only to StatLean's. -/
theorem compiled_derivative_agrees
    (Q : Measure (X × ℝ)) [IsProbabilityMeasure Q]
    (r : Kernel (X × ℝ) Bool) [IsMarkovKernel r]
    (π m : X → ℝ)
    (hπr : MARResponseKernel π r)
    (hπ : ∀ o : MARObs X, π o.x ≠ 0)
    (hProp : MARPropensity π (marObsMeasure Q r))
    (hReg : MARRegression π m (marObsMeasure Q r))
    (hVar : MARVariance π (marObsMeasure Q r))
    (hLp : MemLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_coar : MemLp
      (marMean_coarseningScore π (fun x => m x - marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_bm : MemLp (marMean_coarseningScore π m) 2 (marObsMeasure Q r))
    (hm_int : Integrable (fun o : MARObs X => m o.x) (marObsMeasure Q r))
    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) (marObsMeasure Q r))
    (h_ipwMeas : Measurable (fun o : MARObs X => ind o.r * o.ry / π o.x))
    (C : ℝ)
    (h_ipwBddAE : ∀ᵐ o ∂(marObsMeasure Q r), |ind o.r * o.ry / π o.x| ≤ C)
    (hh : MemLp (hReprMAR π m) 2 (marObsMeasure Q r))
    (g : ↥(marObservedTangent Q r)) :
    (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative g
      = inner ℝ (hh.toLp (hReprMAR π m))
          (((g : ↥(L2ZeroMean (marObsMeasure Q r))) : Lp ℝ 2 (marObsMeasure Q r))) := by
  have hEIF := marMean_isEIF Q r π m hπr hπ hProp hReg hVar hLp hLp_ipw hLp_coar
    hLp_bm hm_int hInt_weight h_ipwMeas C h_ipwBddAE
  have hg : integralL2 (marObsMeasure Q r)
      (((g : ↥(L2ZeroMean (marObsMeasure Q r))) : Lp ℝ 2 (marObsMeasure Q r))) = 0 := by
    have hmem := (g : ↥(L2ZeroMean (marObsMeasure Q r))).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hsplit : hh.toLp (hReprMAR π m)
      = hLp.toLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r)))
        + (marMean_Ψ π (marObsMeasure Q r)) • oneL2 (marObsMeasure Q r) := by
    apply Lp.ext
    have h1 := hh.coeFn_toLp
    have h2 := hLp.coeFn_toLp
    have h3 := (memLp_const (1 : ℝ) (μ := marObsMeasure Q r) (p := 2)).coeFn_toLp
    have h4 := Lp.coeFn_add
      (hLp.toLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r))))
      ((marMean_Ψ π (marObsMeasure Q r)) • oneL2 (marObsMeasure Q r))
    have h5 := Lp.coeFn_smul (marMean_Ψ π (marObsMeasure Q r))
      (oneL2 (marObsMeasure Q r))
    filter_upwards [h1, h2, h3, h4, h5] with o e1 e2 e3 e4 e5
    simp only [e4, e5, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [e1, e2]
    simp only [oneL2]
    rw [e3]
    rw [hReprMAR_eq π m (marMean_Ψ π (marObsMeasure Q r)) hπ]
    simp
  rw [← hEIF.1 g]
  rw [show (inner ℝ ((marMean_eifCandidate π m hπ hProp hLp hLp_ipw hLp_coar hm_int
        hInt_weight).toL2ZeroMean) ((g : ↥(L2ZeroMean (marObsMeasure Q r)))) : ℝ)
      = inner ℝ (hLp.toLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r))))
          (((g : ↥(L2ZeroMean (marObsMeasure Q r))) : Lp ℝ 2 (marObsMeasure Q r)))
      from rfl]
  rw [hsplit, inner_add_left, real_inner_smul_left]
  rw [show (inner ℝ (oneL2 (marObsMeasure Q r))
        (((g : ↥(L2ZeroMean (marObsMeasure Q r))) : Lp ℝ 2 (marObsMeasure Q r))) : ℝ)
      = integralL2 (marObsMeasure Q r)
          (((g : ↥(L2ZeroMean (marObsMeasure Q r))) : Lp ℝ 2 (marObsMeasure Q r)))
      from rfl]
  rw [hg]
  ring

open ProbabilityTheory in
/-- **AutoEIF certificate.** The candidate AutoEIF derived is the efficient
influence function of the MAR mean on the observed tangent space, for a
derivative that is BOTH StatLean's pathwise derivative of the clipped
functional AND `⟪hReprMAR, ·⟫` with `hReprMAR` the compiled representer. -/
theorem autoeif_certificate
    (Q : Measure (X × ℝ)) [IsProbabilityMeasure Q]
    (r : Kernel (X × ℝ) Bool) [IsMarkovKernel r]
    (π m : X → ℝ)
    (hπr : MARResponseKernel π r)
    (hπ : ∀ o : MARObs X, π o.x ≠ 0)
    (hProp : MARPropensity π (marObsMeasure Q r))
    (hReg : MARRegression π m (marObsMeasure Q r))
    (hVar : MARVariance π (marObsMeasure Q r))
    (hLp : MemLp (marMean_eif π m (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_ipw : MemLp (marMean_ipwRep π (marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_coar : MemLp
      (marMean_coarseningScore π (fun x => m x - marMean_Ψ π (marObsMeasure Q r))) 2
      (marObsMeasure Q r))
    (hLp_bm : MemLp (marMean_coarseningScore π m) 2 (marObsMeasure Q r))
    (hm_int : Integrable (fun o : MARObs X => m o.x) (marObsMeasure Q r))
    (hInt_weight : Integrable (fun o : MARObs X => ind o.r / π o.x) (marObsMeasure Q r))
    (h_ipwMeas : Measurable (fun o : MARObs X => ind o.r * o.ry / π o.x))
    (C : ℝ)
    (h_ipwBddAE : ∀ᵐ o ∂(marObsMeasure Q r), |ind o.r * o.ry / π o.x| ≤ C) :
    Pathwise.IsEfficientInfluenceFunction (marObsMeasure Q r) (marObservedTangent Q r)
      (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative
      (candidate (marObsMeasure Q r) π m hπ hProp hLp hLp_ipw hLp_coar
        hm_int hInt_weight).toL2ZeroMean
    ∧ ∀ (hh : MemLp (hReprMAR π m) 2 (marObsMeasure Q r))
        (g : ↥(marObservedTangent Q r)),
      (marMeanBounded_pathwise π C h_ipwMeas (marObservedTangent Q r)).derivative g
        = inner ℝ (hh.toLp (hReprMAR π m))
            (((g : ↥(AsymptoticStatistics.Core.Hilbert.L2ZeroMean (marObsMeasure Q r)))
              : Lp ℝ 2 (marObsMeasure Q r))) :=
  ⟨eif_clause Q r π m hπr hπ hProp hReg hVar hLp hLp_ipw hLp_coar hLp_bm hm_int
      hInt_weight h_ipwMeas C h_ipwBddAE,
   fun hh g => compiled_derivative_agrees Q r π m hπr hπ hProp hReg hVar hLp hLp_ipw
      hLp_coar hLp_bm hm_int hInt_weight h_ipwMeas C h_ipwBddAE hh g⟩

#print axioms autoeif_certificate

end AutoEIF.Generated
"""
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=mar_expected_type(spec),
            # (candidate, derivative) by the runner's contract. The derivative
            # equation pins `hReprMAR`, which the headline's second conjunct
            # proves is the representer of the library's derivative.
            candidate_binding=(mar_candidate_binding(spec, candidate, params),
                               mar_hrepr_binding(spec, params=params)),
            assumptions=(
                "Observations follow the MAR coarsening model: O = (X, R, R·Y) with "
                "response kernel r satisfying MARResponseKernel π r.",
                "Positivity: π(X) ≠ 0 everywhere (no covariate value has zero "
                "probability of being observed).",
                "π is the true propensity (MARPropensity) and m the true regression "
                "(MARRegression); MARVariance relates the conditional second moment.",
                "Square-integrability of the influence function, the IPW representer, "
                "and the coarsening scores under P.",
                "Integrability of m(X) and of the IPW weight R/π(X).",
                "The observed IPW response is a.e. bounded by some C (regularity that "
                "identifies the clipped extension with the estimand at the model law).",
            ) + ((
                f"Binary support (declared by the specification): {ind_name} takes the "
                f"values 0 and 1. In this certificate that is a theorem, not a hypothesis "
                f"(`coordTrt_binary`: the indicator is built from a `Bool`), and it is what "
                f"lets a candidate written with 1{{{ind_name}=0}} or 1 − 1{{{ind_name}=1}} "
                f"be certified.",
            ) if binary_declared else ()),
            scope=_request_declarations.MARMeanLibraryAdapter_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def nuisance_binders(spec: ProblemSpec, candidate: IRNode):
    """All Lean binders the AIPW template needs, or ``None`` if unrenderable.

    Module level rather than a method so that `nuisance_expected_type` can
    rebuild the headline's ∀-type from the same DATA the template is rendered
    from, without either one reading the other's text.
    """
    pair = nuisance_representer_for(spec)
    if pair is None:
        return None
    h, centring = pair
    nuis = _nuisance_atoms(h) | _nuisance_atoms(candidate)
    arity: Dict[str, int] = {}
    for n in nuis:
        if arity.setdefault(n.name, len(n.args)) != len(n.args):
            return None  # same name used at two arities: refuse, don't guess
    # The template emits ONE grouped binder `(pi1 m1 : ℝ → ℝ)`, which is
    # only correct when every nuisance has the same arity. Mixed arities
    # would need per-binder types; refuse rather than emit a term that
    # happens to elaborate into something else.
    if len({k for _, k in arity.items()}) > 1:
        return None
    # Spelled here, once: every binder list below is made from these.
    names = [lean_name(n) for n in sorted({o.name for o in _obs_names(h) | _obs_names(candidate)})]
    params = [lean_function_name(p) for p in sorted(_param_names(h) | _param_names(centring)
                                                    | _param_names(candidate))]
    inverted = sorted(_inverted_nuisances(h) | _inverted_nuisances(candidate),
                      key=lambda n: n.name)
    arities = [(lean_function_name(k), v) for k, v in sorted(arity.items())]
    return h, centring, names, arities, params, inverted


def nuisance_expected_type(spec: ProblemSpec, candidate: IRNode) -> str:
    """The AIPW route's headline ∀-type, rebuilt from the problem.

    Rendered from `nuisance_binders` — the same DATA the template consumes —
    and assembled here independently of the f-string that emits the theorem.
    That independence is the point of the witness: a type spliced from the proof
    template is true by construction and establishes nothing beyond name
    resolution.

    What it binds: the observation coordinates, the nuisance function binders and
    their arity, every positivity side condition, the centring identity, the
    tangent space `⊤`, the derivative `deriv … ⊤` and the exact candidate. A
    theorem quantified over more or fewer binders than these is rejected.
    """
    got = nuisance_binders(spec, candidate)
    if got is None:
        return ""
    h, centring, names, arities, params, inverted = got
    coord = " ".join(names) if names else "Y"
    nuis_binders = " ".join(n for n, _ in arities)
    nuis_types = " → ".join(["ℝ"] * (arities[0][1] + 1)) if arities else "ℝ"
    param_binders = " ".join(params)
    sig = f"({coord} : Ω → ℝ) ({nuis_binders} : {nuis_types})"
    psig = f" ({param_binders} : ℝ)" if param_binders else ""
    app = f"P {coord} {nuis_binders}"
    papp = f" {param_binders}" if param_binders else ""
    pos = "".join(f" (hnz_{lean_function_name(n.name)} : ∀ ω : Ω, {lean_expr(n)} ≠ 0)" for n in inverted)
    pos_args = "".join(f" hnz_{lean_function_name(n.name)}" for n in inverted)
    centre = f" (hcentre : (∫ ω, hRepr {app} ω ∂P) = {lean_expr(centring)})"
    full_args = f"{app}{papp}{pos_args} hcentre"
    return (
        f"{_TYPE_PREFIX} {sig}{psig}{pos}{centre}\n"
        f"    (hh : MemLp (hRepr {app}) 2 P),\n"
        f"  Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        f"    (deriv {app} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
        f"    (candidate {full_args} hh).toL2ZeroMean"
    )


def nuisance_binding_equations(spec: ProblemSpec, candidate: IRNode) -> Tuple[str, ...]:
    """External definition equations, from the route's spec/IR data.

    They bind the raw candidate, derivative map and representer outside the
    generated artifact.
    """
    got = nuisance_binders(spec, candidate)
    if got is None:
        raise ValueError("unrenderable nuisance-route binding signature")
    h, centring, names, arities, params, inverted = got
    coord = " ".join(names) if names else "Y"
    nuis = " ".join(n for n, _ in arities)
    nuisance_type = " → ".join(["ℝ"] * (arities[0][1] + 1)) if arities else "ℝ"
    sig = f"({coord} : Ω → ℝ) ({nuis} : {nuisance_type})"
    app = f"P {coord} {nuis}"
    psig = f" ({' '.join(params)} : ℝ)" if params else ""
    papp = f" {' '.join(params)}" if params else ""
    pos = "".join(f" (hnz_{lean_function_name(n.name)} : ∀ ω : Ω, {lean_expr(n)} ≠ 0)" for n in inverted)
    pos_args = "".join(f" hnz_{lean_function_name(n.name)}" for n in inverted)
    centre = f" (hcentre : (∫ ω, hRepr {app} ω ∂P) = {lean_expr(centring)})"
    hh = f" (hh : MemLp (hRepr {app}) 2 P)"
    return (
        f"{_TYPE_PREFIX} {sig}{psig}{pos}{centre}{hh},\n"
        f"  (candidate {app}{papp}{pos_args} hcentre hh).raw = {lean_lambda(candidate)}",
        f"{_TYPE_PREFIX} {sig}{hh} (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        f"  deriv {app} hh T =\n"
        f"    (_root_.innerSL ℝ (hh.toLp (hRepr {app}))).comp\n"
        f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        f"{_TYPE_PREFIX} {sig},\n"
        f"  hRepr {app} = {lean_lambda(h)}",
    )


class NuisanceRepresenterFullTangent(Route):
    """AIPW-family representers, whose `h` carries nuisance functions.

    The difference from :class:`RepresenterFullTangent` is not the mathematics
    but the *signature*. The g-formula arm's representer

        h_a = 1{X=a}/π_a(Z)·(Y − m_a(Z)) + m_a(Z)

    mentions two unknown functions of the covariate, so the generated theorem
    quantifies over them as Lean binders (`π_a m_a : ℝ → ℝ`) and carries the
    positivity side condition `π_a(Z ω) ≠ 0` that the division needs. The
    centring is the scalar parameter the derivation emitted rather than a bare
    `E[h]`, so `∫h = centring` is a stated hypothesis — see
    :func:`nuisance_representer_for` for why that is a side condition and not
    the conclusion.

    ORDERING. This route is registered AFTER :class:`MARMeanLibraryAdapter`,
    which applies first: StatLean's `marMeanBounded_pathwise` builds the
    derivative from the (clipped) MAR functional rather than from a representer
    AutoEIF supplied; that route's scope note records what remains unproved.
    This route is the fallback for
    the arms and contrasts the library theorem does not cover — the control arm,
    and the ATE.

    SCOPE, restated because it is easy to over-read. With `π_a` and `m_a` free
    binders, the theorem holds for *any* pair of functions satisfying the
    hypotheses. What is certified is that the candidate is the efficient
    influence function of the derivative `⟪h, ·⟫`. That `h` is the representer
    of the declared g-formula estimand — which additionally requires `π_a` and
    `m_a` to be the true propensity and outcome regression under P — is the step
    the two numerical layers test and the formal layer does not. This is the
    same boundary the whole `representer_*` family sits at
    (`docs/trust-model.md`).
    """

    name = "nuisance_representer_full_tangent"
    proof_latex = (
        r"The model is locally nonparametric, so $T = L^2_0(P)$. For the arm "
        r"at level $a$ the representer carries the two nuisances the "
        r"functional depends on --- the propensity $\pi_a(Z)$ and the outcome "
        r"regression $m_a(Z)$ --- in the augmented inverse-probability-"
        r"weighted form "
        r"\[ h_a(O) \;=\; \frac{\mathbb{1}\{X = a\}}{\pi_a(Z)}\bigl(Y - "
        r"m_a(Z)\bigr) \;+\; m_a(Z), \] "
        r"which requires $\pi_a(Z) \neq 0$ (assumed at every point): overlap is what "
        r"makes the weight finite, and it is carried as an explicit hypothesis "
        r"rather than assumed away."
        "\n\n"
        r"Differentiating $\Psi$ along a submodel with score $g$ gives "
        r"$\dot\Psi_P(g) = \langle h_a, g\rangle$. Centring by the parameter "
        r"value, $\varphi = h_a - \psi_a$, leaves the inner product unchanged "
        r"on $T$ since $\langle 1, g\rangle = 0$ there, and $E_P[\varphi] = 0$ "
        r"places $\varphi$ in $T$. Hence $\varphi$ is the efficient influence "
        r"function."
        "\n\n"
        r"\noindent\emph{The double-robust structure} is visible in $h_a$: the "
        r"first term corrects the regression using only the observed arm, the "
        r"second supplies the plug-in."
    )
    description = (
        "AIPW-family representers with nuisance functions as Lean binders: "
        "dψ(g) = ⟪h,g⟫ with h built from the estimand, then StatLean "
        "candidate_isEIF_of_full_tangent on T = ⊤."
    )

    def _binders(self, spec: ProblemSpec, candidate: IRNode):
        """All Lean binders the template needs, or ``None`` if unrenderable."""
        return nuisance_binders(spec, candidate)

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if not spec.model.tangent_is_full:
            return False
        return self._binders(spec, candidate) is not None

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if not spec.model.tangent_is_full:
            return "model tangent space is not the full L²₀(P)"
        if nuisance_representer_for(spec) is None:
            return (
                f"no nuisance-carrying representer is encoded for estimand kind "
                f"{spec.estimand.kind!r}"
            )
        return (
            "the nuisance functions do not all take the same number of "
            "arguments, so the template's grouped Lean binder would be wrong; "
            "per-binder types are not encoded"
        )

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not `h − ψ` for this estimand's AIPW representer "
            "`h`; the generated proof clears the propensity denominators with "
            "`field_simp` and closes by `ring`, so a candidate that differs by "
            "anything other than rearrangement fails here"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        h, centring, names, arities, params, inverted = self._binders(spec, candidate)
        coord = " ".join(names) if names else "Y"
        nuis_binders = " ".join(n for n, _ in arities)
        nuis_types = " → ".join(["ℝ"] * (arities[0][1] + 1)) if arities else "ℝ"
        param_binders = " ".join(params)
        # `∀ ω, π(Z ω) ≠ 0` for every nuisance the representer divides by. This
        # is the positivity/overlap assumption, stated where it bites rather
        # than buried in prose.
        pos_names = [f"hnz_{lean_function_name(n.name)}" for n in inverted]
        pos_hyps = "".join(
            f"\n    ({hn} : ∀ ω : Ω, {lean_expr(n)} ≠ 0)"
            for hn, n in zip(pos_names, inverted)
        )
        pos_args = "".join(f" {hn}" for hn in pos_names)
        pos_haves = "".join(f"\n  have {hn}' := {hn} ω" for hn in pos_names)

        h_term = lean_lambda(h)
        raw_term = lean_lambda(candidate)
        raw_at = lean_expr(candidate)
        centring_term = lean_expr(centring)

        # Everything after `hRepr` takes the same binder prefix; spelling it once
        # keeps the template from drifting between the five places it appears.
        sig = f"({coord} : Ω → ℝ) ({nuis_binders} : {nuis_types})"
        app = f"P {coord} {nuis_binders}"
        psig = f"({param_binders} : ℝ)" if param_binders else ""
        papp = f" {param_binders}" if param_binders else ""
        centre_hyp = (
            f"(hcentre : (∫ ω, hRepr {app} ω ∂P) = {centring_term})"
        )
        full_args = f"{app}{papp}{pos_args} hcentre"

        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        body = f'''{prov}
{_HEADER}
/-- The Riesz representer `h` of the estimand's derivative, rendered from the
canonical IR. Built from the ESTIMAND: the AIPW form of the g-formula arm, with
the propensity and outcome regression as free function binders. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} : Ω → ℝ :=
  {h_term}

/-- The AutoEIF candidate, pointwise, is `h − ∫h`.

This is where a wrong candidate dies: the two sides are related by `field_simp`
and `ring` after substituting the centring, not by assumption. -/
theorem raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} {psig}{pos_hyps}
    {centre_hyp} (ω : Ω) :
    {raw_at} = hRepr {app} ω - ∫ ω', hRepr {app} ω' ∂P := by
  rw [hcentre]
  simp only [hRepr]{pos_haves}
  field_simp
  try ring

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} {psig}{pos_hyps}
    {centre_hyp} (hh : MemLp (hRepr {app}) 2 P) : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    have hform : ({raw_term})
        = fun ω => hRepr {app} ω - ∫ ω', hRepr {app} ω' ∂P :=
      funext (fun ω => raw_eq {full_args} ω)
    rw [hform]
    exact hh.sub (memLp_const _)
  mean_zero := by
    have hform : ({raw_term})
        = fun ω => hRepr {app} ω - ∫ ω', hRepr {app} ω' ∂P :=
      funext (fun ω => raw_eq {full_args} ω)
    have hint : Integrable (hRepr {app}) P := hh.integrable (by norm_num)
    rw [hform, integral_sub hint (integrable_const _)]
    simp

/-- The candidate's L² class is `h − (∫h)·1`. -/
theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} {psig}{pos_hyps}
    {centre_hyp} (hh : MemLp (hRepr {app}) 2 P) :
    ((candidate {full_args} hh).toL2ZeroMean : Lp ℝ 2 P)
      = hh.toLp (hRepr {app}) - (∫ ω, hRepr {app} ω ∂P) • oneL2 P := by
  have h : ((candidate {full_args} hh).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate {full_args} hh).memLp2.toLp
          (candidate {full_args} hh).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {full_args} hh).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hh.toLp (hRepr {app}))
      ((∫ ω, hRepr {app} ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, hRepr {app} ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3]
  simp only [candidate]
  rw [raw_eq {full_args} ω]
  ring

/-- The pathwise derivative `dψ(g) = ⟪h, g⟫ = ∫ h·g dP`, as a continuous linear
functional on the tangent space. Bounded because `h ∈ L²(P)`. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} (hh : MemLp (hRepr {app}) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr {app}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF certificate.** The candidate above is the efficient influence
function *of the derivative represented by* `hRepr`, on the full nonparametric
tangent space.

SCOPE. `hRepr` is emitted by AutoEIF's `nuisance_representer_for`, which is
ordinary Python and is NOT verified here, so the step "this is the Riesz
representer of the DECLARED estimand" is outside the formal boundary — and with
free nuisance binders it additionally presumes those binders are the true
propensity and regression under P. Both are what the numerical layers test:
they evaluate the estimand directly from the specification, with the true
nuisances computed from the law, and check the von Mises identity against this
candidate. See the report's numerical sections and `docs/trust-model.md`. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} {psig}{pos_hyps}
    {centre_hyp} (hh : MemLp (hRepr {app}) 2 P) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv {app} hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate {full_args} hh).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe {full_args} hh
  show inner ℝ ((candidate {full_args} hh).toL2ZeroMean)
      ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {full_args} hh).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate {full_args} hh).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

#print axioms autoeif_certificate

end AutoEIF.Generated
'''
        overlap = tuple(
            f"Nonvanishing: {n.name} is pointwise nonzero — the "
            f"certificate carries `∀ ω, {lean_expr(n)} ≠ 0`; this does not "
            "assert a uniform positive lower bound."
            for n in inverted
        )
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=nuisance_expected_type(spec, candidate),
            candidate_binding=nuisance_binding_equations(spec, candidate),
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all of L²₀(P).",
                "The representer h of the estimand's derivative is square-integrable "
                "under P (MemLp h 2 P); this is what makes g ↦ ∫ h·g dP a bounded "
                "linear functional on the tangent space.",
            ) + overlap + (
                "The centring scalars equal the mean of the representer "
                "(∫h dP = ψ). This is what makes the candidate mean-zero, so "
                "without it no influence-function statement could be formed; it "
                "says nothing about whether the candidate represents the "
                "derivative, which is proved.",
                "The nuisance binders are the true propensity and outcome "
                "regression under P. The Lean theorem holds for any functions "
                "satisfying the hypotheses; that these particular ones make h "
                "the representer of the DECLARED estimand is checked "
                "numerically, not formally.",
            ),
            scope=_request_declarations.NuisanceRepresenterFullTangent_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class RepresenterSpannedTangent(Route):
    """Restricted tangent, via `candidate_isEIF_of_membership`.

    A proper subspace `T ⊊ L²₀(P)` carries an obligation the full-tangent route
    never faces: representing the derivative on `T` is not enough, the candidate
    must also **lie in** `T`. Restricting the tangent enlarges the set of
    influence functions, and only the one inside `T` is efficient.

    The model here is `T = span{g − E_P[g]}` for a declared coordinate `g` — the
    tangent space of a one-dimensional submodel whose score is the centred
    coordinate. For `Ψ(P) = E_P[g]` the nonparametric EIF already lies in `T`,
    so it remains the EIF for the restricted model; but that is *proved*
    (`Submodule.mem_span_singleton_self`) rather than assumed.

    `dψ` is still `⟪h, ·⟫` built from the estimand, so nothing is circular; the
    only change from the full-tangent route is the tangent space and the extra
    membership step. If the candidate were not the declared generator, the
    membership proof would fail to compile and no certificate would issue.
    """

    name = "representer_spanned_tangent"
    proof_latex = (
        r"Here the model is \emph{restricted}: the tangent space is not all of "
        r"$L^2_0(P)$ but the closed span of a single centred generator, "
        r"$T = \overline{\operatorname{span}}\{g_0 - E_P[g_0]\}$. In a "
        r"restricted model an influence function is no longer unique, and "
        r"efficiency is the additional requirement $\varphi \in T$ --- so "
        r"membership must be proved, not assumed."
        "\n\n"
        r"The estimand is the mean of the generator itself, so its representer "
        r"is that generator and the candidate is its centring, "
        r"$\varphi = g_0 - E_P[g_0]$. Representation holds on $T$ by the same "
        r"computation as in the unrestricted case: $\langle \varphi, g\rangle "
        r"= \langle g_0, g\rangle = \dot\Psi_P(g)$ for $g \in T$, using "
        r"$\langle 1, g\rangle = 0$. Membership is immediate --- $\varphi$ "
        r"\emph{is} the generator of the span, so it lies in it. Both "
        r"requirements hold."
    )
    description = (
        "Restricted tangent T = span{g − E[g]}: dψ(g) = ⟪h,g⟫ from the "
        "estimand, plus a proved membership φ ∈ T, via StatLean "
        "candidate_isEIF_of_membership."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.model.kind != "score_span":
            return False
        gen = dict(spec.model.generator).get("of")
        return (spec.estimand.kind == "mean"
                and gen is not None
                and gen == spec.estimand.params.get("of"))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.model.kind != "score_span":
            return f"model kind {spec.model.kind!r} is not 'score_span'"
        gen = dict(spec.model.generator).get("of")
        if spec.estimand.kind != "mean":
            return (f"only the mean is supported by this route; estimand "
                    f"kind is {spec.estimand.kind!r}")
        if gen != spec.estimand.params.get("of"):
            return (
                f"the tangent is spanned by {gen!r} but the estimand is the mean "
                f"of {spec.estimand.params.get('of')!r}; the candidate would not "
                "lie in T and the membership obligation could not be discharged"
            )
        return "route not applicable"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        declared = spec.estimand.params["of"]
        coord = lean_name(declared)
        hc = lean_derived("h", coord)
        raw_term = lean_lambda(candidate)
        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        body = f"""{prov}
{_HEADER}
/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    have hform : ({raw_term})
        = fun ω => {coord} ω - ∫ ω', {coord} ω' ∂P := by
      funext ω; ring
    rw [hform]
    exact {hc}.sub (memLp_const _)
  mean_zero := by
    have hform : ({raw_term})
        = fun ω => {coord} ω - ∫ ω', {coord} ω' ∂P := by
      funext ω; ring
    have hint : Integrable {coord} P := {hc}.integrable (by norm_num)
    rw [hform, integral_sub hint (integrable_const _)]
    simp

/-- The DECLARED score direction: the model's generator, centred, rendered from
the specification. It never mentions the candidate. -/
noncomputable def gen (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) : CandidateIF P where
  raw := fun ω => {coord} ω - ∫ ω', {coord} ω' ∂P
  memLp2 := {hc}.sub (memLp_const _)
  mean_zero := by
    have hint : Integrable {coord} P := {hc}.integrable (by norm_num)
    rw [integral_sub hint (integrable_const _)]
    simp

/-- The RESTRICTED tangent space declared by the model: the closed span of the
centred generator. A proper subspace of L²₀(P). Built from `gen`, NOT from the
candidate: a span of the candidate would make membership true by definition
and tie the tangent space to the object being certified. -/
noncomputable def T (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ {{(gen P {coord} {hc}).toL2ZeroMean}}

/-- The candidate IS the declared generator, as an element of L²₀(P). Proved
pointwise; a candidate that is not `{coord} − E[{coord}]` fails here. -/
theorem candidate_eq_gen (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) :
    (candidate P {coord} {hc}).toL2ZeroMean = (gen P {coord} {hc}).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq
    (Filter.Eventually.of_forall (fun ω => by simp only [candidate, gen]; ring))

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) :
    ((candidate P {coord} {hc}).toL2ZeroMean : Lp ℝ 2 P)
      = {hc}.toLp {coord} - (∫ ω, {coord} ω ∂P) • oneL2 P := by
  have h : ((candidate P {coord} {hc}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate P {coord} {hc}).memLp2.toLp
          (candidate P {coord} {hc}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate P {coord} {hc}).memLp2.coeFn_toLp
  have h2 := {hc}.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub ({hc}.toLp {coord})
      ((∫ ω, {coord} ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, {coord} ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3]
  simp only [candidate]
  ring

/-- dψ(g) = ⟪{coord}, g⟫, built from the ESTIMAND and restricted to T. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) :
    ↥(T P {coord} {hc}) →L[ℝ] ℝ :=
  (innerSL ℝ ({hc}.toLp {coord})).comp
    ((L2ZeroMean P).subtypeL.comp (T P {coord} {hc}).subtypeL)

/-- **AutoEIF certificate (restricted tangent).** Establishes both obligations:
the pathwise-derivative identity on T, and membership φ ∈ T. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({hc} : MemLp {coord} 2 P) :
    Pathwise.IsEfficientInfluenceFunction P (T P {coord} {hc})
      (deriv P {coord} {hc})
      (candidate P {coord} {hc}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ ?_
  · intro g
    have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
      have hmem := (g : ↥(L2ZeroMean P)).property
      simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
    have hcoe := candidate_coe P {coord} {hc}
    show inner ℝ ((candidate P {coord} {hc}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) = _
    rw [show (inner ℝ ((candidate P {coord} {hc}).toL2ZeroMean)
          ((g : ↥(L2ZeroMean P))) : ℝ)
          = inner ℝ (((candidate P {coord} {hc}).toL2ZeroMean : Lp ℝ 2 P))
              (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
    rw [hcoe, inner_sub_left, real_inner_smul_left]
    simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
      Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
    rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
          = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
    rw [hg]
    ring
  · -- The obligation a proper subspace carries and ⊤ does not: the
    -- candidate is the declared generator, which spans T.
    rw [candidate_eq_gen P {coord} {hc}]
    exact Submodule.mem_span_singleton_self _

#print axioms autoeif_certificate

end AutoEIF.Generated
"""
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=spanned_expected_type(spec),
            candidate_binding=spanned_bindings(spec, candidate),
            assumptions=(
                "P is a probability measure on the observation space.",
                f"The model is the submodel whose tangent space is the closed span "
                f"of the centred coordinate {declared}: T = span{{{declared} − E[{declared}]}} "
                f"⊊ L²₀(P).",
                f"{declared} is square-integrable under P (MemLp {declared} 2 P).",
                "Membership φ ∈ T is PROVED in the certificate, not assumed — it is "
                "the obligation a restricted tangent space carries.",
            ),
            scope=_request_declarations.RepresenterSpannedTangent_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


#: The contrast lemmas, lifted from `lean/proofs/Contrast.lean`. Generated
#: certificates compile standalone against StatLean's oleans only, so anything
#: AutoEIF proves for itself has to travel inside the file — the same rule the
#: PsiDeriv and Projection preludes follow, and the same benefit: a reader
#: re-checking the artifact needs `lean` and the pinned StatLean, nothing else.
def contrast_prelude() -> str:
    """`AutoEIF.Contrast`, verbatim from the hand-proof file, pasted through the
    shared pinning mechanism (`prelude_pin`, transform ``contrast``)."""
    return inline_prelude("Contrast.lean", "contrast")


def declared_binary_support(spec: ProblemSpec, coordinate: str):
    """The two declared levels of ``coordinate``, or ``None``.

    ``None`` unless the specification declares (``treatment_levels`` /
    ``indicator_levels``) a support of EXACTLY two levels for that coordinate. This is
    the one switch for the binary-support hypotheses of the routes below: a
    specification that declares nothing never reaches them, so its certificate is
    unaffected by the declaration.
    """
    levels = spec.estimand.declared_support.get(coordinate)
    return tuple(levels) if levels is not None and len(levels) == 2 else None


def _binary_assumptions(binary: dict, coordinate: str, treated, control) -> Tuple[str, ...]:
    """The certificate's wording of the binary-support hypotheses of the contrast route."""
    if not binary["hyps"]:
        return ()
    pi = binary["defs"]["pi"]
    return (
        f"Binary support (declared by the specification, `estimand.treatment_levels`): "
        f"P-almost surely {coordinate} takes a value in {{{treated}, {control}}} "
        f"(hypothesis `hbin`), and the two registered propensities are complementary, "
        f"{pi[0].name}(Z) = 1 − {pi[1].name}(Z), P-almost surely (hypothesis `hcompl`). "
        f"Both are hypotheses of the theorem, not facts it proves: they are what lets a "
        f"candidate written with the complement of an indicator or of a propensity "
        f"(1 − 1{{{coordinate}={treated}}} for 1{{{coordinate}={control}}}, "
        f"1 − {pi[1].name} for {pi[0].name}) be certified; Lean proves that rewriting from "
        f"them, and a candidate that needs anything more is still refused.",
    )


def _contrast_binary(spec: ProblemSpec, reps) -> dict:
    """The binary-support hypotheses of the contrast route (empty when none is declared).

    ``hbin``: the treatment coordinate takes one of its two declared levels, P-almost
    surely. ``hcompl``: the two registered propensities are complementary at the
    covariate, ``π_control(Z) = 1 − π_treated(Z)``, P-almost surely. Both are STATED in
    the theorem; neither is assumed silently. ``hcompl`` is a hypothesis and not a lemma
    because the route's propensities are free function binders (``ℝ → ℝ``) that the
    statement does not tie to the law of the treatment: there is nothing to derive
    it from.
    """
    p = spec.estimand.params
    levels = declared_binary_support(spec, p["treatment"])
    if levels is None:
        return dict(hyps="", args="", hyp_lines="", defs=None)
    trt = lean_expr(Obs(p["treatment"]))
    lv = " ∨ ".join(f"{trt} = {lean_expr(Const(v))}" for v in levels)
    pi = {t: sorted(_inverted_nuisances(Add(reps[t][0])), key=lambda n: n.name)[0] for t in (1, 0)}
    hbin = f"(hbin : ∀ᵐ ω ∂P, {lv})"
    hcompl = (f"(hcompl : ∀ᵐ ω ∂P, {lean_expr(pi[0])} = (1 : ℝ) - {lean_expr(pi[1])})")
    return dict(hyps=f" {hbin} {hcompl}", args=" hbin hcompl",
                hyp_lines=f"\n    {hbin}\n    {hcompl}", defs=dict(trt=trt, pi=pi))


def _contrast_parts(spec: ProblemSpec) -> dict:
    """Binder text for the contrast route, rebuilt from the SPECIFICATION.

    Shared by the headline type and the four binding equations so they cannot
    disagree about binder order; none of it is spliced from the proof template.
    """
    p = spec.estimand.params
    out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]
    treated, control = p["levels"]
    arms = [(1, treated), (0, control)]
    reps = {t: _arm_representer(out_name, trt_name, cov_name, lv)
            for t, lv in arms}
    coord = lean_names(sorted({out_name, trt_name, cov_name}))
    nuis = [lean_function_name(n) for n in sorted({n.name for t, _lv in arms
                                                    for n in _nuisance_atoms(Add(reps[t][0]))})]
    params = [lean_function_name(p) for p in sorted({reps[t][1].name for t, _lv in arms})]
    inverted = sorted({n for t, _lv in arms
                       for n in _inverted_nuisances(Add(reps[t][0]))},
                      key=lambda n: n.name)
    sig = (f"({coord} : Ω → ℝ) ({' '.join(nuis)} : ℝ → ℝ) "
           f"({' '.join(params)} : ℝ)")
    app = f"P {coord} {' '.join(nuis)} {' '.join(params)}"
    pos = "".join(f" (hnz_{lean_function_name(n.name)} : ∀ ω : Ω, {lean_expr(n)} ≠ 0)"
                  for n in inverted)
    pos_args = "".join(f" hnz_{lean_function_name(n.name)}" for n in inverted)
    hh = "".join(f" (hh{t} : MemLp (hRepr{t} {app}) 2 P)" for t, _lv in arms)
    hc = "".join(
        f" (hc{t} : (∫ ω, hRepr{t} {app} ω ∂P) = {lean_expr(reps[t][1])})"
        for t, _lv in arms)
    hh_args = " ".join(f"hh{t}" for t, _lv in arms)
    binary = _contrast_binary(spec, reps)
    return dict(reps=reps, sig=sig, app=app, pos=pos, pos_args=pos_args,
                hh=hh, hc=hc, hh_args=hh_args, binary=binary)


def contrast_expected_type(spec: ProblemSpec) -> str:
    """The contrast route's headline ∀-type, rebuilt from the SPECIFICATION.

    Every piece is re-derived from the declared estimand — the outcome,
    treatment and covariate coordinates, the two levels, and through them the
    per-arm nuisance and plug-in names — rather than spliced from the proof
    template. That independence is what gives the typed witness its force: the
    binder order, the tangent space, the per-arm derivatives and the exact
    candidate all have to agree with what was emitted, or the certificate is
    rejected.
    """
    c = _contrast_parts(spec)
    app = c["app"]
    b = c["binary"]
    return (
        f"{_TYPE_PREFIX} {c['sig']}{c['pos']}{c['hh']}{c['hc']}{b['hyps']},\n"
        f"  Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        f"    (deriv1 {app} hh1 - deriv0 {app} hh0)\n"
        f"    (candidateATE {app}{c['pos_args']} {c['hh_args']} hc1 hc0{b['args']}).toL2ZeroMean"
    )


def contrast_candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    """`candidateATE.raw` IS the IR term the report displays — by structure.

    The artifact's own `ate_raw_eq` relates the displayed term to the two arms,
    but it is a theorem INSIDE the artifact about a definition the artifact
    chose. This equation is elaborated outside it, so a `candidateATE` that is
    not the IR-rendered formula cannot pass whatever its comments say.
    """
    c = _contrast_parts(spec)
    b = c["binary"]
    return (
        f"{_TYPE_PREFIX} {c['sig']}{c['pos']}{c['hh']}{c['hc']}{b['hyps']},\n"
        f"  (candidateATE {c['app']}{c['pos_args']} {c['hh_args']} hc1 hc0{b['args']}).raw"
        f" = {lean_lambda(candidate)}"
    )


def contrast_hrepr_binding(spec: ProblemSpec, swap: bool = False) -> str:
    """BOTH arm representers ARE the ones built from the estimand — one equation.

    A pair, because `rfl` proves a `Prod` equality componentwise by unfolding
    and does not prove a conjunction. Each arm's level is rendered into its
    representer's indicator, so a swapped or relabelled arm is a different
    term. ``swap`` exists only for the refusal test: it states the arms the
    wrong way round, and the audit must refuse it.
    """
    c = _contrast_parts(spec)
    lam1 = lean_lambda(Add(c["reps"][1][0]))
    lam0 = lean_lambda(Add(c["reps"][0][0]))
    if swap:
        lam1, lam0 = lam0, lam1
    return (
        f"{_TYPE_PREFIX} {c['sig']},\n"
        f"  (hRepr1 {c['app']}, hRepr0 {c['app']}) =\n"
        f"    ({lam1},\n     {lam0})"
    )


def contrast_deriv_binding(spec: ProblemSpec, tag: int, scale: str = "") -> str:
    """Arm ``tag``'s `deriv` IS ⟪hRepr_tag, ·⟫ on ⊤ — by structure.

    Same purpose as :func:`representer_deriv_binding`: the headline names
    `deriv1 - deriv0`, so each must be checked to be the Riesz map of its bound
    representer, not of the arm's candidate. ``scale`` exists only for the
    refusal test.
    """
    c = _contrast_parts(spec)
    app = c["app"]
    rhs = (f"(_root_.innerSL ℝ (hh{tag}.toLp (hRepr{tag} {app}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp "
           f"(⊤ : Submodule ℝ ↥(L2ZeroMean P)).subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (
        f"{_TYPE_PREFIX} {c['sig']} (hh{tag} : MemLp (hRepr{tag} {app}) 2 P),\n"
        f"  deriv{tag} {app} hh{tag} = {rhs}"
    )


class ContrastOfArms(Route):
    """The ATE, as a COMPOSITION of two separately certified arms.

    `NuisanceRepresenterFullTangent` already certifies the ATE, but
    monolithically: one representer, one candidate, one `ring`. That cannot
    distinguish "both arms are right" from "the two errors cancelled", and it
    makes no use of the fact that a contrast is a generic construction.

    This route certifies each arm on its own — each with its own level, its own
    propensity and its own outcome regression — and then applies
    `AutoEIF.Contrast.isEfficientInfluenceFunction_sub`, which is linearity of
    the derivative and of the inner product plus closure of a submodule. The
    derivation's single common-denominator expression is proved equal to the
    difference of the two arm candidates, so the composition is about the exact
    object AutoEIF returned.

    SCOPE IS THE MEET, NOT THE MAX. Both arms are representer-only: their `dψ`
    is `⟪h_a,·⟫` for an `h_a` Python emitted. A contrast of representer-only
    results inherits that missing connection, so this route records
    `functional_derivative_lean = NONE` — never more. In particular it does NOT borrow
    the MAR library adapter's functional connection for the treated arm: that
    theorem lives on StatLean's own measure and observed tangent space, and
    `isEfficientInfluenceFunction_sub` requires both arms on the SAME `P` and
    `T`. Composing across different tangent spaces is a type error here, which
    is exactly the protection wanted.
    """

    name = "contrast_of_arms"
    proof_latex = (
        r"The estimand is a difference of two functionals, $\Psi = \Psi_1 - "
        r"\Psi_0$, each of which has already been shown to admit an efficient "
        r"influence function --- $\varphi_1$ and $\varphi_0$ --- \emph{at the "
        r"same $P$ and over the same tangent space $T$}. That shared setting "
        r"is not a convention; it is what makes the two derivatives additive."
        "\n\n"
        r"Pathwise differentiation is linear, so for every $g \in T$ "
        r"\[ \dot\Psi_P(g) = \dot\Psi_{1,P}(g) - \dot\Psi_{0,P}(g) "
        r"= \langle \varphi_1, g\rangle - \langle \varphi_0, g\rangle "
        r"= \langle \varphi_1 - \varphi_0,\; g\rangle, \] "
        r"so $\varphi = \varphi_1 - \varphi_0$ represents the derivative of "
        r"the contrast. Membership is inherited: $T$ is a subspace, closed "
        r"under subtraction, so $\varphi_1, \varphi_0 \in T$ gives $\varphi "
        r"\in T$. Hence $\varphi$ is the efficient influence function of the "
        r"contrast."
    )
    description = (
        "ATE as a contrast: each arm certified separately on T = ⊤ against its "
        "own representer, then composed by AutoEIF.Contrast."
    )

    def _params(self, spec: ProblemSpec):
        if spec.estimand.kind != "ate" or not spec.model.tangent_is_full:
            return None
        p = spec.estimand.params
        return p["outcome"], p["treatment"], p["covariate"], p["levels"]

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        # The contrast lemmas travel INSIDE the certificate, read from
        # `lean/proofs/Contrast.lean` as a package resource. A build that did
        # not ship them must make the route DECLINE — producing
        # FORMAL_VERIFICATION_UNSUPPORTED with a reason — rather than raise out
        # of `generate`.
        return (self._params(spec) is not None
                and proof_sources_available("Contrast.lean"))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if not proof_sources_available("Contrast.lean"):
            return (
                "this route inlines `lean/proofs/Contrast.lean`, which is not "
                "available in this installation; reinstall from a wheel built "
                "with the `lean/proofs` package data, or run from a source "
                "checkout")
        if spec.estimand.kind != "ate":
            return (f"estimand kind {spec.estimand.kind!r} is not 'ate'; this "
                    f"route composes exactly two potential-outcome arms")
        if not spec.model.tangent_is_full:
            return "model tangent space is not the full L²₀(P)"
        return "route not applicable"

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the difference of the two arm candidates "
            "`(h₁ − ψ₁) − (h₀ − ψ₀)`. The generated `ate_raw_eq` clears both "
            "propensity denominators with `field_simp` and closes by `ring`, so "
            "a dropped arm, a swapped level, a flipped sign or a changed weight "
            "fails there rather than being absorbed"
        )

    @staticmethod
    def _binary_raw_ae_eq(binary: dict, sig, pos_hyps, hh_hyps, hc_hyps, raw_term, full1, full0,
                          pos_haves, treated, control, trt_name) -> str:
        """``ate_raw_ae_eq``: the candidate IS the difference of the arms, P-almost surely.

        Used only when the specification declares a binary support for the treatment. The
        first alternative is the pointwise proof used when no binary support is declared, so a
        candidate written in the route's own arrangement is proved by it. The
        second uses the two stated hypotheses: ``1{X = control} = 1 − 1{X = treated}``
        (from ``hbin``) and ``π_control(Z) = 1 − π_treated(Z)`` (``hcompl``), which turn a
        candidate written with the complement of an indicator or of a propensity into the
        same rational function. Lean checks both; nothing is trusted.
        """
        ind_t = lean_expr(Indicator(Obs(trt_name), treated))
        ind_c = lean_expr(Indicator(Obs(trt_name), control))
        pi_t = lean_expr(binary["defs"]["pi"][1])
        return f'''theorem ate_raw_ae_eq (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps}{binary["hyp_lines"]} :
    ({raw_term}) =ᵐ[P]
      (AutoEIF.Contrast.subC
        (candidate1 {full1}) (candidate0 {full0})).raw := by
  filter_upwards [hbin, hcompl] with ω hb hc
  simp only [AutoEIF.Contrast.subC_raw, candidate1, candidate0,
    hRepr1, hRepr0]{pos_haves}
  have hnz_c' := hnz_{lean_function_name(binary["defs"]["pi"][0].name)}'
  rw [hc] at hnz_c'
  have hq1 : (-1 : ℝ) * {pi_t} + 1 ≠ 0 := by
    intro h
    apply hnz_c'
    linarith
  have hq3 : -{pi_t} + 1 ≠ 0 := by
    intro h
    apply hnz_c'
    linarith
  have hq2 : {pi_t} ≠ 1 := by
    intro h
    apply hnz_c'
    rw [h]
    norm_num
  first
  | (field_simp
     try ring
     done)
  | (rw [hc]
     rcases hb with hb | hb
     all_goals
       norm_num [hb]
       try field_simp
       try ring
       done)
  | (have hind : {ind_c} = (1 : ℝ) - {ind_t} := by
       rcases hb with hb | hb
       · simp only [hb]
         norm_num
       · simp only [hb]
         norm_num
     rw [hind]
     rw [hc]
     field_simp
     try ring
     done)

'''

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        out_name, trt_name, cov_name, levels = self._params(spec)
        treated, control = levels
        arms = []
        for tag_i, level in ((1, treated), (0, control)):
            summands, psi = _arm_representer(out_name, trt_name, cov_name, level)
            arms.append((tag_i, level, Add(summands), psi))

        names = sorted({n.name for n in _obs_names(candidate)}
                       | {out_name, trt_name, cov_name})
        coord = lean_names(names)
        nuis = [lean_function_name(n) for n in sorted({n.name for a in arms
                                                        for n in _nuisance_atoms(a[2])})]
        params = [lean_function_name(p) for p in sorted({p for a in arms
                                                         for p in _param_names(a[3])})]
        inverted = sorted({n for a in arms for n in _inverted_nuisances(a[2])},
                          key=lambda n: n.name)
        pos_names = [f"hnz_{lean_function_name(n.name)}" for n in inverted]
        pos_hyps = "".join(
            f"\n    ({hn} : ∀ ω : Ω, {lean_expr(n)} ≠ 0)"
            for hn, n in zip(pos_names, inverted)
        )
        pos_args = "".join(f" {hn}" for hn in pos_names)

        sig = (f"({coord} : Ω → ℝ) ({' '.join(nuis)} : ℝ → ℝ) "
               f"({' '.join(params)} : ℝ)")
        app = f"P {coord} {' '.join(nuis)} {' '.join(params)}"
        # Each arm's representer and its own centring scalar. Everything about
        # an arm — its level, its propensity, its regression, its plug-in — is
        # named after that arm, so nothing can be shared by accident.
        arm_defs: List[str] = []
        for tag_i, level, h, psi in arms:
            lvl = str(level)
            arm_defs.append(f'''
/-- Arm {tag_i}: the AIPW representer at treatment level {lvl}. The level appears
in the rendered indicator, so an arm generated at a different level is a
different Lean term. -/
noncomputable def hRepr{tag_i} (P : Measure Ω) [IsProbabilityMeasure P]
    {sig} : Ω → ℝ :=
  {lean_lambda(h)}

/-- Arm {tag_i}'s candidate influence function, `h_{tag_i} − ψ_{tag_i}`. -/
noncomputable def candidate{tag_i} (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}
    (hh{tag_i} : MemLp (hRepr{tag_i} {app}) 2 P)
    (hc{tag_i} : (∫ ω, hRepr{tag_i} {app} ω ∂P) = {lean_expr(psi)}) :
    CandidateIF P where
  raw := fun ω => hRepr{tag_i} {app} ω - {lean_expr(psi)}
  memLp2 := hh{tag_i}.sub (memLp_const _)
  mean_zero := by
    have hint : Integrable (hRepr{tag_i} {app}) P :=
      hh{tag_i}.integrable (by norm_num)
    rw [integral_sub hint (integrable_const _), hc{tag_i}]
    simp

theorem candidate{tag_i}_coe (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}
    (hh{tag_i} : MemLp (hRepr{tag_i} {app}) 2 P)
    (hc{tag_i} : (∫ ω, hRepr{tag_i} {app} ω ∂P) = {lean_expr(psi)}) :
    ((candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean : Lp ℝ 2 P)
      = hh{tag_i}.toLp (hRepr{tag_i} {app})
        - (∫ ω, hRepr{tag_i} {app} ω ∂P) • oneL2 P := by
  have h : ((candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate{tag_i} {app} hh{tag_i} hc{tag_i}).memLp2.toLp
          (candidate{tag_i} {app} hh{tag_i} hc{tag_i}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate{tag_i} {app} hh{tag_i} hc{tag_i}).memLp2.coeFn_toLp
  have h2 := hh{tag_i}.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hh{tag_i}.toLp (hRepr{tag_i} {app}))
      ((∫ ω, hRepr{tag_i} {app} ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, hRepr{tag_i} {app} ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3]
  simp only [candidate{tag_i}]
  rw [hc{tag_i}]
  ring

/-- Arm {tag_i}'s derivative, `dψ_{tag_i}(g) = ⟪h_{tag_i}, g⟫`, built from the
ESTIMAND's arm at level {lvl}. -/
noncomputable def deriv{tag_i} (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}
    (hh{tag_i} : MemLp (hRepr{tag_i} {app}) 2 P) :
    ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ :=
  (innerSL ℝ (hh{tag_i}.toLp (hRepr{tag_i} {app}))).comp
    ((L2ZeroMean P).subtypeL.comp (⊤ : Submodule ℝ ↥(L2ZeroMean P)).subtypeL)

/-- **Arm {tag_i} is certified on its own.** This is the object the contrast
composes; it does not depend on the other arm in any way. -/
theorem arm{tag_i}_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}
    (hh{tag_i} : MemLp (hRepr{tag_i} {app}) 2 P)
    (hc{tag_i} : (∫ ω, hRepr{tag_i} {app} ω ∂P) = {lean_expr(psi)}) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv{tag_i} {app} hh{tag_i})
      (candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate{tag_i}_coe {app} hh{tag_i} hc{tag_i}
  show inner ℝ ((candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean)
      ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate{tag_i} {app} hh{tag_i} hc{tag_i}).toL2ZeroMean
            : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [deriv{tag_i}, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring
''')

        raw_term = lean_lambda(candidate)
        raw_at = lean_expr(candidate)
        hc_hyps = "".join(
            f"\n    (hc{t} : (∫ ω, hRepr{t} {app} ω ∂P) = {lean_expr(p)})"
            for t, _l, _h, p in arms)
        hh_hyps = "".join(
            f"\n    (hh{t} : MemLp (hRepr{t} {app}) 2 P)" for t, _l, _h, _p in arms)
        hh_args = " ".join(f"hh{t}" for t, _l, _h, _p in arms)
        full1 = f"{app} hh1 hc1"
        full0 = f"{app} hh0 hc0"
        pos_haves = "".join(f"\n  have {hn}' := {hn} ω" for hn in pos_names)

        binary = _contrast_parts(spec)["binary"]
        bin_hyps, bin_args = binary["hyp_lines"], binary["args"]
        if not binary["hyps"]:
            # No declared binary support: the pointwise equality theorem.
            raw_eq_theorem = f'''theorem ate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps} (ω : Ω) :
    {raw_at}
      = (AutoEIF.Contrast.subC
          (candidate1 {full1}) (candidate0 {full0})).raw ω := by
  simp only [AutoEIF.Contrast.subC_raw, candidate1, candidate0,
    hRepr1, hRepr0]{pos_haves}
  field_simp
  try ring

'''
            candidate_def = f'''noncomputable def candidateATE (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    have hform : ({raw_term})
        = (AutoEIF.Contrast.subC
            (candidate1 {full1}) (candidate0 {full0})).raw :=
      funext (fun ω => ate_raw_eq {app}{pos_args} {hh_args} hc1 hc0 ω)
    rw [hform]
    exact (AutoEIF.Contrast.subC
      (candidate1 {full1}) (candidate0 {full0})).memLp2
  mean_zero := by
    have hform : ({raw_term})
        = (AutoEIF.Contrast.subC
            (candidate1 {full1}) (candidate0 {full0})).raw :=
      funext (fun ω => ate_raw_eq {app}{pos_args} {hh_args} hc1 hc0 ω)
    rw [hform]
    exact (AutoEIF.Contrast.subC
      (candidate1 {full1}) (candidate0 {full0})).mean_zero

'''
            ae_eq_use = (f"(Filter.Eventually.of_forall\n"
                         f"        (fun ω => ate_raw_eq {app}{pos_args} {hh_args} hc1 hc0 ω))")
        else:
            raw_eq_theorem = self._binary_raw_ae_eq(
                binary, sig, pos_hyps, hh_hyps, hc_hyps, raw_term, full1, full0, pos_haves,
                treated, control, trt_name)
            candidate_def = f'''noncomputable def candidateATE (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps}{bin_hyps} : CandidateIF P where
  raw := {raw_term}
  memLp2 := MemLp.ae_eq
    (ate_raw_ae_eq {app}{pos_args} {hh_args} hc1 hc0{bin_args}).symm
    (AutoEIF.Contrast.subC
      (candidate1 {full1}) (candidate0 {full0})).memLp2
  mean_zero :=
    (integral_congr_ae
      (ate_raw_ae_eq {app}{pos_args} {hh_args} hc1 hc0{bin_args})).trans
      (AutoEIF.Contrast.subC
        (candidate1 {full1}) (candidate0 {full0})).mean_zero

'''
            ae_eq_use = f"(ate_raw_ae_eq {app}{pos_args} {hh_args} hc1 hc0{bin_args})"

        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        arm_nuisances = {tag_i: _arm_nuisance_summary(h) for tag_i, _l, h, _p in arms}
        body = f'''{prov}
{_IMPORTS}{_OPENS}
open scoped InnerProductSpace

{contrast_prelude()}
{_NAMESPACE}
/-! ## The two arms, and what distinguishes them

    treated arm   {trt_name} = {treated}   {arm_nuisances[1]}
    control arm   {trt_name} = {control}   {arm_nuisances[0]}

Both levels are rendered into the arms' indicators below, and each arm carries
its own nuisance binders and its own centring scalar. Nothing is shared between
them except the observation coordinates and the measure. -/

/-- The treated arm's declared level. -/
def levelTreated : ℝ := {lean_expr(Const(treated))}

/-- The control arm's declared level. -/
def levelControl : ℝ := {lean_expr(Const(control))}

/-- The two levels are distinct. A contrast of identical levels is identically
zero and is not an average treatment effect; this is where that is checked. -/
theorem levels_distinct : levelTreated ≠ levelControl := by
  simp only [levelTreated, levelControl]
  norm_num
{"".join(arm_defs)}
/-- The AutoEIF candidate, rendered verbatim from the canonical IR, IS the
difference of the two arm candidates.

This is the load-bearing step of the contrast. The derivation returns one
expression over the common denominator `π₁·π₀`; here it is related to
`(h₁ − ψ₁) − (h₀ − ψ₀)` by `field_simp` and `ring` under the two positivity
hypotheses. Dropping an arm, swapping the levels, flipping a sign or changing a
weight all fail here. -/
{raw_eq_theorem}/-- The AutoEIF candidate for the contrast, rendered verbatim from the IR. -/
{candidate_def}theorem ate_toL2 (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps}{bin_hyps} :
    (candidateATE {app}{pos_args} {hh_args} hc1 hc0{bin_args}).toL2ZeroMean
      = (candidate1 {full1}).toL2ZeroMean
        - (candidate0 {full0}).toL2ZeroMean := by
  have hsub : (candidateATE {app}{pos_args} {hh_args} hc1 hc0{bin_args}).toL2ZeroMean
      = (AutoEIF.Contrast.subC
          (candidate1 {full1}) (candidate0 {full0})).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq
      {ae_eq_use}
  rw [hsub, AutoEIF.Contrast.subC_toL2]

/-- **AutoEIF certificate (contrast).** The candidate is the efficient influence
function of `dψ₁ − dψ₀` on the full tangent space.

The proof is a COMPOSITION: two arm certificates, each proved on its own, joined
by `AutoEIF.Contrast.isEfficientInfluenceFunction_sub`. The arms must share `P`
and `T`, which is a type constraint rather than a comment.

SCOPE. Each arm's `dψ_a` is `⟪h_a,·⟫` for a representer AutoEIF's Python
emitted; no Lean definition of Ψ_a enters. A contrast of representer-only
results inherits that gap — it does not repair it — so the scope recorded for
this certificate is the MEET of the two arms', never the stronger of them. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    {sig}{pos_hyps}{hh_hyps}{hc_hyps}{bin_hyps} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv1 {app} hh1 - deriv0 {app} hh0)
      (candidateATE {app}{pos_args} {hh_args} hc1 hc0{bin_args}).toL2ZeroMean := by
  rw [ate_toL2 {app}{pos_args} {hh_args} hc1 hc0{bin_args}]
  exact AutoEIF.Contrast.isEfficientInfluenceFunction_sub
    (arm1_certificate {full1}) (arm0_certificate {full0})

#print axioms arm1_certificate
#print axioms arm0_certificate
#print axioms autoeif_certificate

end AutoEIF.Generated
'''
        overlap = tuple(
            f"Overlap/positivity for the arm whose propensity is {n.name}: "
            f"bound in the certificate as `∀ ω, {lean_expr(n)} ≠ 0`."
            for n in inverted
        )
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=contrast_expected_type(spec),
            # (candidate, derivative, …) by the runner's contract: the
            # derivative of the contrast is `deriv1 - deriv0`, pinned by the
            # pair of arm representers and then by each arm's `deriv`.
            candidate_binding=(contrast_candidate_binding(spec, candidate),
                               contrast_hrepr_binding(spec),
                               contrast_deriv_binding(spec, 1),
                               contrast_deriv_binding(spec, 0)),
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all "
                "of L²₀(P), and BOTH arms are certified on that same space — "
                "the contrast lemma requires it.",
                f"The contrast is between treatment level {treated} and level "
                f"{control} of {trt_name}; both levels are rendered into the "
                f"arms' indicators and `levels_distinct` checks they differ.",
                "Each arm's representer is square-integrable under P.",
            ) + overlap + (
                "Each arm's centring scalar equals the mean of that arm's "
                "representer (∫h_a = ψ_a). This is what makes each arm's "
                "candidate mean-zero; it says nothing about whether the "
                "candidate represents the derivative, which is proved.",
                "Each arm's nuisance binders are the true propensity and "
                "outcome regression under P, for that arm's level. The theorem "
                "holds for any functions satisfying the hypotheses; that these "
                "particular ones make h_a the representer of the DECLARED arm "
                "is checked numerically, not formally.",
            ) + _binary_assumptions(binary, trt_name, treated, control),
            scope=_request_declarations.ContrastOfArms_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def _span_projection(spec: ProblemSpec):
    """`(representer, projection)` for a declared finite span, or ``None``.

    Recomputed FROM THE SPECIFICATION — the estimand's representer, centred, and
    the model's declared generators — never from the candidate handed in. That
    independence is the point: the Gram system the certificate proves things
    about has to be the one the estimand and model determine, so a candidate
    that is not the projection fails the generated `candidate_raw_eq` instead of
    quietly redefining what was projected.
    """
    if spec.model.kind != "score_span":
        return None
    h = representer_for(spec)
    if h is None:
        return None
    proj = project_symbolic(spec.model.tangent, centred_representer(h))
    if not proj.ok:
        return None
    return h, proj


class ProjectedSpannedTangent(Route):
    """The PROJECTION onto a declared finite span.

    The case `RepresenterSpannedTangent` cannot reach. When the estimand's own
    influence function does not lie in the declared span — `Ψ = E[Y]` on
    `T = span{Z − E[Z]}` is the smallest example — the efficient influence
    function is a different object, `Cov(Y,Z)/Var(Z)·(Z − E[Z])`.
    The symbolic derivation returns it; this route certifies it.

    WHAT IS PROVED. With `bᵢ` the centred generators and `h` the representer
    built from the estimand:

        Σᵢ cᵢ E[bᵢbⱼ] = E[(h − E[h])·bⱼ]   for every generator j
        φ = Σᵢ cᵢ bᵢ ∈ T
        ⟹ φ is the EIF of dψ = ⟪h,·⟫ on T

    The first line is a real algebraic goal discharged under `det G ≠ 0`, not a
    library lemma applied blind. This matters because
    Lean totalises `x / 0 = 0`, so a singular Gram must make the normal equations
    UNPROVABLE rather than automatically true, and it does.

    The generic Hilbert-space half — agreement on generators propagating to the
    span, and membership plus representation giving the EIF — lives in
    `lean/proofs/Projection.lean` and is dimension-free. Nothing in it mentions
    a matrix or a determinant, which is what keeps the generated file from
    growing a hand-expanded determinant proof per dimension.
    """

    name = "projected_spanned_tangent"
    proof_latex = (
        r"The model is restricted to a finite-dimensional tangent space, "
        r"$T = \operatorname{span}\{b_1, \dots, b_k\}$ with $b_i$ the centred "
        r"generators. The unrestricted representer $h$ need not lie in $T$, so "
        r"the efficient influence function is its projection, and the "
        r"candidate is written $\varphi = \sum_i c_i b_i$."
        "\n\n"
        r"The coefficients are those of the \emph{normal equations}: "
        r"\[ \sum_j \langle b_i, b_j\rangle\, c_j \;=\; \langle h, b_i\rangle "
        r"\qquad (i = 1, \dots, k), \] "
        r"a $k \times k$ linear system whose matrix is the Gram matrix of the "
        r"generators; it has a unique solution precisely when that matrix is "
        r"non-degenerate, which is carried as an explicit hypothesis. "
        r"Satisfying these equations makes $\langle \varphi, b_i\rangle = "
        r"\langle h, b_i\rangle = \dot\Psi_P(b_i)$ on every generator, and "
        r"agreement on a generating set extends to the whole span by linearity "
        r"and continuity of the inner product. Membership holds by "
        r"construction, $\varphi$ being a combination of the $b_i$. Hence "
        r"$\varphi$ is the efficient influence function."
        "\n\n"
        r"\noindent\emph{Geometrically}, $\varphi = \Pi_T h$: the residual "
        r"$h - \varphi$ is orthogonal to $T$, which is why projecting cannot "
        r"increase the variance bound."
    )
    description = (
        "Restricted tangent T = span{cᵢ − E[cᵢ]}: the candidate is the "
        "PROJECTION Π_T(h − E[h]); its normal equations and membership are "
        "proved, then the reusable AutoEIF.Projection theorem gives the EIF."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        # Independent of the candidate: whether THIS candidate is
        # the projection is what the generated proof decides, in Lean. It is
        # NOT independent of the Projection library, which is inlined from a
        # package resource — see `ContrastOfArms.applies`.
        return (_span_projection(spec) is not None
                and proof_sources_available("Projection.lean"))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if not proof_sources_available("Projection.lean"):
            return (
                "this route inlines `lean/proofs/Projection.lean`, which is not "
                "available in this installation; reinstall from a wheel built "
                "with the `lean/proofs` package data, or run from a source "
                "checkout")
        if spec.model.kind != "score_span":
            return f"model kind {spec.model.kind!r} is not 'score_span'"
        if representer_for(spec) is None:
            return (
                f"no Riesz representer is encoded for estimand kind "
                f"{spec.estimand.kind!r}, so the right-hand side of the normal "
                f"equations could not be built from the estimand"
            )
        proj = project_symbolic(spec.model.tangent, centred_representer(
            representer_for(spec)))
        return f"no closed-form projection onto the declared span: {proj.reason}"

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        pair = _span_projection(spec)
        if pair is None:
            return ""
        _h, proj = pair
        if candidate == proj.node:
            return ("the candidate is structurally the projection AutoEIF "
                    "computed, so the failure is unlikely to be the candidate")
        return (
            "the candidate is not Π_T(h − E[h]) for this estimand and declared "
            "span; the generated `candidate_raw_eq` relates the two by `ring` "
            "against the rendered Cramer coefficients, so anything other than "
            "rearrangement fails there"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        h, proj = _span_projection(spec)
        # Coordinates come from the ESTIMAND's representer and the MODEL's
        # generators, not from the candidate. A candidate mentioning anything
        # else then fails to elaborate, which is the correct outcome.
        coords = sorted({n.name for n in _obs_names(h)} | set(proj.coords))
        cert = span_certificate(spec, candidate, proj, h, coords, self.name)
        return GeneratedArtifact(
            route=self.name,
            source=cert.source,
            theorem_name=cert.theorem_name,
            module_name="AutoEIFCertificate",
            expected_type=cert.expected_type,
            candidate_binding=span_bindings(candidate, proj, h, coords),
            assumptions=cert.assumptions,
            scope=cert.scope,
            candidate_sha=candidate_hash(candidate),
        )



# ---------------------------------------------------------------------------
# The fixed-reference selected mean
# ---------------------------------------------------------------------------
#
# WHY THIS IS NOT `MARMeanLibraryAdapter`, AND NOT `RepresenterFullTangent`.
#
# `MARMeanLibraryAdapter` proves a DIFFERENT target: the selected outcome
# regression averaged over the CURRENT covariate law. This parameter averages it
# over a FIXED, KNOWN reference population G_0. The two differ by exactly the
# centred current-population augmentation `y(X) − ∫ y dP_X`, which is mean zero
# and pairs correctly against an outcome score — so an outcome-only check cannot
# separate them — and which disagrees along a covariate-density score. Reusing
# the MAR theorem here would silently certify the wrong functional.
#
# `RepresenterFullTangent` cannot be reused either, for a structural reason: its
# candidate is `h − E[h]` and its `MemLp (hRepr …) 2 P` is a HYPOTHESIS. Here
# the candidate IS the representer, uncentred, and both `MemLp φ 2 P` and
# `∫ φ dP = 0` are CONCLUSIONS of the theorem, proved from the law-level
# hypotheses listed in `FIXED_REFERENCE_HYPOTHESIS_KEYS` (steps (ii) and (iii) of
# the route's `proof_latex`). Taking them as binders would assume two of the four
# things being proved.

#: The seven hypotheses of the conditional theorem. Kept as a tuple of KEYS so
#: the correspondence is checkable by a test rather than asserted in prose:
#: `tests/test_route_fixed_reference.py` requires seven distinct keys, each
#: reported as an `[key]` assumption of the generated certificate.
FIXED_REFERENCE_HYPOTHESIS_KEYS = (
    "probability_law",
    "locally_nonparametric_model",
    "fixed_reference_dominated",
    "propensity_bounded_away",
    "bounded_density_ratio",
    "square_integrable_outcome",
    "selected_conditional_mean_identity",
)

#: The binder prefix for this route, and the binder ORDER is load-bearing.
#:
#: This statement quantifies over a conditioning sub-σ-algebra `m` as well as
#: the ambient one, so both are in scope — and Lean puts every local hypothesis
#: of class type into the instance set, an explicit `(m : MeasurableSpace Ω)`
#: included. Whichever was declared LAST wins the search.
#:
#: Declaring the ambient one last is therefore not a style choice. With
#: `[m₀ : …]` first and `(m : …)` after it, every later `Measure Ω`,
#: `MemLp … P` and `CandidateIF P` synthesises `m` and fails with
#: "synthesized m, inferred m₀". Writing the measure as
#: `Measure[m₀] Ω` with `m₀` a plain implicit binder does NOT fix it either:
#: StatLean's `CandidateIF` and `L2ZeroMean` take the σ-algebra
#: instance-implicitly, so the search happens inside them. Ordering fixes it.
_FR_TYPE_PREFIX = ("∀ {Ω : Type*} (m : MeasurableSpace Ω) "
                   "[m₀ : MeasurableSpace Ω] (P : Measure Ω) "
                   "[IsProbabilityMeasure P]")

#: The same prefix for the declarations that do NOT mention `m`. They must not
#: bind it: an unused `(m : MeasurableSpace Ω)` would be a second local instance
#: shadowing the ambient one at every use site of the declaration.
_FR_AMBIENT_PREFIX = ("∀ {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
                      "[IsProbabilityMeasure P]")

#: The corresponding Lean binder text (not a ∀-type), for the generated
#: declarations themselves.
_FR_SIG = ("(m : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
           "[IsProbabilityMeasure P]")
_FR_AMBIENT_SIG = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _fr_names(spec: ProblemSpec):
    """Coordinate and symbol names, from the ESTIMAND. Never from the candidate."""
    p = spec.estimand.params
    return {
        "out": p["outcome"],
        "ind": p["indicator"],
        "cov": p["covariate"],
        "ref": p["reference_density"],
        "sel": p["selected_density"],
        "reg": p["regression"],
    }


def _fr_lean_names(spec: ProblemSpec):
    """:func:`_fr_names` spelled for the certificate being generated."""
    return {k: (lean_name(v) if k in ("out", "ind", "cov") else lean_function_name(v))
            for k, v in _fr_names(spec).items()}


def fixed_reference_representer_for(spec: ProblemSpec):
    """The derivative representer `K`, built from the ESTIMAND alone.

        K(o) = p_0(x) · 1{r = 1} · (y − y(x)) / f_{X,R}(x, 1)

    Structurally parallel to :func:`representer_for`, and load-bearing in the
    same way: `hRepr` is rendered from THIS, the certificate's `candidate` is
    rendered from the IR the derivation actually produced, and the generated
    proof has to reconcile them. Nothing here reads a candidate, so a wrong
    candidate cannot steer the derivative it is checked against.

    Where the formula comes from is recorded separately and is not this
    function's claim to make: `autoeif.score_calculus.score_action` reduces the
    STORED compiled derivative, along dominated score directions, to
    `∫ K · s · f dμ`, the formula this function renders from the specification.
    """
    if spec.estimand.kind != "fixed_reference_selected_mean":
        return None
    n = _fr_names(spec)
    ind = Indicator(Obs(n["ind"]), Fraction(1))
    p0 = Nuisance(n["ref"], (Obs(n["cov"]),))
    reg = Nuisance(n["reg"], (Obs(n["cov"]),))
    den = Pow(Nuisance(n["sel"], (Obs(n["cov"]), Const(Fraction(1)))), -1)
    return Mul((
        Add((
            Mul((Const(Fraction(-1)), ind, p0, reg)),
            Mul((ind, p0, Obs(n["out"]))),
        )),
        den,
    ))


def _fr_binders(spec: ProblemSpec) -> str:
    """Every binder after `P`, in one place, rendered from the spec.

    Two groups:

    * the SETTING. `Ω` is abstract, so what the prose can leave to notation
      (that `R` is `{0,1}`-valued, that `p_0`, `y` and `f_{X,R}(·,1)` are
      functions of the covariate, that `f_{X,R}(x,1) = p(x)e(x)`) has to be
      stated.
    * the seven HYPOTHESES, one per key of `FIXED_REFERENCE_HYPOTHESIS_KEYS`.
      Each is a statement about the law and the model. None mentions the
      candidate, centring, representation, orthogonality or efficiency.
    """
    n = _fr_lean_names(spec)
    out, ind, cov = n["out"], n["ind"], n["cov"]
    ref, sel, reg = n["ref"], n["sel"], n["reg"]
    return f"""
    ({ind} {cov} {out} : Ω → ℝ) ({sel} : ℝ → ℝ → ℝ) ({ref} {reg} : ℝ → ℝ)
    (hm : m ≤ m₀)
    (hRm : StronglyMeasurable[m] {ind})
    (hym : StronglyMeasurable[m] (fun ω => {reg} ({cov} ω)))
    (hwm : StronglyMeasurable[m]
      (fun ω => {ref} ({cov} ω) * ({sel} ({cov} ω) (1 : ℝ))⁻¹))
    (hRbin : ∀ ω, {ind} ω = 0 ∨ {ind} ω = 1)
    (pX eX : Ω → ℝ)
    (hfact : ∀ᵐ ω ∂P, {sel} ({cov} ω) (1 : ℝ) = pX ω * eX ω)
    (hRef : ∀ᵐ ω ∂P, 0 ≤ {ref} ({cov} ω) ∧ 0 < pX ω)
    (hepsilon : ℝ) (hepos : 0 < hepsilon) (hpos : ∀ᵐ ω ∂P, hepsilon ≤ eX ω)
    (hbnd : ℝ) (hratio : ∀ᵐ ω ∂P, {ref} ({cov} ω) ≤ hbnd * pX ω)
    (hY2 : MemLp (fun ω => {ind} ω * {out} ω) 2 P)
    (hnuis : P[fun ω => {ind} ω * {out} ω | m]
      =ᵐ[P] fun ω => {ind} ω * {reg} ({cov} ω))"""


def _fr_args(spec: ProblemSpec) -> str:
    """The same binders, as an argument list. Order must match `_fr_binders`."""
    n = _fr_lean_names(spec)
    return (f"m P {n['ind']} {n['cov']} {n['out']} {n['sel']} {n['ref']} "
            f"{n['reg']} hm hRm hym hwm hRbin pX eX hfact hRef hepsilon "
            f"hepos hpos hbnd hratio hY2 hnuis")


def fixed_reference_expected_type(spec: ProblemSpec) -> str:
    """The headline ∀-type, rebuilt from the specification.

    Rendered by a function that shares no text with the proof template, for the
    reason `representer_expected_type` gives: a type spliced out of the
    f-string that renders the theorem would be true by construction.
    """
    if fixed_reference_representer_for(spec) is None:
        return ""
    binders = _fr_binders(spec)
    args = _fr_args(spec)
    return (
        f"{_FR_TYPE_PREFIX}{binders},\n"
        f"  Pathwise.IsEfficientInfluenceFunction\n"
        f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
        f"    (deriv {args} (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
        f"    (candidate {args}).toL2ZeroMean"
    )


def fixed_reference_candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    """`candidate.raw` IS the IR term the report displays — by structure."""
    if fixed_reference_representer_for(spec) is None:
        return ""
    return (f"{_FR_TYPE_PREFIX}{_fr_binders(spec)},\n"
            f"  (candidate {_fr_args(spec)}).raw = {lean_lambda(candidate)}")


def fixed_reference_hrepr_binding(spec: ProblemSpec) -> str:
    """`hRepr` IS the representer built from the estimand — by structure.

    Same purpose as :func:`representer_hrepr_binding`: `deriv` is a fixed
    formula over `hRepr`, so pinning `hRepr` pins the derivative the headline is
    stated relative to.
    """
    repr_ir = fixed_reference_representer_for(spec)
    if repr_ir is None:
        return ""
    n = _fr_lean_names(spec)
    return (
        f"{_FR_AMBIENT_PREFIX} ({n['ind']} {n['cov']} {n['out']} : Ω → ℝ) "
        f"({n['sel']} : ℝ → ℝ → ℝ) ({n['ref']} {n['reg']} : ℝ → ℝ),\n"
        f"  hRepr P {n['ind']} {n['cov']} {n['out']} {n['sel']} {n['ref']} "
        f"{n['reg']} = {lean_lambda(repr_ir)}"
    )


def fixed_reference_deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    """`deriv` IS ⟪hRepr, ·⟫ on T — by structure, as for the representer route.

    The square-integrability proof is quantified (`hh`), not named: `MemLp` is
    a proposition, so any two proofs are definitionally equal and the right
    side depends on `hRepr` alone, which :func:`fixed_reference_hrepr_binding`
    pins. Naming the artifact's own lemma would let the artifact choose what
    that lemma says. ``scale`` exists only for the refusal test.
    """
    if fixed_reference_representer_for(spec) is None:
        return ""
    n = _fr_lean_names(spec)
    fn_args = f"{n['ind']} {n['cov']} {n['out']} {n['sel']} {n['ref']} {n['reg']}"
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr P {fn_args}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"{_FR_TYPE_PREFIX}{_fr_binders(spec)}\n"
            f"    (hh : MemLp (hRepr P {fn_args}) 2 P)"
            f" (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv {_fr_args(spec)} T = {rhs}")


def fixed_reference_provenance_binding(spec: ProblemSpec) -> tuple:
    """The DECLARED MEASURE and the density table, bound rather than commented.

    The same functional over a continuous and over a discrete
    covariate produces the SAME candidate and therefore the same candidate
    hash; the sealed density-binding tables differ, because the dominating
    measures differ. A certificate bound to the candidate hash alone would be
    ambiguous between them — it would be a true statement about two different
    runs, and a reader could not tell which one issued it.

    So the certificate carries two string definitions and these equations pin
    them, elaborated by `rfl` in the replayed environment outside the artifact.
    They bind PROVENANCE, not mathematics, and the docstring of the generated
    definitions says exactly that: the proposition the kernel checks is
    identical for the two cases.

    TWO equations, not one conjunction: the audit driver discharges each with
    `by intros; rfl`, and `rfl` does not prove `A ∧ B`. A conjunction here would
    fail the audit for a reason unrelated to the binding.
    """
    p = spec.estimand.params
    if spec.estimand.kind != "fixed_reference_selected_mean":
        return ()
    table = p.get("density_table_sha256", "")
    return (f'referenceMeasure = "{p["reference_measure"]}"',
            f'densityTableSha = "{table}"')


class FixedReferenceSelectedMean(Route):
    """The selected outcome mean over a FIXED reference population.

    Applicability: estimand kind ``fixed_reference_selected_mean`` and a full
    tangent space. A restricted tangent declaration is refused rather than
    improvised: the tangent-membership step (step (iv) of `proof_latex`) is
    `φ ∈ L²₀(P) = T` and nothing else, and under a proper subspace
    the canonical gradient is a projection this route does not compute.

    Three separate objects, three separate renderings:

    * `hRepr` is rendered from :func:`fixed_reference_representer_for`, which
      reads the ESTIMAND. It never sees a candidate.
    * `deriv` is `⟪hRepr, ·⟫`, a fixed formula over `hRepr`, and the audit
      elaborates an equation pinning `hRepr` outside the artifact.
    * `candidate.raw` is the IR the derivation actually produced, and the audit
      elaborates an equation pinning THAT.

    The certificate then has to prove `candidate.toL2ZeroMean` equals
    `hRepr`'s L² class. A candidate that is not the representer — wrong arm,
    wrong sign, `f_X` in place of `f_{X,R}`, `p_0` omitted, a constant added, a
    current-population augmentation added — makes that proof fail. It is not
    checked in Python, and `applies` does not look at the
    candidate.

    **What is assumed and what is proved.** Square-integrability and centring
    are PROVED, from the seven hypotheses, through
    `AutoEIF.FixedReferenceMean`. That file is inlined as the prelude and
    mentions no influence function.
    """

    name = "fixed_reference_selected_mean"
    description = (
        "The selected outcome regression averaged over a fixed, known reference "
        "population: φ = p_0(X)1{R=1}(Y − y(X))/f_{X,R}(X,1). Centring and L² "
        "are proved from law-level hypotheses, then StatLean "
        "candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Write $O=(X,R,Y)$, let $G_0$ be a \emph{fixed, known} reference "
        r"population with density $p_0$, and let "
        r"$\tau(P)=\int y_P(x)\,p_0(x)\,\mathrm{d}x$ with "
        r"$y_P(x)=\mathbb{E}_P[Y\mid R=1,X=x]$. The fixedness of $G_0$ is what "
        r"individuates the parameter: replacing $p_0$ by the current covariate "
        r"density gives the missing-at-random mean, a different target with a "
        r"different influence function."
        "\n\n"
        r"The compiled derivative's representer is "
        r"\[ K(x,r,y)=\frac{p_0(x)\,\mathbf{1}\{r=1\}\,(y-y_P(x))}{f_{X,R}(x,1)}, \] "
        r"where $f_{X,R}(\cdot,1)$ is the \emph{selected} measure --- the law of "
        r"$X$ restricted to $\{R=1\}$, its mass $\mathbb{P}(R=1)$ left "
        r"unrenormalised. Writing $W=p_0(X)/f_{X,R}(X,1)$ and "
        r"$U=\mathbf{1}\{R=1\}(Y-y(X))$, the certificate proves four things from "
        r"hypotheses about the law alone."
        "\n\n"
        r"\emph{(i) Bounded weight.} With $f_{X,R}(x,1)=p(x)e(x)$, "
        r"$p_0\le M p$ and $e\ge\varepsilon>0$, one has $0\le W\le M/\varepsilon$."
        r" \emph{(ii) $L^2$.} $y(X)\mathbf{1}\{R=1\}\in L^2$ follows from "
        r"$\mathbb{E}[Y^2\mathbf{1}\{R=1\}]<\infty$ by conditional Jensen, so "
        r"$U\in L^2$, and $|WU|\le (M/\varepsilon)|U|$ gives $WU\in L^2$. "
        r"\emph{(iii) Centring.} $\mathbb{E}[U\mid\sigma(X,R)]=0$ is exactly the "
        r"nuisance identity, and $W$ is $\sigma(X,R)$-measurable, so "
        r"$\mathbb{E}[WU]=\mathbb{E}[W\,\mathbb{E}[U\mid\sigma(X,R)]]=0$. "
        r"\emph{(iv) Representation and membership.} $\mathrm{d}\psi$ is "
        r"$\langle K,\cdot\rangle$, built from the estimand; the candidate's "
        r"$L^2$ class is $K$'s, so it represents $\mathrm{d}\psi$ on all of "
        r"$L^2_0(P)$, and being mean-zero and square-integrable it lies there."
        "\n\n"
        r"\noindent\emph{Scope.} Boundedness of $p_0/p$ is a sufficient condition "
        r"used here, not a necessary one; the same conclusions hold under the "
        r"weaker moment condition "
        r"$\mathbb{E}[w(X)^2e(X)^{-2}\mathbf{1}\{R=1\}(Y-y(X))^2]<\infty$ with "
        r"$w=p_0/p$."
        "\n\n"
        r"\noindent\emph{Remark.} No hypothesis mentions the candidate: "
        r"centring, square-integrability, representation and tangent membership "
        r"are conclusions. The argument does not use a point-mass contamination "
        r"path, which is not valid for this parameter when the covariate is "
        r"continuous (Luedtke, Carone and van der Laan, 2015, p.~876)."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "fixed_reference_selected_mean":
            return False
        if not spec.model.tangent_is_full:
            return False
        # A packaging problem must downgrade to UNSUPPORTED with a
        # reason, not raise out of generation.
        return proof_sources_available("FixedReferenceMean.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "fixed_reference_selected_mean":
            return (f"estimand kind {spec.estimand.kind!r} is not the "
                    f"fixed-reference selected mean")
        if not spec.model.tangent_is_full:
            return (
                "the model's tangent space is not the full L²₀(P). This route's "
                "tangent-membership step is `φ ∈ L²₀(P) = T` and nothing else; "
                "under a proper subspace the canonical gradient is a projection, "
                "which this route does not compute"
            )
        return ("the hand-written prelude lean/proofs/FixedReferenceMean.lean "
                "is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        repr_ir = fixed_reference_representer_for(spec)
        if repr_ir is None:
            return ""
        if candidate == repr_ir:
            return (
                "the candidate is structurally identical to the representer "
                "built from the estimand, so the failure is not the candidate: "
                "look at the analytic steps (the weight bound, conditional "
                "Jensen, or the conditional-centring pull-out)"
            )
        return (
            "the candidate is not the derivative representer "
            "p_0(X)1{R=1}(Y − y(X))/f_{X,R}(X,1) built from the estimand. The "
            "usual causes, in order of how often they look right: a "
            "current-population augmentation y(X) − ∫y dP_X added (that is the "
            "missing-at-random mean, a DIFFERENT parameter); f_X in place of "
            "f_{X,R}(·,1), or p_0 omitted; the unselected arm; a sign; an added "
            "constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        n = _fr_lean_names(spec)
        repr_ir = fixed_reference_representer_for(spec)
        h_term = lean_lambda(repr_ir)
        raw_term = lean_lambda(candidate)
        binders = _fr_binders(spec)
        args = _fr_args(spec)
        out, ind, cov = n["out"], n["ind"], n["cov"]
        ref, sel, reg = n["ref"], n["sel"], n["reg"]
        fn_sig = (f"({ind} {cov} {out} : Ω → ℝ) ({sel} : ℝ → ℝ → ℝ) "
                  f"({ref} {reg} : ℝ → ℝ)")
        fn_args = f"{ind} {cov} {out} {sel} {ref} {reg}"
        # Strip the prelude's own imports: they are hoisted into the header,
        # because `import` must precede every other command in a Lean file.
        prelude_body = inline_prelude("FixedReferenceMean.lean", "strip_imports")
        measure = spec.estimand.params["reference_measure"]
        table = spec.estimand.params.get("density_table_sha256", "")
        prov = provenance_block(
            candidate,
            estimand=spec.estimand.describe(),
            model=spec.model.describe(),
            route=self.name,
            statlean_rev=STATLEAN_REV,
        )
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\n"
            + "variable {Ω : Type*}\n"
        )
        body = f'''{prov}
{header}
/-- **Provenance, bound rather than commented.** `referenceMeasure` names the
dominating measure the fixed reference density `{ref}` is taken with respect to,
and `densityTableSha` is the SHA-256 of the sealed density-binding table of the
run this certificate was generated for.

They are here because the continuous-covariate and discrete-covariate instances
of this parameter produce the SAME candidate and therefore the same candidate
hash. The proposition the kernel checks below is identical for the two; these
two strings, pinned by the audit outside the artifact, are what say which run
issued this file. They are PROVENANCE and carry no mathematical weight — no
theorem below mentions them. -/
def referenceMeasure : String := "{measure}"

/-- SHA-256 of the sealed density-binding table. See `referenceMeasure`. -/
def densityTableSha : String := "{table}"

/-- The derivative representer `K`, rendered from the canonical IR built from
the ESTIMAND. Never from the candidate: that is what keeps `dψ` from being
defined in terms of the object it is meant to certify. -/
noncomputable def hRepr {_FR_AMBIENT_SIG}
    {fn_sig} : Ω → ℝ :=
  {h_term}

/-- The reference-to-selected weight `{ref}({cov})/{sel}({cov},1)`. -/
noncomputable def wgt ({cov} : Ω → ℝ) ({sel} : ℝ → ℝ → ℝ) ({ref} : ℝ → ℝ) :
    Ω → ℝ :=
  fun ω => {ref} ({cov} ω) * ({sel} ({cov} ω) (1 : ℝ))⁻¹

/-- The selected outcome residual `1{{{ind}=1}}({out} − {reg}({cov}))`. -/
noncomputable def resid ({ind} {cov} {out} : Ω → ℝ) ({reg} : ℝ → ℝ) : Ω → ℝ :=
  fun ω => {ind} ω * {out} ω - {ind} ω * {reg} ({cov} ω)

/-- The representer factors as weight × selected residual.

The only input is that `{ind}` takes the values `0` and `1`. This is where a
representer of the wrong shape dies: there is no tactic here that can absorb a
missing `{ref}`, a swapped arm or a sign. -/
theorem hRepr_factor {_FR_AMBIENT_SIG} {fn_sig}
    (hRbin : ∀ ω, {ind} ω = 0 ∨ {ind} ω = 1) :
    hRepr P {fn_args}
      = fun ω => wgt {cov} {sel} {ref} ω * resid {ind} {cov} {out} {reg} ω := by
  funext ω
  have hind : (if {ind} ω = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) = {ind} ω := by
    rcases hRbin ω with h | h <;> rw [h] <;> norm_num
  simp only [hRepr, wgt, resid, hind]
  ring

/-- Square-integrability and centring of the representer.

BOTH ARE CONCLUSIONS, proved here from the law-level hypotheses (`hm` …
`hnuis`) through the inlined `AutoEIF.FixedReferenceMean` lemmas. Neither is a
binder. -/
theorem hRepr_memLp_and_mean {_FR_SIG}{binders} :
    MemLp (hRepr P {fn_args}) 2 P ∧ ∫ ω, hRepr P {fn_args} ω ∂P = 0 := by
  have hfac := hRepr_factor P {fn_args} hRbin
  have hb : ∀ᵐ ω ∂P, |wgt {cov} {sel} {ref} ω| ≤ hbnd / hepsilon :=
    AutoEIF.FixedReferenceMean.weight_abs_le
      (wgt {cov} {sel} {ref}) (fun ω => {ref} ({cov} ω))
      (fun ω => {sel} ({cov} ω) (1 : ℝ)) pX eX hepsilon hbnd
      (fun _ => rfl) hfact hRef hepos hpos hratio
  have hWm : StronglyMeasurable[m] (wgt {cov} {sel} {ref}) := hwm
  have hRySM : StronglyMeasurable[m] (fun ω => {ind} ω * {reg} ({cov} ω)) :=
    hRm.mul hym
  have key := AutoEIF.FixedReferenceMean.weighted_residual_memLp_and_mean_zero
    hm hWm hb hRySM hY2 hnuis
  rw [hfac]
  exact ⟨key.1, key.2⟩

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate {_FR_SIG}{binders} :
    CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    have hform : ({raw_term}) = hRepr P {fn_args} := by
      funext ω
      simp only [hRepr]
      try ring
    rw [hform]
    exact (hRepr_memLp_and_mean {args}).1
  mean_zero := by
    have hform : ({raw_term}) = hRepr P {fn_args} := by
      funext ω
      simp only [hRepr]
      try ring
    rw [hform]
    exact (hRepr_memLp_and_mean {args}).2

/-- The candidate's `L²` class is the representer's.

This is the reconciliation the route turns on: `candidate` came from the
derivation's own IR and `hRepr` from the estimand, and this theorem is where
they have to agree. A candidate that is not the representer fails here. -/
theorem candidate_coe {_FR_SIG}{binders} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp_and_mean {args}).1.toLp (hRepr P {fn_args}) := by
  have h : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {args}).memLp2.coeFn_toLp
  have h2 := (hRepr_memLp_and_mean {args}).1.coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  simp only [candidate, hRepr]
  try ring

/-- The pathwise derivative `dψ(g) = ⟪K, g⟫ = ∫ K·g dP`, as a continuous linear
functional on the tangent space.

Bounded because `K ∈ L²(P)` — and that is the theorem `hRepr_memLp_and_mean`,
not a hypothesis supplied by the caller. -/
noncomputable def deriv {_FR_SIG}{binders}
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp_and_mean {args}).1.toLp (hRepr P {fn_args}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- The influence-function clause: the candidate represents `dψ` on `T = ⊤`. -/
theorem eif_clause {_FR_SIG}{binders} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv {args} (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean)
      ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

{PLAIN_DOC}
theorem autoeif_certificate {_FR_SIG}{binders} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv {args} (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate {args}).toL2ZeroMean :=
  eif_clause {args}

#print axioms autoeif_certificate

end AutoEIF.Generated
'''
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=fixed_reference_expected_type(spec),
            candidate_binding=(
                fixed_reference_candidate_binding(spec, candidate),
                fixed_reference_hrepr_binding(spec),
                fixed_reference_deriv_binding(spec),
            ) + fixed_reference_provenance_binding(spec),
            assumptions=(
                # ONE FOR ONE with `FIXED_REFERENCE_HYPOTHESIS_KEYS`. A test pins
                # that every key is reported.
                "[probability_law] P is a probability measure on the declared "
                "observation space (X, R, Y).",
                "[locally_nonparametric_model] The model is locally "
                "nonparametric at P: the tangent space is all of L²₀(P). This "
                "is the ⊤ in the headline, discharged by `rfl`; a restricted "
                "declaration is refused rather than projected.",
                "[fixed_reference_dominated] G_0 is fixed, does not vary with "
                "P, and is dominated by P_X, so that p_0 ≥ 0 exists and the "
                "covariate density p is positive P-a.e. (hypothesis `hRef`).",
                "[propensity_bounded_away] There is ε > 0 with e(X) ≥ ε "
                "P-almost surely (hypotheses `hepos`, `hpos`).",
                "[bounded_density_ratio] p_0 ≤ M·p P_X-a.e. (hypothesis "
                "`hratio`). This bound is sufficient, not necessary; the same "
                "conclusions hold under E[w(X)²e(X)⁻²1{R=1}(Y−y(X))²] < ∞ with "
                "w = p_0/p, which this certificate does not use.",
                "[square_integrable_outcome] E_P[Y²1{R=1}] < ∞ (hypothesis "
                "`hY2`). Square-integrability of the regression is DERIVED from "
                "it by conditional Jensen, not assumed.",
                "[selected_conditional_mean_identity] E_P[1{R=1}Y | σ(X,R)] = "
                "1{R=1}y(X): the registered nuisance is the true selected "
                "conditional mean under the same P (hypothesis `hnuis`).",
                # Setting, not hypotheses. Stated separately because Ω is
                # abstract and what prose leaves to notation must be said.
                "[setting] Ω is abstract, so the notation is made explicit: "
                "m = σ(X,R) with m ≤ m₀; R is "
                "{0,1}-valued; p_0∘X, y∘X and f_{X,R}(·,1)∘X are "
                "m-measurable; and f_{X,R}(x,1) = p(x)e(x), the SELECTED "
                "measure with its mass P(R=1) left unrenormalised.",
                "[scope] The point-mass Gateaux path is not used anywhere in "
                "this certificate: for a continuous covariate it is the step "
                "that fails for this parameter (Luedtke, Carone & van der Laan "
                "2015, p. 876), and the certificate needs it in neither case. "
                "The derivative is read along dominated score directions.",
            ),
            scope=_request_declarations.FixedReferenceSelectedMean_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


# ---------------------------------------------------------------------------
# Scalar estimating equation, CDF-threshold subclass
# ---------------------------------------------------------------------------
#: Binder names inside the generated CDF so they cannot capture a coordinate.
_EE_XI, _EE_W0 = "ξ", "ω₀"


def ee_threshold_form(spec: ProblemSpec):
    """``(coord, c1, c0)`` when ``U(θ, O) = c1·1{coord ≤ θ} + c0``, else None.

    The subclass whose derivative ``A = ∂θ E_P[U] = c1·f_coord(θ)`` is a density
    at a point -- the quantile (``c1 = 1``, ``c0 = −τ``). Read from the
    SPECIFICATION's canonical score terms, never from the candidate.
    """
    if spec.estimand.kind != "estimating_equation" or not spec.model.tangent_is_full:
        return None
    moving, const = [], Fraction(0)
    for coeff, power, mono, inds in spec.estimand.params["score"]:
        if power == 0 and not mono and not inds:
            const += coeff
            continue
        if power == 0 and not mono and len(inds) == 1:
            coord, op, (a, b) = inds[0]
            if op == "<=" and a == 1 and b == 0:
                moving.append((coord, coeff))
                continue
        return None
    if len(moving) != 1 or moving[0][1] == 0:
        return None
    coord, c1 = moving[0]
    # The root solves F(θ) = τ with τ = −c0/c1. At τ ∈ {0, 1} (or outside) the
    # parameter is not regular: a CDF at level 0 or 1 cannot have a non-zero
    # slope there, so `hA` and `hA0` could never hold together and a
    # certificate would be vacuous. Such scores get no route.
    tau = -const / c1
    if not (0 < tau < 1):
        return None
    return coord, c1, const


def _ee_step(coord: str, point: str, omega: str) -> str:
    # ``coord`` and ``point`` are Lean spellings here, as in the helpers below.
    return f"(if (0 : ℝ) ≤ {point} - {coord} {omega} then (1 : ℝ) else (0 : ℝ))"


def _ee_cdf_deriv(coord: str, at: str) -> str:
    """``f_coord(at)`` spelled as the slope of the CDF of ``coord`` at ``at``.

    `_root_.deriv` totalises (it is 0 where the function is not
    differentiable), which is why the theorem carries `hA`: under it the slope
    exists and equals ``A / c1``, and the proof uses exactly that.
    """
    return (f"(_root_.deriv (fun {_EE_XI} => ∫ {_EE_W0}, "
            f"{_ee_step(coord, _EE_XI, _EE_W0)} ∂P) {at})")


def _ee_coords() -> CoordMap:
    return CoordMap(density=lambda coord, at, omega: _ee_cdf_deriv(lean_name(coord), at))


def _ee_score(coord: str, c1: Fraction, c0: Fraction, t: str, omega: str = "ω") -> str:
    return f"({_rat(c1)} * {_ee_step(coord, t, omega)} + {_rat(c0)})"


def _ee_binders(coord: str, th: str) -> str:
    coord, th = lean_name(coord), lean_function_name(th)
    return (f"({coord} : Ω → ℝ) ({th} A : ℝ) (hY : Measurable {coord})\n"
            f"    (hroot : ∫ ω, scoreU {coord} {th} ω ∂P = 0)\n"
            f"    (hA : HasDerivAt (fun t => ∫ ω, scoreU {coord} t ω ∂P) A {th})"
            f" (hA0 : A ≠ 0)\n"
            f"    (hh : MemLp (hRepr P {coord} {th} A) 2 P)")


def ee_expected_type(spec: ProblemSpec) -> str:
    form = ee_threshold_form(spec)
    if form is None:
        return ""
    coord, _c1, _c0 = form
    th = spec.estimand.params["parameter"]
    binders = _ee_binders(coord, th)
    coord, th = lean_name(coord), lean_function_name(th)
    return (f"{_TYPE_PREFIX} {binders},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
            f"    (deriv P {coord} {th} A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
            f"    (candidate P {coord} {th} A hY hroot hA hA0 hh).toL2ZeroMean")


def ee_candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    form = ee_threshold_form(spec)
    if form is None:
        return ""
    coord, _c1, _c0 = form
    th = spec.estimand.params["parameter"]
    binders = _ee_binders(coord, th)
    coord, th = lean_name(coord), lean_function_name(th)
    return (f"{_TYPE_PREFIX} {binders},\n"
            f"  (candidate P {coord} {th} A hY hroot hA hA0 hh).raw = "
            f"{lean_lambda(candidate, coords=_ee_coords())}")


def ee_hrepr_binding(spec: ProblemSpec, scale: str = "") -> str:
    """`hRepr` IS ``−U(θ, ·)/A`` with ``U`` the declared score -- by structure."""
    form = ee_threshold_form(spec)
    if form is None:
        return ""
    coord, c1, c0 = form
    coord, th = lean_name(coord), lean_function_name(spec.estimand.params["parameter"])
    rhs = f"-({_ee_score(coord, c1, c0, th)}) / A"
    if scale:
        rhs = f"({scale} : ℝ) * ({rhs})"
    return (f"{_TYPE_PREFIX} ({coord} : Ω → ℝ) ({th} A : ℝ),\n"
            f"  hRepr P {coord} {th} A = fun ω => {rhs}")


def ee_score_binding(spec: ProblemSpec) -> str:
    """`scoreU` IS the declared score: `hA` and `hroot` are stated through it."""
    form = ee_threshold_form(spec)
    if form is None:
        return ""
    coord, c1, c0 = form
    coord = lean_name(coord)
    return (f"{_TYPE_PREFIX} ({coord} : Ω → ℝ) (t : ℝ),\n"
            f"  scoreU {coord} t = fun ω => {_ee_score(coord, c1, c0, 't')}")


def ee_deriv_binding(spec: ProblemSpec) -> str:
    form = ee_threshold_form(spec)
    if form is None:
        return ""
    coord, _c1, _c0 = form
    coord, th = lean_name(coord), lean_function_name(spec.estimand.params["parameter"])
    return (f"{_TYPE_PREFIX} ({coord} : Ω → ℝ) ({th} A : ℝ)\n"
            f"    (hh : MemLp (hRepr P {coord} {th} A) 2 P) "
            f"(T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {coord} {th} A hh T = (_root_.innerSL ℝ (hh.toLp "
            f"(hRepr P {coord} {th} A))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")


class ScalarEstimatingEquationThreshold(Route):
    """A scalar Z-estimand whose score jumps at the parameter.

    ``θ(P)`` solves ``E_P[U(θ, O)] = 0`` with ``U = c1·1{Y ≤ θ} + c0`` (the
    quantile). The certificate is RELATIVE TO THE COMPILED DERIVATIVE
    ``dθ[s] = −L(s)/A``, ``L(s) = E_P[U(θ,O)s(O)]``: the representer
    ``h = −U(θ,·)/A`` is rendered from the score, and
    ``A = ∂θ E_P[U(θ,O)]`` is bound by the hypothesis ``hA`` (the map
    ``t ↦ E_P[U(t,O)]`` is differentiable at ``θ`` with slope ``A``), with
    ``A ≠ 0``. The implicit-function step -- that ``−L/A`` IS the pathwise
    derivative of the root -- is not proved here; it is the compiled
    derivative, exactly as for every other representer route.

    WHY THE DENOMINATOR CANNOT BE WRONG AND PASS. The candidate divides by
    AutoEIF's ``f_Y(θ)``. That node is spelled as the slope of the CDF of
    ``Y`` at ``θ`` -- a term fixed by ``P`` -- and the proof derives
    ``slope = A / c1`` from ``hA``. Nothing equates the candidate's
    denominator with ``A`` by hypothesis; a candidate dividing by ``2·f_Y(θ)``,
    or by the density elsewhere, does not compile.
    """

    name = "scalar_estimating_equation_threshold"
    description = (
        "Scalar estimating equation U = c1·1{Y ≤ θ} + c0 (the quantile): "
        "candidate represents ⟪−U/A,·⟫ on T = ⊤, with A bound to ∂θE[U] by a "
        "HasDerivAt hypothesis and the density spelled as the CDF's slope."
    )
    proof_latex = (
        r"Let $\theta$ solve $E_P[U(\theta,O)]=0$ with "
        r"$U(t,O)=c_1\mathbf 1\{Y\le t\}+c_0$. The compiled derivative is "
        r"$\dot\theta(s)=-L(s)/A$ with $L(s)=E_P[U(\theta,O)s(O)]$ and "
        r"$A=\partial_t E_P[U(t,O)]|_{t=\theta}=c_1 F_Y'(\theta)$, so its "
        r"representer is $h=-U(\theta,\cdot)/A$, built from the score alone. "
        r"The hypothesis that $t\mapsto E_P[U(t,O)]$ has slope $A\neq0$ at "
        r"$\theta$ gives $F_Y'(\theta)=A/c_1$; substituting it into the "
        r"candidate's density shows the candidate equals $h$ pointwise. Since "
        r"$E_P[h]=-E_P[U(\theta,O)]/A=0$, $h\in L^2_0(P)=T$ and "
        r"$\langle h,s\rangle=-L(s)/A$, so the candidate is the efficient "
        r"influence function relative to the compiled derivative. That "
        r"$-L/A$ is the pathwise derivative of the root (the implicit-function "
        r"step) is not proved here."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        form = ee_threshold_form(spec)
        if form is None:
            return False
        coord = form[0]
        return all(n.coord == coord for n in _iter_nodes(candidate)
                   if isinstance(n, Density))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "estimating_equation":
            return f"estimand kind {spec.estimand.kind!r} is not 'estimating_equation'"
        if not spec.model.tangent_is_full:
            return "model tangent space is not the full L²₀(P)"
        if ee_threshold_form(spec) is None:
            return ("the score is not of the CDF-threshold form "
                    "c1·1{Y ≤ θ} + c0; only that subclass has an encoded route")
        return "the candidate's density is not of the thresholded coordinate"

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        declared, c1, c0 = ee_threshold_form(spec)
        declared_th = spec.estimand.params["parameter"]
        coord, th = lean_name(declared), lean_function_name(declared_th)
        raw_term = lean_lambda(candidate, coords=_ee_coords())
        c1s, c0s = _rat(c1), _rat(c0)
        step_xi = _ee_step(coord, _EE_XI, _EE_W0)
        cdf = f"(fun {_EE_XI} => ∫ {_EE_W0}, {step_xi} ∂P)"
        binders = _ee_binders(declared, declared_th)
        args = f"P {coord} {th} A hY hroot hA hA0 hh"
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        body = f"""{prov}
{_IMPORTS}{_DERIV_IMPORTS}{_OPENS}
open scoped InnerProductSpace
{_NAMESPACE}
/-- The score `U(t, ω)`, rendered from the SPECIFICATION's canonical terms. -/
noncomputable def scoreU ({coord} : Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  {_ee_score(coord, c1, c0, "t")}

/-- The compiled derivative's representer `h = −U(θ, ·)/A`. Built from the
score; it never mentions the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({th} A : ℝ) : Ω → ℝ :=
  fun ω => -(scoreU {coord} {th} ω) / A

/-- Under `hA`, the CDF of `{coord}` has slope `A / c1` at `{th}`. -/
theorem cdf_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({th} A : ℝ) (hY : Measurable {coord})
    (hA : HasDerivAt (fun t => ∫ ω, scoreU {coord} t ω ∂P) A {th}) :
    HasDerivAt {cdf} (A / {c1s}) {th} := by
  have hint : ∀ {_EE_XI} : ℝ, Integrable (fun {_EE_W0} => {step_xi}) P := by
    intro {_EE_XI}
    have hm : Measurable (fun {_EE_W0} => {step_xi}) :=
      Measurable.ite (measurableSet_le measurable_const (measurable_const.sub hY))
        measurable_const measurable_const
    exact (memLp_top_of_bound hm.aestronglyMeasurable 1
      (Filter.Eventually.of_forall (fun {_EE_W0} => by split_ifs <;> simp))).integrable le_top
  have hG : ∀ {_EE_XI} : ℝ, ∫ ω, scoreU {coord} {_EE_XI} ω ∂P
      = {c1s} * (∫ {_EE_W0}, {step_xi} ∂P) + {c0s} := by
    intro {_EE_XI}
    simp only [scoreU]
    rw [integral_add ((hint {_EE_XI}).const_mul _) (integrable_const _), integral_const_mul]
    simp
  have hfun : {cdf} = fun {_EE_XI} => ({c1s})⁻¹ * ((∫ ω, scoreU {coord} {_EE_XI} ω ∂P) - {c0s}) := by
    funext {_EE_XI}
    rw [hG {_EE_XI}]
    first | ring1 | (field_simp; done) | (field_simp; ring1)
  rw [hfun]
  have h := (hA.sub_const {c0s}).const_mul (({c1s})⁻¹)
  convert h using 1
  first | ring1 | (field_simp; done) | (field_simp; ring1)

theorem cdf_slope (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({th} A : ℝ) (hY : Measurable {coord})
    (hA : HasDerivAt (fun t => ∫ ω, scoreU {coord} t ω ∂P) A {th}) :
    _root_.deriv {cdf} {th} = A / {c1s} :=
  (cdf_hasDerivAt P {coord} {th} A hY hA).deriv

/-- The candidate, rendered from the IR with its density spelled as the CDF's
slope, IS `h`. Proved, with the slope supplied by `hA`. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({th} A : ℝ) (hY : Measurable {coord})
    (hA : HasDerivAt (fun t => ∫ ω, scoreU {coord} t ω ∂P) A {th}) (hA0 : A ≠ 0) :
    ({raw_term}) = hRepr P {coord} {th} A := by
  have hd := cdf_slope P {coord} {th} A hY hA
  funext ω
  simp only [hRepr, scoreU]
  first | rw [hd] | simp only [hd]
  split_ifs <;> first | (exfalso; linarith) | ring1 | (field_simp; ring1)

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq P {coord} {th} A hY hA hA0]
    exact hh
  mean_zero := by
    rw [candidate_raw_eq P {coord} {th} A hY hA hA0]
    show ∫ ω, -(scoreU {coord} {th} ω) / A ∂P = 0
    rw [integral_div, integral_neg, hroot]
    simp

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) = hh.toLp (hRepr P {coord} {th} A) := by
  have h : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {args}).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq P {coord} {th} A hY hA hA0) ω

/-- The compiled derivative `dθ(s) = −L(s)/A = ⟪h, s⟫`, as a continuous linear
functional on the tangent space. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) ({th} A : ℝ) (hh : MemLp (hRepr P {coord} {th} A) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {coord} {th} A))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF certificate.** Relative to the compiled derivative `−L/A`. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P {coord} {th} A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

#print axioms autoeif_certificate

end AutoEIF.Generated
"""
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=ee_expected_type(spec),
            # (candidate, derivative, ...): the derivative is `⟪hRepr, ·⟫`,
            # pinned by the hRepr equation, then `deriv` itself and the score
            # through which `hA` and `hroot` are stated.
            candidate_binding=(ee_candidate_binding(spec, candidate),
                               ee_hrepr_binding(spec),
                               ee_deriv_binding(spec),
                               ee_score_binding(spec)),
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all of L²₀(P).",
                f"Root: E_P[U({declared_th}, O)] = 0 at the declared {declared_th} (hypothesis "
                f"`hroot`; it is the estimand's defining equation).",
                f"Slope: t ↦ E_P[U(t, O)] is differentiable at {declared_th} with "
                f"derivative A ≠ 0 (hypotheses `hA`, `hA0`). For this score "
                f"A = {c1s}·F_{declared}'({declared_th}): the density of {declared} at {declared_th} "
                f"must exist and be non-zero.",
                f"{declared} is measurable (hypothesis `hY`), and the representer "
                f"−U({declared_th},·)/A is square-integrable (`hh`; bounded here).",
            ),
            scope=_request_declarations.ScalarEstimatingEquationThreshold_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class ScalarEstimatingEquationSmooth(Route):
    """A scalar Z-estimand whose score is polynomial in the parameter.

    ``U(t, O) = Σ c_k t^{p_k} m_k(O)`` with fixed (θ-free) thresholds: the
    mean as a Z-estimand, least squares through the origin, the method of
    moments. Same contract as `ScalarEstimatingEquationThreshold` -- relative to the compiled derivative
    ``−L/A``, ``A`` bound to ``∂θ E_P[U]`` by ``hA`` -- but here Lean COMPUTES
    ``A``: the slope of ``t ↦ Σ c_k t^{p_k} ∫m_k`` is ``∫ ∂_tU(θ)``, so ``hA``
    forces ``A = ∫ ∂_tU(θ)`` by uniqueness of derivatives, and each
    expectation in the candidate is checked to be ``κ·∫ ∂_tU(θ)``. See
    `autoeif.formal.ee_smooth`. The implicit-function step is not proved.
    """

    name = "scalar_estimating_equation_smooth"
    description = (
        "Scalar estimating equation polynomial in θ with fixed thresholds: "
        "candidate represents ⟪−U/A,·⟫ on T = ⊤, A forced to E[∂θU] by hA and "
        "uniqueness of derivatives."
    )
    proof_latex = (
        r"Let $\theta$ solve $E_P[U(\theta,O)]=0$ with "
        r"$U(t,O)=\sum_k c_k t^{p_k} m_k(O)$, each $m_k$ integrable. By "
        r"linearity $t\mapsto E_P[U(t,O)]$ is the polynomial "
        r"$\sum_k c_k t^{p_k}E_P[m_k]$, whose derivative at $\theta$ is "
        r"$E_P[\partial_t U(\theta,O)]$; the hypothesis that its slope is "
        r"$A\neq0$ therefore gives $A=E_P[\partial_tU(\theta,O)]$. Every "
        r"expectation in the candidate is shown to be a fixed multiple of "
        r"that integral, so the candidate equals $h=-U(\theta,\cdot)/A$. As "
        r"$E_P[h]=0$ by the root equation, $h\in L^2_0(P)=T$ represents the "
        r"compiled derivative $-L/A$. The implicit-function step is not proved."
    )

    def _plan(self, spec: ProblemSpec, candidate: IRNode):
        from . import ee_smooth as S
        terms = S.smooth_terms(spec)
        if terms is None:
            return None
        th = spec.estimand.params["parameter"]
        theta = ScalarParam(th)
        if any(isinstance(n, Density) for n in _iter_nodes(candidate)):
            return None
        ks = []
        for e in S.expectation_nodes(candidate):
            k = S.kappa(e, terms, theta)
            if k is None:
                return None
            ks.append((e, k))
        return terms, th, ks

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        return self._plan(spec, candidate) is not None

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from . import ee_smooth as S
        if spec.estimand.kind != "estimating_equation":
            return f"estimand kind {spec.estimand.kind!r} is not 'estimating_equation'"
        if S.smooth_terms(spec) is None:
            return ("the score has a threshold that moves with the parameter, so "
                    "E_P[U(t,O)] is not a polynomial in t")
        return ("an expectation in the candidate is not a constant multiple of "
                "E_P[∂_θU(θ,O)]")

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import ee_smooth as S
        terms, declared_th, ks = self._plan(spec, candidate)
        th = lean_function_name(declared_th)
        dts = S.dterms(terms)
        cs = lean_names(S.coordinates(terms, candidate))
        hkb, hka = S.hyp_binders(terms), S.hyp_args(terms)
        raw_term = lean_lambda(candidate)
        binders = ee_smooth_binders(cs, th, hkb)
        args = f"P {cs} {th} A{hka} hroot hA hA0 hh"
        hd_blocks, hd_names = [], []
        for j, (e, k) in enumerate(ks):
            hd_names.append(f"hD{j}")
            hd_blocks.append(
                f"  have hD{j} : {lean_expr(e)} = {_rat(k)} * "
                f"∫ ω, dscoreU {cs} {th} ω ∂P := by\n"
                f"    rw [← integral_const_mul]\n"
                f"    congr 1\n"
                f"    funext ω\n"
                f"    simp only [dscoreU]\n"
                + "\n".join("  " + ln for ln in S.split_close("ring1").splitlines()))
        rw_d = (f"  rw [{', '.join(hd_names)}]\n" if hd_names else "")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        final = "(field_simp; done) | (field_simp; ring1) | ring1"
        body = f"""{prov}
{_IMPORTS}{_DERIV_IMPORTS}import Mathlib.Analysis.Calculus.Deriv.Pow
{_OPENS}
open scoped InnerProductSpace
{_NAMESPACE}
/-- The score `U(t, ω)`, rendered from the SPECIFICATION's canonical terms. -/
noncomputable def scoreU ({cs} : Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  {S.body(terms, "t")}

/-- `∂_t U(t, ω)`, differentiated term by term in Python from the same terms. -/
noncomputable def dscoreU ({cs} : Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  {S.body(dts, "t")}

/-- The compiled derivative's representer `h = −U(θ, ·)/A`. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ) ({th} A : ℝ) : Ω → ℝ :=
  fun ω => -(scoreU {cs} {th} ω) / A

theorem score_integral (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ){hkb} (t : ℝ) :
    ∫ ω, scoreU {cs} t ω ∂P = {S.poly(terms, "t")} := by
{S.linearity_proof(terms, "t", "scoreU", S.kernel_index(terms))}

theorem dscore_integral (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ){hkb} (t : ℝ) :
    ∫ ω, dscoreU {cs} t ω ∂P = {S.poly(dts, "t")} := by
{S.linearity_proof(dts, "t", "dscoreU", S.kernel_index(terms))}

/-- `hA` forces `A = ∫ ∂_tU(θ)`: the map is a polynomial with that slope. -/
theorem slope_value (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ){hkb} ({th} A : ℝ)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU {cs} t ω ∂P) A {th}) :
    A = ∫ ω, dscoreU {cs} {th} ω ∂P := by
  have hfun : (fun t => ∫ ω, scoreU {cs} t ω ∂P) = fun t => {S.poly(terms, "t")} :=
    funext (fun t => score_integral P {cs}{hka} t)
  have hpoly : HasDerivAt (fun t => {S.poly(terms, "t")}) ({S.poly(dts, th)}) {th} := by
    have h := {S.derivative_chain(terms, th)}
    convert h using 1 <;> {S.conversion_close()}
  rw [hfun] at hA
  rw [dscore_integral P {cs}{hka} {th}]
  exact hA.unique hpoly

/-- The candidate, rendered from the IR, IS `h`. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ){hkb} ({th} A : ℝ)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU {cs} t ω ∂P) A {th}) (hA0 : A ≠ 0) :
    ({raw_term}) = hRepr P {cs} {th} A := by
  have hAv := slope_value P {cs}{hka} {th} A hA
  have hE : {S.poly(dts, th)} ≠ 0 := by
    rw [← dscore_integral P {cs}{hka} {th}, ← hAv]; exact hA0
{chr(10).join(hd_blocks)}
  funext ω
  simp only [hRepr]
{rw_d}  rw [hAv, dscore_integral P {cs}{hka} {th}]
  simp only [scoreU]
{S.split_close(final)}

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq P {cs}{hka} {th} A hA hA0]
    exact hh
  mean_zero := by
    rw [candidate_raw_eq P {cs}{hka} {th} A hA hA0]
    show ∫ ω, -(scoreU {cs} {th} ω) / A ∂P = 0
    rw [integral_div, integral_neg, hroot]
    simp

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) = hh.toLp (hRepr P {cs} {th} A) := by
  have h : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate {args}).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq P {cs}{hka} {th} A hA hA0) ω

/-- The compiled derivative `dθ(s) = −L(s)/A = ⟪h, s⟫`. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    ({cs} : Ω → ℝ) ({th} A : ℝ) (hh : MemLp (hRepr P {cs} {th} A) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {cs} {th} A))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF certificate.** Relative to the compiled derivative `−L/A`. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    {binders} :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P {cs} {th} A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

#print axioms autoeif_certificate

end AutoEIF.Generated
"""
        return GeneratedArtifact(
            route=self.name,
            source=body,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=ee_smooth_expected_type(spec, candidate),
            candidate_binding=ee_smooth_bindings(spec, candidate),
            assumptions=(
                "P is a probability measure on the observation space.",
                "The model is locally nonparametric: the tangent space is all of L²₀(P).",
                f"Root: E_P[U({declared_th}, O)] = 0 at the declared {declared_th} (hypothesis `hroot`).",
                f"Slope: t ↦ E_P[U(t, O)] has derivative A ≠ 0 at {declared_th} (`hA`, "
                f"`hA0`); the proof derives A = E_P[∂_{declared_th}U({declared_th}, O)].",
                "Each monomial of the score is P-integrable (`hk…`), and the "
                "representer −U/A is square-integrable (`hh`).",
            ),
            scope=_request_declarations.ScalarEstimatingEquationSmooth_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def ee_smooth_binders(cs: str, th: str, hkb: str) -> str:
    return (f"({cs} : Ω → ℝ) ({th} A : ℝ){hkb}\n"
            f"    (hroot : ∫ ω, scoreU {cs} {th} ω ∂P = 0)\n"
            f"    (hA : HasDerivAt (fun t => ∫ ω, scoreU {cs} t ω ∂P) A {th})"
            f" (hA0 : A ≠ 0)\n"
            f"    (hh : MemLp (hRepr P {cs} {th} A) 2 P)")


def ee_smooth_expected_type(spec: ProblemSpec, candidate: IRNode) -> str:
    from . import ee_smooth as S
    terms = S.smooth_terms(spec)
    if terms is None:
        return ""
    th = lean_function_name(spec.estimand.params["parameter"])
    cs = lean_names(S.coordinates(terms, candidate))
    args = f"P {cs} {th} A{S.hyp_args(terms)} hroot hA hA0 hh"
    return (f"{_TYPE_PREFIX} {ee_smooth_binders(cs, th, S.hyp_binders(terms))},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))\n"
            f"    (deriv P {cs} {th} A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))\n"
            f"    (candidate {args}).toL2ZeroMean")



def ee_smooth_bindings(spec: ProblemSpec, candidate: IRNode) -> tuple:
    """The five independent smooth-root equations, from the request inputs."""
    from . import ee_smooth as S
    terms = S.smooth_terms(spec)
    if terms is None:
        raise ValueError("no smooth estimating-equation declaration")
    th = lean_function_name(spec.estimand.params["parameter"])
    dts = S.dterms(terms)
    cs = lean_names(S.coordinates(terms, candidate))
    hkb, hka = S.hyp_binders(terms), S.hyp_args(terms)
    raw_term = lean_lambda(candidate)
    binders = ee_smooth_binders(cs, th, hkb)
    args = f"P {cs} {th} A{hka} hroot hA hA0 hh"
    return (f'{_TYPE_PREFIX} {binders},\n  (candidate {args}).raw = {raw_term}', f'{_TYPE_PREFIX} ({cs} : Ω → ℝ) ({th} A : ℝ),\n  hRepr P {cs} {th} A = fun ω => -({S.body(terms, th)}) / A', f'{_TYPE_PREFIX} ({cs} : Ω → ℝ) ({th} A : ℝ)\n    (hh : MemLp (hRepr P {cs} {th} A) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n  deriv P {cs} {th} A hh T = (_root_.innerSL ℝ (hh.toLp (hRepr P {cs} {th} A))).comp\n      ((L2ZeroMean P).subtypeL.comp T.subtypeL)', f"{_TYPE_PREFIX} ({cs} : Ω → ℝ) (t : ℝ),\n  scoreU {cs} t = fun ω => {S.body(terms, 't')}", f"{_TYPE_PREFIX} ({cs} : Ω → ℝ) (t : ℝ),\n  dscoreU {cs} t = fun ω => {S.body(dts, 't')}")


def _iter_nodes(node):
    yield node
    for c in node.children():
        yield from _iter_nodes(c)


class OptimalRuleValueStrict(Route):
    """The optimal-rule value under DECLARED uniqueness.

    The regular case of the optimal-rule value: ``Ψ(P) = E_X[max{μ_a(X), μ_b(X)}]`` at
    laws where the arm regressions tie with probability zero, declared by the
    hypothesis ``unique_argmax_almost_surely``. The analytic core is
    ``lean/proofs/SelectedMaximum.lean``, inlined; see
    :mod:`autoeif.formal.selected_maximum_codegen` for the three bound objects.

    It does NOT apply without the declaration. Then the target has no gradient
    at an exhibited law of the model (``autoeif.exceptional_law``), and a
    conditional regular theorem must not be reported as if it covered that law.
    """

    name = "optimal_rule_value_strict"
    description = (
        "The optimal-rule value E_X[max{μ_a(X), μ_b(X)}] with the engine's strict "
        "selectors, certified under the declared unique_argmax_almost_surely: "
        "centring and L² proved from eighteen law-level fields, then StatLean "
        "candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Let $\Psi(P)=\mathbb{E}_P[\max\{\mu_a(X),\mu_b(X)\}]$ with "
        r"$\mu_r(x)=\mathbb{E}_P[Y\mid T=r,X=x]$ and $\pi_r(x)=P(T=r\mid X=x)\ge"
        r"\varepsilon>0$. The compiled representer is "
        r"$K=\sum_r \mathbf 1\{\mu_r>\mu_{r'}\}\mathbf 1\{T=r\}(Y-\mu_r)/\pi_r"
        r"+\max\{\mu_a,\mu_b\}$. Under the declared hypothesis "
        r"$P(\mu_a(X)=\mu_b(X))=0$ the strict selectors agree a.e.\ with the "
        r"$\ge$ selectors, and the inlined lemmas of SelectedMaximum.lean "
        r"prove centring, square-integrability, "
        r"representation and membership from the law alone. Without the "
        r"hypothesis nothing here applies: at a law with a tie of positive mass "
        r"and a nondegenerate outcome $\Psi$ has no gradient."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "optimal_rule_value":
            return False
        if not spec.model.tangent_is_full:
            return False
        if "unique_argmax_almost_surely" not in spec.estimand.params["hypotheses"]:
            return False
        return proof_sources_available("SelectedMaximum.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "optimal_rule_value":
            return (f"estimand kind {spec.estimand.kind!r} is not the "
                    f"optimal-rule value")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "selected-maximum theorem's membership step is φ ∈ L²₀(P) = T")
        if "unique_argmax_almost_surely" not in spec.estimand.params["hypotheses"]:
            return ("the hypothesis unique_argmax_almost_surely is not declared. "
                    "Without it the model contains laws whose arm regressions tie "
                    "with positive probability, where the target has no gradient "
                    "(the exceptional-law statement in this run's report); the "
                    "regular-case theorem must not be reported as covering them")
        return ("the hand-written prelude lean/proofs/SelectedMaximum.lean is "
                "not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not a.e. the strict selected-maximum representer "
            "minus Ψ built from the estimand. Usual causes: a selector on the "
            "wrong arm, the non-strict (Step) convention where the engine emits "
            "the strict one, a wrong centring constant, a sign, or a propensity "
            "of the other arm"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import selected_maximum_codegen as smc

        prelude_body = inline_prelude("SelectedMaximum.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{smc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=smc.expected_type(spec),
            candidate_binding=(
                smc.candidate_binding(spec, candidate),
                smc.deriv_binding(spec),
                smc.hrepr_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (X, T, Y).",
                "[locally_nonparametric_model] The tangent space is all of "
                "L²₀(P): the ⊤ in the headline.",
                "[unique_argmax_almost_surely] DECLARED: P(μ_a(X) = μ_b(X)) = 0 "
                "(binder `hUnique`). Not checked by AutoEIF at the true law. It "
                "is sufficient, not necessary; without it the target has no "
                "gradient at an exhibited law of the unrestricted model.",
                "[arm_positivity] π_a, π_b ≥ ε > 0 almost surely.",
                "[square_integrable_outcome] 1{T=r}Y ∈ L²(P) for both arms.",
                "[dominated_conditional_means] μ_a, μ_b are σ(X,T)-measurable "
                "and in L²(P).",
                "[arm_conditional_mean_identity] E[1{T=r}Y | σ(X,T)] = "
                "1{T=r}μ_r: the registered nuisances are the true arm "
                "regressions under the same P.",
                "[setting] T takes exactly the two declared levels (the arm "
                "indicators are complementary); the sub-σ-algebra mSub plays "
                "σ(X, T).",
            ),
            scope=_request_declarations.OptimalRuleValueStrict_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class IncrementalPropensityMean(Route):
    """The incremental propensity score intervention.

    ``ψ_δ(P) = E_X[(δπμ₁ + (1−π)μ₀)/(δπ + 1 − π)]`` with a binary treatment, for
    a symbolic or numeric ``δ > 0``. The analytic core is
    ``lean/proofs/IncrementalPropensity.lean``, inlined; see
    :mod:`autoeif.formal.incremental_propensity_codegen` for the three bound
    objects. No positivity hypothesis: the weights are bounded for every
    ``π ∈ [0, 1]``. At ``δ = 1`` the artifact also proves the WHOLE candidate is
    ``Y − E[Y]``.
    """

    name = "incremental_propensity_mean"
    description = (
        "Kennedy's incremental propensity score intervention: two weighted arm "
        "residuals, the propensity (law-dependent policy) term and the plug-in, "
        "centred and L² from law-level hypotheses with no positivity, then "
        "StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Let $D=\delta\pi+1-\pi$ with $\pi=E[A\mid X]\in[0,1]$ and $\delta>0$, so "
        r"$D\ge\min(1,\delta)>0$ and the weights $\delta/D$, $1/D$, $\delta/D^2$ are "
        r"bounded. The representer is "
        r"$\tfrac{\delta}{D}A(Y-\mu_1)+\tfrac1D(1-A)(Y-\mu_0)+"
        r"\tfrac{\delta(\mu_1-\mu_0)(A-\pi)}{D^2}+m_\delta$. The arm blocks are centred "
        r"given $\sigma(X,A)$ by the regression identities, the propensity block "
        r"given $\sigma(X)$ by $E[A\mid X]=\pi$ pulled through the "
        r"$\sigma(X)$-measurable factor $\mu_1-\mu_0$; each is a bounded weight "
        r"times an $L^2$ residual. At $\delta=1$ the representer is $Y$ exactly, so "
        r"$\psi_1=E[Y]$ and the candidate is $Y-E[Y]$."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "incremental_propensity_mean":
            return False
        if not spec.model.tangent_is_full:
            return False
        return proof_sources_available("IncrementalPropensity.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "incremental_propensity_mean":
            return (f"estimand kind {spec.estimand.kind!r} is not the incremental "
                    f"propensity mean")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "membership step is φ ∈ L²₀(P) = T")
        return ("the hand-written prelude lean/proofs/IncrementalPropensity.lean is "
                "not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the incremental-propensity representer minus ψ "
            "built from the estimand. Usual causes: the propensity (chain) term "
            "deleted or with D instead of D², the policy frozen (no π-derivative), "
            "an arm weight on the wrong arm, or a wrong centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import incremental_propensity_codegen as ipc

        prelude_body = inline_prelude("IncrementalPropensity.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{ipc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=ipc.expected_type(spec),
            candidate_binding=(
                ipc.candidate_binding(spec, candidate),
                ipc.deriv_binding(spec),
                ipc.hrepr_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (X, A, Y).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                "[binary_treatment] A ∈ {0, 1}, so E[A | X] = P(A = 1 | X).",
                "[odds_ratio_shift] δ > 0 (declared; symbolic or numeric).",
                "[propensity_is_probability] 0 ≤ π ≤ 1. NO positivity is assumed.",
                "[square_integrable_outcome] A·Y and (1−A)·Y ∈ L²(P); μ₁, μ₀ ∈ L²(P).",
                "[nuisance_identities] E[A | σ(X)] = π, E[A·Y | σ(X,A)] = A·μ₁, "
                "E[(1−A)·Y | σ(X,A)] = (1−A)·μ₀: the registered nuisances are the "
                "true ones under the same P.",
            ),
            scope=_request_declarations.IncrementalPropensityMean_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class IncrementalPropensityLongitudinalRoute(Route):
    """The two-stage incremental propensity score intervention.

    ``lean/proofs/IncrementalPropensityLongitudinal.lean``, inlined; see
    :mod:`autoeif.formal.incremental_longitudinal_codegen` for the three bound
    objects. No positivity hypothesis at either stage. The candidate is bound on
    each of the four treatment cells; at ``δ = 1`` the artifact also proves the
    WHOLE candidate is ``Y − E[Y]``.
    """

    name = "incremental_propensity_longitudinal"
    description = (
        "Kennedy's (2019) incremental propensity score intervention at two time points: "
        "Theorem 2's representer W₁V₁R₁ + W₁W₂V₂R₂ + W₁W₂Y, centred by a "
        "telescoping through σ(H₂, A₂), σ(H₂), σ(H₁, A₁), σ(H₁) and L² from bounded "
        "weights, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Let $D_t=\delta\pi_t+1-\pi_t\ge\min(1,\delta)>0$. For a binary $a$, "
        r"$W(a\,g_1+(1-a)g_0)=\tfrac{\delta g_1-g_0}{D}(a-p)+R$ and "
        r"$WV=\tfrac{1-\delta}{D}(a-p)$. Hence $\int W_1W_2Y=\int W_1W_2\mu(H_2,A_2)"
        r"=\int W_1R_2$ (tower through $\sigma(H_2,A_2)$, then $E[A_2\mid H_2]="
        r"\pi_2$), $\int W_1R_2=\int W_1m_1(H_1,A_1)=\int R_1$ (Kennedy 2019, Remark 2, then "
        r"$E[A_1\mid H_1]=\pi_1$), and $\int W_tV_tR_t\cdots=0$; so $\int K=\psi$. "
        r"Every weight is bounded, so $K\in L^2$ with no positivity. At $\delta=1$, "
        r"$K=Y$ exactly."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "incremental_propensity_longitudinal":
            return False
        if not spec.model.tangent_is_full:
            return False
        return proof_sources_available("IncrementalPropensityLongitudinal.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "incremental_propensity_longitudinal":
            return (f"estimand kind {spec.estimand.kind!r} is not the two-stage "
                    f"incremental propensity mean")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "membership step is φ ∈ L²₀(P) = T")
        return ("the hand-written prelude lean/proofs/IncrementalPropensityLongitudinal.lean "
                "is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the two-stage representer of Kennedy (2019, "
            "Theorem 2) minus ψ on some "
            "treatment cell. Usual causes: a stage's propensity (chain) term "
            "deleted, a stage policy frozen, the stages' histories swapped, the "
            "outcome inside the weight product (Y^T), or a wrong centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import incremental_longitudinal_codegen as ilc

        prelude_body = inline_prelude("IncrementalPropensityLongitudinal.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{ilc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=ilc.expected_type(spec),
            candidate_binding=(
                ilc.candidate_binding(spec, candidate),
                ilc.deriv_binding(spec),
                ilc.hrepr_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (X₁, A₁, X₂, A₂, Y).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                "[binary_treatments] A₁, A₂ ∈ {0, 1}, so E[A_t | H_t] = P(A_t = 1 | H_t).",
                "[odds_ratio_shift] δ > 0 (declared; symbolic or numeric).",
                "[propensities_are_probabilities] 0 ≤ π₁, π₂ ≤ 1. NO positivity is assumed.",
                "[square_integrability] Y ∈ L²(P); μ(H₂, a), m₁(H₁, a) ∈ L²(P).",
                "[nuisance_identities] E[A₁ | σ(H₁)] = π₁, E[A₂ | σ(H₂)] = π₂, "
                "E[Y | σ(H₂, A₂)] = μ(H₂, A₂), E[R₂ | σ(H₁, A₁)] = m₁(H₁, A₁) (Kennedy 2019, Remark 2): "
                "the registered nuisances are the true ones under the same P.",
            ),
            scope=_request_declarations.IncrementalPropensityLongitudinalRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class ModifiedTreatmentPolicyLongitudinalRoute(Route):
    """The two-stage modified treatment policy.

    ``lean/proofs/ModifiedTreatmentPolicyLongitudinal.lean``, inlined; see
    :mod:`autoeif.formal.mtp_longitudinal_codegen` for the three bound objects.
    The candidate is bound on each of the sixteen cells of the binary
    coordinates; positivity of both stage propensities is a law hypothesis.
    """

    name = "modified_treatment_policy_longitudinal"
    description = (
        "Díaz et al.'s (2023) longitudinal modified treatment policy at two time points: "
        "Theorem 2's representer r₁(M₂ᵈ − M₁) + r₁r₂(Y − M₂) + M₁ᵈ, centred by the "
        "regression and Theorem 1's recursion, L² from bounded density ratios, "
        "then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"With $r_t=g^d_t/g_t$ bounded, $\int r_1r_2(Y-M_2)=0$ because "
        r"$E[Y\mid H_2,A_2]=M_2$, and $\int r_1(M_2^d-M_1)=0$ because "
        r"$E[M_2^d\mid H_1,A_1]=M_1$ (Díaz et al. 2023, Theorem 1); so $\int K=E[M_1^d]=\theta$ "
        r"and each block is a bounded weight times an $L^2$ residual."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "modified_treatment_policy_longitudinal":
            return False
        if not spec.model.tangent_is_full:
            return False
        return proof_sources_available("ModifiedTreatmentPolicyLongitudinal.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "modified_treatment_policy_longitudinal":
            return (f"estimand kind {spec.estimand.kind!r} is not the two-stage "
                    f"modified treatment policy")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "membership step is φ ∈ L²₀(P) = T")
        return ("the hand-written prelude lean/proofs/ModifiedTreatmentPolicyLongitudinal.lean "
                "is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the two-stage representer of Díaz et al. (2023, "
            "Theorem 2) minus θ on some cell. Usual causes: a residual block lost, "
            "a density ratio with the "
            "wrong normaliser, a regression bound to the wrong history, the policy "
            "applied at the wrong stage, or a wrong centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import mtp_longitudinal_codegen as mlc

        prelude_body = inline_prelude("ModifiedTreatmentPolicyLongitudinal.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{mlc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=mlc.expected_type(spec),
            candidate_binding=(
                mlc.candidate_binding(spec, candidate),
                mlc.deriv_binding(spec),
                mlc.hrepr_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (L₁, A₁, L₂, A₂, Y).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                "[binary_coordinates] L₁, A₁, L₂, A₂ ∈ {0, 1}.",
                "[positivity] 0 < P(A_t = 1 | H_t) < 1 at both stages, and the "
                "density ratios r_t = g_tᵈ/g_t are bounded.",
                "[square_integrability] Y ∈ L²(P); m₂(A₂ᵈ, H₂), m₁(A₁ᵈ, L₁) ∈ L²(P).",
                "[nuisance_identities] E[Y | σ(H₂, A₂)] = m₂(A₂, H₂) and "
                "E[m₂(A₂ᵈ, H₂) | σ(H₁, A₁)] = m₁(A₁, L₁) (Díaz et al. 2023, Theorem 1): the registered "
                "nuisances are the true ones under the same P.",
            ),
            scope=_request_declarations.ModifiedTreatmentPolicyLongitudinalRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class StochasticMediationTiltRoute(Route):
    """Stochastic interventional mediation under an exponential tilt.

    ``lean/proofs/StochasticMediationTilt.lean``, inlined; see
    :mod:`autoeif.formal.stochastic_mediation_codegen` for the three bound
    objects. The candidate is bound on both exposure cells; positivity of the
    exposure mechanisms and ε > 0 are law hypotheses. The two tilt identities are
    derived in the prelude from ``E[A | σ(W)] = g`` and the definitions of the tilt
    weight, ``Φ`` and ``Φ̄``, not assumed.
    """

    name = "stochastic_mediation_tilt"
    description = (
        "Díaz & Hejazi's (2020) stochastic interventional mediation parameter under an "
        "exponential tilt: Theorem 2 + Lemma 2's representer r_Y(Y − M) + "
        "r_A(Φ − Φ̄) + M_ZW, centred by the regression and by the tilt average, L² "
        "from bounded weights, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"With $r_Y=g_\delta/e$ bounded (and $r_A=g_\delta/g$, bounded by Díaz \& "
        r"Hejazi's (2020) Lemma 2 formula), $\int r_Y(Y-M)=0$ because $E[Y\mid A,Z,W]=M$, and "
        r"$\int r_A(\Phi-\bar\Phi)=0$ because $E[r_A\Phi\mid W]=\bar\Phi$ and "
        r"$E[r_A\mid W]=1$, both derived from $E[A\mid W]=g$ and the definitions of "
        r"$r_A$, $\Phi$ and $\bar\Phi$; so $\int K=E[M_{ZW}]=\theta$ and each block "
        r"is a bounded weight times an $L^2$ term."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .stochastic_mediation_codegen import name_clash

        if spec.estimand.kind != "stochastic_mediation_tilt":
            return False
        if not spec.model.tangent_is_full:
            return False
        if name_clash(spec) is not None:
            return False
        return proof_sources_available("StochasticMediationTilt.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .stochastic_mediation_codegen import name_clash

        if spec.estimand.kind != "stochastic_mediation_tilt":
            return (f"estimand kind {spec.estimand.kind!r} is not the stochastic "
                    f"mediation parameter under a tilt")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "membership step is φ ∈ L²₀(P) = T")
        clash = name_clash(spec)
        if clash is not None:
            return clash
        return ("the hand-written prelude lean/proofs/StochasticMediationTilt.lean "
                "is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the representer of Díaz & Hejazi (2020, Theorem 2 "
            "with Lemma 2) minus θ on some exposure cell. Usual causes: the tilt's "
            "treatment-law block missing or "
            "without g_δ/g, the propensity given the covariate used where the one "
            "given the mediator belongs, the exposure arms exchanged, or a wrong "
            "centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import stochastic_mediation_codegen as smc

        prelude_body = inline_prelude("StochasticMediationTilt.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{smc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=smc.expected_type(spec),
            candidate_binding=(
                smc.candidate_binding(spec, candidate),
                smc.deriv_binding(spec),
                smc.hrepr_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (W, A, Z, Y).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                "[binary_exposure] A ∈ {0, 1}; ε > 0 (`A_binary`, `eps_pos`).",
                "[positivity] 0 < P(A = 1 | W) < 1 and 0 < P(A = 1 | Z, W) < 1 "
                "(`g_pos`, `e_pos`), and the outcome weight g_δ/e is bounded (`rY_bdd`). "
                "The bound of the tilt weight g_δ/g is DERIVED from Díaz & Hejazi's (2020) Lemma 2 formula "
                "(`TiltLaw.rA_bdd`), not assumed.",
                "[square_integrability] Y, φ(A, W) and Σ_a m(a, Z, W) g_δ(a | W) ∈ L²(P) "
                "(`Y_L2`, `Phi_L2`, `MZW_L2`); Σ_a φ(a, W) g_δ(a | W) ∈ L²(P) is DERIVED "
                "(`TiltLaw.Phib_L2`).",
                "[nuisance_identities] E[Y | σ(A, Z, W)] = m(A, Z, W) (`nuisance_m`) and "
                "E[A | σ(W)] = g(1 | W), g(1 | ·) a function of W (`nuisance_g`, "
                "`g_meas`): the registered regression and exposure mechanism are the true "
                "ones under the same P.",
                "[definitions] Lemma 2's tilt weight g_δ(A | W)/g(A | W) = "
                "ε^A/(ε g(1 | W) + 1 − g(1 | W)) (`rA_tilt`); Φ = φ(A, W) = A φ(1, W) + "
                "(1 − A) φ(0, W) and Φ̄ = Σ_a φ(a, W) g_δ(a | W), with φ(1, ·), φ(0, ·) "
                "functions of W (`Phi_def`, `Phib_def`, `phi1_meas`, `phi0_meas`). The two "
                "tilt identities E[(g_δ/g)(A | W) φ(A, W) | σ(W)] = Σ_a φ(a, W) g_δ(a | W) "
                "and E[(g_δ/g)(A | W) | σ(W)] = 1 are DERIVED from these and `nuisance_g` "
                "(`TiltLaw.tilt_phi`, `TiltLaw.tilt_one`), not assumed.",
                "[measurability] σ(W) and σ(A, Z, W) are sub-σ-algebras of the ambient "
                "one (`le0`, `le2`); g_δ/e and m(A, Z, W) are functions of (A, Z, W) "
                "(`rY_meas`, `M_meas`). The measurability of g_δ/g and of "
                "Σ_a φ(a, W) g_δ(a | W) is DERIVED (`TiltLaw.rA_aesm`, `TiltLaw.Phib_meas`).",
            ),
            scope=_request_declarations.StochasticMediationTiltRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class TransportedMediationRoute(Route):
    """The transported interventional mediation parameter.

    ``lean/proofs/TransportedMediation.lean``, inlined; see
    :mod:`autoeif.formal.transported_mediation_codegen` for the three bound
    objects. The candidate is bound on all four (population, treatment) cells;
    positivity of the selection model and of the target population's laws, and
    the regressions' defining conditional expectations, are law hypotheses.
    ``v̄ = ū`` is derived in the prelude from Rudolph, Williams & Díaz's held definitions of
    ``u, ū, v, v̄`` and Fubini's integrability condition, not
    assumed.
    """

    name = "transported_mediation"
    description = (
        "Rudolph, Williams & Díaz's (2024) transported interventional mediation parameter: "
        "Theorem 2's representer S 1{A=a'} w_Y (Y − b) + (1 − S) 1{A=a'} w_U (u − ū) + "
        "(1 − S) 1{A=a*} w_V (v − ū) + (1 − S)/P(S=0) (ū − θ^T), each residual centred "
        "by its own regression (the v block by ū, since v̄ = ū is derived from the held "
        "definitions by Fubini) and the last by θ^T's identification formula, L² from "
        "bounded weights, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"With bounded weights, $\int S1\{A=a'\}w_Y(Y-b)=0$ because "
        r"$E[S1\{A=a'\}Y\mid S,A,Z,M,W]=S1\{A=a'\}b$; the target-population blocks "
        r"are centred because $E[(1-S)1\{A=a'\}u\mid S,A,W]=(1-S)1\{A=a'\}\bar u$ and "
        r"$E[(1-S)1\{A=a^*\}v\mid S,A,W]=(1-S)1\{A=a^*\}\bar u$ ($\bar v=\bar u$, "
        r"derived by Fubini from the held definitions of $u,\bar u,v,\bar v$); and "
        r"$\int(1-S)(\bar u-\theta^T)/P(S=0)=0$ by "
        r"$\theta^T=E[(1-S)\bar u]/E[1-S]$. So $\int K=0$ and $K\in L^2$."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .transported_mediation_codegen import name_clash

        if spec.estimand.kind != "transported_mediation":
            return False
        if not spec.model.tangent_is_full:
            return False
        if name_clash(spec) is not None:
            return False
        return proof_sources_available("TransportedMediation.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .transported_mediation_codegen import name_clash

        if spec.estimand.kind != "transported_mediation":
            return (f"estimand kind {spec.estimand.kind!r} is not the transported "
                    f"mediation parameter")
        if not spec.model.tangent_is_full:
            return ("the model's tangent space is not the full L²₀(P); the "
                    "membership step is φ ∈ L²₀(P) = T")
        clash = name_clash(spec)
        if clash is not None:
            return clash
        return ("the hand-written prelude lean/proofs/TransportedMediation.lean "
                "is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not the representer of Rudolph, Williams & Díaz (2024, "
            "Theorem 2) on some (population, treatment) cell. Usual causes: a bare "
            "−θ^T centring instead of "
            "1{S=0}/P(S=0)(ū − θ^T), the transport odds (1 − c)/c missing, a "
            "marginal intermediate-confounder law where the one given the mediator "
            "belongs, a held pseudo-outcome replaced by a conditional one, or the "
            "arms or the populations exchanged"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import transported_mediation_codegen as tmc

        prelude_body = inline_prelude("TransportedMediation.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + "import Mathlib.MeasureTheory.Integral.Prod\n"
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{tmc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        p = spec.estimand.params
        s, w, a, z, m, y = (p[k] for k in ("population", "covariate", "treatment",
                                           "intermediate", "mediator", "outcome"))
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=tmc.expected_type(spec),
            candidate_binding=(
                tmc.candidate_binding(spec, candidate),
                tmc.deriv_binding(spec),
                tmc.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({s}, {w}, {a}, {z}, "
                f"{m}, {y}).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                f"[binary_population_and_treatment] {s}, {a} ∈ {{0, 1}}; {s} = 1 is the "
                f"source, {s} = 0 the target (`S_binary`, `IA1_binary`, `IA0_binary`).",
                f"[positivity] 0 < P({s}=1 | {a}=a', {z}, {m}, {w}) < 1, "
                f"0 < P({a}=1 | {w}, {s}=0) < 1, 0 < P({a}=1 | {m}, {w}, {s}=0) < 1, "
                f"P({z} | {a}=a', {m}, {w}, {s}=0) > 0 and 0 < P({s}=1) < 1 (`c_pos`, "
                f"`g_pos`, `e_pos`, `r_pos`, `t_pos`); the weights are bounded (`wY_bdd`, "
                f"`wU_bdd`, `wV_bdd`).",
                f"[square_integrability] {y}, u({z}, {w}), v({m}, {w}) and ū({w}) ∈ L²(P) "
                f"(`Y_L2`, `U_L2`, `V_L2`, `Ub_L2`).",
                f"[nuisance_identities] E[{s} 1{{{a}=a'}} {y} | σ({s}, {a}, {z}, {m}, {w})] = "
                f"{s} 1{{{a}=a'}} b(a', {z}, {m}, {w}); E[(1 − {s}) 1{{{a}=a'}} u | σ({s}, "
                f"{a}, {w})] = (1 − {s}) 1{{{a}=a'}} ū({w}); E[(1 − {s}) 1{{{a}=a*}} v | "
                f"σ({s}, {a}, {w})] = (1 − {s}) 1{{{a}=a*}} v̄({w}); E[1 − {s}] = 1 − "
                f"P({s}=1) (`reg_b`, `reg_u`, `reg_v`, `t_mass`): the registered nuisances "
                f"are the true ones under the same P.",
                f"[held_definitions] Rudolph, Williams & Díaz's (2024) definitions of u, ū, v, v̄ "
                f"(with {z}, respectively {m}, held fixed): "
                f"u(z, {w}) = ∫ b(a', z, m, {w}) κM({w})(dm), ū({w}) = ∫ u(z, {w}) "
                f"κZ({w})(dz), v(m, {w}) = ∫ b(a', z, m, {w}) κZ({w})(dz) and v̄({w}) = "
                f"∫ v(m, {w}) κM({w})(dm), for probability kernels κZ({w}) = P({z} ∈ · | "
                f"{s}=0, {a}=a', {w}) and κM({w}) = P({m} ∈ · | {s}=0, {a}=a*, {w}) "
                f"(`held.u_def`, `held.ubar_def`, `held.v_def`, `held.vbar_def`, "
                f"`held.kZ_prob`, `held.kM_prob`), read at the covariate (`Ub_at`, "
                f"`Vbar_at`). The certificate quantifies over the two kernels.",
                f"[fubini_integrability] Fubini's condition: b(a', ·, ·, {w}) is integrable "
                f"on κZ({w}) ⊗ κM({w}) for every {w} (`held.b_int`). The identity "
                f"ū({w}) = v̄({w}) is DERIVED from it and the held definitions "
                f"(`HeldDefinitions.fubini`, `TransportLaw.fubini`), not "
                f"assumed; the conditional-closure pass (`autoeif.conditional_closure`, its "
                f"Fubini rule) and the numerical layer (ū = v̄ "
                f"compared, exactly, at every covariate value with target mass) check it too.",
                f"[measurability] σ({s}, {a}, {w}) and σ({s}, {a}, {z}, {m}, {w}) are "
                f"sub-σ-algebras of the ambient one (`le1`, `le2`); {s}, the arm indicators, "
                f"the weights, b(a', {z}, {m}, {w}) and ū({w}) are measurable for them "
                f"(`S_meas1`, `IA1_meas1`, `IA0_meas1`, `S_meas2`, `IA1_meas2`, `wY_meas`, "
                f"`wU_meas`, `wV_meas`, `B_meas`, `Ub_meas`).",
            ),
            scope=_request_declarations.TransportedMediationRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class ModifiedTreatmentPolicyMeanRoute(Route):
    """The single-time modified-treatment-policy mean.

    A finite discrete treatment on declared levels, a finite discrete
    covariate, and a policy TABLE (non-injective allowed). Reuses the proved
    ``ModifiedTreatmentPolicyMean.lean`` through the thin full-tangent adapter
    ``ModifiedTreatmentPolicyEIF.lean``; see
    :mod:`autoeif.formal.mtp_codegen` for the bound objects.
    """

    name = "modified_treatment_policy_mean"
    description = (
        "The single-time modified-treatment-policy mean: the pushforward-ratio "
        "weighted residual plus the policy-evaluated regression, centred by the "
        "unique constant; proved by the route's lemmas through a full-tangent "
        "adapter (StatLean candidate_isEIF_of_full_tangent on T = ⊤)."
    )
    proof_latex = (
        r"Let $r(a,l)=\sum_{s:d(s)=a}f(s,l)/f(a,l)$ over ALL preimages of $a$ under "
        r"the policy table $d$. The compiled representer is "
        r"$K=r(A,L)(Y-m(A,L))+m(d(A),L)$; with cell positivity the weight is "
        r"bounded, the residual is centred given $\sigma(A,L)$, and "
        r"$E[K]=\theta=\sum_{a,l}m(d(a),l)f(a,l)$, the only constant that centres "
        r"$K$ (\texttt{centring\_constant\_unique})."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "modified_treatment_policy_mean":
            return False
        if not spec.model.tangent_is_full:
            return False
        return proof_sources_available("ModifiedTreatmentPolicyMean.lean",
                                       "ModifiedTreatmentPolicyEIF.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "modified_treatment_policy_mean":
            return (f"estimand kind {spec.estimand.kind!r} is not the single-time "
                    f"modified-treatment-policy mean")
        if not spec.model.tangent_is_full:
            return "the model's tangent space is not the full L²₀(P)"
        return ("the hand-written preludes ModifiedTreatmentPolicyMean.lean / "
                "ModifiedTreatmentPolicyEIF.lean are not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not, cell by cell, the representer minus θ built "
            "from the estimand. Usual causes: a preimage omitted from the ratio, "
            "the wrong intervention (policy), the identity policy in place of d, "
            "or a wrong (e.g. doubled) centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import mtp_codegen as mc

        bodies = [inline_prelude(fname, "strip_imports_and_axiom_prints")
                  for fname in ("ModifiedTreatmentPolicyMean.lean",
                                "ModifiedTreatmentPolicyEIF.lean")]
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut\n"
            + "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
            + "import Mathlib.MeasureTheory.Integral.Bochner.Basic\n"
            + _OPENS + "\n" + bodies[0] + "\n" + bodies[1]
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{mc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=mc.expected_type(spec),
            candidate_binding=(
                mc.candidate_binding(spec, candidate),
                mc.deriv_binding(spec),
                mc.hrepr_binding(spec),
                mc.policy_binding(spec),
            ),
            assumptions=(
                "[probability_law] P is a probability measure on (Y, A, L).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                "[finite_discrete_coordinates] A and L take the declared finite "
                "levels (`hlaw`: ∫ g(A,L) dP = Σ g(a,l) f(a,l)).",
                "[cell_positivity] f(a, l) > 0 for every declared cell (`hpos`).",
                "[square_integrable_outcome] Y ∈ L²(P) (`hY2`).",
                "[regression_identity] E[Y | σ(A,L)] = m(A, L) (`hnuis`); "
                "`hmeasAL` makes every function of (A, L) measurable for the "
                "conditioning σ-algebra.",
                "[policy] d is the declared table, pinned outside the artifact.",
            ),
            scope=_request_declarations.ModifiedTreatmentPolicyMeanRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class ShiftedPolicyMeanRoute(Route):
    """The continuous shifted-policy mean.

    ``θ = E[m(A + δ, L)]`` for a continuous treatment translated by δ, through
    ``lean/proofs/ShiftedPolicyMean.lean`` (inlined; see
    :mod:`autoeif.formal.shifted_policy_codegen` for the bound objects). The
    candidate is bound ALMOST SURELY, through the a.s. positivity of the joint
    density that the law hypothesis implies. Domination of the translated law
    by the observed one is a law hypothesis: Díaz et al.'s (2023) Assumption 1
    plus the bounded density ratio of their Theorem 3 (their own working
    condition); stronger than Assumption 1 alone, and the report says so.
    """

    name = "shifted_policy_mean"
    description = (
        "The continuous shifted-policy mean (Díaz et al. 2023, Theorem 2 case (ii) at "
        "τ = 1): the representer r(A, L)(Y − m(A, L)) + m(A + δ, L) with r = f(A − δ, L)/"
        "f(A, L); Lebesgue translation invariance for the compiled target, the ratio "
        "bounded by domination, the shifted regression's L² derived, centring iff the "
        "constant is θ, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Translation invariance of Lebesgue measure gives $\mathrm{law}(L,A+\delta)"
        r"=(\nu\otimes\lambda)\cdot f(a-\delta,l)$, so $E[m(A+\delta,L)]=\theta=\int\!\!\int "
        r"m(a,l)f(a-\delta,l)\,da\,d\nu(l)$ and re-weighting by $r=f(a-\delta,l)/f(a,l)$ "
        r"is shifting by $+\delta$. Domination $f(a-\delta,l)\le Mf(a,l)$ bounds $r$ and "
        r"gives $E[m(A+\delta,L)^2]\le M\,E[Y^2]$; the residual $r(Y-m)$ is centred by "
        r"$E[Y\mid\sigma(A,L)]=m(A,L)$. So $K\in L^2$, $E[K]=\theta$, and $K-\theta$ is "
        r"the only centred translate (\texttt{centring\_constant\_unique})."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .shifted_policy_codegen import name_clash

        if spec.estimand.kind != "shifted_policy_mean":
            return False
        if not spec.model.tangent_is_full:
            return False
        if name_clash(spec) is not None:
            return False
        return proof_sources_available("ShiftedPolicyMean.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .shifted_policy_codegen import name_clash

        if spec.estimand.kind != "shifted_policy_mean":
            return (f"estimand kind {spec.estimand.kind!r} is not the continuous "
                    f"shifted-policy mean")
        if not spec.model.tangent_is_full:
            return "the model's tangent space is not the full L²₀(P)"
        clash = name_clash(spec)
        if clash is not None:
            return clash
        return ("the hand-written prelude lean/proofs/ShiftedPolicyMean.lean is not "
                "available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not, almost surely, the translated-policy representer "
            "minus θ. Usual causes: the density ratio in the wrong direction "
            "f(A + δ, L)/f(A, L), the ratio dropped, the regression read at A instead "
            "of A + δ, or a missing or wrong centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import shifted_policy_codegen as spc

        prelude = proof_source("ShiftedPolicyMean.lean")
        imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
        prelude_body = inline_prelude("ShiftedPolicyMean.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{spc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = spc.names(spec)
        y, a, lv, d = n["y"], n["a"], n["l"], (n["dname"] or "0")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=spc.expected_type(spec),
            candidate_binding=(
                spc.candidate_binding(spec, candidate),
                spc.deriv_binding(spec),
                spc.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({y}, {a}, {lv}).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P).",
                f"[density] ({lv}, {a}) has the joint density f_{a},{lv}(a, l) with "
                f"respect to ν ⊗ Lebesgue measure on the WHOLE real line in {a} (`law`); "
                f"ν is the counting measure of the discrete {lv} -- the theorem holds for "
                f"every s-finite ν.",
                f"[domination] For some M, f(a − {d}, l) ≤ M f(a, l) for every (a, l) "
                f"(`dom`): the post-intervention law is dominated by the observed one. "
                f"This STRENGTHENS Díaz et al.'s (2023) Assumption 1 alone (qualitative "
                f"positivity, the model restriction), and it is their own working "
                f"condition: Assumption 1 with the bounded density ratio of their "
                f"Theorem 3, P{{r(A, L) < c}} = 1. It excludes, e.g., "
                f"Gaussian exposures (`gaussian_violates_domination`), for which the "
                f"formula is still the influence function but outside this theorem.",
                f"[square_integrability] {y} ∈ L²(P) (`Y_L2`); the shifted regression's L² "
                f"is derived from domination, not assumed.",
                f"[nuisance_identities] E[{y} | mSub] = m({a}, {lv}) a.s. with {a}, {lv} "
                f"mSub-measurable (`nuis`; σ({a}, {lv}) is the intended mSub); E[{y} | {a} = "
                f"a + {d}, {lv}] is read as m(a + {d}, {lv}), which does not depend on the "
                f"version of m under domination (`regShift_version_free`).",
                "[measurability] f and m are jointly measurable and f ≥ 0 (`f_meas`, "
                "`m_meas`, `f_nonneg`).",
                f"[translation] The policy is d(a, l) = a + {d}, Jacobian one; the theorem "
                f"holds for every real shift, of either sign.",
            ),
            scope=_request_declarations.ShiftedPolicyMeanRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class StochasticDoseResponseRoute(Route):
    """The stochastic dose-response surrogate.

    ``ψ = ∫∫ μ(a, l) ϖ(a) p(l) da dν(l)`` with ``ϖ`` the treatment's own marginal
    density (Kennedy, Ma, McHugh & Small 2017, Theorem 1), through
    ``lean/proofs/StochasticDoseResponse.lean`` (inlined; see
    :mod:`autoeif.formal.stochastic_dose_codegen` for the bound objects). The
    candidate is bound ALMOST SURELY, through the a.s. positivity of the joint
    density that the law hypothesis implies. The law hypotheses are Kennedy et
    al.'s own conditions -- their Assumption 2 positivity on the treatment support
    and a bounded marginal treatment density (from their Theorem 2's compact
    support and continuous ϖ) -- and domination of the product of the marginals by
    the joint law is DERIVED from them (``DoseLaw.dom``), never assumed.
    """

    name = "stochastic_dose_response"
    description = (
        "Kennedy, Ma, McHugh & Small's (2017) stochastic-intervention surrogate for the "
        "dose-response curve (Theorem 1): the representer W(A, L)(Y − μ(A, L)) + T_L(L) "
        "+ T_A(A) with W = ϖ(A)p(L)/f(A, L) = ϖ(A)/π(A | L) and ϖ the treatment's own "
        "marginal; positivity and a bounded ϖ give domination of the product of the "
        "marginals by the joint law (derived), both marginal blocks have mean ψ, the "
        "centring constant is 2ψ, then StatLean candidate_isEIF_of_full_tangent on "
        "T = ⊤."
    )
    proof_latex = (
        r"Kennedy et al.'s positivity $\pi(a\mid l)\ge\pi_{\min}>0$ wherever "
        r"$\varpi(a)>0$ and $\varpi\le K$ give $\varpi(a)p(l)\le(K/\pi_{\min})f(a,l)$ "
        r"everywhere, so the weight $W=\varpi p/f=\varpi/\pi$ is bounded and the "
        r"product of the marginals $Q=\mathrm{law}(L)\otimes\mathrm{law}(A)$ is dominated "
        r"by $\mathrm{law}(L,A)$. The residual $W(Y-\mu)$ is centred by "
        r"$E[Y\mid\sigma(A,L)]=\mu(A,L)$; $E[T_L(L)]=\psi$ because $L$ has density $p$, "
        r"and $E[T_A(A)]=\psi$ because $A$ has density $\varpi$ (Fubini on $Q$); "
        r"$T_L(L),T_A(A)\in L^2$ by Jensen and the domination. So $K\in L^2$, "
        r"$E[K]=2\psi$, and $K-2\psi$ is the only centred translate "
        r"(\texttt{centring\_constant\_unique})."
    )

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .stochastic_dose_codegen import name_clash

        if spec.estimand.kind != "stochastic_dose_response":
            return False
        if not spec.model.tangent_is_full:
            return False
        if name_clash(spec) is not None:
            return False
        return proof_sources_available("StochasticDoseResponse.lean")

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .stochastic_dose_codegen import name_clash

        if spec.estimand.kind != "stochastic_dose_response":
            return (f"estimand kind {spec.estimand.kind!r} is not the stochastic "
                    f"dose-response surrogate")
        if not spec.model.tangent_is_full:
            return "the model's tangent space is not the full L²₀(P)"
        clash = name_clash(spec)
        if clash is not None:
            return clash
        return ("the hand-written prelude lean/proofs/StochasticDoseResponse.lean is not "
                "available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not, almost surely, the stochastic dose-response "
            "representer minus 2ψ. Usual causes: the intervention density treated as "
            "fixed (the T_A block dropped and the centring at ψ), a marginal block "
            "deleted or counted twice, −ψ in place of −2ψ, or the weight ϖ(A)p(L)/f(A, L) "
            "dropped or replaced by p(L)/f(A, L)"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import stochastic_dose_codegen as sdc

        prelude = proof_source("StochasticDoseResponse.lean")
        imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
        prelude_body = inline_prelude("StochasticDoseResponse.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{sdc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = sdc.names(spec)
        y, a, lv = n["y"], n["a"], n["l"]
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=sdc.expected_type(spec),
            candidate_binding=(
                sdc.candidate_binding(spec, candidate),
                sdc.deriv_binding(spec),
                sdc.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({y}, {a}, {lv}).",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P) "
                "(Kennedy et al.'s Theorem 1: \"under a nonparametric model\").",
                f"[density] ({lv}, {a}) has the joint density f_{a},{lv}(a, l) = π(a | l) "
                f"p(l) with respect to ν ⊗ Lebesgue measure in {a} (`law`); ν is the "
                f"counting measure of the discrete {lv} -- the theorem holds for every "
                f"s-finite ν.",
                f"[marginals] ϖ = f_{a} and p = f_{lv} are the marginal densities of {a} "
                f"and {lv} under the SAME law P (`lawA`, `lawL`): the intervention density "
                f"is a functional of P, not a fixed known density -- the model "
                f"restriction. A frozen ϖ is a different estimand and is not certified "
                f"here.",
                f"[positivity] π(a | l) ≥ π_min > 0 for every a with ϖ(a) > 0 and every l "
                f"with p(l) > 0, stated π_min p(l) ≤ f_{a},{lv}(a, l) (`pos`): Kennedy et "
                f"al.'s Assumption 2, the positivity assumed in the model "
                f"(`DoseLaw.propensity_ge` reads it back as π ≥ π_min, "
                f"`propensity_lower_bound_iff`).",
                f"[bounded_treatment_density] ϖ ≤ K < ∞ (`varpi_bdd`): from Kennedy et "
                f"al.'s Theorem 2 conditions (a compact treatment support and a continuous "
                f"ϖ); an additional assumption beyond the positivity of Assumption 2. "
                f"Domination of the product of the marginals by the "
                f"joint law, ϖ(a) p(l) ≤ (K/π_min) f_{a},{lv}(a, l), is DERIVED from "
                f"positivity and this bound (`DoseLaw.dom`), not assumed; without the "
                f"bound positivity does not suffice (`weak_hypotheses_insufficient`).",
                f"[square_integrability] {y} ∈ L²(P) (`Y_L2`); T_L({lv}), T_A({a}) and "
                f"the weighted residual are derived to be in L² (domination and Jensen), "
                f"not assumed.",
                f"[nuisance_identities] E[{y} | mSub] = m({a}, {lv}) a.s. with {a}, {lv} "
                f"mSub-measurable (`nuis`; σ({a}, {lv}) is the intended mSub); ψ, T_L and "
                f"T_A do not depend on the version of m (`target_version_free`, "
                f"`TL_version_free`, `TA_version_free`).",
                "[measurability] f, ϖ, p and m are (jointly) measurable and the densities "
                "are nonnegative (`fA_meas`, `fL_meas`, `fAL_meas`, `m_meas`, "
                "`fA_nonneg`, `fL_nonneg`, `fAL_nonneg`).",
            ),
            scope=_request_declarations.StochasticDoseResponseRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class CoxScoreRootRoute(Route):
    """The Cox partial-likelihood score root, on the hazard-ratio
    scale ``w = e^β`` (default) or the log scale ``β = log w`` (``estimand.scale``).

    HAZARD-RATIO SCALE (the default). ``w = e^β`` solves ``E[Δ (X − S1(T; w)/S0(T; w))] = 0`` with the CLOSED risk sets
    ``S_k(t; w) = E[X^k w^X 1{T ≥ t}]``, through ``lean/proofs/CoxScoreRoot.lean``
    (inlined; see :mod:`autoeif.formal.cox_codegen` for the bound objects). The estimating-equation route's
    estimating-equation contract -- relative to the compiled derivative ``−ρ/A`` --
    with the two things a P-dependent score adds: the risk-set compensator ``κ``
    in ``ρ = U + κ`` (bound to its definition; ``E[κ] = 0`` by Fubini) and the
    Jacobian ``A``, which Lean COMPUTES as the derivative of the estimand's own
    score functional through ``∂_w S_k = S_{k+1}/w``; the distribution derivative
    along tilted laws is computed too (``autoeif_derivative_partials``). The
    implicit-function step is not proved. The candidate is bound almost surely
    (``S0(T) > 0`` a.s.). The certificate is for ``w``: it is NOT a certificate for the
    Cox coefficient ``β`` (``φ_w = w · φ_β``).

    LOG SCALE (``scale = "log"``). The target is ``β = log w``. The same prelude is inlined,
    then ``Contrast.lean`` and the add-on ``lean/proofs/CoxScoreRootLog.lean``: the Jacobian
    is Mathlib's ``deriv`` of ``β ↦ Ψ(e^β)`` (chain rule through ``exp``, proved), the
    representer is the ``w``-scale one times ``(log)'(w₀)`` (the delta method, proved), the
    partials theorem is stated for ``∂_β``, and the headline is obtained from the ``w``-scale
    certificate by composition (``Contrast.isEfficientInfluenceFunction_smul``). The
    implicit-function step is not proved on either scale.
    """

    name = "cox_score_root"
    description = (
        "The Cox partial-likelihood root, on the hazard-ratio scale w = e^β (the default; "
        "NOT the Cox coefficient β) or, with scale 'log', on the scale of β = log w "
        "(closed risk sets): the representer "
        "−(U + κ)/A with U = Δ(X − S1(T)/S0(T)), κ the risk-set compensator and A = Ψ'(w) "
        "(or ∂_βΨ(e^β) = w Ψ'(w) on the log scale, by the chain rule through exp) "
        "proved from the risk-set definitions; E[κ] = 0 by Fubini, E[U] = 0 by the root; "
        "then StatLean candidate_isEIF_of_full_tangent on T = ⊤ (log scale: that "
        "certificate scaled by (log)'(w) = 1/w, Contrast.isEfficientInfluenceFunction_smul)."
    )
    proof_latex = (
        r"Let $w$ solve $\Psi(w)=E[\Delta(X-S_1(T;w)/S_0(T;w))]=0$ with "
        r"$S_k(t;w)=E[X^kw^X1\{T\ge t\}]$. Differentiating under the integral, "
        r"$\partial_wS_k=S_{k+1}/w$, so $\Psi'(w)=A=E[-\Delta S_2(T)/(wS_0(T))+\Delta "
        r"S_1(T)^2/(wS_0(T)^2)]=-I_\beta/w\neq0$. With $\rho=U+\kappa(T,X)$, "
        r"$E[\kappa(T,X)]=0$ by Fubini and the definitions of $S_0,S_1$, and "
        r"$E[U]=0$ by the root, so $h=-\rho/A\in L^2_0(P)=T$ represents the compiled "
        r"derivative $-\langle\rho,\cdot\rangle/A$. This is the certificate for the "
        r"hazard ratio $w=e^\beta$, whose influence function is $w\varphi_\beta$. For the "
        r"coefficient $\beta=\log w$ (scale ``log''), $\partial_\beta\Psi(e^\beta)=w\,"
        r"\Psi'(w)$ by the chain rule, the representer is $h/w=(\log)'(w)\,h$, and the "
        r"certificate is the one above scaled by the constant $(\log)'(w)=1/w$ "
        r"(linearity of the derivative and of the inner product). The implicit-function "
        r"step is not proved."
    )

    @staticmethod
    def _sources(spec: ProblemSpec) -> Tuple[str, ...]:
        """The proof files the route inlines for this scale."""
        if spec.estimand.scale == "log":
            return ("CoxScoreRoot.lean", "Contrast.lean", "CoxScoreRootLog.lean")
        return ("CoxScoreRoot.lean",)

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .cox_codegen import name_clash

        if spec.estimand.kind != "cox_score_root":
            return False
        if not spec.model.tangent_is_full:
            return False
        if name_clash(spec) is not None:
            return False
        return all(proof_sources_available(f) for f in self._sources(spec))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .cox_codegen import name_clash

        if spec.estimand.kind != "cox_score_root":
            return (f"estimand kind {spec.estimand.kind!r} is not the Cox score root")
        if not spec.model.tangent_is_full:
            return "the model's tangent space is not the full L²₀(P)"
        clash = name_clash(spec)
        if clash is not None:
            return clash
        missing = [f for f in self._sources(spec) if not proof_sources_available(f)]
        return (f"the hand-written prelude(s) lean/proofs/{', lean/proofs/'.join(missing)} "
                f"are not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not, almost surely, −(U + κ(T, X))/A with A the derivative "
            "of the score functional. Usual causes: the risk-set compensator κ dropped "
            "(a frozen nuisance), the Jacobian's sign or form wrong, an expectation in "
            "the candidate that is not the Jacobian, or a nuisance read at the wrong "
            "argument"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import cox_codegen as cc

        log = spec.estimand.scale == "log"
        prelude = proof_source("CoxScoreRoot.lean")
        imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
        prelude_body = inline_prelude("CoxScoreRoot.lean", "strip_imports_and_axiom_prints")
        if log:
            # The delta-method add-on (its own Mathlib imports), after the prelude it
            # extends and the contrast lemmas it composes with.
            add_on = proof_source("CoxScoreRootLog.lean")
            imports += [ln + "\n" for ln in add_on.split(NL)
                        if ln.startswith("import ") and ln + "\n" not in imports]
            prelude_body += (
                "\n" + contrast_prelude() + "\n"
                + inline_prelude("CoxScoreRootLog.lean", "strip_imports_and_axiom_prints"))
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{cc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = cc.names(spec)
        t, d, x, w = n["t"], n["d"], n["x"], n["w"]
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=cc.expected_type(spec),
            candidate_binding=(
                cc.candidate_binding(spec, candidate),
                cc.deriv_binding(spec),
                cc.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({t}, {d}, {x}).",
                (f"[target_scale] The target is the Cox coefficient β(P) = log {w}(P), the "
                 f"log of the root {w}(P) of the score in the hazard ratio {w} = e^β "
                 f"(scale 'log'). Its representer is the hazard-ratio one divided by "
                 f"{w} (the delta method, `hReprLog_eq_deriv_log_mul`), and its Jacobian "
                 f"is Mathlib's derivative of β ↦ Ψ(e^β) (the chain rule through exp, "
                 f"`hasDerivAt_scoreFunLog`)."
                 if log else
                 f"[target_scale] The target is the hazard ratio {w} = e^β (scale "
                 f"'hazard_ratio', the default), the root of the score in {w}. The "
                 f"certificate is NOT for the Cox coefficient β: the influence function of "
                 f"{w} is {w}·φ_β. Use scale 'log' for β."),
                "[locally_nonparametric_model] The tangent space is all of L²₀(P): the "
                f"certificate concerns the observed-data functional {'β = log ' if log else ''}"
                f"{w}(P), the root of the "
                "population partial-likelihood score, which is defined for every law "
                "satisfying the hypotheses below. The proportional-hazards and "
                "censoring restrictions of the Cox model are not used; "
                "under them the same function is the classical efficient influence "
                "function, but membership in that model's tangent space is not proved "
                "here.",
                f"[binary_event] {d} ∈ {{0, 1}} almost surely (`Delta_bin`).",
                f"[ag_moments] For some 0 < ε < {w}, E[(1 + {x}²)(({w} − ε)^{x} + "
                f"({w} + ε)^{x})] < ∞ (`ag_moments`): Andersen and Gill's (1982) "
                f"condition (4.2) of their Theorem 4.1 (the i.i.d. case, under which "
                f"their Conditions A–D hold), E{{sup over β near β₀ of {x}² e^(β{x})}} < ∞, "
                f"written on the {w} = e^β scale (the same condition for a time-fixed "
                f"scalar covariate; `ag_moments_of_sq`). It bounds the risk-set functions "
                f"s^(0), s^(1), s^(2) of their Condition D near the root. A bounded "
                f"covariate is a special case (`of_bounded_covariate`).",
                f"[square_integrability] E[{d} {x}²] < ∞ (`DX_L2`) and E[(1 + {x}²) "
                f"{w}^(2{x})] < ∞ (`exp_L2`), for a square-integrable influence "
                f"function. Andersen and Gill obtain its variance from the "
                f"proportional-hazards martingale structure; this certificate concerns "
                f"the nonparametric model, where that structure is absent. `DX_L2` asks "
                f"for a second moment of the covariate only at observed events (in place "
                f"of E[{x}²] < ∞, which it strictly "
                f"weakens: CoxScoreRootStrict.lean, `coxLaw_strictly_weaker`, a law "
                f"satisfying every hypothesis with E[{x}²] = ∞). `exp_L2` is "
                f"essentially necessary for the compensator κ to be in L², except where "
                f"the cumulative baseline hazard Λ0({t}) is 0 (before the first event); "
                f"it is Tsiatis's (1981) second-moment condition at the root, which "
                f"Andersen and Gill (p. 1110) call stronger than natural in their "
                f"proportional-hazards setting.",
                f"[risk_set_positivity] For some c > 0, S0({t}) ≥ c almost surely "
                f"(`risk_lb`): the usual \"S0 bounded away from zero\"; Andersen and "
                f"Gill's Condition D requirement on s^(0), here at the root and the "
                f"observed times (their Theorem 4.1 obtains it from (4.3)).",
                f"[root] {w} > 0 solves E[{d} ({x} − S1({t})/S0({t}))] = 0 (`root`); "
                f"uniqueness is not needed.",
                ("[nonsingular_information] I_β = E[Δ (S2/S0 − (S1/S0)²)(T)] ≠ 0 "
                 "(`info_ne`), so the log-scale Jacobian J_β = −I_β = w·A is nonzero: "
                 if log else
                 "[nonsingular_information] I_β = E[Δ (S2/S0 − (S1/S0)²)(T)] ≠ 0 "
                 "(`info_ne`), so the Jacobian A = −I_β/w is nonzero: ")
                + "Andersen and "
                "Gill's (4.4), Σ positive definite (for a scalar covariate I_β ≥ 0, and "
                "under proportional hazards I_β = Σ).",
                f"[nuisance_identities] S0, S1, S2 are the CLOSED risk-set moments "
                f"E[{x}^k {w}^{x} 1{{{t} ≥ t}}] at {w} and kappa(t, x) = E[{d} {w}^x "
                f"1{{{t} ≤ t}} (S1({t})/S0({t})² − x/S0({t}))] is the risk-set "
                f"compensator, each by its definition (`S0_def`, `S1_def`, `S2_def`, "
                f"`κ_def`).",
                f"[measurability] {t}, {d}, {x} are measurable.",
            ),
            scope=_request_declarations.CoxScoreRootRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class CoxScoreOperatorRoute(Route):
    """The Cox coefficient θ through the score operator.

    θ of van der Vaart's Cox model (1998, §25.12.1), whose tangent space is DERIVED
    from the model: ``lean/proofs/CoxScoreOperatorFull.lean`` (inlined, with the
    StatLean complement it imports, :mod:`autoeif.formal.statlean_ext`) proves that
    every generator -- the θ-score, the baseline-hazard scores ``B a``, the covariate
    and censoring scores -- is the score of a submodel differentiable in quadratic
    mean, and that the tangent space is their closed span. The headline carries both
    forms: van der Vaart's model (with its
    corollary for his corrected printed model, positive information derived) and the
    counting-process identities on the observed law. See
    :mod:`autoeif.formal.cox_score_operator_codegen` for the bound objects; the
    candidate is bound almost surely.
    """

    name = "cox_score_operator"
    derivative_binding = "estimand_template"
    description = (
        "The Cox regression coefficient θ in van der Vaart's model through the score "
        "operator B a = Δ a(Y) − e^{θZ}∫_{[0,Y]} a dΛ: the candidate Ĩ⁻¹(ℓ̇ − B a*) with "
        "a* = L1/L0 solving the normal equation B*B a = B*ℓ̇ (B*B = L0·, B*ℓ̇ = L1, "
        "both derived from the law), orthogonal to every nuisance score; the tangent "
        "space derived from the model (QMD submodel scores, closed span) and the "
        "θ-coordinate extended to the closure; StatLean candidate_isEIF_of_membership."
    )
    proof_latex = (
        r"For bounded $a$, $Ba=\Delta a(Y)-e^{\theta Z}\int_{[0,Y]}a\,d\Lambda$ pairs with "
        r"every martingale-integral score as $\langle Ba,g\rangle_P=\langle a,B^*g"
        r"\rangle_\Lambda$ by the compensator identity, which van der Vaart's density "
        r"implies; $B^*\dot\ell=L_1$ and $B^*B=L_0\cdot$, so $a^*=L_1/L_0$ solves the "
        r"normal equation and $\tilde\ell=\dot\ell-Ba^*$ is orthogonal to every $Bb$, to "
        r"every covariate score $b(Z)-Eb(Z)$ and to every censoring score $M^C_c$, with "
        r"$\|\tilde\ell\|^2=\langle\tilde\ell,\dot\ell\rangle=\int(L_0L_2-L_1^2)/L_0\,"
        r"d\Lambda=\tilde I\neq0$. Hence $\varphi=\tilde I^{-1}\tilde\ell$ lies in the span "
        r"of the scores and represents the $\theta$-coordinate there; each generator is "
        r"the score of a submodel differentiable in quadratic mean, and the "
        r"representation passes to the closed span (Hahn--Banach and density)."
    )
    required_statlean_modules = (
        "StatLean.AsymptoticStatistics.Core.EIF",
        "StatLean.AsymptoticStatistics.Core.Pathwise",
        "StatLean.AsymptoticStatistics.Core.QMDPath",
        "StatLean.AsymptoticStatistics.Core.TangentAbstract",
    )

    #: The prelude this route inlines.
    PRELUDE = "CoxScoreOperatorFull.lean"

    def _sources_available(self) -> bool:
        from .statlean_ext import closure, imports_of, is_ext_module

        if not proof_sources_available(self.PRELUDE):
            return False
        try:
            closure([m for m in imports_of(proof_source(self.PRELUDE)) if is_ext_module(m)])
        except ValueError:
            return False
        return True

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from .cox_score_operator_codegen import name_clash

        if spec.estimand.kind != "cox_ph_score_operator":
            return False
        if spec.model.kind != "cox_proportional_hazards":
            return False
        if name_clash(spec) is not None:
            return False
        return self._sources_available()

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from .cox_score_operator_codegen import name_clash

        if spec.estimand.kind != "cox_ph_score_operator":
            return (f"estimand kind {spec.estimand.kind!r} is not the Cox coefficient "
                    f"through the score operator")
        if spec.model.kind != "cox_proportional_hazards":
            return "the model is not van der Vaart's Cox model"
        clash = name_clash(spec)
        if clash is not None:
            return clash
        return (f"the hand-written prelude lean/proofs/{self.PRELUDE} or a module of "
                f"lean/statlean_ext it imports is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not, almost surely, Ĩ⁻¹(ℓ̇ − B a*) with a* = L1/L0. Usual "
            "causes: the projection dropped (ℓ̇/Ĩ), its sign flipped (ℓ̇ + B a*), the "
            "information operator's multiplier wrong (a* = L1/L2), the efficient "
            "information wrong, a risk-set moment read at the wrong argument, or a "
            "Stieltjes integral over another interval or against another measure"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        from . import cox_score_operator_codegen as coc
        from .statlean_ext import imports_of, inline_plan, is_ext_module

        full = proof_source(self.PRELUDE)
        imported = imports_of(full)
        ext = [m for m in imported if is_ext_module(m)]
        plan = inline_plan(ext)
        header_imports: List[str] = []
        for m in ["StatLean.AsymptoticStatistics.Core.EIF"] + imported + list(plan.imports):
            if m not in ext and m not in header_imports:
                header_imports.append(m)
        full_body = inline_prelude(self.PRELUDE, "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            "".join(f"import {m}\n" for m in header_imports) + plan.blocks
            + _OPENS + "\n" + full_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        score, apply_ir = coc.estimand_objects(spec)
        source = (f"{prov}\n{header}{coc.body(spec, candidate, score=score, apply_ir=apply_ir)}"
                  f"\n#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = coc.names(spec)
        T, D, Z, th = n["t"], n["d"], n["x"], n["th"]
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=coc.expected_type(spec),
            candidate_binding=coc.bindings(spec, candidate, score=score, apply_ir=apply_ir),
            assumptions=(
                f"[probability_law] P is a probability measure on ({T}, {D}, {Z}) "
                f"(`IsProbabilityMeasure P`), in all three forms.",
                f"[model_form] THE MODEL FORM (`VdVModel.cox_vdv_full`), van der Vaart's "
                f"(1998, §25.12.1) hypotheses field by field (`VdVModel`): the law of "
                f"({T}, {D}, {Z}) has his density [e^(θz) λ(y) e^(−e^(θz)Λ(y)) "
                f"(1 − F_C|Z(y|z))]^δ [e^(−e^(θz)Λ(y)) f_C|Z(y|z)]^(1−δ) p_Z(z) -- "
                f"proportional hazards, censoring independent of the event time given "
                f"{Z} -- with respect to (Λ ⊗ δ₁ + μ ⊗ δ₀) ⊗ law({Z}) (`density`: event "
                f"times dominated by Λ itself, censoring times by a FINITE measure μ that "
                f"may carry the atom at τ, the covariate by its own law); f_C|Z(·|z) a "
                f"conditional probability density w.r.t. μ (`μ_finite`, `f_meas`, "
                f"`f_nonneg`, `f_int`, `f_prob`); |{Z}| ≤ K and {D} ∈ {{0, 1}} ALMOST "
                f"SURELY (`Z_bdd`, `D_bin`); Λ finite and atomless "
                f"(`Λ_finite`, `Λ_noAtoms`: van der Vaart identifies Λ with its "
                f"restriction to [0, τ] and takes a continuous hazard density, weakened "
                f"here to atomless); the efficient information ∫ (L0 L2 − L1²)/L0 dΛ is "
                f"nonzero (`info_ne`; van der Vaart asserts it positive); "
                f"{T}, {D}, {Z} measurable. No bound on the censoring hazard: the "
                f"counting-process compensators and the integrability of the censoring "
                f"cumulative hazard are DERIVED from the density.",
                "[tangent_space] DERIVED from the model, not supplied: every generator "
                "of the tangent set -- the θ-score, B a for bounded measurable a, "
                "b(Z) − E b(Z), the censoring scores M^C_c -- is the score of a submodel "
                "of van der Vaart's model through P that is differentiable in quadratic "
                "mean in StatLean's sense (`generator_isQMDModelScore`, through the "
                "inlined StatLean complement's sufficient condition), and the tangent "
                "space is their CLOSED linear span (`closedTangent_eq_tangentSpace`). Not "
                "claimed: that these four families exhaust every QMD submodel of the "
                "model (the maximal tangent set).",
                "[derivative] The derivative of θ is the θ-coordinate: 1 on the θ-score "
                "and 0 on every nuisance score (`h1`, `h0`). Each form of the headline "
                "STATES that it exists and is unique -- on the closed tangent space in "
                "forms (1) and (2) (`existsUnique_thetaCoord_closed`), on the span in "
                "form (3) (`exists_thetaCoord_ref`, `thetaCoord_unique_ref`) -- so no "
                "form holds vacuously. Forms (1) and (2) also state that the θ-generator "
                "is the QMD score of a submodel with θ_t = θ + t and every nuisance "
                "generator that of a submodel with θ_t = θ (`generator_isQMDAlong`): "
                "along them θ moves with derivative 1 and 0. The θ-score and the score "
                "operator the coordinate is specified on are the ESTIMAND's "
                "(`thetaScore`, `scoreOperator`: rendered from score_expr and "
                "CoxScoreOperator.apply, bound by rfl, and proved a.s. equal to the "
                "generators). Not stated in Lean: θ as a functional of the law (θ_t is "
                "the submodel's parameter, not θ(P_t) computed from the law).",
                "[printed_model] COROLLARY (`VdVPrintedCond.cox_full`): van der Vaart's "
                "model AS PRINTED -- a Lebesgue hazard density λ ≥ 0, continuous and "
                "integrable on [0, τ] and 0 off it, σ-finite reference measures for the "
                "censoring times and the covariate, τ > 0 -- with the end-time condition "
                "read CONDITIONALLY, P(C ≥ τ | Z) = P(C = τ | Z) > 0 almost surely (a correction of the printed "
                "condition), P(T > τ) > 0, Z not almost surely a function of Y, "
                "and Λ(τ) > 0 (implicit in van der Vaart (1998); a second correction): "
                "every such law "
                "satisfies the model form's hypotheses for Λ = λ · Lebesgue and a finite "
                "μ describing the same censoring law, with positive efficient "
                "information DERIVED (`VdVPrintedCond.effInfo_pos`).",
                f"[observed_data_form] THE OBSERVED-DATA FORM (`cox_full_isEIF_ref`): "
                f"hypotheses on the observed law directly. `CoxScoreLaw`: the event "
                f"compensator identity E[{D} k({T}, {Z})] = E[e^(θ{Z}) ∫_(−∞,{T}] k(t, {Z}) "
                f"dΛ(t)] for every bounded measurable k (proportional hazards and "
                f"independent censoring, stated on the observable law); {D} ∈ {{0, 1}} and "
                f"|{Z}| ≤ K ALMOST SURELY (`D_bin`, `Z_bdd`; as in the "
                f"model form: the proofs pass to the P-a.e.-equal modified observation, "
                f"`CoxScoreLaw.toPW`); Λ finite and atomless; the efficient information "
                f"nonzero. "
                f"`CensoringLaw`: a conditional censoring density w.r.t. a finite measure "
                f"μ whose crude censoring hazard is its net hazard (the censoring "
                f"compensator identity, Tonelli form). Same candidate, same full score "
                f"span (θ-score, B a, covariate and censoring scores) -- its linear span, "
                f"not its closure, and the scores are not tied to van der Vaart's density "
                f"or shown to be QMD in this form.",
                f"[nuisance_identities] The registered symbols are their definitions "
                f"(`Registered`): L_k(s, θ) = E[1{{{T} ≥ s}} {Z}^k e^(θ{Z})] for k = 0, 1, "
                f"2 (the CLOSED risk set, at the true θ), Lam(y) = Λ([0, y]) (the "
                f"cumulative hazard in the θ-score), and Λ lives on [0, ∞).",
                "[parameter] θ (`" + th + "`) is the true regression coefficient of the "
                "law, the same θ in the density, the risk-set moments and the scores.",
            ),
            scope=_request_declarations.CoxScoreOperatorRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


class PolicyValueRoute(Route):
    """The value of a fixed, known evaluation policy over a trajectory (one stage, or
    two stages in the non-Markov model M1).

    One stage: ``ρ = E_P[R · π^e(A, S) f_S(S)/f_{S,A}(S, A)] = E_{π^e}[R]`` (Kallus and
    Uehara 2020, Theorem 3 at one stage), through ``lean/proofs/PolicyValue.lean``
    (inlined; see :mod:`autoeif.formal.policy_value_codegen`). Two stages:
    ``ρ = E_P[R · η_0 η_1]`` in their non-Markov model M1 (Theorem 1, Eq. (1), at
    ``T = 1``), through ``lean/proofs/NMDP2Value.lean`` (see
    :mod:`autoeif.formal.nmdp2_value_codegen`); the model must be ``nmdp``, whose
    tangent space (all of ``L²₀``) is derived from the M1 factorisation. The law
    hypotheses are Kallus and Uehara's own: Assumption 1 (the η-clause per stage,
    without division) and Assumption 2 (bounded rewards); every bound the proof uses,
    the μ-clause and every L² are DERIVED, never assumed. The
    theorems are general in the state and action spaces with their reference measures.
    The candidate is bound ALMOST SURELY, through the a.s.
    positivity of the printed denominators the law hypothesis implies.
    """

    name = "trajectory_policy_value"
    description = (
        "Kallus and Uehara's (2020) policy value: one stage (Theorem 3 at T = 0) -- the "
        "representer η_0(S, A)(R − q(S, A)) + v_0(S); two stages in the non-Markov model "
        "M1 (Theorem 1 at T = 1) -- λ_1(R − q_1) + η_0(v_1 − q_0) + v_0 with λ_1 = η_0 η_1 "
        "and full-history regressions and values; the bounded ratios (Assumption 1) bound "
        "the weights, the bounded rewards (Assumption 2) give R ∈ L², each residual is "
        "centred by its regression, the initial value telescopes to ρ (towers), the "
        "centring constant is ρ, then StatLean candidate_isEIF_of_full_tangent on T = ⊤."
    )
    proof_latex = (
        r"Kallus and Uehara's Assumption 1, $0\le\pi^e(a\mid s)f_S(s)\le C f_{S,A}(s,a)$ "
        r"at each stage, bounds the density ratios $\eta_t$ (and $\lambda_1=\eta_0\eta_1"
        r"\le C^2$) everywhere, and their Assumption 2 ($0\le R\le R_{\max}$ a.s.) gives "
        r"$R\in L^2$. Each weighted residual is centred by its regression ($E[R\mid H_{a_1}]"
        r"=q_1$, $E[v_1\mid H_{a_0}]=q_0$); the values $v_1=E[\eta_1R\mid H_{s_1}]$ and "
        r"$v_0=E[\eta_0v_1\mid S_0]$ are in $L^2$ by conditional Jensen, and $E[v_0]=E[\eta_0"
        r"v_1]=E[\eta_0\eta_1R]=\rho$ by the tower property. So $K\in L^2$, $E[K]=\rho$, "
        r"and $K-\rho$ is the only centred translate (\texttt{centring\_constant\_unique}); "
        r"the printed denominators are positive almost surely, so the printed single "
        r"fraction is that candidate almost surely. (One stage: the first residual and "
        r"$v_0=E[\eta_0R\mid S]$ only.)"
    )

    @staticmethod
    def _two_stage(spec: ProblemSpec) -> bool:
        return len(spec.estimand.params["stages"]) == 2

    @staticmethod
    def _three_stage_markov(spec: ProblemSpec) -> bool:
        """Three stages in Kallus and Uehara's Markov model M2."""
        return len(spec.estimand.params["stages"]) == 3 and spec.model.kind == "mdp"

    @staticmethod
    def _tangent_derivation(spec: ProblemSpec) -> str:
        """Which reason the scope gives for T = L²₀(P).

        ``nmdp`` (and an all-free ``factorized`` declaration) gets T from the
        factorisation compiler, at ``TANGENT_PROVED``; a ``nonparametric``
        declaration has it by definition. Read off the compiled model, never assumed.
        """
        if (spec.model.kind in ("nmdp", "factorized")
                and spec.model.tangent_is_full
                and spec.model.tangent_status == "TANGENT_PROVED"):
            return "FACTORISATION_COMPILER"
        return "DEFINITIONAL"

    def _codegen(self, spec: ProblemSpec):
        if self._three_stage_markov(spec):
            from . import mdp3_value_codegen as cg
        elif self._two_stage(spec) and spec.model.kind == "mdp":
            from . import mdp2_value_codegen as cg  # type: ignore[no-redef]
        elif self._two_stage(spec):
            from . import nmdp2_value_codegen as cg  # type: ignore[no-redef]
        else:
            from . import policy_value_codegen as cg  # type: ignore[no-redef]
        return cg

    @staticmethod
    def _prelude_name(spec: ProblemSpec) -> str:
        if len(spec.estimand.params["stages"]) == 3:
            return "MDP3Value.lean"
        if len(spec.estimand.params["stages"]) == 2:
            return "MDP2Value.lean" if spec.model.kind == "mdp" else "NMDP2Value.lean"
        return "PolicyValue.lean"

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        if spec.estimand.kind != "trajectory_policy_value":
            return False
        markov = (self._two_stage(spec) and spec.model.kind == "mdp") \
            or self._three_stage_markov(spec)
        if not spec.model.tangent_is_full and not markov:
            return False
        if len(spec.estimand.params["stages"]) not in (1, 2) \
                and not self._three_stage_markov(spec):
            return False
        if self._two_stage(spec) and spec.model.kind not in ("nmdp", "mdp"):
            return False
        if self._codegen(spec).name_clash(spec) is not None:
            return False
        return proof_sources_available(self._prelude_name(spec))

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if spec.estimand.kind != "trajectory_policy_value":
            return (f"estimand kind {spec.estimand.kind!r} is not the value of a fixed "
                    f"evaluation policy over a trajectory")
        markov = (self._two_stage(spec) and spec.model.kind == "mdp") \
            or self._three_stage_markov(spec)
        if not spec.model.tangent_is_full and not markov:
            return ("the model's tangent space is not the full L²₀(P) (and it is not "
                    "Kallus and Uehara's Markov model M2 at two or three stages)")
        if len(spec.estimand.params["stages"]) not in (1, 2) \
                and not self._three_stage_markov(spec):
            return ("the preludes certify one stage (PolicyValue.lean), two stages in the "
                    "non-Markov model (NMDP2Value.lean) and the Markov model "
                    "(MDP2Value.lean), and three stages in the Markov model (MDP3Value.lean); "
                    "no Lean prelude certifies three stages in the non-Markov model "
                    "M1 or four or more stages")
        if self._two_stage(spec) and spec.model.kind not in ("nmdp", "mdp"):
            return ("two stages are certified in Kallus and Uehara's non-Markov model M1 "
                    "(model 'nmdp') and their Markov model M2 (model 'mdp') only")
        clash = self._codegen(spec).name_clash(spec)
        if clash is not None:
            return clash
        return (f"the hand-written prelude lean/proofs/{self._prelude_name(spec)} is not "
                f"available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        if self._three_stage_markov(spec):
            return (
                "the candidate is not, almost surely, Theorem 3's function at T = 2: the "
                "projection of the compiled representer onto T_M2 minus ρ. Usual causes: "
                "an unprojected weight λ_1 = η_0 η_1 or λ_2 = η_0 η_1 η_2 kept (Theorem 1's "
                "function: an influence function of M2, not its efficient one), μ_t "
                "conditioned on the wrong coordinates (E[λ_2 | S2], E[λ_2 | S1, A1]), a "
                "stage residual dropped or misindexed, or a missing or doubled centring "
                "constant")
        if self._two_stage(spec) and spec.model.kind == "mdp":
            return (
                "the candidate is not, almost surely, Theorem 3's function: the "
                "projection of the compiled representer onto T_M2 minus ρ. Usual causes: "
                "the unprojected weight λ_1 = η_0 η_1 kept (Theorem 1's function: an "
                "influence function of M2, not its efficient one), μ_1 conditioned on the "
                "wrong coordinates (E[λ_1 | S1], η_1·E[η_0]), a stage residual dropped, or "
                "a missing or doubled centring constant")
        if self._two_stage(spec):
            return (
                "the candidate is not, almost surely, Theorem 1's representer minus ρ. "
                "Usual causes: a stage residual dropped, the cumulative ratio λ_1 = η_0 η_1 "
                "replaced by η_1 alone or by the Markov ratio μ_1 = E[λ_1 | S1, A1] (the "
                "Markov model's weight, a projection), a full-history regression replaced "
                "by its Markov reading, the initial value v_0 − ρ dropped (the "
                "known-initial-law form), or a missing or doubled centring constant"
            )
        return (
            "the candidate is not, almost surely, the policy-value representer minus ρ. "
            "Usual causes: the weighted residual dropped, the initial-value term v_0(S) − ρ "
            "dropped (the known-initial-law form), the density ratio replaced by π^e alone "
            "or by 1/π^b alone, the regression E[R | S, A] replaced by E[R | S], or a "
            "missing or doubled centring constant"
        )

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        if self._three_stage_markov(spec):
            return _generate_three_stage_markov(self, spec, candidate)
        if self._two_stage(spec) and spec.model.kind == "mdp":
            return _generate_two_stage_markov(self, spec, candidate)
        if self._two_stage(spec):
            return self._generate_two_stage(spec, candidate)
        from . import policy_value_codegen as pvc

        prelude = proof_source("PolicyValue.lean")
        imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
        prelude_body = inline_prelude("PolicyValue.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{pvc.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = pvc.names(spec)
        s, a, r, pol = n["s"], n["a"], n["r"], n["pol"]
        nu = ("Lebesgue measure (the state is continuous)" if n["state_measure"] == "lebesgue"
              else "counting measure (the state is discrete)")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=pvc.expected_type(spec),
            candidate_binding=(
                pvc.candidate_binding(spec, candidate),
                pvc.deriv_binding(spec),
                pvc.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({s}, {a}, {r}): one "
                f"trajectory of length one drawn under the behaviour policy.",
                "[locally_nonparametric_model] The tangent space is all of L²₀(P): "
                "Kallus and Uehara's model at one stage, where the Markov restriction is "
                "vacuous.",
                f"[initial_state_law] The initial-state law is UNKNOWN, part of P: f_{s} is "
                f"the state marginal of the joint density (`marginal`).",
                f"[density] ({s}, {a}) has the joint density f_{s},{a} with respect to ν ⊗ μA "
                f"(`law`); here ν is {nu} and μA the counting measure of the discrete {a} "
                f"-- the theorem holds for every state space with any ν and every action "
                f"space with any μA, the policies being densities w.r.t. μA.",
                f"[evaluation_policy] π^e = {pol} is FIXED and KNOWN, as Kallus and Uehara (2020) "
                f"state (JMLR "
                f"p. 4: \"a given (known) target evaluation policy\"): a parameter of the "
                f"statement, not a functional of P (declared Fixed). The theorem needs only "
                f"its measurability (`pe_meas`) and the bound below; the behaviour policy "
                f"π^b = f_{s},{a}/f_{s} is a functional of P.",
                f"[bounded_density_ratio] Kallus and Uehara's Assumption 1 (sequential "
                f"overlap), as printed: \"The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, "
                f"0 ≤ μ_t ≤ C′ for all t = 0, . . . , T.\" At one stage μ_0 = η_0 = π^e/π^b, "
                f"so both clauses are 0 ≤ η_0 ≤ C, stated without dividing as 0 ≤ "
                f"{pol}(a, s)·f_{s}(s) ≤ C·f_{s},{a}(s, a) for every (s, a) (`dom`). What the "
                f"proof uses, |{pol}|·f_{s} ≤ C·f_{s},{a} and the weight's bound |η_0| ≤ "
                f"max(C, 0), is DERIVED (`dom_abs`, `weight_abs_le`).",
                f"[bounded_rewards] Kallus and Uehara's Assumption 2, as printed (JMLR p. 5): "
                f"\"The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" "
                f"Stated for the one reward almost surely, 0 ≤ {r} ≤ R_max (`R_bdd`), with "
                f"{r} measurable (`R_meas`). What the proof uses, |{r}| ≤ R_max and {r} ∈ L², "
                f"is DERIVED (`R_abs_le`, `R_L2`), and so are the L² of the weighted residual "
                f"and of the initial-value term.",
                f"[nuisance_identities] E[{r} | sSA] = q({s}, {a}) a.s. (`nuis_q`; σ({s}, "
                f"{a}) is the intended sSA) and E[η_0·{r} | sS] = f_{s}({s})·g({s}) a.s. "
                f"(`nuis_g`; σ({s}) the intended sS; the integrable spelling of "
                f"g = E[{pol}·{r}/f_{s},{a} | {s}], v_0 = f_{s}·g).",
                "[measurability] the coordinates are measurable for their sub-σ-algebras "
                "and f_{S,A}, f_S, π^e and q are (jointly) measurable, f_{S,A} ≥ 0 "
                "(`S_meas`, `A_meas`, `fSA_meas`, `fS_meas`, `pe_meas`, `q_meas`, "
                "`fSA_nonneg`).",
            ),
            scope=_request_declarations.PolicyValueRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )

    def _generate_two_stage(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        """Two stages in the non-Markov model M1, through
        ``lean/proofs/NMDP2Value.lean`` (inlined; see
        :mod:`autoeif.formal.nmdp2_value_codegen` for the bound objects)."""
        from . import nmdp2_value_codegen as cg

        prelude = proof_source("NMDP2Value.lean")
        imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
        prelude_body = inline_prelude("NMDP2Value.lean", "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
            + _OPENS + "\n" + prelude_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{cg.body(spec, candidate)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = cg.names(spec)
        s0, a0, s1, a1, r, pol = (n[k] for k in ("s0", "a0", "s1", "a1", "r", "pol"))
        nu = ("Lebesgue measure (the states are continuous)"
              if n["state_measure"] == "lebesgue" else
              "counting measure (the states are discrete)")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=cg.expected_type(spec),
            candidate_binding=(
                cg.candidate_binding(spec, candidate),
                cg.deriv_binding(spec),
                cg.hrepr_binding(spec),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on ({s0}, {a0}, {s1}, {a1}, "
                f"{r}): one two-stage trajectory drawn under the behaviour policy, terminal "
                f"reward only (Kallus and Uehara's r_0 ≡ 0).",
                "[nonmarkov_model_M1] The model is Kallus and Uehara's M1 (JMLR p. 4: \"the "
                "nonparametric model where each distribution is unknown and free\"): the "
                "initial-state law, both behaviour policies, the transition and the reward "
                "law unknown, each reading the whole history; the tangent space is DERIVED "
                "from that factorisation -- every factor free, so all of L²₀(P) (model "
                "'nmdp'). No Markov restriction is assumed.",
                f"[initial_state_law] The initial-state law is UNKNOWN, part of P: f_{s0} is "
                f"the initial-state marginal of the same law (`marg0`).",
                f"[density] (S0, A0, S1, A1) = ({s0}, {a0}, {s1}, {a1}) has the joint density "
                f"f0123 with respect to (ν ⊗ μA) ⊗ (ν ⊗ μA) (`law`), ({s0}, {a0}) the density "
                f"f01 w.r.t. ν ⊗ μA (`law01`), f012 and f0 their marginals (`marg012`, "
                f"`marg0`) -- the density bindings of f_{s0}_{a0}_{s1}_{a1}, f_{s0}_{a0}, "
                f"f_{s0}_{a0}_{s1} and f_{s0}; here ν is {nu} and μA the counting measure of "
                f"the discrete actions -- the theorem holds for every state space with any ν "
                f"and every action space with any μA.",
                f"[evaluation_policy] π^e = {pol} is FIXED and KNOWN, as Kallus and Uehara (2020) "
                f"state (JMLR "
                f"p. 4: \"a given (known) target evaluation policy\"): a parameter of the "
                f"statement, not a functional of P (declared Fixed). The prelude allows a "
                f"history-reading stage-1 policy; this instance is the Markov "
                f"{pol}(a1, s1) AutoEIF prints. The theorem needs only its measurability "
                f"(`pe0_meas`, `pe1_meas`) and the bound below.",
                f"[bounded_density_ratio] Kallus and Uehara's Assumption 1 (sequential "
                f"overlap), as printed (JMLR p. 5): \"The density ratios η_t, μ_t satisfy "
                f"0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T.\" Its η-clause at t = 0, "
                f"1, one C, stated without dividing as 0 ≤ {pol}(a0, s0)·f0(s0) ≤ "
                f"C·f01(s0, a0) and 0 ≤ {pol}(a1, s1)·f012(s0, a0, s1) ≤ C·f0123(s0, a0, s1, "
                f"a1) everywhere (`ovl`). The μ-clause (μ_t = E[λ_t | s_t, a_t]) is DERIVED, "
                f"with the bound C for t = 0 and C² for t = 1, so C′ = max(C, C²) (`mu_clause`), "
                f"as are |η_t| ≤ C and 0 ≤ λ_t ≤ C^(t+1) "
                f"(`dom_abs`, `lam_bounds`).",
                f"[bounded_rewards] Kallus and Uehara's Assumption 2, as printed (JMLR p. 5): "
                f"\"The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Stated "
                f"for the terminal reward almost surely, 0 ≤ {r} ≤ R_max (`R_bdd`; r_0 ≡ 0), "
                f"with {r} measurable (`R_meas`). |{r}| ≤ R_max and {r} ∈ L² are DERIVED "
                f"(`R_abs_le`, `R_L2`), and so is the L² of every term.",
                f"[nuisance_identities] E[{r} | sH1] = q1(H_a1) a.s. (`nuis_q1`); "
                f"E[η_1·{r} | sS1] = f012·g1 a.s. (`nuis_v1`, the integrable spelling of "
                f"g1 = E[{pol}·{r}/f0123 | H_s1], v1 = f012·g1); E[f012·g1 | sH0] = q0(S0, A0) "
                f"a.s. (`nuis_q0`); E[η_0·f012·g1 | sS0] = f0·g0 a.s. (`nuis_v0`, v0 = f0·g0) "
                f"-- Kallus and Uehara's (2020) full-history q_t, v_t (p. 4), sS0 ⊆ sH0 ⊆ sS1 ⊆ sH1 the "
                f"history filtration σ(S0) ⊆ σ(H_a0) ⊆ σ(H_s1) ⊆ σ(H_a1).",
                "[measurability] the coordinates are measurable for their sub-σ-algebras and "
                "the densities, the policy and the regressions are (jointly) measurable, "
                "f01, f0123 ≥ 0 (`S0_meas` ... `q0_meas`, `f01_nonneg`, `f0123_nonneg`).",
            ),
            scope=_request_declarations.PolicyValueRoute_two_stage_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def _generate_two_stage_markov(route: "PolicyValueRoute", spec: ProblemSpec,
                               candidate: IRNode) -> GeneratedArtifact:
    """Two stages in the MARKOV model M2, through ``lean/proofs/MDP2Value.lean``
    (inlined; see :mod:`autoeif.formal.mdp2_value_codegen` for the bound objects)."""
    from . import mdp2_value_codegen as cg

    prelude = proof_source("MDP2Value.lean")
    imports = [ln + "\n" for ln in prelude.split(NL) if ln.startswith("import ")]
    prelude_body = inline_prelude("MDP2Value.lean", "strip_imports_and_axiom_prints")
    prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                            model=spec.model.describe(), route=route.name,
                            statlean_rev=STATLEAN_REV)
    header = (
        _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
        + _OPENS + "\n" + prelude_body
        + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
    )
    source = (f"{prov}\n{header}{cg.body(spec, candidate)}\n"
              f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
    n = cg.names(spec)
    s0, a0, s1, a1, r, pol = (n[k] for k in ("s0", "a0", "s1", "a1", "r", "pol"))
    nu = ("Lebesgue measure (the states are continuous)"
          if n["state_measure"] == "lebesgue" else
          "counting measure (the states are discrete)")
    return GeneratedArtifact(
        route=route.name,
        source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate",
        module_name="AutoEIFCertificate",
        expected_type=cg.expected_type(spec),
        candidate_binding=(
            cg.candidate_binding(spec, candidate),
            cg.deriv_binding(spec),
            cg.hrepr_binding(spec),
        ),
        assumptions=(
            f"[probability_law] P is a probability measure on ({s0}, {a0}, {s1}, {a1}, "
            f"{r}): one two-stage trajectory drawn under the behaviour policy, terminal "
            f"reward only (Kallus and Uehara's r_0 ≡ 0).",
            "[markov_model_M2] The model is Kallus and Uehara's Markov decision process M2, "
            "as printed (JMLR p. 3): \"A (time-varying) Markov decision process (MDP) is an "
            "NMDP where transitions and emissions depend only on the recent state and action "
            "and the time index t, P_st(st | H_at−1) = P_st(st | st−1, at−1) and P_rt(rt | "
            "H_at) = P_rt(rt | st, at), and where we restrict to policies that depend only on "
            "the recent state, πt(at | H_st) = πt(at | st).\" At T = 1 two clauses are not "
            "vacuous and are the hypotheses, clause by clause, in conditional-expectation "
            "form: the policy clause P(A1 ∈ E | S0, A0, S1) = P(A1 ∈ E | S1) "
            "(`policy_markov`) and the emission clause P(R ∈ E | S0, A0, S1, A1) = P(R ∈ E | "
            "S1, A1) (`emission_markov`), for every measurable E; the transition clause "
            "P(s1 | H_a0) = P(s1 | s0, a0) and the stage-0 policy clause are vacuous "
            "(H_a0 = (s0, a0), H_s0 = s0). Otherwise every factor is unknown and free.",
            "[tangent_space] DERIVED from M2's factorisation p(s0) π^b_0(a0 | s0) "
            "p(s1 | s0, a0) π^b_1(a1 | s1) p(R | s1, a1), not supplied: T_M2 = B(s0) ⊕ "
            "B(a0 | s0) ⊕ B(s1 | s0, a0) ⊕ B(a1 | s1) ⊕ B(R | s1, a1) (JMLR p. 44; "
            "`TM2`, `tangentM2_two_eq`), the same blocks the factorisation compiler derives "
            "for model 'mdp'. The headline is stated on T_M2 AND on its closure, the "
            "tangent space of the tangent set of bounded block tilts, each the score of a "
            "QMD path through P all of whose laws satisfy the M2 clauses "
            "(`MarkovMDP.tangent_connection`, `m2Scores_isModelScore`). Not claimed: that "
            "these tilts exhaust every QMD submodel of M2 (the maximal tangent set), nor that "
            "the tilted laws keep the density, overlap and reward-bound hypotheses below "
            "(they keep the M2 clauses).",
            f"[initial_state_law] The initial-state law is UNKNOWN, part of P: f_{s0} is "
            f"the initial-state marginal of the same law (`marg0`).",
            f"[density] (S0, A0, S1, A1) = ({s0}, {a0}, {s1}, {a1}) has the joint density "
            f"f0123 with respect to (ν ⊗ μA) ⊗ (ν ⊗ μA) (`law`), ({s0}, {a0}) the density "
            f"f01 w.r.t. ν ⊗ μA (`law01`), f012 and f0 their marginals (`marg012`, `marg0`) "
            f"-- the density bindings of the derivation's heads; here ν is {nu} and μA the "
            f"counting measure of the discrete actions -- the theorem holds for every state "
            f"space with any ν and every action space with any μA.",
            f"[evaluation_policy] π^e = {pol} is FIXED and KNOWN and Markov, as Kallus and "
            f"Uehara (2020) state (JMLR p. 4: \"a given (known) target evaluation policy\"; M2 restricts "
            f"policies to the recent state): a parameter of the statement, not a functional of "
            f"P (declared Fixed), {pol}(a, s) at both stages.",
            f"[bounded_density_ratio] Kallus and Uehara's Assumption 1 (sequential overlap), "
            f"as printed (JMLR p. 5): \"The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, "
            f"0 ≤ μ_t ≤ C′ for all t = 0, . . . , T.\" Its η-clause at t = 0, 1, one C, "
            f"stated without dividing as 0 ≤ {pol}(a0, s0)·f0(s0) ≤ C·f01(s0, a0) and 0 ≤ "
            f"{pol}(a1, s1)·f012(s0, a0, s1) ≤ C·f0123(s0, a0, s1, a1) everywhere (`ovl`; in "
            f"M2 the full-history ratio π^e/π^b_1(a1 | H_s1) equals the Markov η_1 almost surely, "
            f"a consequence of the policy clause NOT formalised here). The μ-clause -- μ_1 = E[λ_1 | s1, a1] (Table 4, p. 36), the "
            f"Markov weight -- is DERIVED (`MDP2DensityLaw.mu_clause`: 0 ≤ μ_1 "
            f"≤ C² a.s.; μ_0 = η_0 ≤ C), so C′ = max(C, C²).",
            f"[bounded_rewards] Kallus and Uehara's Assumption 2, as printed (JMLR p. 5): "
            f"\"The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Stated "
            f"for the terminal reward almost surely, 0 ≤ {r} ≤ R_max (`R_bdd`; r_0 ≡ 0), with "
            f"{r} measurable (`R_meas`, `R_measurable`). |{r}| ≤ R_max and every L² are "
            f"DERIVED.",
            f"[nuisance_identities] The derivation's full-history atoms, bound as in the non-Markov two-stage route: "
            f"E[{r} | sH1] = q1(H_a1) a.s. (`nuis_q1`), E[η_1·{r} | sS1] = f012·g1 "
            f"(`nuis_v1`), E[f012·g1 | sH0] = q0 (`nuis_q0`), E[η_0·f012·g1 | sS0] = f0·g0 "
            f"(`nuis_v0`), at the natural filtration σ(S0) ⊆ σ(S0, A0) ⊆ σ(S0, A0, S1) ⊆ "
            f"σ(S0, A0, S1, A1). In M2 the full-history regression is the Markov one almost "
            f"surely (`q1_markov`, DERIVED from the emission clause). The projection's μ_1 "
            f"is the prelude's `mu1`, DEFINED as P[λ_1 | σ(S1) ⊔ σ(A1)] -- no binding "
            f"hypothesis.",
            "[measurability] the coordinates, the densities, the policy and the regressions "
            "are (jointly) measurable, f01, f0123 ≥ 0.",
        ),
        scope=_request_declarations.two_stage_markov_scope(spec, route),
        candidate_sha=candidate_hash(candidate),
    )
def _generate_three_stage_markov(route: "PolicyValueRoute", spec: ProblemSpec,
                                 candidate: IRNode) -> GeneratedArtifact:
    """Three stages in the MARKOV model M2, through
    ``lean/proofs/MDP3Value.lean`` (inlined; see :mod:`autoeif.formal.mdp3_value_codegen`
    for the bound objects)."""
    from . import mdp3_value_codegen as cg

    prelude = proof_source("MDP3Value.lean")
    lines = prelude.split(NL)
    imports = [ln + "\n" for ln in lines if ln.startswith("import ")]
    prelude_body = "\n".join(
        ln for ln in lines
        if not ln.startswith("import ") and not ln.startswith("#print axioms"))
    prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                            model=spec.model.describe(), route=route.name,
                            statlean_rev=STATLEAN_REV)
    header = (
        _IMPORTS + "".join(i for i in imports if i != _IMPORTS)
        + _OPENS + "\n" + prelude_body
        + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
    )
    source = (f"{prov}\n{header}{cg.body(spec, candidate)}\n"
              f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
    n = cg.names(spec)
    s0, a0, s1, a1, s2, a2, r, pol = (n[k] for k in ("s0", "a0", "s1", "a1", "s2", "a2",
                                                     "r", "pol"))
    nu = ("Lebesgue measure (the states are continuous)"
          if n["state_measure"] == "lebesgue" else
          "counting measure (the states are discrete)")
    return GeneratedArtifact(
        route=route.name,
        source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate",
        module_name="AutoEIFCertificate",
        expected_type=cg.expected_type(spec),
        candidate_binding=(
            cg.candidate_binding(spec, candidate),
            cg.deriv_binding(spec),
            cg.hrepr_binding(spec),
        ),
        assumptions=_mdp3_assumptions(s0, a0, s1, a1, s2, a2, r, pol, nu),
        scope=_request_declarations.three_stage_markov_scope(spec, route),
        candidate_sha=candidate_hash(candidate),
    )


def _mdp3_assumptions(s0, a0, s1, a1, s2, a2, r, pol, nu):
    """The three-stage Markov certificate's hypotheses, each mapped to Kallus and Uehara (2020)."""
    return (
        f"[probability_law] P is a probability measure on ({s0}, {a0}, {s1}, {a1}, {s2}, "
        f"{a2}, {r}): one three-stage trajectory drawn under the behaviour policy, "
        f"terminal reward only (Kallus and Uehara's r_0 = r_1 ≡ 0).",
        "[markov_model_M2] The model is Kallus and Uehara's Markov decision process M2, "
        "as printed (JMLR p. 3): \"A (time-varying) Markov decision process (MDP) is an "
        "NMDP where transitions and emissions depend only on the recent state and action "
        "and the time index t, P_st(st | H_at−1) = P_st(st | st−1, at−1) and P_rt(rt | "
        "H_at) = P_rt(rt | st, at), and where we restrict to policies that depend only on "
        "the recent state, πt(at | H_st) = πt(at | st).\" At T = 2 four clauses are not "
        "vacuous and are the hypotheses, clause by clause, in conditional-expectation "
        f"form, for every measurable E: the policy clauses P({a1} ∈ E | {s0}, {a0}, {s1}) "
        f"= P({a1} ∈ E | {s1}) (`policy_markov1`) and P({a2} ∈ E | {s0}, {a0}, {s1}, {a1}, "
        f"{s2}) = P({a2} ∈ E | {s2}) (`policy_markov2`), the transition clause P({s2} ∈ E "
        f"| {s0}, {a0}, {s1}, {a1}) = P({s2} ∈ E | {s1}, {a1}) (`transition_markov2`) and "
        f"the emission clause P({r} ∈ E | H_a2) = P({r} ∈ E | {s2}, {a2}) "
        f"(`emission_markov`). The stage-1 transition clause and the stage-0 policy clause "
        f"are vacuous (H_a0 = ({s0}, {a0}), H_s0 = {s0}). Otherwise every factor is unknown "
        f"and free. Nothing beyond these clauses is assumed of the Markov structure: that "
        f"the stage-2 value E[η_2 {r} | H_s2] is a function of {s2} almost surely "
        f"(`v2_markov`) is DERIVED from the emission clause and the density bindings "
        f"(the importance-ratio identity `ImportanceRatio.condExp_ratio_eq`).",
        f"[tangent_space] DERIVED from M2's factorisation p({s0}) π^b_0({a0} | {s0}) "
        f"p({s1} | {s0}, {a0}) π^b_1({a1} | {s1}) p({s2} | {s1}, {a1}) π^b_2({a2} | {s2}) "
        f"p({r} | {s2}, {a2}), not supplied: T_M2 = the sum of its seven blocks B(v | "
        f"pa(v)) (JMLR p. 44; `TM3`), the same blocks the factorisation compiler derives "
        f"for model 'mdp'. The headline is stated on T_M2 AND on its closure, the tangent "
        f"space of the tangent set of bounded block tilts, each the score of a QMD path "
        f"through P all of whose laws satisfy the M2 clauses (`MarkovMDP.tangent_connection`). "
        f"Not claimed: that these tilts exhaust every QMD submodel of M2 (the maximal "
        f"tangent set), nor that the tilted laws keep the density, overlap and reward-bound "
        f"hypotheses below (they keep the M2 clauses).",
        f"[initial_state_law] The initial-state law is UNKNOWN, part of P: f_{s0} is "
        f"the initial-state marginal of the same law (`marg0`).",
        f"[density] the history prefixes ({s0}, {a0}), ({s0}, {a0}, {s1}, {a1}) and "
        f"({s0}, …, {a2}) have the densities f01, f0123, f012345 with respect to products "
        f"of ν ⊗ μA (`law01`, `law0123`, `law012345`), and f0, f012, f01234 are their "
        f"marginals (`marg0`, `marg012`, `marg01234`) -- the density bindings of the "
        f"derivation's heads; here ν is {nu} and μA the counting measure of the discrete "
        f"actions -- the theorem holds for every state space and every action space whose "
        f"reference measures ν, μA are s-finite ([SFinite ν] [SFinite μA], the standard "
        f"condition under which densities with respect to ν ⊗ μA disintegrate (Tonelli); "
        f"Lebesgue and counting measure on a countable set are).",
        f"[evaluation_policy] π^e = {pol} is FIXED and KNOWN and Markov, as Kallus and "
        f"Uehara (2020) state (JMLR p. 4: \"a given (known) target evaluation policy\"; M2 restricts "
        f"policies to the recent state): a parameter of the statement, not a functional of "
        f"P (declared Fixed), {pol}(a, s) at every stage.",
        f"[bounded_density_ratio] Kallus and Uehara's Assumption 1 (sequential overlap), "
        f"as printed (JMLR p. 5): \"The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, "
        f"0 ≤ μ_t ≤ C′ for all t = 0, . . . , T.\" Its η-clause at t = 0, 1, 2, one C, "
        f"stated without dividing: 0 ≤ {pol}(a_t, s_t)·f_(H_s(t)) ≤ C·f_(H_a(t)) "
        f"everywhere (`ovl`). The μ-clause -- μ_t = E[λ_t | s_t, a_t] (Table 4, p. 36), the "
        f"Markov weights -- is DERIVED (`MDP3DensityLaw.mu_clause`: 0 ≤ μ_t ≤ C^(t+1) "
        f"a.s.), so C′ = max(C, C², C³).",
        f"[bounded_rewards] Kallus and Uehara's Assumption 2, as printed (JMLR p. 5): "
        f"\"The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Stated "
        f"for the terminal reward almost surely, 0 ≤ {r} ≤ R_max (`R_bdd`; r_0 = r_1 ≡ 0), "
        f"with {r} measurable (`R_meas`). |{r}| ≤ R_max and every L² are DERIVED.",
        f"[nuisance_identities] The derivation's full-history atoms, bound as the IR reads "
        f"them, at the natural filtration: E[{r} | H_a2] = q2 (`nuis_q2`), E[η_2·{r} | "
        f"H_s2] = f01234·g2 (`nuis_v2`), E[f01234·g2 | H_a1] = q1 (`nuis_q1`), "
        f"E[η_1·f01234·g2 | H_s1] = f012·g1 (`nuis_v1`) -- nested, as at two stages -- and "
        f"E[η_1 η_2 {r} | H_a0] = q0 (`nuis_q0`), E[η_0 η_1 η_2 {r} | {s0}] = f0·g0 "
        f"(`nuis_v0`) -- flat, as the derivation averages two stages back in one step. "
        f"Every other relation is DERIVED: the towers q0 = E[v1 | H_a0] and v0 = E[η_0 v1 "
        f"| {s0}], and in M2 the Markov readings of q2, v2 and q1. The projection's μ_1, "
        f"μ_2 are the prelude's `mu1`, `mu2`, DEFINED as P[λ_t | σ(S_t) ⊔ σ(A_t)] -- no "
        f"binding hypothesis.",
        "[measurability] the coordinates, the densities, the policy and the regressions "
        "are (jointly) measurable, f01, f0123, f012345 ≥ 0.",
    )


#: The three-stage Markov certificate's scope notes.
_MDP3_SCOPE_NOTES = (
    "Certified relative to the compiled derivative (one derivation for both of Kallus "
    "and Uehara's models), whose representer is built from the estimand; Ψ → DΨ is the "
    "compiler's symbolic step, not proved in this certificate.",
    "The candidate is the PROJECTION of the compiled representer onto T_M2 (λ_1, λ_2 "
    "replaced by μ_1 = E[λ_1 | S1, A1], μ_2 = E[λ_2 | S2, A2]); Lean proves it lies in "
    "T_M2 (`cand3_mem`) and that the projected-away residual (λ_1 − μ_1)(v2 − q1) + "
    "(λ_2 − μ_2)(R − q2) is orthogonal to T_M2 (`resid_perp`, from `stage_resid_perp` at "
    "t = 1, 2, DERIVED from the M2 clauses, never assumed), hence it represents the "
    "derivative there: candidate_isEIF_of_membership on T_M2.",
    "Tangent connection PROVED for the tangent set of bounded block tilts: each is the "
    "score of a QMD path of laws satisfying the M2 clauses, and the tangent space they "
    "generate is the closure of T_M2 (the attainability section, inlined). NOT claimed: "
    "the maximal tangent set of M2, and that the tilted laws keep the density, overlap "
    "and reward-bound hypotheses (they keep the M2 clauses).",
    "The law hypotheses are the M2 clauses (JMLR p. 3) and Kallus and Uehara's "
    "Assumption 1 (η-clause per stage) and Assumption 2 as printed; the μ-clause, every "
    "bound and every L² are derived. Theorem 3 does not assume Assumptions 1 and 2 "
    "(\"Again, we do not assume Assumptions 1 and 2 in the above\", JMLR p. 11); the "
    "certificate assumes them.",
    "The Markov hypotheses are exactly M2's clauses in event form; the step new at three "
    "stages, that the compiled stage-2 value is a function of the current state almost "
    "surely, is derived (`v2_markov`, via the importance-ratio identity "
    "`ImportanceRatio.condExp_ratio_eq`, Tonelli over the s-finite reference measures).",
    "The candidate is bound almost surely (the derivation's centring atom is the "
    "prelude's target by pointwise algebra); CandidateIF.toL2ZeroMean_eq_of_aeEq makes "
    "that exactly enough.",
)


class DiscountedPolicyValueRoute(Route):
    """The normalised discounted policy value.

    Kallus and Uehara, Operations Research 70(6) (2022; arXiv:1909.05850v6), Theorem 3:
    ``φ = w(S) η(S, A)(R + γ v(S') − q(S, A))`` is the EIF of ``ρ = (1 − γ) E_{ν0}[v]``
    in their model ``M_3`` (Definition 3) and in ``M_{3,b}``. Through
    ``lean/proofs/DiscountedOPE.lean`` (inlined, with the repository's StatLean
    complement): the law hypotheses are Kallus and Uehara's clauses (rewards in ``[0, R_max]``,
    the known ``π_e`` and ``ν0``, the factorised law with ``s' ⟂ r | (s, a)``,
    densities, positivity) and the overlap bounds (``w ≤ C_w``, ``η ≤ C_η``, without
    division); the value fixed point, the occupancy, its adjoint (Lemma 1, Eq. (11)),
    ``φ ∈ T₃ ⊕ T₄`` and the tangent connection (bounded tilts, QMD paths inside the
    model) are DERIVED. The route renders ``hRepr`` from the derivation's own COMPILED
    DERIVATIVE (the pipeline's ``derivative_node``), not from a template: the
    certificate is about the derivative the fixed-point pass produced.
    """

    name = "discounted_policy_value"
    #: The pipeline hands this route the compiled derivative (``derivative_node``).
    takes_compiled_derivative = True
    description = (
        "Kallus and Uehara's (2022) normalised discounted policy value: the compiled "
        "derivative (c/(1−γ)) d_e(S,A)/f_SA(S,A) (R + γ v(S') − E[R + γ v(S') | S, A]) "
        "is a.s. Theorem 3's w(S) η(S,A)(R + γ v(S') − q(S,A)) (the conditional "
        "expectations by the law, the data density positive); φ_R = wη(R − r̄) ∈ T₄ and "
        "φ_S = γ wη(v(S') − Pv) ∈ T₃ (bounded weights, conditionally centred residuals, "
        "s' ⟂ r | s,a), so φ ∈ T₃ ⊕ T₄ ⊆ T(M_3); every block element is a QMD score "
        "of a bounded tilt satisfying the model's clause (M3Clause; for M_3b also the (s, a) "
        "law); StatLean candidate_isEIF_of_membership."
    )
    proof_latex = (
        r"Under Kallus and Uehara's clauses and the overlap bounds ($w\le C_w$, "
        r"$\eta\le C_\eta$) the weight $W=w\eta$ is bounded, the rewards are in "
        r"$[0,R_{\max}]$, and $q,v$ are the bounded fixed point (Neumann series). The law's "
        r"factorisation gives $E[R\mid S,A]=\bar r$ and $E[v(S')\mid S,A]=Pv$, so the "
        r"compiled derivative $\frac{d_e}{f_{SA}}(R+\gamma v(S')-E[R+\gamma v(S')\mid "
        r"S,A])$ equals $\varphi=w\eta(R+\gamma v(S')-q)$ almost surely ($d_e/f_{SA}=w\eta$, "
        r"the occupancy's Radon--Nikodym derivative; the Bellman equation). "
        r"$\varphi_R=W(R-\bar r)\in T_4$, $\varphi_S=\gamma W(v(S')-Pv)\in T_3$, and "
        r"$T_3\perp T_4$ uses $s'\perp r\mid(s,a)$; hence $\varphi$ is in the tangent space "
        r"and represents the derivative there. Each block's bounded elements are scores "
        r"of tilts $(1+cu)P$ that satisfy the model's clause, QMD paths, dense in the block "
        r"(the tilted laws are checked against the clause, not against the law's "
        r"regularity and overlap fields)."
    )
    required_statlean_modules = (
        "StatLean.AsymptoticStatistics.Core.EIF",
        "StatLean.AsymptoticStatistics.Core.Pathwise",
        "StatLean.AsymptoticStatistics.Core.QMDPath",
        "StatLean.AsymptoticStatistics.Core.TangentAbstract",
    )

    #: The prelude this route inlines.
    PRELUDE = "DiscountedOPE.lean"

    def _sources_available(self) -> bool:
        from .statlean_ext import closure, imports_of, is_ext_module

        if not proof_sources_available(self.PRELUDE):
            return False
        try:
            closure([m for m in imports_of(proof_source(self.PRELUDE)) if is_ext_module(m)])
        except ValueError:
            return False
        return True

    @staticmethod
    def _gamma_zero(spec: ProblemSpec) -> bool:
        p = spec.estimand.params
        return (not p["gamma_symbolic"]) and p["gamma"] == 0

    def applies(self, spec: ProblemSpec, candidate: IRNode) -> bool:
        from . import discounted_value_codegen as dvc

        if spec.estimand.kind != "discounted_policy_value":
            return False
        if self._gamma_zero(spec):
            return False
        if dvc.name_clash(spec) is not None or dvc.check_atoms(spec, candidate) is not None:
            return False
        return self._sources_available()

    def why_not(self, spec: ProblemSpec, candidate: IRNode) -> str:
        from . import discounted_value_codegen as dvc

        if spec.estimand.kind != "discounted_policy_value":
            return (f"estimand kind {spec.estimand.kind!r} is not the discounted policy "
                    f"value")
        if self._gamma_zero(spec):
            return ("γ = 0 is the known-initial-law bandit (no fixed point): its candidate "
                    "(ν0/f_S) η (R − E[R | S, A]) is derived and checked numerically, but "
                    "this route renders the fixed-point objects w, q, v and is not stated "
                    "at γ = 0 separately")
        clash = dvc.name_clash(spec)
        if clash is not None:
            return clash
        bad = dvc.check_atoms(spec, candidate)
        if bad is not None:
            return (f"the candidate mentions {bad}, which this route has no meaning for "
                    f"(it binds w, eta, q, v, d_e and the (state, action) density)")
        return (f"the hand-written prelude lean/proofs/{self.PRELUDE} or a module of "
                f"lean/statlean_ext it imports is not available in this installation")

    def explain_proof_failure(self, spec: ProblemSpec, candidate: IRNode) -> str:
        return (
            "the candidate is not Theorem 3's w(S) η(S, A)(R + γ v(S') − q(S, A)), or the "
            "compiled derivative is not its weighted Bellman residual almost surely. Usual "
            "causes: γ v(S') dropped, w read at the next state, the occupancy started from "
            "the data's state law (the p. 23 display) or under the behaviour policy, the "
            "action ratio inverted, an unnormalised occupancy, the reward regression in "
            "place of the observed reward, or an initial-state term added (Remark 4's "
            "design, a different estimand)")

    def generate(self, spec: ProblemSpec, candidate: IRNode) -> GeneratedArtifact:
        raise ValueError(
            "the discounted policy-value route renders hRepr from the derivation's "
            "compiled derivative; call generate_with_derivative(spec, candidate, "
            "derivative) -- the pipeline does, with its derivative_node")

    def generate_with_derivative(self, spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]) -> GeneratedArtifact:
        from . import discounted_value_codegen as dvc
        from .statlean_ext import imports_of, inline_plan, is_ext_module

        if derivative is None:
            raise ValueError("no compiled derivative was supplied: the route binds hRepr "
                             "to the derivative the derivation produced, never to a "
                             "template")
        bad = dvc.check_atoms(spec, derivative)
        if bad is not None:
            raise ValueError(f"the compiled derivative mentions {bad}, which this route "
                             f"has no meaning for")
        full = proof_source(self.PRELUDE)
        imported = imports_of(full)
        ext = [m for m in imported if is_ext_module(m)]
        plan = inline_plan(ext)
        header_imports: List[str] = []
        for m in ["StatLean.AsymptoticStatistics.Core.EIF"] + imported + list(plan.imports):
            if m not in ext and m not in header_imports:
                header_imports.append(m)
        full_body = inline_prelude(self.PRELUDE, "strip_imports_and_axiom_prints")
        prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                                model=spec.model.describe(), route=self.name,
                                statlean_rev=STATLEAN_REV)
        header = (
            "".join(f"import {m}\n" for m in header_imports) + plan.blocks
            # `ProbabilityTheory.Kernel` is opened explicitly so the independent
            # expected-statement context does not depend on a library's global open.
            + _OPENS + "\nopen ProbabilityTheory\n\n" + full_body
            + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n"
        )
        source = (f"{prov}\n{header}{dvc.body(spec, candidate, derivative)}\n"
                  f"#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")
        n = dvc.names(spec)
        s, a, r, sn, pe, nu0 = n["s"], n["a"], n["r"], n["sn"], n["pe"], n["nu0"]
        g = n["gamma_name"] if n["symbolic"] else str(n["gamma"])
        model = n["model"]
        model_text = (
            "Kallus and Uehara's M_3 (Definition 3; p. 53: M_3 = {p(s)p(a | s)p(r | s, a)"
            "p(s′ | s, a) : p(s)p(a | s) > 0})" if model == "M3" else
            "Kallus and Uehara's M_3b (Definition 3: M_3 with p^(0)_{π_b} and π_b fixed "
            "at their known values)")
        return GeneratedArtifact(
            route=self.name,
            source=source,
            theorem_name="AutoEIF.Generated.autoeif_certificate",
            module_name="AutoEIFCertificate",
            expected_type=dvc.expected_type(spec),
            candidate_binding=(
                dvc.candidate_binding(spec, candidate),
                dvc.deriv_binding(spec),
                dvc.hrepr_binding(spec, derivative),
            ),
            assumptions=(
                f"[probability_law] P is a probability measure on the transition ({s}, "
                f"{a}, {r}, {sn}) (`IsProbabilityMeasure P`), i.i.d. transition sampling "
                f"(Kallus and Uehara p. 5).",
                f"[model] {model_text}: the law of (({s}, {a}), ({r}, {sn})) is "
                f"densM fS ⊗ π_b ⊗ (κR ×ₖ κS) -- given ({s}, {a}), {r} and {sn} are "
                f"independent (\"the distribution of s′ is independent of r given s, a\") "
                f"with Markov kernels κR, κS (`law`, `markov`); the conditional laws have "
                f"densities w.r.t. their base measures and the base measure of {s} is "
                f"absolutely continuous w.r.t. its law (`kR_ac`, `kS_ac`, `base_ac`); "
                f"positivity p(s) > 0 and π_b(a | s) > 0 (`pos`). The tangent space is "
                f"DERIVED from the factorisation: T₁ + T₂ + T₃ + T₄ for M_3, T₃ + T₄ for "
                f"M_3b, every block element a QMD score of a bounded tilt whose laws satisfy "
                f"the model's clause s′ ⟂ r | s, a (and, for M_3b, keep the law of (s, a)) "
                f"(`tangent_connection_M3{'b' if model == 'M3b' else ''}`). Not claimed: that "
                f"these exhaust every QMD submodel (maximality); and, as the prelude states, "
                f"the tilted laws are checked against the clause(s), not against "
                f"DiscountedOPELaw's regularity fields (densities, w ≤ C_w, η ≤ C_η).",
                f"[discount] γ = {g} in [0, 1) (`gamma_mem`; p. 5: \"a given discount "
                f"factor γ ∈ [0, 1)\").",
                f"[bounded_rewards] p. 4: \"reward space R ⊂ [0, R_max]\" -- 0 ≤ {r} ≤ "
                f"R_max almost surely (`reward_bdd`); |{r}| ≤ R_max, the bounded value "
                f"fixed point 0 ≤ q, v ≤ R_max/(1 − γ) and every L² are DERIVED.",
                f"[known_objects] p. 5: \"we assume an evaluation policy π_e and the "
                f"initial distribution p^(0)_{{π_e}}(s_0) we want to evaluate are known\" "
                f"-- π_e = {pe} and ν0 = {nu0} are fixed densities w.r.t. the action and "
                f"state reference measures (`pe_dens`, `nu0_dens`), parameters of the "
                f"statement, not functionals of P.",
                "[bounded_ratios] the overlap bounds (a): w ≤ C_w (Kallus and Uehara 2022, "
                "Theorems 6 (6a) and 10), stated without division as the measure "
                "inequality p^(∞)_{π_e,γ} ≤ C_w · p^(0)_{π_b} (`w_bdd`), and η ≤ C_η "
                "(Kallus and Uehara 2020, Assumption 1), stated as π_e ≤ C_η π_b "
                "(`eta_bdd`). Theorem 6's next-state density bound is NOT assumed (the "
                "proof does not use it). Kallus and Uehara's (2022) theorem is conditional on φ ∈ L² "
                "(\"if the L2-norm is finite\", p. 56); these two bounds are what make it "
                "so.",
                "[derived] the occupancy p^(∞)_{π_e,γ} as a probability measure, its flow "
                "equation and Kallus and Uehara's (2022) limit definition; its absolute continuity w.r.t. "
                "the data's state law and w ≤ C a.e.; d_e/f_{S,A} = w η; ρ = (1 − γ) "
                "E_{ν0}[v] = E[w η R]; Lemma 1's adjoint identity with ν0; E[R | S, A] = r̄ "
                "and E[v(S′) | S, A] = P v; the Markov clause in conditional-expectation "
                "form -- all DERIVED from the fields, never assumed.",
            ),
            scope=_request_declarations.DiscountedPolicyValueRoute_scope(spec, self),
            candidate_sha=candidate_hash(candidate),
        )


def derivative_binding_of(route_name: str) -> str:
    """``Route.derivative_binding`` of the route with this name (``"compiled"`` when no
    route has it)."""
    for r in ALL_ROUTES:
        if r.name == route_name:
            return r.derivative_binding
    return "compiled"


ALL_ROUTES: List[Route] = [
    ConstantFunctionalFullTangent(),
    # kind-specific (estimating_equation), so its position is immaterial.
    ScalarEstimatingEquationThreshold(),
    ScalarEstimatingEquationSmooth(),
    RepresenterSpannedTangent(),   # restricted tangent: checked before the full one
    # The projected route handles every other declared span: the candidate is
    # Π_T(h − E[h]) rather than a generator itself. Ordered after the
    # self-generator route, whose proof is shorter where it applies.
    ProjectedSpannedTangent(),
    RepresenterFullTangent(),
    ExpressionRepresenterFullTangent(),
    # The library adapter comes BEFORE the nuisance-carrying representer route
    # and applies first: StatLean's `marMeanBounded_pathwise` builds the
    # derivative from the (clipped) MAR functional rather than from a
    # representer AutoEIF supplied; its scope note records what remains
    # unproved. The route below is the fallback for the arms and contrasts the
    # library theorem does not cover.
    MARMeanLibraryAdapter(),
    # The ATE, certified as a COMPOSITION of two separately proved arms rather
    # than as one monolithic `ring`. Ordered before the nuisance representer
    # route, which would otherwise absorb it.
    ContrastOfArms(),
    NuisanceRepresenterFullTangent(),
    # Keyed on its own estimand kind; ordering carries no precedence.
    FixedReferenceSelectedMean(),
    # keyed on its own estimand kind AND the declared hypothesis.
    OptimalRuleValueStrict(),
    # keyed on its own estimand kind.
    IncrementalPropensityMean(),
    # keyed on its own estimand kind.
    ModifiedTreatmentPolicyMeanRoute(),
    # keyed on its own estimand kind.
    IncrementalPropensityLongitudinalRoute(),
    # keyed on its own estimand kind.
    ModifiedTreatmentPolicyLongitudinalRoute(),
    StochasticMediationTiltRoute(),
    # keyed on its own estimand kind.
    TransportedMediationRoute(),
    # keyed on its own estimand kind.
    ShiftedPolicyMeanRoute(),
    # keyed on its own estimand kind.
    StochasticDoseResponseRoute(),
    # keyed on its own estimand kind.
    CoxScoreRootRoute(),
    # keyed on its own estimand kind and van der Vaart's Cox model.
    CoxScoreOperatorRoute(),
    # keyed on its own estimand kind.
    PolicyValueRoute(),
    # keyed on its own estimand kind; renders the compiled derivative.
    DiscountedPolicyValueRoute(),
]


def select_route(spec: ProblemSpec, candidate: IRNode) -> Optional[Route]:
    """First route whose mathematical preconditions hold, else ``None``."""
    from .route_planner import plan_routes

    return plan_routes(spec, candidate).selected


#: Families with no proof route at all, and the precise reason. Stated once,
#: at the family level, so a report leads with the real blocker instead of a
#: list of routes each declining for its own local reason.
KIND_LEVEL_REASONS: Dict[str, str] = {
    "estimating_equation": (
        "only two subclasses have encoded routes, each certified relative to "
        "the compiled derivative −L/A: the CDF threshold U = c1·1{Y ≤ θ} + c0 "
        "(the quantile) and scores polynomial in θ with fixed thresholds; this "
        "score is outside both. A certificate needs the root equation, "
        "the parameter derivative ∂_θ E_P[U] bound to the law and non-zero (Lean "
        "totalises x/0, so omitting it would establish nothing) and, for a "
        "threshold that moves with θ, the density there; no template "
        "discharges those for this score, so the candidate is stress-tested "
        "numerically and not certified"
    ),
}


#: The lead reason for a factorised model that declares conditional independence,
#: reported when NO route certified it. Stated at the model level, before the
#: per-route refusals, so a report leads with the real blocker. The
#: conditional DAG-block route (`dag_block_projection`, lean/proofs/DAGTangent.lean)
#: certifies the blockwise projection relative to the DECLARED DAG tangent when the
#: candidate and the retained derivative are in its vocabulary; its own refusal
#: follows this lead in `unsupported_reason`.
DECLARED_DAG_UNSUPPORTED = (
    "declared conditional-independence (DAG) tangent T = ⊕ B(v | pa(v)) "
    "[{independences}]: no encoded Lean route certified membership or representation "
    "on this DAG block decomposition. The conditional DAG-block projection route "
    "(dag_block_projection) did not apply (its reason follows); the retained-chain "
    "projection route covers only factorisations whose every factor conditions on all "
    "preceding coordinates. The candidate is checked numerically against the DECLARED "
    "DAG tangent (TANGENT_UNVERIFIED) and is not certified"
)


def declared_dag_reason(spec: ProblemSpec) -> str:
    """:data:`DECLARED_DAG_UNSUPPORTED` for a factorised model whose compiled
    tangent declares conditional independence, else ``""``."""
    if spec.model.kind != "factorized":
        return ""
    try:
        tangent = spec.model.tangent
    except Exception:  # noqa: BLE001 -- a model that does not compile has its own refusal
        return ""
    if not getattr(tangent, "declares_independence", False):
        return ""
    text = getattr(tangent, "_independence_text", str)
    return DECLARED_DAG_UNSUPPORTED.format(
        independences="; ".join(text(r) for r in tangent.independences))


def unsupported_reason(spec: ProblemSpec, candidate: IRNode) -> str:
    """Why no route applied — reported verbatim to the user."""
    reasons = [f"{r.name}: {r.why_not(spec, candidate)}" for r in ALL_ROUTES]
    if spec.model.kind == "factorized":
        from .retained_projection_codegen import RetainedChainProjection

        retained = RetainedChainProjection()
        reasons.insert(0, f"{retained.name}: {retained.why_not(spec, candidate)}")
    dag = declared_dag_reason(spec)
    if dag:
        from .dag_projection_codegen import DAGBlockProjection

        dag_route = DAGBlockProjection()
        reasons.insert(0, f"{dag_route.name}: {dag_route.why_not(spec, candidate)}")
        reasons.insert(0, dag)
    lead = KIND_LEVEL_REASONS.get(spec.estimand.kind)
    if lead:
        reasons.insert(0, f"{spec.estimand.kind}: {lead}")
    return "; ".join(reasons)
