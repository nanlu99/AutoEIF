"""The projected certificate for a finite declared span.

WHAT THIS ROUTE COVERS. `project_symbolic.py` computes `Π_T φ` in closed form for a
tangent space `T = span{c₁ − E[c₁], …, c_k − E[c_k]}`, and the pipeline returns
that projection as the candidate. This route certifies that projection for any
finite declared span; `RepresenterSpannedTangent` covers only the case where the
estimand's coordinate is the single generator.

WHAT THE GENERATED CERTIFICATE PROVES. With `bᵢ` the centred generators, `h` the
representer built from the estimand, and `cᵢ` the Cramer coefficients:

    Σᵢ cᵢ E[bᵢbⱼ] = E[h·bⱼ]   for every j      (the normal equations)
    φ = Σᵢ cᵢ bᵢ ∈ span{b₁,…,b_k}              (membership)
    ⟹ φ is the EIF of dψ = ⟪h, ·⟫ on T          (AutoEIF.Projection)

plus the residual orthogonality and the variance bound, both instantiated from
the same normal equations.

NON-DEGENERACY. The normal equations are a real goal: the coefficients are ratios
of determinants, and closing the goal needs `det G ≠ 0`, an explicit hypothesis of
the theorem. Lean totalises real division (`x / 0 = 0`), so with a singular Gram
the normal equations are in general false, not vacuously true.

The remaining hazard is an *unsatisfiable* `det G ≠ 0`, which would make the
theorem vacuously true. `project_symbolic` therefore refuses syntactically
dependent generators outright, and the hypothesis is surfaced in the report's
assumption list rather than buried in the Lean source.

WHAT IT DOES NOT PROVE. The Ψ-derivative block (`functional_codegen`) covers
bounded affine paths only, so the scope stops at `PROVED_NAMED_PATH_CLASS`.
And `T` is the span the MODEL DECLARED; nothing here derives it from a structural
factorisation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from ..ir import Expectation, IRNode
from ..project_symbolic import SymbolicProjection
from ..spec import ProblemSpec
from . import request_declarations as _request_declarations
from .config import STATLEAN_REV
from .functional_codegen import (
    functional_block_for,
    psideriv_prelude,
)
from .lean_codegen import lean_expr, lean_lambda, provenance_block
from .lean_names import lean_derived, lean_name, lean_names
from .scope import ProofScope

__all__ = [
    "projection_prelude",
    "SpanCertificate",
    "span_certificate",
    "span_expected_type",
]


# ---------------------------------------------------------------------------
# The Projection library, inlined
# ---------------------------------------------------------------------------
#: Generated certificates are compiled standalone with `lean` and a LEAN_PATH
#: pointing at StatLean/Mathlib oleans only. `AutoEIF.Projection` is not on that
#: path, so its lemmas must travel INSIDE the certificate — the same reason
#: `functional_codegen.psideriv_prelude` inlines the affine-path lemmas, and the
#: same benefit: a reader re-checking the artifact needs `lean` and the pinned
#: StatLean, not a repository checkout.
def projection_prelude() -> str:
    """The span-projection lemmas, lifted verbatim from `lean/proofs/Projection.lean`.

    Read from the file at generation time so there is exactly one source of
    truth: the copy inside a certificate cannot drift from the file that is
    compiled as a hand proof. Pasted through the shared pinning mechanism
    (`prelude_pin`, transform ``projection``): the runner re-derives the block
    from the repository file and refuses a certificate whose copy differs.
    """
    from .prelude_pin import inline_prelude

    return inline_prelude("Projection.lean", "projection")


# ---------------------------------------------------------------------------
# Determinants, at the level of Lean text
# ---------------------------------------------------------------------------
# WHY THE GRAM SYSTEM IS NAMED RATHER THAN WRITTEN OUT. With the
# entries left as integrals, the normal equations do not close: `field_simp`
# normalises under the integral binder and need not normalise identically on both
# sides of the goal — the same integrand can come out as `… - Y ω' * ∫Z + …` on the
# left and `… - (∫Z) * Y ω' + …` on the right, after which `ring` sees two atoms
# for one quantity. Naming each entry makes the integrals opaque, and the linear
# solve becomes ordinary field algebra over scalars, which is all it ever needed.


# ---------------------------------------------------------------------------
# The certificate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpanCertificate:
    """Everything a route needs to hand back a projected certificate."""

    source: str
    theorem_name: str
    expected_type: str
    assumptions: Tuple[str, ...]
    scope: ProofScope


_IMPORTS = """import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
"""

_OPENS = """
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped InnerProductSpace ENNReal
"""

_HEADER = _IMPORTS + _OPENS


def _header(extra_imports: Sequence[str] = ()) -> str:
    """The file header, with the functional block's own imports spliced in.

    Split rather than concatenated at the end because `import` must precede
    every other command in a Lean file: a module appended after the `open`s is
    a syntax error, not a late import. The families that need this are the
    ratios (`HasDerivAt.div`) and the iterated mean (`condExp`).
    """
    extra = "".join(f"import {m}\n" for m in extra_imports)
    return _IMPORTS + extra + _OPENS


def _binders(coords: Sequence[str], gcoords: Sequence[str]):
    """The Lean binder text shared by every declaration in the certificate."""
    coord = lean_names(coords) if coords else "Y"
    gsig = " ".join(f"({lean_derived('h', lean_name(c))} : MemLp {lean_name(c)} 2 P)"
                    for c in gcoords)
    gargs = " ".join(lean_derived("h", lean_name(c)) for c in gcoords)
    return coord, gsig, gargs


def _gram_name(i: int, j: int) -> str:
    """The Lean name of Gram entry `(i,j)`.

    Only `i ≤ j` gets a definition: `project_symbolic` builds `G_ij` and `G_ji`
    as the SAME node, so two names would be two simp rules matching one term.
    """
    return f"gram{min(i, j)}{max(i, j)}"


def _coef_named_text(projection: SymbolicProjection, i: int, app: str) -> str:
    """Cramer coefficient `cᵢ`, with every integral replaced by its Gram name.

    Done by EXACT TEXTUAL substitution on the IR rendering rather than by
    re-deriving the determinant, for two reasons.

    First, it keeps the shape identical to the candidate's own coefficient, so
    unfolding the names again lands back on the same term and the step that ties
    the returned candidate to this system closes without `ring` ever looking
    inside an integral.

    Second, it avoids `simp`'s matching. Folding `∫ bᵢ·bⱼ` back into a name with
    a reverse simp rule does not work: `rhs0_def` is quantified over the
    coordinates, so its left-hand side also matches the Gram entry with both
    coordinates instantiated to the same one. That produces
    `rhs0 P Y Z * gram00 P Y Z * (rhs0 P Z Z)⁻¹ = rhs0 P Y Z` — a goal with the
    Gram entry wearing the right-hand side's name. Exact substitution has no
    metavariables and cannot make that mistake.
    """
    return _named(lean_expr(projection.coeffs[i]), projection, app)


def _named(text: str, projection: SymbolicProjection, app: str) -> str:
    """Replace every Gram / right-hand-side integral in `text` by its Lean name."""
    k = len(projection.coords)
    subs = [(lean_expr(projection.gram[a][b]), f"({_gram_name(a, b)} {app})")
            for a in range(k) for b in range(a, k)]
    subs += [(lean_expr(projection.rhs[j]), f"(rhs{j} {app})") for j in range(k)]
    # Longest first, so no replacement can be swallowed by a longer one.
    for src, dst in sorted(subs, key=lambda q: -len(q[0])):
        text = text.replace(src, dst)
    if "\u222b" in text:
        raise AssertionError(
            "a Gram-system expression still contains an integral after naming; "
            "the normal equations would then be solved over non-opaque atoms"
        )
    return text


def _expectation_body(node: IRNode, what: str) -> IRNode:
    """The integrand of an ``E[·]`` node.

    `SymbolicProjection` declares its Gram entries and right-hand sides as
    plain `IRNode` but builds every one of them as ``E[bᵢbⱼ]`` / ``E[bᵢ·φ]``.
    The generated `inner{i}{j}` lemma rewrites the POINTWISE product, so it
    needs that integrand. Anything else would be silently rendered as if it
    were one, producing a lemma whose two sides are about different objects.
    """
    if not isinstance(node, Expectation):
        raise TypeError(
            f"{what} must be an expectation node E[...] for the inner-product "
            f"lemma to be written against its integrand, got "
            f"{type(node).__name__}"
        )
    return node.body


def _det_named_text(projection: SymbolicProjection, app: str) -> str:
    """`det G` in the SHAPE the coefficients divide by, over the Gram names.

    Not a freshly expanded determinant. `field_simp` matches a `x ≠ 0` hypothesis against
    the denominator SYNTACTICALLY, not up to `ring`, and the two shapes differ:
    for example `hdet : g00*g11 - g01*g01 ≠ 0` does not match the denominator
    `(-g01^2 + g11*g00)⁻¹` of the goal `… * (-g01^2 + g11*g00)⁻¹ = r0`, because the
    denominator the coefficients carry is the IR determinant, ordered differently.
    Rendering the hypothesis from the same IR node removes the mismatch.
    """
    det = projection.det
    if det is None:
        # `span_certificate` is only reached for a successful projection, where
        # the determinant was computed alongside the coefficients. Raise rather
        # than render `None`: a certificate with a missing denominator would be
        # a proof about a different linear system.
        raise ValueError(
            "the projection carries no determinant, so the Gram system it was "
            "solved with cannot be rendered; refusing to emit a certificate"
        )
    return _named(lean_expr(det), projection, app)


def span_expected_type(spec: ProblemSpec, projection: SymbolicProjection,
                       coords: Sequence[str]) -> str:
    """The headline theorem's full ∀-type, rendered FROM THE SPECIFICATION.

    Not built from the proof template's f-string. The runner
    appends

        theorem …_binds_declared_statement : <this> := @autoeif_certificate

    and `@` makes every binder explicit, so this must be the complete ∀-type. If
    it were spliced from the same string that renders the theorem, the witness
    would be true by construction and would establish nothing beyond name
    resolution. Re-deriving it here means the binder order, the tangent space,
    the derivative and the candidate all have to agree with what the template
    actually emitted, or the certificate is rejected.

    What comes from the SPEC: that the model is a declared score span (hence `T`
    and the membership obligation), which coordinates exist, which of them
    generate, and that the estimand's derivative is represented by `hRepr`. What
    comes from the PROJECTION: the Gram determinant whose non-vanishing the
    theorem assumes.
    """
    gcoords = projection.coords
    coord, gsig, gargs = _binders(coords, gcoords)
    app = f"P {coord}"
    det = _det_named_text(projection, app)
    binders = (
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) "
        f"[IsProbabilityMeasure P] ({coord} : Ω → ℝ) "
        f"(hh : MemLp (hRepr P {coord}) 2 P) {gsig} "
        f"(hdet : ({det}) ≠ 0),"
    )
    return (
        f"{binders}\n"
        f"  Pathwise.IsEfficientInfluenceFunction P (T {app} {gargs})\n"
        f"    (deriv {app} hh {gargs})\n"
        f"    (candidate {app} {gargs}).toL2ZeroMean"
    )


def span_bindings(candidate: IRNode, projection: SymbolicProjection,
                  repr_ir: IRNode, coords: Sequence[str], *,
                  gram_scale: str = "") -> tuple:
    """Outside-artifact equations for the projected certificate.

    (candidate, derivative, deriv, T, generators…, Gram entries…), every right
    side rendered from the estimand, the declared generators and the symbolic
    projection -- never from the candidate. The Gram entries are pinned
    because the theorem's `hdet` hypothesis is stated through their NAMES: a
    certificate that redefined one could make `hdet` false and the headline
    vacuous. ``gram_scale`` scales entry (0, 0) to build a binding that must be
    refused; leave it empty.
    """
    gcoords = list(projection.coords)
    k = len(gcoords)
    coord, gsig, gargs = _binders(coords, gcoords)
    app = f"P {coord}"
    pre = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
           "[IsProbabilityMeasure P]")
    head = f"{pre} ({coord} : Ω → ℝ) {gsig},\n"
    span_set = ", ".join(f"(gen{i} {app} {gargs}).toL2ZeroMean" for i in range(k))
    eqs = [
        head + f"  (candidate {app} {gargs}).raw = {lean_lambda(candidate)}",
        f"{pre} ({coord} : Ω → ℝ),\n  hRepr P {coord} = {lean_lambda(repr_ir)}",
        (f"{pre} ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig},\n"
         f"  deriv {app} hh {gargs} = (_root_.innerSL ℝ (hh.toLp (hRepr P {coord}))).comp\n"
         f"      ((L2ZeroMean P).subtypeL.comp (T {app} {gargs}).subtypeL)"),
        head + f"  T {app} {gargs} = Submodule.span ℝ ({{{span_set}}} : Set ↥(L2ZeroMean P))",
    ]
    for i in range(k):
        eqs.append(head + f"  (gen{i} {app} {gargs}).raw = {lean_lambda(projection.basis[i])}")
    for i in range(k):
        for j in range(i, k):
            rhs = lean_expr(projection.gram[i][j])
            if gram_scale and (i, j) == (0, 0):
                rhs = f"({gram_scale} : ℝ) * {rhs}"
            eqs.append(f"{pre} ({coord} : Ω → ℝ),\n  gram{i}{j} P {coord} = {rhs}")
    return tuple(eqs)


def span_certificate(spec: ProblemSpec, candidate: IRNode,
                     projection: SymbolicProjection, repr_ir: IRNode,
                     coords: Sequence[str],
                     route_name: str) -> SpanCertificate:
    """Generate the Lean certificate for a projected candidate on a finite span."""
    gcoords = list(projection.coords)
    k = len(gcoords)
    coord, gsig, gargs = _binders(coords, gcoords)
    app = f"P {coord}"
    genapp = [f"(gen{i} {app} {gargs})" for i in range(k)]

    h_term = lean_lambda(repr_ir)
    raw_term = lean_lambda(candidate)

    # --- the generators -------------------------------------------------
    gen_defs = []
    for i, c in enumerate(gcoords):
        lc = lean_name(c)
        hlc = lean_derived("h", lc)
        b_term = lean_lambda(projection.basis[i])
        gen_defs.append(f'''
/-- Centred generator {i}: the declared score direction `{c} − E[{c}]`, rendered
from the canonical IR rather than retyped. -/
noncomputable def gen{i} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} : CandidateIF P where
  raw := {b_term}
  memLp2 := by
    have hform : ({b_term}) = fun ω => {lc} ω - ∫ ω', {lc} ω' ∂P := by
      funext ω; ring
    rw [hform]
    exact {hlc}.sub (memLp_const _)
  mean_zero := by
    have hform : ({b_term}) = fun ω => {lc} ω - ∫ ω', {lc} ω' ∂P := by
      funext ω; ring
    have hint : Integrable {lc} P := {hlc}.integrable (by norm_num)
    rw [hform, integral_sub hint (integrable_const _)]
    simp
''')

    # --- the Gram system, as NAMED scalars -------------------------------
    # Each entry is given a name so the linear solve is ordinary field algebra
    # over opaque constants. Written directly over the integrals it is not:
    # `field_simp` normalises under the integral binder and need not
    # normalise identically on both sides of the goal (see above).
    gram_defs = []
    for i in range(k):
        for j in range(i, k):
            gram_defs.append(f'''
/-- Gram entry `G_{i}{j} = E[b_{i}·b_{j}]`. Symmetric by construction: entry
`({j},{i})` is this same definition, so the solve never sees two atoms for one
quantity. -/
noncomputable def gram{i}{j} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : ℝ :=
  {lean_expr(projection.gram[i][j])}

/-- The defining equation, as a THEOREM. A bare `def` cannot be folded (`simp`
refuses `← gram{i}{j}`: "a declaration name to be unfolded"), and folding is
exactly what the normal equations need — the integrals must become opaque before
`field_simp` runs. -/
theorem gram{i}{j}_def (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) :
    gram{i}{j} {app} = {lean_expr(projection.gram[i][j])} := rfl
''')
    for j in range(k):
        gram_defs.append(f'''
/-- Right-hand side `r_{j} = E[(h − E[h])·b_{j}]`, built from the ESTIMAND's
representer. -/
noncomputable def rhs{j} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : ℝ :=
  {lean_expr(projection.rhs[j])}

theorem rhs{j}_def (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) :
    rhs{j} {app} = {lean_expr(projection.rhs[j])} := rfl
''')

    # --- inner products, identified with those scalars -------------------
    inner_thms = []
    for i in range(k):
        for j in range(k):
            gij = lean_expr(_expectation_body(projection.gram[i][j],
                                              f"Gram entry G_{i}{j}"))
            inner_thms.append(f'''
theorem inner{i}{j} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} :
    ⟪{genapp[i]}.toL2ZeroMean, {genapp[j]}.toL2ZeroMean⟫_ℝ
      = {_gram_name(i, j)} {app} := by
  have hf : (fun ω => {genapp[i]}.raw ω * {genapp[j]}.raw ω)
      = (fun ω => {gij}) := by
    funext ω
    simp only [gen{i}, gen{j}]
    try ring
  rw [AutoEIF.Projection.inner_candidate, hf, {_gram_name(i, j)}_def]
''')
    for j in range(k):
        rj = lean_expr(_expectation_body(projection.rhs[j],
                                         f"right-hand side r_{j}"))
        inner_thms.append(f'''
theorem innerR{j} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig} :
    ⟪(hCentred {app} hh).toL2ZeroMean, {genapp[j]}.toL2ZeroMean⟫_ℝ
      = rhs{j} {app} := by
  have hf : (fun ω => (hCentred {app} hh).raw ω * {genapp[j]}.raw ω)
      = (fun ω => {rj}) := by
    funext ω
    simp only [hCentred, hRepr, gen{j}]
    try ring
  rw [AutoEIF.Projection.inner_candidate, hf, rhs{j}_def]
''')

    # --- the coefficients ------------------------------------------------
    # Defined with the IR rendering, so that `candidate_raw_eq` — the step that
    # ties the returned candidate to this system — closes without `ring` ever
    # having to look inside an integral.
    coef_defs = []
    for i in range(k):
        coef_defs.append(f'''
/-- Cramer coefficient `c{i} = det(G with column {i} replaced by r) / det G`.

Written over the NAMED Gram entries, so the normal equations below are ordinary
field algebra over opaque scalars. Unfolding the names recovers exactly the
coefficient the returned candidate carries — see `candidate_raw_eq`. -/
noncomputable def coef{i} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : ℝ :=
  {_coef_named_text(projection, i, app)}
''')

    # --- the linear combination -----------------------------------------
    # Right-nested `addC (smulC c₀ b₀) (addC (smulC c₁ b₁) (smulC c₂ b₂))`, so
    # the membership and inner-product expansions below have one fixed shape to
    # peel apart regardless of dimension.
    parts = [f"AutoEIF.Projection.smulC (coef{i} {app}) {genapp[i]}" for i in range(k)]
    combo_term = parts[-1]
    for p in reversed(parts[:-1]):
        combo_term = f"AutoEIF.Projection.addC\n    ({p})\n    ({combo_term})"

    # `candidate_raw_eq` has to go the other way: unfold the coefficient to its
    # Gram names, then unfold those to the integrals, landing back on exactly
    # the term the candidate carries.
    simp_unfold = ", ".join(
        [f"coef{i}" for i in range(k)]
        + [f"{_gram_name(i, j)}_def" for i in range(k) for j in range(i, k)]
        + [f"rhs{j}_def" for j in range(k)]
        + [f"gen{i}" for i in range(k)])

    # --- membership, normal equations, certificate -----------------------
    mem_leaf = "(Submodule.smul_mem _ _ (Submodule.subset_span (by simp)))"
    mem_term = mem_leaf
    for _ in range(k - 1):
        mem_term = f"(Submodule.add_mem _ {mem_leaf} {mem_term})"

    span_set = ", ".join(f"{g}.toL2ZeroMean" for g in genapp)

    flatten = ""
    if k > 1:
        flatten = ("\n  rw [" + ", ".join(
            ["AutoEIF.Projection.inner_addC_left"] * (k - 1)) + "]")
    smuls = "\n  rw [" + ", ".join(
        ["AutoEIF.Projection.inner_smulC_left"] * k) + "]"

    ne_thms = []
    det_text = _det_named_text(projection, app)
    for j in range(k):
        rewrites = ", ".join([f"inner{i}{j}" for i in range(k)] + [f"innerR{j}"])
        ne_thms.append(f'''
/-- **Normal equation {j}.** `Σᵢ cᵢ⟪bᵢ,b{j}⟫ = ⟪h − E[h], b{j}⟫`.

This is where the Gram determinant has to be non-zero. Cramer's rule produces
the coefficients as ratios; clearing those ratios is the only step that uses
`hdet`, and without it the goal is in general false (Lean's `x / 0 = 0` sets every
coefficient to zero), not vacuously true.

The clearing is done explicitly rather than by `field_simp`. `field_simp`
matches a `≠ 0` hypothesis against the denominator syntactically, and after its
own normalisation the two need not agree: for example, `hdet` in the form
`g01*g01*(-1) + g11*g00 ≠ 0` does not discharge a denominator normalised to
`-g01^2 + g11*g00`. Stating `D·D⁻¹ = 1` and letting `linear_combination` do the
ring reasoning has nothing to match — the identity
`Σᵢ det(Gᵢ)·G_ij = r_j·det(G)` is a polynomial identity in the Gram entries, and
`ring` knows it. -/
theorem normal_eq{j} (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (hdet : ({det_text}) ≠ 0) :
    ⟪(candidate {app} {gargs}).toL2ZeroMean, {genapp[j]}.toL2ZeroMean⟫_ℝ
      = ⟪(hCentred {app} hh).toL2ZeroMean, {genapp[j]}.toL2ZeroMean⟫_ℝ := by
  rw [candidate_eq_combo]
  simp only [combo]{flatten}{smuls}
  rw [{rewrites}]
  simp only [{", ".join(f"coef{i}" for i in range(k))}]
  have hDD : ({det_text}) * ({det_text})⁻¹ = 1 := mul_inv_cancel₀ hdet
  linear_combination (rhs{j} {app}) * hDD
''')

    cases = ""
    if k == 1:
        cases = ("    simp only [Set.mem_singleton_iff] at hb\n"
                 "    subst hb\n"
                 f"    exact normal_eq0 {app} hh {gargs} hdet\n")
    else:
        cases = ("    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hb\n"
                 "    rcases hb with " + " | ".join(["rfl"] * k) + "\n")
        for j in range(k):
            cases += f"    · exact normal_eq{j} {app} hh {gargs} hdet\n"

    blk = functional_block_for(spec, coord)
    functional_block = blk.source if blk is not None else ""
    prelude = psideriv_prelude(blk.extra_imports) if blk is not None else ""
    scope = _request_declarations.projected_span_scope(spec, coords)

    prov = provenance_block(
        candidate,
        estimand=spec.estimand.describe(),
        model=spec.model.describe(),
        route=route_name,
        statlean_rev=STATLEAN_REV,
    )

    header = _header(blk.extra_imports if blk is not None else ())
    if prelude:
        header = header + "\n" + prelude
    header = header + "\n" + projection_prelude()

    source = f'''{prov}
{header}
namespace AutoEIF.Generated

variable {{Ω : Type*}} [MeasurableSpace Ω]

/-- The Riesz representer `h` of the estimand's derivative, rendered from the
canonical IR. Built from the ESTIMAND, never from the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) : Ω → ℝ :=
  {h_term}

{functional_block}
/-- The centred representer `h − E[h]`, as a candidate. This is the influence
function the derivation returns BEFORE projection; on a restricted model it
represents the derivative but is generally not the efficient one. -/
noncomputable def hCentred (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) : CandidateIF P where
  raw := fun ω => hRepr P {coord} ω - ∫ ω', hRepr P {coord} ω' ∂P
  memLp2 := hh.sub (memLp_const _)
  mean_zero := by
    have hint : Integrable (hRepr P {coord}) P := hh.integrable (by norm_num)
    rw [integral_sub hint (integrable_const _)]
    simp
{"".join(gen_defs)}
/-- The RESTRICTED tangent space the model declares: the closed span of the
centred generators. A proper subspace of L²₀(P), so the candidate must also LIE
in it — the obligation `⊤` never faces. -/
noncomputable def T (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} : Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ ({{{span_set}}} : Set ↥(L2ZeroMean P))
{"".join(gram_defs)}{"".join(inner_thms)}{"".join(coef_defs)}
/-- `Π_T φ = Σᵢ cᵢ bᵢ`, assembled from the generators. Being a linear
combination of them is what makes membership in `T` provable. -/
noncomputable def combo (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} : CandidateIF P :=
  {combo_term}

/-- The candidate AutoEIF returned, rendered verbatim from the canonical IR, IS
that linear combination. Proved by `ring` against the rendered coefficients — a
candidate that is not the projection fails here rather than being certified. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} :
    ({raw_term}) = (combo {app} {gargs}).raw := by
  funext ω
  simp only [combo, AutoEIF.Projection.smulC_raw, AutoEIF.Projection.addC_raw,
    {simp_unfold}]
  try ring

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} : CandidateIF P where
  raw := {raw_term}
  memLp2 := by
    rw [candidate_raw_eq {app} {gargs}]
    exact (combo {app} {gargs}).memLp2
  mean_zero := by
    rw [candidate_raw_eq {app} {gargs}]
    exact (combo {app} {gargs}).mean_zero

theorem candidate_eq_combo (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} :
    (candidate {app} {gargs}).toL2ZeroMean = (combo {app} {gargs}).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq
    (Filter.Eventually.of_forall
      (fun ω => congrFun (candidate_raw_eq {app} {gargs}) ω))

/-- Membership `φ ∈ T`, the obligation a proper subspace carries. -/
theorem candidate_mem (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) {gsig} :
    (candidate {app} {gargs}).toL2ZeroMean ∈ T {app} {gargs} := by
  rw [candidate_eq_combo]
  simp only [T, combo, AutoEIF.Projection.addC_toL2,
    AutoEIF.Projection.smulC_toL2]
  exact {mem_term}
{"".join(ne_thms)}
/-- The normal equations, packaged for the reusable projection theorem. -/
theorem normal_equations (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (hdet : ({det_text}) ≠ 0) :
    ∀ b ∈ ({{{span_set}}} : Set ↥(L2ZeroMean P)),
      ⟪(candidate {app} {gargs}).toL2ZeroMean, b⟫_ℝ
        = ⟪(hCentred {app} hh).toL2ZeroMean, b⟫_ℝ := by
    intro b hb
{cases}
/-- dψ(g) = ⟪h, g⟫, built from the ESTIMAND and restricted to T. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig} :
    ↥(T {app} {gargs}) →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {coord}))).comp
    ((L2ZeroMean P).subtypeL.comp (T {app} {gargs}).subtypeL)

theorem deriv_apply (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (g : ↥(T {app} {gargs})) :
    deriv {app} hh {gargs} g
      = ⟪hh.toLp (hRepr P {coord}), ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

/-- **AutoEIF certificate (projected, finite declared span).** The candidate is
the efficient influence function of the derivative represented by `hRepr`, on the
declared restricted tangent space `T`.

Both obligations are discharged: the pathwise-derivative identity on `T`, and
membership `φ ∈ T`. The second is what makes this the EFFICIENT influence
function rather than merely an influence function. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (hdet : ({det_text}) ≠ 0) :
    Pathwise.IsEfficientInfluenceFunction P (T {app} {gargs})
      (deriv {app} hh {gargs})
      (candidate {app} {gargs}).toL2ZeroMean :=
  AutoEIF.Projection.isEIF_of_normal_equations hh
    (deriv_apply {app} hh {gargs})
    (fun _ => rfl)
    (normal_equations {app} hh {gargs} hdet)
    (candidate_mem {app} {gargs})

/-- The residual `(h − E[h]) − Π_T(h − E[h])` is orthogonal to T: the defining
property of a projection, about this exact candidate. -/
theorem residual_orthogonal (P : Measure Ω) [IsProbabilityMeasure P]
    ({coord} : Ω → ℝ) (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (hdet : ({det_text}) ≠ 0) :
    ∀ s ∈ T {app} {gargs},
      ⟪(hCentred {app} hh).toL2ZeroMean
        - (candidate {app} {gargs}).toL2ZeroMean, s⟫_ℝ = 0 :=
  AutoEIF.Projection.residual_orthogonal
    (normal_equations {app} hh {gargs} hdet)

/-- **Projection does not increase variance.** In L²₀(P) the squared norm is the
variance, so the projected candidate is no more variable than the influence
function it replaced. -/
theorem projection_does_not_increase_variance (P : Measure Ω)
    [IsProbabilityMeasure P] ({coord} : Ω → ℝ)
    (hh : MemLp (hRepr P {coord}) 2 P) {gsig}
    (hdet : ({det_text}) ≠ 0) :
    ‖(candidate {app} {gargs}).toL2ZeroMean‖
      ≤ ‖(hCentred {app} hh).toL2ZeroMean‖ :=
  AutoEIF.Projection.projected_norm_le hh
    (deriv_apply {app} hh {gargs})
    (fun _ => rfl)
    (normal_equations {app} hh {gargs} hdet)
    (candidate_mem {app} {gargs})

#print axioms autoeif_certificate
#print axioms residual_orthogonal
#print axioms projection_does_not_increase_variance

end AutoEIF.Generated
'''

    assumptions = (
        "P is a probability measure on the observation space.",
        f"The model is the submodel whose tangent space is the closed span of "
        f"the centred coordinates "
        f"{', '.join(f'{c} − E[{c}]' for c in gcoords)}: a PROPER subspace of "
        f"L²₀(P).",
    ) + tuple(
        f"{c} is square-integrable under P (MemLp {c} 2 P)." for c in gcoords
    ) + (
        "The representer h of the estimand's derivative is square-integrable "
        "under P; this is what makes g ↦ ∫ h·g dP bounded on the tangent space.",
        "NON-DEGENERACY: the Gram determinant det E[bᵢbⱼ] is non-zero — the "
        "declared generators are linearly independent in L²(P). This is a "
        "hypothesis of the theorem, bound as `hdet`. The projection formula "
        "divides by it, and Lean's real division is totalised, so without this "
        "hypothesis the normal equations could not be proved at all.",
        "Membership φ ∈ T is PROVED in the certificate, not assumed.",
    )
    if blk is not None:
        assumptions = assumptions + (
            "The Ψ-derivative is proved along BOUNDED AFFINE paths only "
            "(dP_t/dP = 1 + t·s with |s| ≤ M). That is one path class, not "
            "every model-valid QMD path.",
        )

    return SpanCertificate(
        source=source,
        theorem_name="AutoEIF.Generated.autoeif_certificate",
        expected_type=span_expected_type(spec, projection, coords),
        assumptions=assumptions,
        scope=scope,
    )
