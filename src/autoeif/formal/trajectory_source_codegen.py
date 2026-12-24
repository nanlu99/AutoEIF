"""Lean text for the ORIGINAL finite-horizon trajectory source at a measure.

The trajectory policy-value route's headline already binds three objects
(:mod:`autoeif.formal.policy_value_codegen`): the candidate's raw IR, the
compiled derivative as an inner product against the compiled representer, and
the compiled representer itself. The FOURTH binding -- the one this module
renders -- is the SOURCE binding

    psiFun Q ν μA <coordinates> <policy> = <the original source at Q>

together with the headline conjunct

    HasDerivAt (fun t => <the original source at affinePath P s t>)
      (deriv … g) 0

which is what makes the derivative claim a claim about the ORIGINAL functional
rather than about a definition read back from a candidate or a gradient.

What the original source IS, read from typed source data
-------------------------------------------------------
The typed estimand is the importance-weighted trajectory value

    ρ(Q) = E_Q[ reward · ∏_t π^e(A_t, S_t) / π^b_t(A_t | H_t) ],

with every behaviour policy a functional of the ARGUMENT law: the typed
builder writes π^b_t as the ratio of two marginals of the one joint density,
``f(history ⊕ S_t ⊕ A_t) / f(history ⊕ S_t)``
(:func:`autoeif.mdp._estimand._build_marginal_ratio_for_stage`),
where the history is the whole trajectory prefix. So the per-stage weight is

    π^e(A_t, S_t) · f_before(t) / f_after(t)

with ``f_before(t)`` the density of the law of the prefix (S_0, A_0, …, S_t)
and ``f_after(t)`` the density of the law of (S_0, A_0, …, S_t, A_t), each with
respect to that prefix's reference measure. Those are exactly the history
prefix densities the specification reserves names for
(:mod:`autoeif.spec`, the ``f_<c_1>_…_<c_k>`` heads), and that weight is the
``W = pi_e * f_before / f_after`` identification
``lean/proofs/FinitePolicySourcePath.lean`` asks a caller for; the stage's two
sigma-algebras are the comaps of those two prefix coordinates.

Each density is rendered as a Radon--Nikodym derivative of the ARGUMENT law's
pushforward along the prefix coordinate, read at the coordinate's value --
``((Q.map X).rnDeriv ref (X ω)).toReal``, which is the shape
``AutoEIF.TrajectoryCoordinateSource.coordinateDensity`` reconciles with the
library's restricted-law ``marginalDensity``. The rendered text mentions no
baseline law, so the source binding quantifies over an arbitrary ``Q``, as the
source bindings of the other target-derivative certificates do.

One renderer, any horizon
-------------------------
:func:`trajectory_source_at` is parameterised by the stage list that
:func:`source_stages` derives from the estimand, and the horizon appears only
as the length of that list: a stage contributes one weight factor and the fold
over the trajectory prefix produces its two history coordinates. There is no
per-horizon branch. The uniform
rate ``AutoEIF.TrajectorySourceDerivative.horizonRate`` exists for the same
reason, and the two ``hasDerivAt_*_horizonRate`` theorems state it at the two
horizons that have proof terms.

Only two horizons have proof terms
----------------------------------
``lean/proofs/TrajectorySourceDerivative.lean`` proves ``HasDerivAt`` for
``oneStepSource`` and ``twoStepSource`` only. A third moving stage would need a
``threeStepSource`` curve identity and a third differentiation theorem, neither
of which exists; this module's text would render for it, and nothing would
prove it. :data:`HORIZONS_WITH_PROOF_TERMS` records that, and no claim here
extends past it.

What this module does NOT read
------------------------------
Only typed source data enter the rendered source: the estimand's stage triples,
its policy name and the trajectory order they induce. The source renderer reads
no compiler IR, no proposed proof text, no source-gradient definition and no
generated table name, and it does not consult the candidate or the derivative
even when the contract builder is handed them. (Binding 1 renders the supplied
candidate IR, which is what that binding is FOR; the source binding and the
headline conjunct do not.)

Stated assumptions and limitations
----------------------------------
1. ``oneStepSource``/``twoStepSource`` are stated with ``marginalDensity``, the
   density of the argument law RESTRICTED to a history sigma-algebra RELATIVE
   to the same restriction of the baseline. The text rendered here uses the
   argument law's density against the prefix's own REFERENCE measure. The two
   agree only after the chain rule, i.e. only where the BASELINE prefix
   densities are nonzero. Identifying the rendered source with those library
   functionals therefore needs, beyond the coordinate-density bridge and the
   absolute continuity the affine path supplies, a.e. positivity of the
   baseline history densities. The certificate proves this identification
   under the hypothesis ``hposA``, which is stated in the declared type.
2. Beyond the bounded-path block of the other target-derivative certificates,
   the headline adds the source-side hypotheses of :func:`_certificate_extras`,
   among them an integrable envelope for the source integrand at the baseline
   (``Hsrc``/``hsrcEnv``/``hsrcBound``). The envelope is source-derived -- it is
   over the renderer's own integrand, not over a candidate -- and it is the
   hypothesis the two differentiation theorems take as ``hH`` and ``hRW``.
3. The typed source writes a Markov evaluation policy ``π^e(A_t, S_t)`` at
   every stage, which is what the estimand declares. A library or generated
   theorem stated with a history-reading stage policy is more general and must
   be instantiated at this one; that instantiation is not done here.
4. The contract builder's first three bindings are the ONE-STAGE route's, so
   :func:`trajectory_source_contract` declines a longer horizon with a reason
   rather than pairing a horizon-general source binding with one-stage
   candidate, derivative and representer bindings. The renderer itself is not
   restricted that way.
5. The headline's tangent binder is ``gTan``, not the ``g`` of the other
   target-derivative certificates: this route's signature already binds ``g``
   for the nuisance regression, and reusing that name would capture it, so the
   compiled derivative would be applied to the wrong argument. The binder's
   NAME does not change the proposition, but a runner that compares the
   expected text literally must be given this spelling.
6. ``estimand.state_measure`` is deliberately not read: the route's own Lean
   signature quantifies over an arbitrary state reference measure ``ν`` and an
   arbitrary action reference measure ``μA``, so naming Lebesgue or counting
   measure here would narrow the rendered statement rather than sharpen it.

Private helpers of the one-stage route (``_args``, ``_fns``, ``_ln`` and the
others listed in the import below) are imported rather than re-derived. ``_ln`` in particular MUST be shared: it is the
measured reservation that spells a user coordinate, and a second, independent
reservation could spell the same coordinate differently, which would silently
state the source binding about a different function than the other three
bindings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

from ..ir import IRNode, Obs
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, lean_expr, lean_lambda
from .policy_value_codegen import (
    _SIG,
    NS,
    TOP,
    _args,
    _binding_proof,
    _coords,
    _fns,
    _hyp,
    _ln,
    _memlp,
    _prelude_args,
    _sig,
    _target,
    candidate_binding,
    deriv_binding,
    hrepr_binding,
    names,
)
from .scope import NONPARAMETRIC_MODEL_ASSUMPTION

if TYPE_CHECKING:
    from .routes import TargetDerivativeContract

#: The horizons at which ``lean/proofs/TrajectorySourceDerivative.lean`` has a
#: ``HasDerivAt`` proof term (``hasDerivAt_oneStepSource``,
#: ``hasDerivAt_twoStepSource``). The renderer below is horizon-parameterised;
#: this is not, and no text generated here claims otherwise.
HORIZONS_WITH_PROOF_TERMS = (1, 2)

#: The Lean reference measures the route's own signature binds: the state
#: space's and the action space's, both arbitrary.
_STATE_MEASURE = "ν"
_ACTION_MEASURE = "μA"


@dataclass(frozen=True)
class SourceStage:
    """One stage's typed source data: its coordinates and its two histories.

    ``before`` is the trajectory prefix the stage's behaviour policy conditions
    on (through and including the stage's state); ``after`` is the same prefix
    with the stage's action appended. Both are tuples of coordinate names in
    trajectory order, so a stage carries its own histories and the renderer
    needs no horizon.
    """

    index: int
    state: str
    action: str
    before: Tuple[str, ...]
    after: Tuple[str, ...]


def _check_kind(spec: ProblemSpec) -> None:
    if spec.estimand.kind != "trajectory_policy_value":
        raise LeanRenderError(
            f"the trajectory source renderer reads the trajectory policy value's typed "
            f"stages; the estimand kind here is {spec.estimand.kind!r}")


def uses_trajectory_source(spec: ProblemSpec) -> bool:
    """Whether this contract can render the spec's source, with a proof term.

    Narrow by construction: the typed estimand must be the trajectory
    policy-value kind AND the horizon must be 1, the horizon the certificate's
    headline is proved at. Any other horizon is NOT claimed, so this returns
    ``False`` there rather than rendering text nothing proves.
    """
    try:
        stages = source_stages(spec)
    except (LeanRenderError, KeyError, TypeError, AttributeError):
        return False
    return len(stages) in HORIZONS_WITH_PROOF_TERMS and len(stages) == 1


def source_stages(spec: ProblemSpec) -> Tuple[SourceStage, ...]:
    """The per-stage history data, from ``estimand.stages`` and nothing else.

    The trajectory order of the stage triples IS the history: the behaviour
    policy of stage ``t`` conditions on the prefix through ``S_t``, and its
    numerator marginal on that prefix with ``A_t``. Reading the prefixes off
    the declared order is what keeps one renderer sufficient for any horizon.
    """
    _check_kind(spec)
    stages = spec.estimand.params["stages"]
    trajectory = tuple(name for stage in stages for name in stage[:2])
    return tuple(
        SourceStage(index=index, state=stage[0], action=stage[1],
                    before=trajectory[:2 * index + 1],
                    after=trajectory[:2 * index + 2])
        for index, stage in enumerate(stages))


def source_reward(spec: ProblemSpec) -> str:
    """The one terminal reward coordinate: the last stage's third name.

    The specification admits a reward on the last stage only, so this reads a
    field rather than choosing among several.
    """
    _check_kind(spec)
    return spec.estimand.params["stages"][-1][2]


def source_coords(spec: ProblemSpec) -> CoordMap:
    """Spell every stage coordinate as the route's own Lean identifier.

    Shares the one-stage route's measured reservation, so the coordinate a
    source binding talks about is the coordinate the other three bindings talk
    about. Nothing else is spelled: a node that is not one of these
    coordinates has no rendering here, which is what keeps compiler IR out.
    """
    _check_kind(spec)
    stages = spec.estimand.params["stages"]
    return CoordMap(obs={name: f"({_ln(name)} {{o}})"
                         for stage in stages for name in stage if name is not None})


def _nested(parts: Sequence[str], combine) -> str:
    """Left-nested fold; a single part is itself.

    Points and reference measures nest the same way, so a prefix of any length
    -- and hence any horizon -- goes through this one fold.
    """
    folded = parts[0]
    for part in parts[1:]:
        folded = combine(folded, part)
    return folded


def _prefix_point(prefix: Sequence[str], coords: CoordMap, omega: str) -> str:
    """The history prefix's value at ``omega``, as a left-nested Lean tuple."""
    return _nested([lean_expr(Obs(name), omega=omega, coords=coords) for name in prefix],
                   lambda left, right: f"({left}, {right})")


def _prefix_reference(prefix: Sequence[str], spec: ProblemSpec) -> str:
    """The prefix's reference measure, as a left-nested product of the route's.

    A state contributes the state space's reference measure and an action the
    action space's; the nesting matches :func:`_prefix_point`'s, because the
    coordinate's codomain is that same nested product.
    """
    states = {stage[0] for stage in spec.estimand.params["stages"]}
    factors = [_STATE_MEASURE if name in states else _ACTION_MEASURE for name in prefix]
    return _nested(factors, lambda left, right: f"({left}.prod {right})")


def _prefix_density(prefix: Sequence[str], spec: ProblemSpec, measure: str,
                    coords: CoordMap, omega: str) -> str:
    """The ARGUMENT law's prefix-marginal density, read at the prefix's value.

    ``((Q.map X).rnDeriv ref (X ω)).toReal`` -- the pushforward's density
    against the prefix's reference measure. This is the quantity the typed
    source's behaviour policy is a ratio of, and the shape the
    coordinate-density reconciliation is stated at.
    """
    inner = omega + "'"
    coordinate = f"(fun {inner} => {_prefix_point(prefix, coords, inner)})"
    reference = _prefix_reference(prefix, spec)
    point = _prefix_point(prefix, coords, omega)
    return f"(((({measure}).map {coordinate}).rnDeriv {reference} {point}).toReal)"


def _stage_weight(stage: SourceStage, spec: ProblemSpec, measure: str,
                  coords: CoordMap, omega: str) -> str:
    """One stage's weight: ``π^e(A_t, S_t) · f_before / f_after`` at ``measure``.

    The evaluation policy is a FIXED function of (action, state) -- the typed
    kind declares it so -- and both densities are the argument law's, which is
    why the whole weight moves with the measure.
    """
    policy = _ln(spec.estimand.params["policy"])
    action = lean_expr(Obs(stage.action), omega=omega, coords=coords)
    state = lean_expr(Obs(stage.state), omega=omega, coords=coords)
    before = _prefix_density(stage.before, spec, measure, coords, omega)
    after = _prefix_density(stage.after, spec, measure, coords, omega)
    return f"({policy} {action} {state} * {before} / {after})"


def trajectory_source_integrand(spec: ProblemSpec, measure: str, coords: CoordMap, *,
                                stages: Sequence[SourceStage], omega: str = "ω") -> str:
    """The source's integrand at ``measure``: the reward times one weight per stage.

    Only typed source data enter this denotation. It does not read compiler IR,
    proposed proof text, source-gradient definitions or generated table names.
    Exposed separately because the headline's envelope hypothesis is about this
    integrand at the baseline, and an envelope over a RE-WRITTEN integrand
    would not be an envelope over the source.
    """
    reward = lean_expr(Obs(source_reward(spec)), omega=omega, coords=coords)
    factors = [reward] + [_stage_weight(stage, spec, measure, coords, omega)
                          for stage in stages]
    return "(" + " * ".join(factors) + ")"


def trajectory_source_at(spec: ProblemSpec, measure: str, coords: CoordMap, *,
                         stages: Sequence[SourceStage], omega: str = "ω") -> str:
    """Expand the ORIGINAL finite-horizon trajectory source at ``measure``.

    Only typed source data enter this denotation. It does not read compiler IR,
    proposed proof text, source-gradient definitions or generated table names.

    ONE renderer for every horizon: ``stages`` carries each stage's own
    before-action and after-action history, so a one-stage and a two-stage
    source differ only in the length of that list and nothing branches on it.
    Rendering text for a longer horizon is not a claim that the horizon has a
    proof term -- see :data:`HORIZONS_WITH_PROOF_TERMS`.
    """
    if not stages:
        raise LeanRenderError("the trajectory source needs at least one stage")
    body = trajectory_source_integrand(spec, measure, coords, stages=stages, omega=omega)
    return f"(∫ {omega}, {body} ∂({measure}))"


def _source_signature(spec: ProblemSpec) -> Tuple[str, str]:
    """``(binders, arguments)`` for the source binding's own quantifiers.

    States live in the state space, actions in the action space, the reward in
    the reals, and the evaluation policy is a fixed function of (action,
    state): the same typing the one-stage route's signature uses, laid out for
    whatever stages the estimand declares.
    """
    stages = spec.estimand.params["stages"]
    binders, arguments = [], []
    for state, action, reward in stages:
        for name, codomain in ((state, "σ"), (action, "α")):
            binders.append(f"({_ln(name)} : Ω → {codomain})")
            arguments.append(_ln(name))
        if reward is not None:
            binders.append(f"({_ln(reward)} : Ω → ℝ)")
            arguments.append(_ln(reward))
    policy = _ln(spec.estimand.params["policy"])
    binders.append(f"({policy} : α → σ → ℝ)")
    arguments.append(policy)
    return " ".join(binders), " ".join(arguments)



def source_clause_lean(spec: ProblemSpec) -> str:
    """Emit the ``psiFun`` definition, its ``rfl`` bridge and the source clause.

    The body is :func:`trajectory_source_at` at an arbitrary argument law, so the
    definition holds the ORIGINAL typed source and nothing else: no candidate, no
    compiled derivative and no proof text enters it.

    The bridge is ``rfl`` because the definition's argument order is the
    renderer's own. The clause then
    instantiates the proved headline, passing every hypothesis through rather
    than re-deriving any of it.

    This returns TEXT only; the trajectory artifact appends it after the
    one-stage route's body, which is emitted unchanged.
    """
    stages = source_stages(spec)
    if len(stages) != 1:
        raise LeanRenderError(
            "the emitted source clause instantiates the one-stage headline; this "
            f"spec declares {len(stages)} stages"
        )
    coords = source_coords(spec)
    stage = stages[0]
    state = _ln(stage.state)
    action = _ln(stage.action)
    reward = _ln(source_reward(spec))
    policy = _ln(spec.estimand.params["policy"])
    body = trajectory_source_at(spec, "Q", coords, stages=stages)
    # SELF-CONTAINED on purpose. The artifact's generated namespace declares only
    # `variable {Ω : Type*}`, with no state or action type and no ambient
    # sigma-algebra, so the clause binds everything it needs itself instead of
    # relying on a section variable that is not there. The sub-sigma-algebras are
    # declared BEFORE the ambient one, because instance search takes the most
    # recently declared `MeasurableSpace Ω` and a sub-sigma-algebra declared later
    # silently becomes the ambient one for every measure operation.
    return f"""section TrajectorySourceClause

variable {{σ' α' : Type*}} [MeasurableSpace σ'] [MeasurableSpace α']
  {{mSA mS mAmbient : MeasurableSpace Ω}}

/-- The ORIGINAL typed source at an arbitrary argument law. No candidate and
no compiled derivative enters this definition. -/
noncomputable def psiFun (Q : Measure[mAmbient] Ω) ({_STATE_MEASURE} : Measure σ')
    ({_ACTION_MEASURE} : Measure α') ({state} : Ω → σ') ({action} : Ω → α')
    ({reward} : Ω → ℝ) ({policy} : α' → σ' → ℝ) : ℝ :=
  {body}

/-- The emitted source is DEFINITIONALLY the proved library definition. -/
theorem psiFun_eq_renderedSource (Q : Measure[mAmbient] Ω)
    ({_STATE_MEASURE} : Measure σ') ({_ACTION_MEASURE} : Measure α')
    ({state} : Ω → σ') ({action} : Ω → α') ({reward} : Ω → ℝ)
    ({policy} : α' → σ' → ℝ) :
    psiFun Q {_STATE_MEASURE} {_ACTION_MEASURE} {state} {action} {reward} {policy}
      = AutoEIF.PolicySourceEquivalence.renderedSource Q {_STATE_MEASURE} {_ACTION_MEASURE} {state} {action} {reward} {policy} :=
  rfl

end TrajectorySourceClause
"""


#: The AutoEIF closure a certificate must INLINE to carry the source clause. The
#: artifact is self-contained — it pastes its prelude rather than importing
#: AutoEIF modules — so the clause's whole closure travels with it. The order is
#: dependency order, and the mutation suites re-derive and assert the same list
#: from the sources.
SOURCE_CLAUSE_PROOF_FILES = (
    # PsiDeriv first: it has no AutoEIF imports, and it carries
    # `inner_toLp_eq_integral`, which the certificate REUSES rather than
    # reproving.
    "PsiDeriv.lean",
    "CondExpPath.lean",
    "TrajectoryPathAdmissibility.lean",
    "PolicyValue.lean",
    "FinitePolicySourcePath.lean",
    "CoordinateDensityBridge.lean",
    "TrajectoryCoordinateSource.lean",
    "TrajectoryReferenceDensityBridge.lean",
    "PolicyBaselineDensityMatch.lean",
    "SelectedRatioIntegral.lean",
    "SelectedProductRatioIntegral.lean",
    "TrajectorySourceDerivative.lean",
    "TrajectoryRepresenterIdentity.lean",
    "PolicySourceEquivalence.lean",
    "PolicyCertificateHeadline.lean",
)


def source_clause_full_lean(spec: ProblemSpec,
                            derivative: IRNode) -> str:
    """The emitted source clause INCLUDING its ``HasDerivAt`` conjunct.

    Extends :func:`source_clause_lean` with the clause the fourth binding's
    headline asserts. The proof instantiates
    ``PolicyCertificateHeadline.hasDerivAt_renderedSource_eq_hRepr_pairing``,
    passing every hypothesis through; nothing is re-derived here, and no
    candidate or compiled derivative enters the statement.

    Self-contained for the same reason as :func:`source_clause_lean`: the
    artifact's generated namespace carries only ``variable {Ω : Type*}``.
    """
    stages = source_stages(spec)
    if len(stages) != 1:
        raise LeanRenderError(
            "the emitted clause instantiates the one-stage headline; this spec "
            f"declares {len(stages)} stages"
        )
    stage = stages[0]
    state, action = _ln(stage.state), _ln(stage.action)
    reward = _ln(source_reward(spec))
    policy = _ln(spec.estimand.params["policy"])
    nu, mu = _STATE_MEASURE, _ACTION_MEASURE
    pair = f"(fun w => ({state} w, {action} w))"
    hd = "AutoEIF.PolicyCertificateHeadline.hasDerivAt_renderedSource_eq_hRepr_pairing"
    cl = "AutoEIF.CoordinateDensityBridge.comap_le"
    rd = "AutoEIF.TrajectoryReferenceDensityBridge.referenceDensity"
    cd = "AutoEIF.TrajectoryCoordinateSource.coordinateDensity"
    ap = "AutoEIF.CondExpPath.affinePath"
    return source_clause_lean(spec) + f"""
section TrajectorySourceDerivativeClause

variable {{σ' α' : Type*}} [MeasurableSpace σ'] [MeasurableSpace α']
  {{mSA mS mAmbient : MeasurableSpace Ω}}

/-- **The source clause.** The derivative of the ORIGINAL rendered source along
an affine tilt is the pairing of the engine's COMPILED representer with the
score. Instantiates the proved headline; every hypothesis is passed through. -/
theorem psiFun_derivative_is_hRepr_pairing
    {{P : Measure[mAmbient] Ω}} {{{nu} : Measure σ'}} {{{mu} : Measure α'}}
    {{{state} : Ω → σ'}} {{{action} : Ω → α'}} {{{reward} : Ω → ℝ}}
    {{fSA : σ' → α' → ℝ}} {{fS : σ' → ℝ}} {{{policy} : α' → σ' → ℝ}}
    {{q : σ' → α' → ℝ}} {{g : σ' → ℝ}}
    (hl : AutoEIF.PolicyValue.PolicyValueLaw mSA mS P {nu} {mu} {state} {action}
      {reward} fSA fS {policy} q g)
    (hS : Measurable[mAmbient] {state})
    (hSA : Measurable[mAmbient] {pair})
    [IsProbabilityMeasure P] [SigmaFinite {nu}] [SigmaFinite {mu}]
    [SigmaFinite (P.map {state})] [SigmaFinite (P.trim ({cl} hS))]
    [SigmaFinite (P.map {pair})] [SigmaFinite (P.trim ({cl} hSA))]
    (hSsig : mS = MeasurableSpace.comap {state} inferInstance)
    (hSAsig : mSA = MeasurableSpace.comap {pair} inferInstance)
    (s H : Ω → ℝ) {{M : ℝ}} (hM : 0 < M)
    (hsmeas : Measurable[mAmbient] s) (hsb : ∀ w, |s w| ≤ M)
    (hH : Integrable H P)
    (hRW : ∀ᵐ w ∂P,
      |{reward} w * AutoEIF.PolicyValue.weight {policy} fS fSA {state} {action} w|
        ≤ H w)
    (hint : ∀ u, Integrable (fun b => fSA u b) {mu})
    (hPrefB : P.map {state} ≪ {nu})
    (hPrefA : P.map {pair} ≪ {nu}.prod {mu})
    (hQBs : ∀ u : ℝ, |u| < 1 / M → SigmaFinite (({ap} P s u).map {state}))
    (hQAs : ∀ u : ℝ, |u| < 1 / M → SigmaFinite (({ap} P s u).map {pair}))
    (hQBsf : ∀ u : ℝ, |u| < 1 / M → SFinite (({ap} P s u).map {state}))
    (hQAsf : ∀ u : ℝ, |u| < 1 / M → SFinite (({ap} P s u).map {pair}))
    (hposA : ∀ᵐ w ∂P, {rd} {pair} ({nu}.prod {mu}) P w ≠ 0)
    (hposQA : ∀ u : ℝ, |u| < 1 / M → ∀ᵐ w ∂P,
      {cd} {pair} P ({ap} P s u) w ≠ 0) :
    HasDerivAt (fun t : ℝ =>
        psiFun ({ap} P s t) {nu} {mu} {state} {action} {reward} {policy})
      (∫ w, AutoEIF.PolicyValue.hRepr {policy} fS fSA q g {state} {action}
        {reward} w * s w ∂P) 0 := by
  simp only [psiFun_eq_renderedSource]
  exact {hd} hl hS hSA hSsig hSAsig s H hM hsmeas hsb hH hRW hint hPrefB hPrefA
    hQBs hQAs hQBsf hQAsf hposA hposQA

end TrajectorySourceDerivativeClause
""" + source_certificate_lean(spec, derivative)

#: The declared headline of the trajectory source certificate. NOT
#: ``autoeif_certificate``: the artifact emits the one-stage route's
#: body VERBATIM, which already declares that name. This theorem CONJOINS that
#: clause with the source derivative.
SOURCE_CERTIFICATE_THEOREM = "AutoEIF.Generated.autoeif_source_certificate"


def _certificate_extras(spec: ProblemSpec) -> Tuple[str, str, str]:
    """The certificate's extra hypotheses, split by dependence on the score.

    Returns ``(outer, inner, inner_names)``. ONE definition feeds both the
    emitted theorem and the contract's declared type, so the two cannot drift
    apart; a drift there would be a statement nobody proved.

    The SPLIT IS FORCED, not chosen. The headline conjunct binds the score `s`
    in its own ``∀``, so any hypothesis whose statement mentions `s` -- the four
    σ-finiteness/s-finiteness families of the TILTED pushforwards and the tilted
    after-history positivity -- cannot be stated in the outer signature, where
    `s` is not yet in scope. Everything else is score-free and therefore sits
    outside, as the regularity hypotheses of the other target-derivative
    certificates do.

    The four tilted-pushforward families and the tilted positivity are
    RESTRICTED to the admissible window ``|u| < 1 / cM``, and that restriction
    is load bearing rather than cosmetic. Quantified over all real ``u`` the
    positivity hypothesis is UNSATISFIABLE whenever the score is measurable
    with respect to the after-action σ-algebra and not a.e. zero: the tilt is
    by ``ENNReal.ofReal (1 + u · s)``, which clips negatives to zero, so a
    mean-zero score has δ > 0 with P(s > δ) > 0 and at any ``u < -1/δ`` the
    tilted coordinate density vanishes on that positive-measure set. The
    headline conjunct would then be VACUOUSLY true for exactly the state
    directions that generate the ``fS · g`` term of the representer -- a
    certificate that verifies and says nothing. The restriction costs nothing
    because ``HasDerivAt`` at zero only ever needs a neighbourhood.

    The outer hypotheses are hypotheses of the proved one-stage headline,
    carried into the declared type so a reader sees the scope; the inner,
    score-dependent ones are discharged for every bounded score. In particular ``hSsig`` and
    ``hSAsig`` are NOT consequences of ``PolicyValueLaw``, whose history
    σ-algebras are abstract and are not required to be coordinate comaps; pinning
    them is why they appear.
    """
    stages = source_stages(spec)
    if len(stages) != 1:
        raise LeanRenderError(
            "the certificate instantiates the one-stage headline; this spec "
            f"declares {len(stages)} stages"
        )
    stage = stages[0]
    state, action = _ln(stage.state), _ln(stage.action)
    reward = _ln(source_reward(spec))
    policy = _ln(spec.estimand.params["policy"])
    nu, mu = _STATE_MEASURE, _ACTION_MEASURE
    pair = f"(fun w => ({state} w, {action} w))"
    cl = "AutoEIF.CoordinateDensityBridge.comap_le"
    rd = "AutoEIF.TrajectoryReferenceDensityBridge.referenceDensity"
    cd = "AutoEIF.TrajectoryCoordinateSource.coordinateDensity"
    ap = "AutoEIF.CondExpPath.affinePath"
    outer = (
        f"    (hS : Measurable[m₀] {state})\n"
        f"    (hSA : Measurable[m₀] {pair})\n"
        f"    [SigmaFinite {nu}] [SigmaFinite {mu}]\n"
        f"    [SigmaFinite (P.map {state})] [SigmaFinite (P.trim ({cl} hS))]\n"
        f"    [SigmaFinite (P.map {pair})] [SigmaFinite (P.trim ({cl} hSA))]\n"
        f"    (hSsig : sS = MeasurableSpace.comap {state} inferInstance)\n"
        f"    (hSAsig : sSA = MeasurableSpace.comap {pair} inferInstance)\n"
        f"    (Hsrc : Ω → ℝ) (hsrcEnv : Integrable Hsrc P)\n"
        f"    (hsrcBound : ∀ᵐ w ∂P,\n"
        f"      |{reward} w * AutoEIF.PolicyValue.weight {policy} fS fSA"
        f" {state} {action} w| ≤ Hsrc w)\n"
        f"    (hint : ∀ u, Integrable (fun b => fSA u b) {mu})\n"
        f"    (hPrefB : P.map {state} ≪ {nu})\n"
        f"    (hPrefA : P.map {pair} ≪ {nu}.prod {mu})\n"
        f"    (hposA : ∀ᵐ w ∂P, {rd} {pair} ({nu}.prod {mu}) P w ≠ 0)"
    )
    inner = (
        f"      (hQBs : ∀ u : ℝ, |u| < 1 / cM → SigmaFinite (({ap} P s u).map {state}))\n"
        f"      (hQAs : ∀ u : ℝ, |u| < 1 / cM → SigmaFinite (({ap} P s u).map {pair}))\n"
        f"      (hQBsf : ∀ u : ℝ, |u| < 1 / cM → SFinite (({ap} P s u).map {state}))\n"
        f"      (hQAsf : ∀ u : ℝ, |u| < 1 / cM → SFinite (({ap} P s u).map {pair}))\n"
        f"      (hposQA : ∀ u : ℝ, |u| < 1 / cM → ∀ᵐ w ∂P,"
        f" {cd} {pair} P ({ap} P s u) w ≠ 0)"
    )
    # The binder names in the order the headline's `∀` introduces them. Used
    # ONLY to `intro` them; the forwarding call spells its arguments out in the
    # library's own parameter order, which is not this one.
    return outer, inner, "hQBs hQAs hQBsf hQAsf hposQA"


def _certificate_conclusion(spec: ProblemSpec, derivative: IRNode) -> str:
    """The certificate's conclusion: the EIF clause AND the source
    derivative, conjoined, in the shape of the other target-derivative headlines."""
    from .bounded_path_contract import bounded_path_clause

    n = names(spec)
    stage = source_stages(spec)[0]
    state, action = _ln(stage.state), _ln(stage.action)
    reward = _ln(source_reward(spec))
    policy = _ln(spec.estimand.params["policy"])
    nu, mu = _STATE_MEASURE, _ACTION_MEASURE
    ap = "AutoEIF.CondExpPath.affinePath"
    return (
        f"    Pathwise.IsEfficientInfluenceFunction\n"
        f"      P {TOP}\n"
        f"      (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
        f"      (candidate {_args(n)}).toL2ZeroMean ∧\n"
        # The RETAINED compiled derivative, bound against the prelude's own
        # candidate function. Without this conjunct the certificate constrains
        # NO derivative node: the runner's `derivative_bound` is the
        # definitional pin of `deriv` over the estimand-built template, not a
        # binding of the compiler's output. See `retained_derivative_ae_eq_lean`.
        f"    ({lean_lambda(derivative, coords=_coords(spec))})\n"
        f"      =ᵐ[P] {NS}.candidateRaw {_prelude_args(n)} {_target(n)} ∧\n"
        # EVERY bounded measurable mean-zero score: the σ-finiteness of the
        # tilted pushforwards and the tilted coordinate positivity that the
        # library's derivative theorem takes per score are DISCHARGED in the
        # certificate (they hold for every such score), so this clause carries
        # no premise that could shrink the path class.
        f"    (∀ (gTan : ↑↥{TOP}) (s : Ω → ℝ)\n"
        f"      (hrep : (((gTan : ↑↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        f"      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ w, |s w| ≤ cM)\n"
        f"      (hmeas : Measurable s) (hintegrable : Integrable s P)\n"
        f"      (hzero : ∫ w, s w ∂P = 0),\n"
        f"      {ap} P s 0 = P ∧ 0 < 1 / cM ∧\n"
        f"      (∀ t : ℝ, |t| < 1 / cM →\n"
        f"        IsProbabilityMeasure ({ap} P s t) ∧\n"
        f"        Measure.AbsolutelyContinuous ({ap} P s t) P) ∧\n"
        f"      HasDerivAt (fun t => psiFun ({ap} P s t) {nu} {mu}"
        f" {state} {action} {reward} {policy})\n"
        f"        (deriv P {_fns(n)} {_memlp(n)} {TOP} gTan) 0) ∧\n"
        # The final clause, in StatLean's vocabulary: the source functional is
        # pathwise differentiable relative to the bounded-score path class and
        # the candidate is the efficient influence function of that derivative.
        f"    ("
        + bounded_path_clause(
            f"fun Q : Measure Ω => psiFun Q {nu} {mu} {state} {action} {reward} {policy}",
            f"(deriv P {_fns(n)} {_memlp(n)} {TOP})",
            f"(candidate {_args(n)}).toL2ZeroMean")
        + ")"
    )


def retained_derivative_ae_eq_lean(spec: ProblemSpec, derivative: IRNode) -> str:
    """The theorem that BINDS THE RETAINED COMPILED DERIVATIVE.

    Why this exists, and why it is a theorem rather than a binding.

    The four binding equations do NOT constrain the compiled derivative. The
    runner's ``derivative_bound`` flag is
    ``_BINDING_DERIVATIVE_INDEX = 1`` (`runner.py`), which for this contract is
    ``deriv_binding(spec)`` -- the DEFINITIONAL pin of ``deriv`` as a formula
    over the template ``hRepr``. ``hRepr`` in turn is
    ``policy_value_codegen.representer_for(spec)``, built from the ESTIMAND. So
    the four bindings do not bind the compiled derivative: they bind the
    candidate, the ``hRepr`` template, the ``deriv`` definition and the original
    source.

    A binding equation CANNOT close this. The audit driver proves every binding
    by ``intros; rfl`` (`lean/audit/AuditDriver.lean`), and relating the
    uncentred template to the retained node needs the centring constant AND
    ``fSA · fSA⁻¹ = 1``. The retained node is
    ``template - E_P[g·fS] = template - T``, so the equation
    ``hRepr = <retained node>`` is FALSE and is not used.

    What IS true is the ae-equality against the PRELUDE's own ``candidateRaw``,
    exactly parallel to the route's ``candidate_raw_ae_eq`` but with the left
    side rendered from the RETAINED DERIVATIVE NODE. It is proved by
    ``_binding_proof(spec, derivative)``, whose coefficients come from
    ``binding_coefficients``: that routine reduces ``raw - candidateRaw``
    modulo the ideal generated by ``fSA·fSA⁻¹ - 1`` and ``Θ - T`` and returns
    ``None`` on a non-zero remainder, so the coefficients cannot be chosen to
    absorb a wrong derivative. It is not ``rfl``, so it can fail.

    Catching a wrong candidate does not constrain the derivative node, and a
    refutation works only because the pipeline happens to hand the same object
    as candidate and derivative -- which nothing else enforces; this check does.
    """
    n = names(spec)
    co = _coords(spec)
    der_raw = lean_lambda(derivative, coords=co)
    return f"""
/-- **The retained compiled derivative IS the prelude's candidate function**,
almost surely. Rendered from the node the derivation retained, NOT from the
estimand-built template, and proved rather than asserted by `rfl`: a derivative
that is not this function makes `binding_coefficients` return no certificate and
the proof below fails in the kernel. -/
theorem retained_derivative_ae_eq {_SIG} {_sig(n)}
    {_hyp(n)} :
    ({der_raw}) =ᵐ[P] {NS}.candidateRaw {_prelude_args(n)} {_target(n)} := by
{_binding_proof(spec, derivative)}

#print axioms retained_derivative_ae_eq
"""


def source_certificate_lean(spec: ProblemSpec,
                            derivative: IRNode) -> str:
    """The conjoined headline, plus the one inner-product bridge it needs.

    ``deriv_apply_eq_integral`` is the lemma the other routes emit under the same name, reusing
    the library's ``AutoEIF.PsiDeriv.inner_toLp_eq_integral`` rather than
    reproving it, and composed with the route's ``hRepr_eq`` so the rate is the
    PRELUDE's representer -- the compiled one -- and not a restatement.
    """
    from .bounded_path_codegen import final_clause_proof

    n = names(spec)
    outer, _inner, _inner_names = _certificate_extras(spec)
    pre = _prelude_args(n)
    tpa = "AutoEIF.TrajectoryPathAdmissibility"
    stage = source_stages(spec)[0]
    state, action = _ln(stage.state), _ln(stage.action)
    reward = _ln(source_reward(spec))
    policy = _ln(spec.estimand.params["policy"])
    nu, mu = _STATE_MEASURE, _ACTION_MEASURE
    pair = f"(fun w => ({state} w, {action} w))"
    ap = "AutoEIF.CondExpPath.affinePath"
    cd = "AutoEIF.TrajectoryCoordinateSource.coordinateDensity"
    bridge = final_clause_proof(
        f"fun Q : Measure Ω => psiFun Q {nu} {mu} {state} {action} {reward} {policy}",
        f"deriv P {_fns(n)} {_memlp(n)} {TOP}",
        f"(candidate {_args(n)}).toL2ZeroMean",
        f"autoeif_certificate {_args(n)}", "hsecond")
    bridge = chr(10).join("    " + line for line in bridge.splitlines())
    return retained_derivative_ae_eq_lean(spec, derivative) + f"""
/-- The compiled derivative, evaluated at a tangent element, IS the pairing of
the PRELUDE's representer with any representative of that element. Reuses
`AutoEIF.PsiDeriv.inner_toLp_eq_integral`; nothing is reproved here. -/
theorem deriv_apply_eq_integral {_SIG} {_sig(n)}
    {_hyp(n)}
    (gTan : ↑↥{TOP}) {{s : Ω → ℝ}}
    (hrep : (((gTan : ↑↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P {_fns(n)} {_memlp(n)} {TOP} gTan
      = ∫ w, AutoEIF.PolicyValue.hRepr {pre} w * s w ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show {_memlp(n)}.toLp (hRepr {_fns(n)})
      = h.hRepr_memLp.toLp (AutoEIF.PolicyValue.hRepr {pre}) from
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun w =>
      congrFun (hRepr_eq {_fns(n)}) w)]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral h.hRepr_memLp _ hrep

/-- **The source certificate.** The full-tangent EIF clause for the
derivation's actual candidate, AND the derivative of the ORIGINAL rendered
source along a bounded mean-zero affine tilt, which is the pairing of the
COMPILED representer with the score, for EVERY such score: the per-score
side conditions of the library theorem are discharged here, not assumed. The
final clause states, in StatLean's own vocabulary, that the source is pathwise
differentiable at `P` RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS
(`AutoEIF.BoundedScorePath.boundedScoreCone P`) and that the candidate is the
efficient influence function of that derivative. It names its path class; it
is not a statement about every QMD path. The first component is the one-stage
route's `autoeif_certificate`. Every hypothesis is explicit in this type. -/
theorem autoeif_source_certificate {_SIG} {_sig(n)}
    {_hyp(n)}
{outer} :
{_certificate_conclusion(spec, derivative)} := by
  refine ⟨autoeif_certificate {_args(n)},
    retained_derivative_ae_eq {_args(n)},
    AutoEIF.BoundedScorePath.and_of_imp ?_ ?_⟩
  · intro gTan s hrep cM hpositive hbound hmeas hintegrable hzero
    -- What the library's derivative theorem asks per score holds for EVERY
    -- bounded measurable mean-zero score: the tilt is a probability measure on
    -- the admissible window, so its pushforwards are finite, and it is
    -- mutually absolutely continuous with `P`, so its coordinate density does
    -- not vanish.
    have hprob : ∀ u : ℝ, |u| < 1 / cM → IsProbabilityMeasure ({ap} P s u) :=
      fun u hu => {tpa}.affinePath_isProbabilityMeasure hmeas hintegrable hzero
        hpositive hbound hu
    have hfinB : ∀ u : ℝ, |u| < 1 / cM → IsFiniteMeasure (({ap} P s u).map {state}) :=
      fun u hu => by
        haveI := hprob u hu
        exact Measure.isFiniteMeasure_map _ _
    have hfinA : ∀ u : ℝ, |u| < 1 / cM → IsFiniteMeasure (({ap} P s u).map {pair}) :=
      fun u hu => by
        haveI := hprob u hu
        exact Measure.isFiniteMeasure_map _ _
    have hQBs : ∀ u : ℝ, |u| < 1 / cM → SigmaFinite (({ap} P s u).map {state}) :=
      fun u hu => by
        haveI := hfinB u hu
        infer_instance
    have hQAs : ∀ u : ℝ, |u| < 1 / cM → SigmaFinite (({ap} P s u).map {pair}) :=
      fun u hu => by
        haveI := hfinA u hu
        infer_instance
    have hQBsf : ∀ u : ℝ, |u| < 1 / cM → SFinite (({ap} P s u).map {state}) :=
      fun u hu => by
        haveI := hfinB u hu
        infer_instance
    have hQAsf : ∀ u : ℝ, |u| < 1 / cM → SFinite (({ap} P s u).map {pair}) :=
      fun u hu => by
        haveI := hfinA u hu
        infer_instance
    have hposQA : ∀ u : ℝ, |u| < 1 / cM → ∀ᵐ w ∂P,
        {cd} {pair} P ({ap} P s u) w ≠ 0 :=
      fun u hu => AutoEIF.BoundedScorePath.affine_coordinateDensity_ne_zero
        hSA hmeas hpositive hbound hu
    refine ⟨{tpa}.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
    · intro t ht
      exact ⟨hprob t ht, {tpa}.affinePath_ac P s t⟩
    · rw [deriv_apply_eq_integral {_args(n)} gTan hrep]
      exact psiFun_derivative_is_hRepr_pairing h hS hSA hSsig hSAsig s Hsrc
        hpositive hmeas hbound hsrcEnv hsrcBound hint hPrefB hPrefA
        hQBs hQAs hQBsf hQAsf hposA hposQA
  · intro hsecond
{bridge}

#print axioms deriv_apply_eq_integral
#print axioms autoeif_source_certificate
"""


def trajectory_source_binding(spec: ProblemSpec) -> str:
    """The fourth binding: ``psiFun Q … = <the original source at Q>``.

    Quantified over an ARBITRARY argument measure, as the source bindings of the
    other target-derivative certificates are: the rendered text names no baseline law, so
    nothing here freezes the behaviour policy at the baseline.
    """
    stages = source_stages(spec)
    coords = source_coords(spec)
    binders, arguments = _source_signature(spec)
    return (
        "∀ {Ω : Type*} [MeasurableSpace Ω] (Q : Measure Ω) {σ α : Type*}\n"
        f"    [MeasurableSpace σ] [MeasurableSpace α] ({_STATE_MEASURE} : Measure σ)"
        f" ({_ACTION_MEASURE} : Measure α)\n"
        f"    {binders},\n"
        f"  psiFun Q {_STATE_MEASURE} {_ACTION_MEASURE} {arguments}"
        f" = {trajectory_source_at(spec, 'Q', coords, stages=stages)}")


def is_trajectory_family(spec: ProblemSpec) -> bool:
    """Whether this estimand belongs to the trajectory policy-value FAMILY.

    Recognition is separate from supportedness, exactly as the other
    target-derivative families separate them: ``uses_fixed_law`` recognises a family
    and ``fixed_q_source_reason`` says whether that family's instance is
    covered. Without the split, an unsupported horizon would fall through to
    another family's gate and be refused with an unrelated reason.

    This reads the typed estimand kind and nothing else.
    """
    return getattr(spec.estimand, "kind", "") == "trajectory_policy_value"


def trajectory_source_reason(spec: ProblemSpec) -> str:
    """Why this trajectory instance has no source certificate, or ``""``.

    Returning ``""`` is a CLAIM: that the Lean chain from the rendered source to
    the compiled representer exists at this horizon and that the contract can
    render all four bindings. That holds at one stage only, so every
    longer horizon is refused here with its own reason rather than being
    rendered as text nothing proves.
    """
    if not is_trajectory_family(spec):
        return "the estimand is not a trajectory policy value"
    try:
        stages = source_stages(spec)
    except (LeanRenderError, KeyError, TypeError, AttributeError) as exc:
        return f"the trajectory stage list could not be read: {exc}"
    if len(stages) != 1:
        return (
            f"the source certificate's headline is proved at one stage; this estimand "
            f"declares {len(stages)}. The differentiation theorem exists at two "
            f"(hasDerivAt_twoStepSource) and so does the representer identity "
            f"(hRepr_eq_sum_stageRepresenters), but the equivalence of the rendered "
            f"two-stage source with the library's two-stage source (including the "
            f"reference-density identification of the stage weights) is not proved, "
            f"so no two-stage source binding is claimed")
    if spec.model.kind != "nonparametric":
        # The emitted first conjunct asserts the EIF on the FULL tangent space
        # `⊤`, so the model must have a full tangent. This matches what the
        # parent family requires (`ExpressionRepresenterFullTangent`), and a
        # `{nonparametric, mdp, nmdp}` set would be fail-OPEN against a `⊤`
        # claim, so restricting is the right direction.
        #
        # NOTE: an mdp/nmdp model at ONE stage is not a projected tangent
        # space: `autoeif.mdp.finite_horizon`'s own
        # docstring records that at one stage the two models COINCIDE, so such a
        # declaration has a full tangent and is refused here although the
        # certificate could cover it. The guard is kept because it is
        # fail-closed and matches the parent, but the accurate test is the
        # `tangent_is_full` check below; this kind check is the conservative
        # one, not the principled one.
        return (f"the one-stage source headline asserts efficiency on the FULL "
                f"tangent space, so it is proved on the nonparametric model; "
                f"this estimand declares {spec.model.kind!r}")
    if not spec.model.tangent_is_full:
        # Belt and braces with the kind check above, and the condition
        # `PolicyValueRoute.applies` actually tests. A model that declares a
        # restricted tangent cannot carry a `⊤` efficiency claim.
        return ("the declared tangent space is not full, so the full-tangent "
                "efficiency conjunct this certificate emits is not available")
    # `name_clash` is called because returning at the TOP of `_target_reason`
    # bypasses the parent family's own checks; without it a colliding or
    # non-ASCII coordinate name fails deep inside Lean elaboration instead of
    # being refused here with its reason (fail-closed either way, but not
    # fail-clean, and the Lean error would name a binder rather than the cause).
    #
    # PRECISION: the parent's RESERVED-BINDER loop
    # is still bypassed. That does not matter: every coordinate is spelled through
    # `_ln` -> `Reservations.spell`, which ALWAYS prefixes `obs_` and
    # re-prefixes while a name is taken, and no binder in the generated
    # trajectory text starts with `obs_`. So the collisions that loop guards
    # against cannot arise for this family: the bypass cannot produce a
    # collision.
    from .policy_value_codegen import name_clash

    clash = name_clash(spec)
    if clash is not None:
        return clash
    return ""


def trajectory_ir_reason(spec: ProblemSpec, node: IRNode, label: str) -> str:
    """Why the given IR cannot be bound by this family's contract, or ``""``.

    The contract renders the candidate's Lean term from the canonical IR; an IR
    the renderer cannot spell would otherwise raise deep inside generation,
    after the route had already been admitted.
    """
    reason = trajectory_source_reason(spec)
    if reason:
        return reason
    try:
        candidate_binding(spec, node)
    except Exception as exc:  # noqa: BLE001 - any render failure is a refusal
        return (f"the {label}'s canonical IR has no Lean rendering for this family: "
                f"{type(exc).__name__}: {exc}")
    return ""


def generate_trajectory_artifact(spec: ProblemSpec, candidate: IRNode,
                                 derivative: Optional[IRNode]):
    """The trajectory family's source certificate, as ONE self-contained file.

    Three parts, in this order:

    1. the inlined proof closure, pinned block by block, so the artifact carries
       the libraries its statement names rather than importing repository
       modules the audit would have to trust;
    2. the one-stage route's own ``policy_value_codegen.body`` VERBATIM. It is
       not regenerated, not reformatted and not parameterised. Reusing it
       verbatim is what makes the candidate and compiled-derivative bindings
       here literally the one-stage route's;
    3. the source clause and the conjoined headline, which are the only new
       declarations.

    The result is therefore the one-stage certificate PLUS a source derivative,
    never a substitute for it.
    """
    from . import policy_value_codegen as pvc
    from .functional_codegen import proof_source
    from .prelude_pin import inline_prelude
    from .routes import (
        STATLEAN_REV,
        GeneratedArtifact,
        ProofScope,
        candidate_hash,
        provenance_block,
    )

    reason = (trajectory_ir_reason(spec, candidate, "candidate")
              or (trajectory_ir_reason(spec, derivative, "compiled derivative")
                  if derivative is not None else ""))
    if reason:
        raise ValueError(reason)
    if derivative is None:
        raise ValueError("a separately retained compiled derivative is required")

    # Every external import any inlined module needs, deduplicated. AutoEIF
    # imports are dropped: those modules are inlined, and importing them as
    # well would declare every name twice.
    from . import bounded_path_codegen as bridge_codegen

    lib = sorted({line for name in SOURCE_CLAUSE_PROOF_FILES
                  for line in proof_source(name).splitlines()
                  if line.startswith("import ")
                  and not line.startswith("import AutoEIF.")}
                 | {f"import {module}" for module in bridge_codegen.IMPORTS})
    blocks = "\n".join(inline_prelude(name, "strip_imports_and_axiom_prints")
                        for name in SOURCE_CLAUSE_PROOF_FILES)
    # The bounded-score path-class bridge the final clause is proved from.
    blocks += "\n" + bridge_codegen.bridge_prelude()
    prov = provenance_block(candidate, estimand=spec.estimand.describe(),
                            model=spec.model.describe(),
                            route="expression_target_derivative_full_tangent",
                            statlean_rev=STATLEAN_REV)
    contract = trajectory_source_contract(spec, candidate, derivative)
    nl = chr(10)
    source = f"""{prov}
{nl.join(lib)}

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

{blocks}

namespace AutoEIF.Generated

variable {{Ω : Type*}}
{pvc.body(spec, candidate)}
#print axioms autoeif_certificate

{source_clause_full_lean(spec, derivative)}
end AutoEIF.Generated
"""
    return GeneratedArtifact(
        route="expression_target_derivative_full_tangent",
        source=source,
        theorem_name=SOURCE_CERTIFICATE_THEOREM,
        module_name="AutoEIFCertificate",
        expected_type=contract.expected_type,
        candidate_binding=contract.bindings,
        statement_names=contract.statement_names,
        candidate_sha=candidate_hash(candidate),
        assumptions=(
            NONPARAMETRIC_MODEL_ASSUMPTION,
            "The law hypotheses are the one-stage route's PolicyValueLaw, which is "
            "Kallus and Uehara's Assumption 1 (bounded density ratio) and Assumption 2 "
            "(bounded rewards).",
            "The SOURCE half additionally assumes what PolicyValueLaw does NOT give: "
            "that the law's history σ-algebras ARE the coordinate comaps "
            "(hSsig, hSAsig). PolicyValueLaw carries them abstractly and does not "
            "require it, so they are hypotheses of this certificate, stated in its "
            "type, and are not derived.",
            "The source derivative is proved on bounded measurable mean-zero affine "
            "tilts dP_t = (1 + t·s)dP for |t| < 1/cM, not on every QMD path.",
            "The source half further assumes the reference-measure domination and the "
            "non-vanishing of the after-action reference density, both explicit in the "
            "declared type. The σ-finiteness of the tilted pushforwards and the "
            "non-vanishing of the tilted coordinate density are NOT assumed: they are "
            "proved in the certificate for every bounded measurable mean-zero score.",
            "The final clause is relative to the class of bounded-score affine paths "
            "dP_t = (1 + t g) dP (StatLean's selected-path differentiability on the "
            "bounded-score cone), not to every QMD path.",
        ),
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED",
            functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS",
            notes=(
                "The headline ends in StatLean's own vocabulary: the rendered source is "
                "pathwise differentiable at P relative to the bounded-score affine paths "
                "dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), and the "
                "candidate is the efficient influence function of that pathwise "
                "derivative. Not covered: other paths with the same score, "
                "unbounded-score paths, general QMD paths, restricted models.",
                "Hypotheses of that theorem: PolicyValueLaw, i.e. Kallus and Uehara's "
                "Assumption 1 (bounded density ratio) and Assumption 2 (bounded "
                "rewards); the history sigma-algebras are the coordinate comaps; the "
                "state and state-action laws are dominated by the reference measures; "
                "an integrable envelope for the weighted reward; a non-vanishing "
                "after-action reference density. No per-score premise remains: the "
                "sigma-finiteness of the tilted pushforwards and the positivity of the "
                "tilted coordinate density are proved for every bounded score.",
                "The EIF clause is the one-stage policy-value route's "
                "(policy_value_codegen.body), with the same candidate and "
                "compiled-derivative bindings.",
                "The SOURCE half: the rendered original source is proved "
                "equal to the library's one-stage source, and its derivative along the "
                "affine tilt is proved to be the pairing of the COMPILED representer "
                "with the score.",
                "The coordinate-comap equalities hSsig/hSAsig are assumptions, not "
                "conclusions. PolicyValueLaw's history σ-algebras are abstract and are "
                "not required to be comaps, which is why these appear in the type.",
                "Two stages are NOT covered: the differentiation theorem and the "
                "representer identity exist at horizon two, but the equivalence of the "
                "rendered two-stage source with the library's two-stage source is not "
                "proved.",
            ),
        ),
    )


def trajectory_source_contract(spec: ProblemSpec, candidate: IRNode,
                               derivative: Optional[IRNode] = None
                               ) -> TargetDerivativeContract:
    """Rebuild the trajectory headline with its path conjunct, and four bindings.

    Sharing typed recognition and coordinate spellings does not share the
    proposed theorem text. The SOURCE binding and the headline's ``HasDerivAt``
    conjunct consult no generator, no source-gradient expression and no proof
    lemma: letting the compiled derivative inform the statement of the source
    would defeat the separation the bindings exist to enforce.

    ``derivative`` IS read, and for exactly one purpose: the declared type's
    SECOND CONJUNCT is ``<rendered retained node> =ᵐ[P] candidateRaw …``
    (:func:`retained_derivative_ae_eq_lean`), so the certificate constrains the
    node the derivation actually retained. It is a THEOREM, not a binding,
    because bindings are proved ``intros; rfl`` and this one needs
    ``fSA ≠ 0``.

    A fifth BINDING asserting ``hRepr = <retained node>`` would be
    FALSE by the centring constant (see
    :func:`retained_derivative_ae_eq_lean` for the theorem that is proved). A
    wrong candidate being caught does not constrain the derivative node, and a
    refutation can work only because the pipeline happens to hand the same
    object twice; this conjunct constrains the derivative node itself.

    The first three bindings are the one-stage route's, so a longer horizon is
    DECLINED here with its reason rather than mixed with them. That is a limit
    of this contract, not of :func:`trajectory_source_at`.
    """
    from .routes import TargetDerivativeContract

    stages = source_stages(spec)
    if len(stages) != 1:
        raise LeanRenderError(
            f"the trajectory source renderer is horizon-parameterised, but this contract's "
            f"candidate, derivative and representer bindings are the one-stage route's; a "
            f"{len(stages)}-stage headline must take those three from the route that "
            f"compiled it. The source binding itself is horizon-general")
    if derivative is None:
        raise LeanRenderError(
            "the trajectory source contract requires a separately retained "
            "compiled derivative; the candidate is not a fallback representer")
    # Keep source coordinate/reservation validation without an unused local.
    source_coords(spec)
    spelled = names(spec)
    # The declared type is the ∀-type of `autoeif_source_certificate`, built
    # from the SAME helpers that emit that theorem's signature
    # (`_certificate_extras`, `_certificate_conclusion`). They cannot drift: a
    # declared statement the artifact does not actually prove is precisely what
    # the runner's appended witness exists to catch.
    #
    # The path is spelled `CondExpPath.affinePath`, NOT `PsiDeriv.affinePath`.
    # Both are `P.withDensity (1 + t·s)`, but they are two DIFFERENT
    # declarations: PsiDeriv's takes `Measure Ω` at the ambient instance,
    # CondExpPath's takes `Measure[m₀] Ω` with the σ-algebra explicit. Every
    # theorem this headline instantiates is proved about the CondExpPath one.
    # That they agree is itself proved, not assumed:
    # `TrajectoryPathAdmissibility.condExpPath_eq_psiDeriv`, kernel-checked.
    outer, _inner, _ = _certificate_extras(spec)
    expected = (
        f"∀ {{Ω : Type*}} {_SIG} {_sig(spelled)}\n"
        f"    {_hyp(spelled)}\n"
        f"{outer},\n"
        f"{_certificate_conclusion(spec, derivative)}"
    )
    bindings = (
        candidate_binding(spec, candidate),
        deriv_binding(spec),
        hrepr_binding(spec),
        trajectory_source_binding(spec),
    )
    return TargetDerivativeContract(expected, bindings, ("psiFun",))
