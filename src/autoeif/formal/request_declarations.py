"""Pure scope declarations shared by generation and request checks.

These constructors state each route's conditional/declared/proved boundaries.
They perform no proof generation, source parsing, or certificate inspection.
"""
from .scope import ProofScope


def two_stage_markov_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='PROVED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative of the non-Markov route (one derivation, two models), whose representer is built from the estimand; the compiled derivative is the certificate's starting point, and Ψ → DΨ is not proved in Lean here.", 'The candidate is the PROJECTION of the compiled representer onto T_M2 (λ_1 replaced by μ_1 = E[λ_1 | S1, A1]); Lean proves it lies in T_M2 (`cand3_mem`) and that the projected-away residual (λ_1 − μ_1)(R − q1) is orthogonal to T_M2 (`resid_perp`, from `stage_resid_perp`, DERIVED from the M2 clauses, never assumed), hence it represents the derivative there: candidate_isEIF_of_membership on T_M2.', "Tangent connection PROVED for the tangent set of bounded block tilts: each is the score of a QMD path of laws satisfying the M2 clauses, and the tangent space they generate is the closure of T_M2 (`MarkovMDP.tangent_connection`, inlined). NOT claimed: the maximal tangent set of M2, and that the tilted laws keep the density, overlap and reward-bound hypotheses (they keep the M2 clauses).", 'The law hypotheses are the M2 clauses (JMLR p. 3) and Kallus and Uehara\'s Assumption 1 (η-clause per stage) and Assumption 2 as printed; the μ-clause, every bound and every L² are derived. Theorem 3 does not assume Assumptions 1 and 2 ("Again, we do not assume Assumptions 1 and 2 in the above", JMLR p. 11); the certificate assumes them.', 'Not formalised: that the full-history ratio π^e f012/f0123 equals a σ(S1, A1)-measurable Markov ratio almost surely in general (it needs a disintegration or σ-finite reference measures); the certificate binds the compiled full-history ratio directly, which the projection step does not need to be Markov.', "The candidate is bound almost surely (the derivation's centring atom is the prelude's target by pointwise algebra); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def three_stage_markov_scope(spec, route=None):
    from .routes import _MDP3_SCOPE_NOTES
    return ProofScope(candidate_representation='PROVED', tangent_connection='PROVED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=_MDP3_SCOPE_NOTES)


def ConstantFunctionalFullTangent_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='PROVED_DECLARED_MODEL', notes=("T = ⊤ because the model was DECLARED locally nonparametric; that is the model's definition, not a theorem derived from a structural factorisation.",))


def MARMeanLibraryAdapter_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='DECLARED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('MISSING LEMMA, NAMED. For a target-derivative certificate this route needs (i) `marMeanBounded_Ψ π C Q = marMean_Ψ π Q` for every Q in a neighbourhood of P along a stated path class — not merely at P, which is all `marMeanBounded_Ψ_eq_marMean_Ψ` gives — and (ii) a transfer of `HasDerivAt` / `derivative_spec` across that equality. Neither is proved, so the field is NONE.', "The Lean functional is StatLean's `marMean_Ψ π`, the IPW mean. That it coincides with the declared g-formula estimand rests on the theorem's own `MARPropensity` / `MARRegression` hypotheses, which are model assumptions surfaced in the report.", 'THE PATH CLASS. The derivative that the certificate is stated against is that of the globally clipped extension `marMeanBounded_Ψ π C`, which equals the declared estimand at P under the a.e. bound `h_ipwBddAE` but not along paths that leave the bound. The derivative of the declared functional is therefore established along the QMD paths on which the clip stays inactive.', "The tangent space `marObservedTangent Q r` is built from the coarsening model rather than declared by AutoEIF; the correspondence between it and AutoEIF's declared nonparametric model is not itself proved here, which is why the tangent connection stays `declared`.", "BINDINGS. The coordinate names, the response event, the arm's treatment level and each nuisance's meaning are bound inside the Lean file (`coordOut`, `coordTrt`, `coordCov`, `armLevel`, `armIndicator`, `coordOut_missing`) rather than substituted away in Python. Generating this route for a different arm level makes `armIndicator` false and the certificate fails to compile."))


def NuisanceRepresenterFullTangent_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('The nuisance binders are free functions. The theorem holds for ANY pair satisfying the hypotheses; that these particular ones make h the representer of the declared estimand is checked numerically, not formally.', 'Overlap (π_a ≠ 0) and the centring identity ∫h = ψ are bound inside the theorem as hypotheses.'))


def RepresenterSpannedTangent_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='DECLARED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('The span was DECLARED by the model. Nothing here proves it arose from a structural factorisation, nor that it is the full set of model scores.',))


def ContrastOfArms_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('THE SCOPE IS THE MEET OF THE ARMS. Both arms are representer-only, so the contrast is too. Nothing about composing them repairs the missing Ψ→representer link.', "The treated arm has a stronger library route (`mar_mean_library_adapter`) available in isolation, but it is NOT used here: that theorem lives on StatLean's own measure and observed tangent space, and the contrast lemma requires both arms on the same P and T.", "Overlap (π_a ≠ 0) and each arm's centring identity are bound inside the theorem as hypotheses."))


def FixedReferenceSelectedMean_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Ψ is not defined in Lean for this family, so this route yields no target-derivative certificate: the compiled derivative is the certificate's starting point (docs/trust-model.md), and Ψ → DΨ is not proved in Lean. Concretely it means substituting the representer of a DIFFERENT functional would still yield a certificate the kernel accepts. The run does not certify it: the retained-derivative binding compares the template representer with the compiled derivative and refuses a mismatch; the hash-checked reduction in autoeif.score_calculus.score_action and the numerical layers check the same step. None of these is a Lean proof.", 'The proposition proved is identical for the continuous and discrete covariate instances; the certificates differ only in the bound `referenceMeasure` and `densityTableSha` strings. The continuous instance additionally carries the fixed-measure justification gap recorded in its report; the discrete one does not, because for a discrete covariate the point-mass path is legitimate. Neither fact is established by this certificate — the certificate does not use a point-mass path at all.'))


def ScalarEstimatingEquationThreshold_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('RELATIVE TO THE COMPILED DERIVATIVE −L/A. The representer is built from the score and A is bound to ∂θE_P[U] by hypothesis; the implicit-function step that −L/A is the pathwise derivative of the root is not proved in Lean.', "The candidate's density is spelled as the slope of the CDF and derived from hA inside the proof; no hypothesis equates the candidate's denominator with A."))


def ScalarEstimatingEquationSmooth_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('RELATIVE TO THE COMPILED DERIVATIVE −L/A, with A computed in Lean from hA (polynomial slope, uniqueness of derivatives); the implicit-function step that −L/A is the pathwise derivative of the root is not proved.',))


def OptimalRuleValueStrict_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('Certified relative to the compiled derivative, under the DECLARED unique_argmax_almost_surely. It covers laws with a unique maximiser almost surely, not exceptional laws: there the target has no gradient, which is stated (and not Lean-certified) by autoeif.exceptional_law.',))


def IncrementalPropensityMean_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose propensity (law-dependent policy) term is part of the representer built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.",))


def IncrementalPropensityLongitudinalRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose two propensity (law-dependent policy) terms are part of the representer built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.",))


def ModifiedTreatmentPolicyLongitudinalRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose density ratios and shifted regressions are built from the estimand and the policy tables; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.",))


def StochasticMediationTiltRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose weights, regressions and tilt are built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.",))


def TransportedMediationRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose weights, regressions and centring are built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.",))


def ModifiedTreatmentPolicyMeanRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=('Certified relative to the compiled derivative (the kernel K the prelude takes as given); the analytic lemmas of ModifiedTreatmentPolicyMean.lean are applied through the full-tangent adapter ModifiedTreatmentPolicyEIF.lean.',))


def ShiftedPolicyMeanRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose representer is built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.", "The candidate is bound almost surely (Lean's x/0 = 0 differs on the null set {f(A, L) = 0}); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def StochasticDoseResponseRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose representer is built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.", "The law hypotheses are Kennedy et al.'s own conditions (positivity on the treatment support, a bounded ϖ); domination is derived (DoseLaw.dom), never assumed.", "The candidate is bound almost surely (Lean's x/0 = 0 differs on the null set {f(A, L) = 0}); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def CoxScoreRootRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose representer is built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.", "The Jacobian is not an input: it is Mathlib's derivative of the estimand's score functional, computed from the risk-set definitions (hasDerivAt_scoreFun). The numerator is the distribution derivative along the tilted laws (1 + τs)·P, through the risk-set nuisance derivatives and Fubini (hasDerivAt_tiltScoreFun); the certificate's autoeif_derivative_partials states ⟪hRepr, s⟫ = −∂_τΨ/∂_wΨ for every bounded measurable s (on the log scale, estimand.scale = 'log', ∂_β of β ↦ Ψ(e^β) = w·∂_wΨ, by the chain rule through exp). Only the implicit-function step is not proved.", "The target is the hazard ratio w = e^β by default, NOT the Cox coefficient β: its influence function is w·φ_β. The coefficient β = log w is the 'log' scale, whose certificate is this one composed with the derivative of log (representer hRepr_w / w; Contrast.isEfficientInfluenceFunction_smul).", "The candidate is bound almost surely (Lean's x/0 = 0 differs on the null set {S0(T) = 0}); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def CoxScoreOperatorRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='PROVED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the θ-coordinate on the model's closed tangent space: the derivative is specified on the generators, which are the estimand's declared θ-score and score operator (bound by rfl) and the model's covariate and censoring scores; Ψ → DΨ is not formalised.", "The tangent space is derived from van der Vaart's model in Lean (each generator a QMD score of a submodel; the closed span), with the StatLean complement (closure, QMD sufficient conditions) inlined byte for byte from lean/statlean_ext.", "The candidate is bound almost surely (Lean's x/0 = 0 differs where L0 = 0 inside an observed risk window, a null set); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def PolicyValueRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', tangent_derivation=route._tangent_derivation(spec), candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose representer is built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.", "The law hypotheses are Kallus and Uehara's Assumption 1 (bounded density ratio) and Assumption 2 (bounded rewards) as Kallus and Uehara state them; the bounds the proof uses, the weight's bound and the reward's L² are derived (dom_abs, weight_abs_le, R_abs_le, R_L2), never assumed.", 'Kallus and Uehara\'s efficiency theorems do not assume them ("Note that we do not assume Assumptions 1 and 2 in the above", Kallus and Uehara, JMLR 2020, model M1); the certificate assumes them, so it covers the sub-class of the theorem\'s laws that satisfy both.', "The candidate is bound almost surely (Lean's x/0 = 0 differs on the null set {f_{S,A}(S, A) = 0}); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough.", 'Because the initial-state law is part of P ([initial_state_law]), the initial-value term v_0(S) − ρ^{π^e} is part of the influence function; a known initial-state law is a different estimand and is not certified here.'))


def PolicyValueRoute_two_stage_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='STRUCTURAL', tangent_derivation=route._tangent_derivation(spec), candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative, whose representer is built from the estimand; Ψ → DΨ is the compiler's symbolic step, not proved in this certificate.", "The law hypotheses are Kallus and Uehara's Assumption 1 (its η-clause per stage) and Assumption 2 as Kallus and Uehara state them; the μ-clause, the ratio and cumulative-ratio bounds and every L² are derived (mu_clause, lam_bounds, R_L2), never assumed.", 'Kallus and Uehara\'s Theorem 1 does not assume them ("Note that we do not assume Assumptions 1 and 2 in the above", Kallus and Uehara, JMLR 2020, model M1); the certificate assumes them, so it covers the sub-class of the theorem\'s laws that satisfy both.', "The model is the non-Markov M1 (model 'nmdp'): the factorisation compiler derives its tangent space from the trajectory chain " + ' → '.join(spec.model.observation) + " with every factor free -- all of L²₀(P), at compiler status TANGENT_PROVED (the telescoping identity FactorizedTangent.block_sum_eq_centred, machine-checked in lean/proofs/FactorizedTangent.lean, not part of this certificate). This is NOT the Markov model's efficiency claim: there the same compiled derivative is projected onto a smaller tangent space.", "The candidate is bound almost surely (Lean's x/0 = 0 differs on the null sets {f01 = 0} and {f0123 = 0}); CandidateIF.toL2ZeroMean_eq_of_aeEq makes that exactly enough."))


def DiscountedPolicyValueRoute_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', tangent_connection='PROVED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("Certified relative to the compiled derivative: hRepr is rendered from the derivation's own derivative node (the fixed-point pass's representer before its definitional rewriting) and bound by rfl; it is proved a.s. equal to the prelude's representer, so Ψ → DΨ is the compiler's symbolic step and nothing else is assumed about it.", "The tangent space is derived from the declared model in Lean: every generator is the score of a QMD path through P whose laws satisfy the model's clause (bounded tilts preserve s′ ⟂ r | s, a, and the (s, a)-law for their model M_3b), and the tangent space is their closed span (the StatLean complement inlined byte for byte from lean/statlean_ext). As the prelude states: the tilted laws are checked against the clause(s), not against DiscountedOPELaw's regularity fields (densities, w ≤ C_w, η ≤ C_η).", "The law hypotheses are Kallus and Uehara's (2022) model clauses plus the regularity and overlap conditions (w ≤ C_w, η ≤ C_η, without division); everything the proof uses beyond them is derived.", "The candidate is bound pointwise (it is Kallus and Uehara's (2022) Theorem 3 function, by ring); the compiled derivative almost surely."))


def projected_span_scope(spec, coords):
    from .functional_codegen import functional_block_for
    blk = functional_block_for(spec, " ".join(coords))
    if blk is not None:
        scope = ProofScope(candidate_representation='PROVED', tangent_connection='DECLARED', candidate_membership='PROVED', functional_derivative_lean=blk.scope.functional_derivative_lean, notes=blk.scope.notes + ('T is the span the MODEL DECLARED. Nothing here derives it from a structural factorisation, nor proves it is the full set of model scores.', 'The projection is justified only where the Gram determinant is non-zero; that is a hypothesis of the theorem, not something established here. AutoEIF refuses syntactically dependent generators so the hypothesis cannot be unsatisfiable by construction, but linear independence of distinct coordinates under P is a model assumption.'))
    else:
        scope = ProofScope(candidate_representation='PROVED', tangent_connection='DECLARED', candidate_membership='PROVED', functional_derivative_lean='NONE', notes=("No Lean definition of Ψ is encoded for this estimand family, so this route yields no target-derivative certificate. The compiled representer h is the compiler's output (docs/trust-model.md), checked numerically, not proved in Lean.", 'T is the span the MODEL DECLARED.', 'The Gram determinant is assumed non-zero.'))
    return scope


def retained_projection_codegen_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', candidate_membership='PROVED', tangent_connection='DECLARED', functional_derivative_lean='NONE', notes=("EIF relative to the declared retained-block tangent geometry. The compiler's Ψ → DΨ step is not proved in Lean here; model-score attainability is assumed rather than Lean-proved.",))


def dag_projection_codegen_scope(spec, route=None):
    return ProofScope(candidate_representation='PROVED', candidate_membership='PROVED', tangent_connection='DECLARED', functional_derivative_lean='NONE', notes=("CONDITIONAL certificate: EIF relative to the DECLARED DAG tangent geometry (span of the free factors' blocks B(v | pa(v))) and conditional on the declared independences, which are hypotheses of the Lean theorem. Not a full-model efficiency claim: score attainability is not proved. The compiler's Ψ → DΨ step is not proved in Lean here.",))
