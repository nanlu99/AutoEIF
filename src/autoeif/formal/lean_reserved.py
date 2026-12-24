"""Identifiers a generated certificate uses itself (derived; do not edit).

Written by ``scripts/derive_lean_reserved.py`` from the generators'
own text; see :mod:`autoeif.formal.lean_names`. ``TOKENS`` are the Lean
tokens that parse as keywords; ``NAMES`` the plain identifiers of each
proof route's certificate; ``FUNCTIONS`` the nuisance functions and
parameters that certificate names itself; ``FAMILIES`` its numbered
identifiers (``hk0``, ``hk1``, ...) as patterns.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, Pattern, Tuple


def _words(text: str) -> FrozenSet[str]:
    return frozenset(text.split())


TOKENS: FrozenSet[str] = _words(
    """
    GL PiType Prop Sort StateRefT Type _ abbrev add_aesop_rules add_decl_doc alias
    assert_not_exists assert_not_imported assumeInstancesCommuteDummy at attribute axiom bif
    binder_predicate break builtin_dsimproc builtin_dsimproc_decl builtin_grind_propagator
    builtin_initialize builtin_simproc builtin_simproc_decl by by_elab calc catch class
    coinductive coinductive_fixpoint continue dbg_trace declare_aesop_rule_sets
    declare_bitwise_int_theorems declare_bitwise_uint_theorems declare_command_config_elab
    declare_config_elab declare_config_getter declare_eval_bin declare_eval_bin_bitwise
    declare_eval_bin_bool_pred declare_int_theorems declare_simp_like_tactic
    declare_sint_simprocs declare_syntax_cat declare_uint_simprocs declare_uint_theorems
    decreasing_by def deprecate deprecated_module deriving do docs_to_verso dsimproc
    dsimproc_decl elab elab_rules elab_stx_quot else end erase_aesop_rules eval_prec eval_prio
    example exists export extend_docs extends finally for forall from fun generalizing
    grind_annotated grind_pattern grind_propagator guard_min_heartbeats have haveI hiding if
    import in include include_str inductive inductive_fixpoint inferInstanceAs infix infixl
    infixr init_grind_norm init_quot initialize initialize_simps_projections
    insert_to_additive_translation instance irreducible_def kerodon leading_parser lemma let
    letI let_delayed let_expr let_fun let_impl_detail let_tmp library_note library_note2 local
    logNamedError logNamedErrorAt logNamedWarning logNamedWarningAt macro macro_rules match
    match_expr matches max_prec meta mk_iff_of_inductive_prop mod_cast mut mutual namespace
    nat_lit no_index nofun nomatch noncomputable nonrec norm_cast_add_elim notation notation3
    omit opaque open partial partial_fixpoint postfix prefix private proof_wanted protected
    public recommended_spelling register_builtin_option register_error_explanation
    register_grind_attr register_hint register_label_attr register_linter_set register_option
    register_parser_alias register_simp_attr register_tactic_tag renaming repeat reprove return
    run_cmd run_elab run_meta says scoped seal section set_library_suggestions set_option show
    show_panel_widgets show_term show_term_elab simproc simproc_decl sorry stacks structure sudo
    suffices suppress_compilation syntax tactic_alt tactic_extension tactic_name tactic_tag
    termination_by test_extern then theorem throwError throwErrorAt throwNamedError
    throwNamedErrorAt to to_dual_insert_cast to_dual_insert_cast_fun trailing_parser try
    unif_hint universe unless unsafe unseal unset_option unsuppress_compilation until using
    variable variables whatsnew where while with with_annotate_term with_weak_namespace
    without_expected_type
    """)

NAMES: Dict[str, FrozenSet[str]] = {
    "constant_functional_full_tangent": _words(
        """
        AsymptoticStatistics AutoEIF CandidateIF Core EIF ENNReal Generated Hilbert
        IsEfficientInfluenceFunction IsProbabilityMeasure MeasurableSpace Measure MeasureTheory
        P Pathwise PathwiseDifferentiableAt StatLean Submodule Subtype T Type _ apply
        autoeif_certificate axioms by candidate candidate_isEIF_of_full_tangent def derivative
        derivative_is_zero derivative_spec end ext fun g h import intro mean_zero namespace
        noncomputable open print raw refine rfl rw scoped simp theorem variable where
        """),
    "contrast_of_arms": _words(
        """
        AsymptoticStatistics AutoEIF CandidateIF ContinuousLinearMap Contrast Core EIF ENNReal
        Function Generated Hilbert InnerProductSpace Integrable IsEfficientInfluenceFunction
        IsProbabilityMeasure LinearMap Lp MeasurableSpace Measure MeasureTheory MemLp P Pathwise
        Pi StatLean Submodule Type _ ae_eq all_goals apply at ate_raw_ae_eq autoeif_certificate
        axioms by candidateATE candidate_isEIF_of_full_tangent coeFn_smul coeFn_sub coeFn_toLp
        coe_subtype comp comp_apply def done else end exact ext field_simp filter_upwards first
        from fun g h have hb hbin hc hcoe hcompl hg hind hint hmem hsub if import inner innerSL
        innerSL_apply_apply inner_sub_left integrable integrable_const integral_congr_ae
        integral_sub intro isEfficientInfluenceFunction_sub levelControl levelTreated
        levels_distinct linarith mean_zero memLp_const mem_ker namespace noncomputable norm_num
        only open print property raw rcases real_inner_smul_left refine rfl ring rw scoped show
        simp simpa smul_apply smul_eq_mul sub subC subC_raw sub_apply subtypeL symm then theorem
        toLp trans try using variable where with
        """),
    "cox_score_root": _words(
        """
        Analysis AsymptoticStatistics AutoEIF Basic Bochner Calculus CandidateIF
        ContinuousLinearMap Core CoxLaw CoxScoreRoot Deriv EIF ENNReal Eventually Filter
        Function Generated Hilbert Integral IsEfficientInfluenceFunction IsProbabilityMeasure M
        Mathlib Measurable MeasurableSpace Measure MeasureTheory MemLp P ParametricIntegral
        Pathwise Pow Prod SpecialFunctions StatLean Submodule Tg Type _ _root_ ae_eq
        autoeif_certificate autoeif_derivative_partials axioms by candidate candidate_raw_ae_eq
        comp congrFun cox_score_root_isEIF def deriv derivCLM deriv_scoreFun dsimp end exact
        filter_upwards fun funext h hL hRepr hRepr_eq hRepr_integral hRepr_memLp have hc hd hh
        hs hsb import innerSL integral_congr_ae jacobian mean_zero namespace noncomputable
        of_forall only open print printed_fraction_ae_eq raw refine representer_ift_binding rho
        ring rw s scoped scoreFun scoreU simp subtypeL symm theorem tiltScoreFun toLp toLp_congr
        trans try unfold variable where with zpow_neg zpow_ofNat zpow_one
        """),
    "expression_representer_full_tangent": _words(
        """
        AsymptoticStatistics AutoEIF CandidateIF ContinuousLinearMap Core EIF ENNReal Function
        Generated Hilbert Integrable IsEfficientInfluenceFunction IsProbabilityMeasure LinearMap
        Lp MeasurableSpace Measure MeasureTheory MemLp P Pathwise Pi StatLean Submodule T Type _
        add apply autoeif_certificate axioms by candidate candidate_coe
        candidate_isEIF_of_full_tangent coeFn_smul coeFn_sub coeFn_toLp coe_subtype comp
        comp_apply const_mul def deriv eif_clause end exact ext filter_upwards from fun funext g
        h hRepr have hcanon hcoe hform hg hh hint hmem import inner innerSL innerSL_apply_apply
        inner_sub_left integrable integrable_const integral_add integral_const
        integral_const_mul integral_sub intro mean_zero memLp_const mem_ker namespace
        noncomputable norm_num only open print probReal_univ property raw real_inner_smul_left
        refine rfl ring rw scoped show simp simpa smul_apply smul_eq_mul sub sub_apply subtypeL
        theorem toLp try using variable where with
        """),
    "expression_target_derivative_full_tangent": _words(
        """
        AbsolutelyContinuous Add Analysis AsymptoticStatistics AutoEIF Basic BigOperators
        Bochner BoundedScorePath Calculus CandidateIF CondExpPath ConditionalExpectation
        Constructions ContinuousLinearMap Core Data Deriv Dirac EIF ENNReal Eventually
        FactorsThrough Filter Fin Fintype Function Generated HasDerivAt Hilbert Injective
        Integrable Integral Inv IsEfficientInfluenceFunction IsProbabilityMeasure K LinearMap
        LiteralFixedReferenceSource Lp M MassMethod Mathlib Matrix Measurable MeasurableSpace
        Measure MeasureTheory MemLp Mul NondominatedPathwise
        NondominatedPathwiseDifferentiableAt NondominatedTangent Nonempty P ParametricIntegral
        Pathwise Pi Pow PsiDeriv PullOut Q Real SelectedMeanPath SelectedMeanRepresenter
        SelectedReferenceGradient Set Slope StatLean Submodule SumMeasure T Tactic Type
        VecNotation WithDensity _ abs_mul abs_nonneg abs_of_nonneg add add_zero
        aestronglyMeasurable affinePath affinePath_isProbabilityMeasure affinePath_zero
        all_goals and_of_imp apply at autoeif_certificate axioms boundedScoreCone by by_cases cM
        calc candidate candidate_coe candidate_isEIF_of_full_tangent candidate_raw_ae_hRepr
        candidate_raw_ae_source candidate_raw_eq classical coeFn_smul coeFn_sub coeFn_toLp
        coe_subtype comap comap_le comp comp_apply congrArg congrFun congr_deriv
        cons_val_fin_one cons_val_succ cons_val_zero const_mul coordinateFiber def deriv
        deriv_apply_eq_integral derivative dsimp eif_clause else end exact ext field_simp
        filter_upwards fin_cases first from fun fun_mul fun_sub funext g h hI hM hR hRepr
        hRepr_ae_source hRepr_eq_source hRepr_memLp hX hasDerivAt_selectedMean_affine
        hasDerivAt_selectedReferenceMean have hb hbound hc hcMpos hcanon hcbdd hcmeas hcoe
        hcsint hcszero hd he hform hg hgb hh hhigh hi hint hintegrable hlisted hlow hmeas hmem
        hoff hone hp hpd hpositive hr hrep hs hsecond hsi hsint hsmean hsnorm hsplit ht hu hup
        hweight hzero i if import in inferInstance inner innerSL innerSL_apply_apply
        inner_sub_left inner_toLp_eq_integral integrable integrable_const integrable_mul_bounded
        integrable_of_bounded integral_add integral_congr_ae integral_const integral_const_mul
        integral_mul_const integral_selectedEventGradient_eq_zero integral_sub intro
        isEIF_relative_to_boundedScorePaths ite j lt_of_lt_of_le mean_zero
        measurableSet_coordinateFiber measurableSet_eq_fun measurable_const memLp_congr_ae
        memLp_const mem_ker mem_singleton_iff mem_top mpr mul mul_bdd mul_const
        mul_le_mul_of_nonneg_right namespace ne_of_gt noncomputable norm_eq_abs norm_num o
        obtain of_forall one_div_pos one_mul only open pow preimage print probReal_univ property
        psiFun psiFun_derivative_is_hRepr_inner psiFun_eq_selectedReferenceMean
        psiFun_hasDerivAt psiFun_representer psiFun_source_binding psiMean
        psiMean_hasDerivAt_affine raw real_inner_smul_left referenceDensity
        referenceDensity_at_level referenceDensity_off_levels refine rfl ring rw rwa s scoped
        selectedEventGradient selectedEventGradient_off_levels selectedEventGradient_on_level
        selectedMean_rate_eq_score selectedMean_representer_integrable_mean
        selectedReferenceMean selectedSetGradient selectedSetGradient_memLp selectedSetMean
        selector_bounds show simp simp_rw simpa skip smul_apply smul_eq_mul sourceCenter
        sourceGradient sourceGradient_integrable sourceGradient_mean_zero sourceLevels
        sourceLevels_injective sourceUncentered sourceUncentered_integrable_mean sourceWeights
        sourceWeights_nonneg sourceWeights_sum source_integrable source_positivity split_ifs
        stronglyMeasurable sub sub_apply subtypeL sum_univ_succ sum_univ_zero symm t
        tangentSpace then theorem toLp trans try using v variable weightedSelectedSetMean where
        with withDensity_absolutelyContinuous zpow_neg zpow_ofNat
        """),
    "fixed_reference_selected_mean": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation
        ContinuousLinearMap Core EIF ENNReal FixedReferenceMean Function Generated Hilbert
        IsEfficientInfluenceFunction IsProbabilityMeasure Lp Mathlib MeasurableSpace Measure
        MeasureTheory MemLp P Pathwise PullOut Real StatLean String StronglyMeasurable Submodule
        T Type _ apply autoeif_certificate axioms by candidate candidate_coe
        candidate_isEIF_of_full_tangent coeFn_toLp coe_subtype comp comp_apply counting def
        densityTableSha deriv eX eif_clause else end exact ext filter_upwards from fun funext g
        h hRbin hRef hRepr hRepr_factor hRepr_memLp_and_mean hRm hRySM hWm have hb hbnd hcoe
        hepos hepsilon hfac hfact hform hind hm hnuis hpos hratio hwm hym if import inner
        innerSL innerSL_apply_apply intro key m mean_zero mul namespace noncomputable norm_num
        only open pX print raw rcases referenceMeasure refine resid rfl ring rw scoped show simp
        subtypeL then theorem toLp try variable weight_abs_le
        weighted_residual_memLp_and_mean_zero wgt where with
        """),
    "incremental_propensity_longitudinal": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core D_pos Dd EIF
        ENNReal Eventually Filter Function Generated Hilbert IncrementalPropensityLongitudinal
        IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib MeasurableSpace Measure
        MeasureTheory MemLp P Pathwise PullOut Real Rt StatLean Submodule T Type Vt Wt _ _root_
        add_zero ae_eq at autoeif_certificate axioms by candidate candidateRaw
        candidate_memLp_and_mean_zero candidate_raw_ae_eq candidate_raw_eq candidate_split comp
        congrFun def delta_pos deriv derivCLM end exact field_simp fun funext generalize h hL
        hRepr hRepr_eq hRepr_memLp have hc hd hh import incremental_propensity_two_stage_isEIF
        innerSL integral_congr_ae mean_zero mul_one mul_zero namespace ne_of_gt noncomputable
        of_forall one_mul only open print psi raw rcases ring rw scoped show simp sub_self
        sub_zero subst subtypeL symm theorem toLp toLp_congr trans variable where with zero_add
        zero_mul
        """),
    "incremental_propensity_mean": _words(
        """
        A_binary AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core
        D_pos Dd EIF ENNReal Eventually Filter Function Generated Hilbert IPSILaw
        IncrementalPropensity IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib
        MeasurableSpace Measure MeasureTheory MemLp P Pathwise PullOut Real StatLean Submodule T
        Type _ _root_ ae_eq at autoeif_certificate axioms by candidate candidateRaw
        candidateRaw_at_one candidate_memLp_and_mean_zero candidate_raw_ae_eq candidate_raw_eq
        chain comp congrFun dd def delta_pos deriv derivCLM done end exact field_simp first fun
        funext generalize h hA hD hDdef hL hRepr hRepr_eq hRepr_memLp have hc hd hh import
        incremental_propensity_isEIF innerSL integral_congr_ae mX mXA mean_zero namespace
        ne_of_gt noncomputable of_forall only open pi_unit plug print psi raw rcases ring
        ring_nf rw scoped show simp subst subtypeL symm theorem toLp toLp_congr trans variable
        where whole_candidate_at_one with
        """),
    "mar_mean_library_adapter": _words(
        """
        AsymptoticStatistics AutoEIF Bool C CandidateIF Core EIF Examples Generated Hilbert
        Integrable IsEfficientInfluenceFunction IsMarkovKernel IsProbabilityMeasure Kernel
        LinearMap Lp MARMean MARObs MARPropensity MARRegression MARResponseKernel MARVariance
        Measurable MeasurableSpace Measure MeasureTheory MemLp P Pathwise Pi ProbabilityTheory Q
        StatLean Subtype Type X _ add_apply apply armComplement armIndicator
        armIndicator_at_armLevel armLevel autoeifRaw autoeif_certificate autoeif_eq_statlean
        axioms by candidate cases coeFn_add coeFn_smul coeFn_toLp compiled_derivative_agrees
        congr coordCov coordOut coordOut_missing coordTrt coordTrt_binary def derivative done
        eif_clause else end exact ext false field_simp filter_upwards first from fun funext g h
        hEIF hInt_weight hLp hLp_bm hLp_coar hLp_ipw hProp hReg hReprMAR hReprMAR_eq hVar
        h_ipwBddAE h_ipwMeas have hg hh hm_int hmem hsplit if import in ind inner inner_add_left
        m marMeanBounded_pathwise marMean_coarseningScore marMean_eif marMean_eifCandidate
        marMean_eif_mean_zero marMean_ipwRep marMean_isEIF marObsMeasure marObservedTangent
        mean_zero memLp_const mem_ker namespace noncomputable norm_num o only open print
        property r raw real_inner_smul_left rfl ring rw ry show simp simpa smul_apply
        smul_eq_mul then theorem toLp using variable where with x
        """),
    "modified_treatment_policy_longitudinal": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core EIF ENNReal
        Eventually Filter Function Generated Hilbert IsEfficientInfluenceFunction
        IsProbabilityMeasure Mathlib MeasurableSpace Measure MeasureTheory MemLp
        ModifiedTreatmentPolicyLongitudinal P Pathwise PullOut Real StatLean Submodule T Type _
        _root_ add_neg_cancel add_zero ae_eq at autoeif_certificate axioms by candidate
        candidateRaw candidate_memLp_and_mean_zero candidate_raw_ae_eq candidate_raw_eq
        candidate_split comp congrFun def deriv derivCLM end exact field_simp fun funext
        generalize h hL hRepr hRepr_eq hRepr_memLp have hc hd hh import innerSL
        integral_congr_ae mean_zero modified_treatment_policy_two_stage_isEIF mpr mul_one
        mul_zero namespace ne_of_gt neg_add_cancel noncomputable of_forall one_mul only open
        pow_two print psi raw rcases ring rw scoped show simp sub_ne_zero sub_self sub_zero
        subtypeL symm theorem toLp toLp_congr trans try variable where with zero_add zero_mul
        """),
    "modified_treatment_policy_mean": _words(
        """
        AsymptoticStatistics AutoEIF Basic Bochner CandidateIF ConditionalExpectation Core EIF
        ENNReal Eventually Filter Fin Function Generated Hilbert Integral
        IsEfficientInfluenceFunction IsProbabilityMeasure MTPLaw Mathlib Matrix MeasurableSpace
        Measure MeasureTheory MemLp ModifiedTreatmentPolicyEIF ModifiedTreatmentPolicyMean P
        Pathwise PullOut Real StatLean Submodule T Type _ _root_ a ae_eq at autoeif_certificate
        axioms by candidate candidateIF candidate_raw_ae_eq candidate_raw_eq comp congrFun
        cons_val_one cons_val_zero dPol def deriv derivCLM done else end exact fAL field_simp
        fin_cases first fun funext generalize h hA hL hRepr hRepr_eq hRepr_memLp have hc hd
        head_cons hh hlaw hne hpos if import innerSL integral_congr_ae kernel l m mSub mean_zero
        mtp_isEIF namespace noncomputable of_forall only open print ratio ratioAt raw regAt
        regShift rfl ring_nf rw scoped shiftedMass simp subtypeL sum_univ_succ symm target
        target_eq_sum then theorem toLp toLp_congr trans variable where
        """),
    "nuisance_representer_full_tangent": _words(
        """
        AsymptoticStatistics AutoEIF CandidateIF ContinuousLinearMap Core EIF ENNReal Function
        Generated Hilbert Integrable IsEfficientInfluenceFunction IsProbabilityMeasure LinearMap
        Lp MeasurableSpace Measure MeasureTheory MemLp P Pathwise Pi StatLean Submodule T Type _
        apply autoeif_certificate axioms by candidate candidate_coe
        candidate_isEIF_of_full_tangent coeFn_smul coeFn_sub coeFn_toLp coe_subtype comp
        comp_apply def deriv else end exact ext field_simp filter_upwards from fun funext g h
        hRepr have hcentre hcoe hform hg hh hint hmem if import inner innerSL
        innerSL_apply_apply inner_sub_left integrable integrable_const integral_sub intro
        mean_zero memLp_const mem_ker namespace noncomputable norm_num only open print property
        raw raw_eq real_inner_smul_left refine rfl ring rw scoped show simp simpa smul_apply
        smul_eq_mul sub sub_apply subtypeL then theorem toLp try using variable where with
        """),
    "optimal_rule_value_strict": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core EIF ENNReal
        Function Generated Hilbert IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib
        MeasurableSpace Measure MeasureTheory MemLp P Pathwise PullOut Real SelectedMaximum
        SelectedMaximumLaw StatLean Submodule T Type _ _root_ ae_eq autoeif_certificate axioms
        by candidate candidateRawStrict candidateStrict candidate_raw_ae_eq comp def deriv
        derivCLM else end eps_pos exact exfalso field_simp filter_upwards first fun funext h hL
        hRepr hReprStrict hRepr_ae_eq hRepr_ae_eq_strict hRepr_eq_strict hRepr_memLp hUnique
        have hc hd hh if import innerSL integral_congr_ae linarith lt_of_lt_of_le mSub max
        max_comm mean_zero namespace ne_of_gt noncomputable only open plugIn print psi raw
        residualTerm rw scoped selected_maximum_isEIF_strict_convention simp split_ifs
        strictStep subtypeL symm then theorem toLp toLp_congr trans variable where with
        """),
    "projected_spanned_tangent": _words(
        """
        Add Analysis AsymptoticStatistics AutoEIF Calculus CandidateIF ContinuousLinearMap Core
        Deriv EIF ENNReal Eventually Filter Function Generated HasDerivAt Hilbert
        InnerProductSpace Integrable IsEfficientInfluenceFunction IsProbabilityMeasure Lp M
        Mathlib Measurable MeasurableSpace Measure MeasureTheory MemLp Mul P Pathwise Projection
        PsiDeriv Q Set StatLean Submodule T Type _ addC_raw affinePath at autoeif_certificate
        axioms b by candidate candidate_eq_combo candidate_mem candidate_raw_eq coe_subtype
        combo comp comp_apply congrFun def deriv deriv_apply end exact fun funext g hCentred hDD
        hM hRepr have hb hdet hf hform hg hgs hh hint hs import innerSL innerSL_apply_apply
        inner_candidate inner_smulC_left integrable integrable_const integral_sub intro
        isEIF_of_normal_equations linear_combination mean_zero memLp_const mem_singleton_iff
        namespace noncomputable norm_num normal_equations of_forall only open print
        projected_norm_le projection_does_not_increase_variance psiFun
        psiFun_derivative_is_hRepr_inner psiFun_hasDerivAt psiFun_representer
        psiMean_hasDerivAt_affine raw residual_orthogonal rfl ring rw s scoped simp smulC
        smulC_raw smul_mem span sub subset_span subst subtypeL t theorem toLp try variable where
        """),
    "representer_full_tangent": _words(
        """
        Add Analysis AsymptoticStatistics AutoEIF Basic Calculus CandidateIF
        ConditionalExpectation ContinuousLinearMap Core Deriv EIF ENNReal Function Generated H
        HasDerivAt Hilbert Integrable Inv IsEfficientInfluenceFunction IsProbabilityMeasure
        LinearMap Lp M Mathlib Measurable MeasurableSpace Measure MeasureTheory MemLp Mul P
        Pathwise Pi PsiDeriv Q StatLean Submodule T Type _ add affinePath affinePath_zero apply
        at autoeif_certificate axioms by candidate candidate_coe candidate_isEIF_of_full_tangent
        coeFn_smul coeFn_sub coeFn_toLp coe_subtype comp comp_apply congr_deriv const_mul dA dB
        def deriv eif_clause else end exact ext field_simp filter_upwards from fun fun_add
        fun_div fun_mul funext g h hM hRepr have hb hcanon hcoe hd hden hform hg hgs hh hint
        hmem hs hsint hsmean hsplit if import inner innerSL innerSL_apply_apply inner_sub_left
        integrable integrable_const integral_add integral_const integral_const_mul integral_sub
        intro mean_zero memLp_const mem_ker namespace noncomputable norm_num only open print
        probReal_univ property psiDen psiDen_hasDerivAt psiFun psiFun_derivative_is_hRepr_inner
        psiFun_hasDerivAt psiFun_representer psiIterated psiIterated_hasDerivAt_affine psiMean
        psiMean_hasDerivAt_affine psiNum psiNum_hasDerivAt raw real_inner_smul_left refine rfl
        ring rw s scoped show simp simpa smul_apply smul_eq_mul sub sub_apply subtypeL t then
        theorem toLp try using variable where with
        """),
    "representer_spanned_tangent": _words(
        """
        AsymptoticStatistics AutoEIF CandidateIF ContinuousLinearMap Core EIF ENNReal Eventually
        Filter Function Generated Hilbert Integrable IsEfficientInfluenceFunction
        IsProbabilityMeasure LinearMap Lp MeasurableSpace Measure MeasureTheory MemLp P Pathwise
        Pi StatLean Submodule T Type _ apply autoeif_certificate axioms by candidate
        candidate_coe candidate_eq_gen candidate_isEIF_of_membership coeFn_smul coeFn_sub
        coeFn_toLp coe_subtype comp comp_apply def deriv end exact ext filter_upwards from fun
        funext g gen h have hcoe hform hg hint hmem import inner innerSL innerSL_apply_apply
        inner_sub_left integrable integrable_const integral_sub intro mean_zero memLp_const
        mem_ker mem_span_singleton_self namespace noncomputable norm_num of_forall only open
        print property raw real_inner_smul_left refine rfl ring rw scoped show simp simpa
        smul_apply smul_eq_mul span sub sub_apply subtypeL theorem toLp using variable where
        with
        """),
    "retained_chain_projection_geometry": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core EIF ENNReal
        Eventually Filter Finset Function Generated Hilbert InnerProductSpace Integrable
        IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib MeasurableSpace Measure
        MeasureTheory MemLp Monotone P Pathwise PullOut Real RetainedBlockProjection StatLean
        StronglyMeasurable Submodule T Type _ ae_eq all_goals at autoeif_certificate axioms
        blockCandidate by candidate candidate_raw_ae_eq comap comp condExp_bot
        condExp_const_add_ae condExp_of_stronglyMeasurable congrFun const_mul def deriv done
        dsimp else end exact filter_upwards filtration first fun funext g hCandidate hInt hMeas
        hRepr have hcanon heq hform hh hj hle hmono hp hrepr htop if import inferInstance
        innerSL integrable integrable_const integral_add integral_congr_ae integral_const
        integral_const_mul intro j le_rfl mean_zero mem_range namespace noncomputable norm_num
        of_forall omega only open print probReal_univ raw retainedCandidate retainedGenerators
        retainedIndices retained_projection_isEIF rfl ring rw scoped simp smul_eq_mul span
        subtypeL symm tangent then theorem toLp trans try variable where with
        """),
    "scalar_estimating_equation_smooth": _words(
        """
        A Add Analysis AsymptoticStatistics AutoEIF Calculus CandidateIF ContinuousLinearMap
        Core Deriv EIF ENNReal Function Generated HasDerivAt Hilbert InnerProductSpace
        Integrable IsEfficientInfluenceFunction IsProbabilityMeasure Lp Mathlib MeasurableSpace
        Measure MeasureTheory MemLp Mul P Pathwise Pi Pow StatLean Submodule T Type _ add
        add_apply apply at autoeif_certificate axioms by candidate candidate_coe
        candidate_isEIF_of_full_tangent candidate_raw_eq coeFn_toLp coe_subtype comp comp_apply
        congr congrFun const_mul convert def deriv done dscoreU dscore_integral end exact
        exfalso ext field_simp filter_upwards first from fun funext g h hA hAv hE hRepr
        hasDerivAt_const hasDerivAt_pow have hcoe hfun hh hpoly hroot import inner innerSL
        innerSL_apply_apply integrable_const integral_add integral_const integral_const_mul
        integral_div integral_neg intro linarith mean_zero mul_const namespace noncomputable
        norm_num one_mul only open print probReal_univ push_cast raw refine rfl ring rw scoped
        scoreU score_integral show simp slope_value smul_eq_mul split_ifs subtypeL t theorem
        toLp try unique using variable where with
        """),
    "scalar_estimating_equation_threshold": _words(
        """
        A Add Analysis AsymptoticStatistics AutoEIF Calculus CandidateIF ContinuousLinearMap
        Core Deriv EIF ENNReal Eventually Filter Function Generated HasDerivAt Hilbert
        InnerProductSpace Integrable IsEfficientInfluenceFunction IsProbabilityMeasure Lp
        Mathlib Measurable MeasurableSpace Measure MeasureTheory MemLp Mul P Pathwise StatLean
        Submodule T Type _ _root_ aestronglyMeasurable apply autoeif_certificate axioms by
        candidate candidate_coe candidate_isEIF_of_full_tangent candidate_raw_eq cdf_hasDerivAt
        cdf_slope coeFn_toLp coe_subtype comp comp_apply congrFun const_mul convert def deriv
        done else end exact exfalso ext field_simp filter_upwards first from fun funext g h hA
        hG hRepr hY have hcoe hd hfun hh hint hm hroot if import inner innerSL
        innerSL_apply_apply integrable integrable_const integral_add integral_const_mul
        integral_div integral_neg intro ite le_top linarith mean_zero measurableSet_le
        measurable_const memLp_top_of_bound namespace noncomputable of_forall only open print
        raw refine rfl rw scoped scoreU show simp split_ifs sub sub_const subtypeL t then
        theorem toLp using variable where with
        """),
    "selected_composition_core": _words(
        """
        Add Analysis AsymptoticStatistics AutoEIF Basic Bochner Calculus CandidateIF
        ConditionalExpectation ContinuousLinearMap Core Deriv EIF ENNReal Function Generated
        Hilbert Integrable Integral Inv IsEfficientInfluenceFunction IsProbabilityMeasure Lp
        Mathlib Measurable MeasurableSpace Measure MeasureTheory MemLp Mul P ParametricIntegral
        Pathwise Pow PullOut Q Real SelectedMeanRepresenter StatLean Submodule T Tactic Type _
        add all_goals apply axioms by candidate candidate_coe candidate_isEIF_of_full_tangent
        candidate_raw_ae_hRepr candidate_raw_ae_source coeFn_toLp coe_subtype comap comap_le
        comp comp_apply const_mul def deriv dsimp eif_clause else end exact ext field_simp
        filter_upwards from fun g hR hRepr hRepr_ae_source have hb hh if import inferInstance
        inner innerSL innerSL_apply_apply integrable_const integral_add integral_congr_ae
        integral_const_mul integral_mul_const integral_sub intro ite lt_of_lt_of_le mean_zero
        measurableSet_eq_fun measurable_const memLp_congr_ae mpr mul_const namespace ne_of_gt
        noncomputable norm_num only open print psiFun raw refine rfl ring rw scoped
        selectedMean_representer_integrable_mean show simp simpa sourceCenter sourceGradient
        sourceGradient_integrable sourceGradient_mean_zero sourceUncentered
        sourceUncentered_integrable_mean split_ifs sub subtypeL symm then theorem toLp trans try
        using variable where with zpow_neg zpow_ofNat
        """),
    "shifted_policy_mean": _words(
        """
        AsymptoticStatistics AutoEIF Basic Bochner CandidateIF ConditionalExpectation
        ContinuousLinearMap Core EIF ENNReal Eventually Filter Function Generated Hilbert
        Integral IsEfficientInfluenceFunction IsProbabilityMeasure Lebesgue Mathlib
        MeasurableSpace Measure MeasureTheory MemLp P Pathwise Prod PullOut Real SFinite
        ShiftLaw ShiftedPolicyMean StatLean Submodule T Type _ _root_ ae_density_pos ae_eq
        autoeif_certificate axioms by candidate candidateRaw candidate_memLp_and_mean_zero
        candidate_raw_ae_eq comp congrFun def deriv derivCLM end exact fAL filter_upwards fun
        funext h hL hRepr hRepr_eq hRepr_memLp have hc hd hh hne import innerSL
        integral_congr_ae linear_combination m mSub mean_zero namespace noncomputable obs_delta
        of_forall only open print ratio ratioAt raw regAt regShift ring rw scoped
        shifted_policy_mean_isEIF show simp subtypeL symm target theorem toLp toLp_congr trans
        variable where with
        """),
    "stochastic_dose_response": _words(
        """
        AsymptoticStatistics AutoEIF Basic Bochner CandidateIF CompareExp ConditionalExpectation
        ContinuousLinearMap Core DoseLaw EIF ENNReal Eventually Filter Function Generated
        Hilbert Integral IsEfficientInfluenceFunction IsProbabilityMeasure Lebesgue LpSeminorm
        Mathlib MeasurableSpace Measure MeasureTheory MemLp P Pathwise Prod PullOut Real SFinite
        StatLean StochasticDoseResponse Submodule T TA TL Type WithDensity _ _root_
        ae_density_pos ae_eq autoeif_certificate axioms by candidate candidateRaw
        candidate_memLp_and_mean_zero candidate_raw_ae_eq comp congrFun def deriv derivCLM end
        exact fA fAL fL filter_upwards fun funext h hL hRepr hRepr_eq hRepr_memLp have hc hd hh
        hne import innerSL integral_congr_ae linear_combination m mSub mean_zero namespace
        noncomputable of_forall only open print raw regAt ring rw scoped simp
        stochastic_dose_isEIF subtypeL symm target theorem toLp toLp_congr trans variable weight
        weightAt where with
        """),
    "stochastic_mediation_tilt": _words(
        """
        A_binary AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core
        D_pos E EIF ENNReal Eventually Filter Function G Generated Hilbert
        IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib MeasurableSpace Measure
        MeasureTheory MemLp P Pathwise PullOut Real StatLean StochasticMediationTilt Submodule T
        TiltLaw Type _ _root_ add_neg_cancel add_zero ae_eq at autoeif_certificate axioms bA by
        candidate candidateRaw candidate_memLp_and_mean_zero candidate_raw_ae_eq
        candidate_raw_eq candidate_split comp congrFun def deriv derivCLM eA e_pos end eps_pos
        exact field_simp fun funext g_pos generalize h hD hE hG hL hRepr hRepr_eq hRepr_memLp
        have hc hd he hep heq hg hh hp hq import innerSL integral_congr_ae le linarith mean_zero
        mpr mul_one mul_zero namespace ne_of_gt neg_add_cancel noncomputable of_forall one_mul
        only open pow_two print psi raw rcases ring ring_nf rw scoped show simp
        stochastic_mediation_tilt_isEIF sub_ne_zero sub_self sub_zero subtypeL symm theorem toLp
        toLp_congr trans try variable where with zero_add zero_mul
        """),
    "trajectory_policy_value": _words(
        """
        AsymptoticStatistics AutoEIF Basic CandidateIF ConditionalExpectation Core EIF ENNReal
        Eventually Filter Function Generated Hilbert IsEfficientInfluenceFunction
        IsProbabilityMeasure Mathlib MeasurableSpace Measure MeasureTheory MemLp P Pathwise
        PolicyValue PolicyValueLaw PullOut Real StatLean Submodule T Type _ _root_ ae_eq
        ae_fSA_pos autoeif_certificate axioms by candidate candidateRaw
        candidate_memLp_and_mean_zero candidate_raw_ae_eq comp congrFun def deriv derivCLM end
        exact fS fSA filter_upwards fun funext g h hL hRepr hRepr_eq hRepr_memLp have hc hd hh
        hne import innerSL integral_congr_ae linear_combination mean_zero mul_comm namespace
        noncomputable obs_pi_e of_forall only open policy_value_isEIF print q raw ring rw sS sSA
        scoped simp subtypeL symm target theorem toLp toLp_congr trans variable vterm_integral
        weight where with
        """),
    "transported_mediation": _words(
        """
        AsymptoticStatistics AutoEIF Basic C CandidateIF ConditionalExpectation Core E EIF
        ENNReal Eventually Filter Function G Generated Hilbert Integral
        IsEfficientInfluenceFunction IsProbabilityMeasure Mathlib MeasurableSpace Measure
        MeasureTheory MemLp P Pathwise Prod PullOut R Real S_binary StatLean Submodule T
        TransportLaw TransportedMediation Type _ _root_ add_neg_cancel add_zero ae_eq all_goals
        at autoeif_certificate axioms bA bS by c_pos candidate candidateRaw candidate_raw_ae_eq
        candidate_raw_eq candidate_split comp congrFun def deriv derivCLM done eA eS e_pos end
        exact field_simp first fun funext g_pos generalize h hA hC hE hG hL hR hRepr hRepr_eq
        hRepr_integral hRepr_memLp hT have hc hcz hd he hep heq hg hh hp hq hr hrz ht htq import
        innerSL integral_congr_ae left linarith mean_zero mpr mul_one mul_zero namespace
        ne_of_gt neg_add_cancel noncomputable of_forall one_mul only open pow_two print psi
        r_pos raw rcases right ring_nf rw scoped simp sub_ne_zero sub_self sub_zero subtypeL
        symm t_pos theorem toLp toLp_congr trans transported_mediation_isEIF variable w where
        with x z zero_add zero_div zero_mul
        """),
}

#: Nuisance functions and parameters the route's certificate names itself: kept
#: apart from coordinates.
FUNCTIONS: Dict[str, FrozenSet[str]] = {
    "constant_functional_full_tangent": _words(
        """

        """),
    "contrast_of_arms": _words(
        """
        m0 m1 pi0 pi1 psi_0 psi_1
        """),
    "cox_score_root": _words(
        """
        zzParam
        """),
    "expression_representer_full_tangent": _words(
        """

        """),
    "expression_target_derivative_full_tangent": _words(
        """
        f_X_R m0 m1 p_0 pi0 pi1 psi_0 psi_1 y
        """),
    "fixed_reference_selected_mean": _words(
        """
        f_X_R p_0 y
        """),
    "incremental_propensity_longitudinal": _words(
        """
        m10 m11 mu pi1 pi2 psi_plug
        """),
    "incremental_propensity_mean": _words(
        """
        mu0 mu1 pi psi_plug
        """),
    "mar_mean_library_adapter": _words(
        """
        m1 mu1 pi pi1 psi_1 psi_plug
        """),
    "modified_treatment_policy_longitudinal": _words(
        """
        g_1 g_2 m_1 m_2 psi_plug
        """),
    "modified_treatment_policy_mean": _words(
        """

        """),
    "nuisance_representer_full_tangent": _words(
        """
        m0 pi0 psi_0
        """),
    "optimal_rule_value_strict": _words(
        """
        m0 m1 pi0 pi1 psi_plug
        """),
    "projected_spanned_tangent": _words(
        """

        """),
    "representer_full_tangent": _words(
        """

        """),
    "representer_spanned_tangent": _words(
        """

        """),
    "retained_chain_projection_geometry": _words(
        """

        """),
    "scalar_estimating_equation_smooth": _words(
        """

        """),
    "scalar_estimating_equation_threshold": _words(
        """

        """),
    "selected_composition_core": _words(
        """

        """),
    "shifted_policy_mean": _words(
        """
        delta zzShift
        """),
    "stochastic_dose_response": _words(
        """

        """),
    "stochastic_mediation_tilt": _words(
        """
        e g m phi psi_plug
        """),
    "trajectory_policy_value": _words(
        """

        """),
    "transported_mediation": _words(
        """
        b c e g psi_plug q r t u ubar v vbar
        """),
}

FAMILIES: Dict[str, Tuple[str, ...]] = {
    "constant_functional_full_tangent": (
        'L\\d+ZeroMean',
        'candidate_toL\\d+ZeroMean_eq_zero',
        'memLp\\d+',
        'toL\\d+ZeroMean',
    ),
    "contrast_of_arms": (
        'L\\d+ZeroMean',
        'arm\\d+_certificate',
        'ate_toL\\d+',
        'candidate\\d+',
        'candidate\\d+_coe',
        'deriv\\d+',
        'e\\d+',
        'hRepr\\d+',
        'h\\d+',
        'hc\\d+',
        'hh\\d+',
        'hnz_pi\\d+',
        'hq\\d+',
        'integralL\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'subC_toL\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "cox_score_root": (
        'L\\d+ZeroMean',
        'jac_\\d+',
        'memLp\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "expression_representer_full_tangent": (
        'L\\d+ZeroMean',
        'e\\d+',
        'h\\d+',
        'hk\\d+',
        'hp\\d+',
        'hs\\d+',
        'integralL\\d+',
        'linint\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'toL\\d+ZeroMean',
    ),
    "expression_target_derivative_full_tangent": (
        'L\\d+ZeroMean',
        'bK\\d+',
        'd\\d+',
        'dleaf_\\d+',
        'e\\d+',
        'hA\\d+',
        'hD_\\d+',
        'hIg_\\d+',
        'hR_\\d+',
        'hZ_\\d+',
        'h\\d+',
        'hcell\\d+',
        'hck\\d+',
        'hck\\d+s',
        'hd_\\d+',
        'hgi_\\d+',
        'hgr_\\d+',
        'hgsi_\\d+',
        'hi_G_\\d+',
        'hi_U_\\d+',
        'hk\\d+',
        'hk\\d+s',
        'hm_G_\\d+',
        'hm_U_\\d+',
        'ho_\\d+',
        'hs\\d+',
        'integralL\\d+',
        'leafG_\\d+',
        'leafG_\\d+_integrable',
        'leafG_\\d+_mean',
        'leafG_\\d+_path',
        'leafIndicator_\\d+',
        'leafIndicator_\\d+_bounds',
        'leafIndicator_\\d+_measurable',
        'leafU_\\d+',
        'leafU_\\d+_mean',
        'leafValue_\\d+',
        'linint\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'source_center_\\d+',
        'toL\\d+ZeroMean',
    ),
    "fixed_reference_selected_mean": (
        'L\\d+ZeroMean',
        'e\\d+',
        'hY\\d+',
        'h\\d+',
        'memLp\\d+',
        'toL\\d+ZeroMean',
    ),
    "incremental_propensity_longitudinal": (
        'A\\d+_binary',
        'IPSI\\d+Law',
        'L\\d+ZeroMean',
        'branch\\d+',
        'dd\\d+',
        'e\\d+',
        'hD\\d+',
        'hd\\d+',
        'hp\\d+',
        'memLp\\d+',
        'pi\\d+_unit',
        'ring\\d+',
        't\\d+',
        't\\d+a',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "incremental_propensity_mean": (
        'L\\d+ZeroMean',
        'arm\\d+',
        'hD\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
        'w\\d+',
    ),
    "mar_mean_library_adapter": (
        'L\\d+ZeroMean',
        'autoeif_toL\\d+_eq',
        'e\\d+',
        'h\\d+',
        'integralL\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'toL\\d+ZeroMean',
    ),
    "modified_treatment_policy_longitudinal": (
        'A\\d+_binary',
        'G\\d+',
        'L\\d+ZeroMean',
        'L\\d+_binary',
        'MTP\\d+Law',
        'bA\\d+',
        'bL\\d+',
        'branch\\d+',
        'eA\\d+',
        'eL\\d+',
        'g\\d+_pos',
        'hG\\d+',
        'hg\\d+',
        'hp\\d+',
        'hq\\d+',
        'hr\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
        'v\\d+',
    ),
    "modified_treatment_policy_mean": (
        'L\\d+ZeroMean',
        'hp_\\d+_\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "nuisance_representer_full_tangent": (
        'L\\d+ZeroMean',
        'e\\d+',
        'h\\d+',
        'hnz_pi\\d+',
        'integralL\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'toL\\d+ZeroMean',
    ),
    "optimal_rule_value_strict": (
        'L\\d+ZeroMean',
        'h\\d+',
        'hp\\d+',
        'memLp\\d+',
        'pi\\d+_lb',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "projected_spanned_tangent": (
        'L\\d+ZeroMean',
        'addC_toL\\d+',
        'coef\\d+',
        'gen\\d+',
        'gram\\d+',
        'gram\\d+_def',
        'innerR\\d+',
        'inner\\d+',
        'memLp\\d+',
        'normal_eq\\d+',
        'rhs\\d+',
        'rhs\\d+_def',
        'smulC_toL\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "representer_full_tangent": (
        'L\\d+ZeroMean',
        'd\\d+',
        'e\\d+',
        'hA\\d+',
        'hT\\d+',
        'h\\d+',
        'hk\\d+',
        'hk\\d+s',
        'hp\\d+',
        'hs\\d+',
        'integralL\\d+',
        'linint\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'toL\\d+ZeroMean',
    ),
    "representer_spanned_tangent": (
        'L\\d+ZeroMean',
        'e\\d+',
        'h\\d+',
        'integralL\\d+',
        'memLp\\d+',
        'oneL\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "retained_chain_projection_geometry": (
        'F\\d+',
        'L\\d+ZeroMean',
        'c\\d+',
        'e\\d+',
        'h\\d+',
        'hk\\d+',
        'hs\\d+',
        'linint\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "scalar_estimating_equation_smooth": (
        'L\\d+ZeroMean',
        'e\\d+',
        'hA\\d+',
        'hD\\d+',
        'h\\d+',
        'hk\\d+',
        'hp\\d+',
        'hs\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
    ),
    "scalar_estimating_equation_threshold": (
        'L\\d+ZeroMean',
        'e\\d+',
        'hA\\d+',
        'h\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
    ),
    "selected_composition_core": (
        'L\\d+ZeroMean',
        'hD_\\d+',
        'hIg_\\d+',
        'hR_\\d+',
        'hZ_\\d+',
        'hd_\\d+',
        'hi_G_\\d+',
        'hi_U_\\d+',
        'hm_G_\\d+',
        'hm_U_\\d+',
        'ho_\\d+',
        'leafG_\\d+',
        'leafG_\\d+_integrable',
        'leafG_\\d+_mean',
        'leafIndicator_\\d+',
        'leafIndicator_\\d+_bounds',
        'leafIndicator_\\d+_measurable',
        'leafU_\\d+',
        'leafU_\\d+_mean',
        'leafValue_\\d+',
        'memLp\\d+',
        'source_center_\\d+',
        'toL\\d+ZeroMean',
    ),
    "shifted_policy_mean": (
        'L\\d+ZeroMean',
        'memLp\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "stochastic_dose_response": (
        'L\\d+ZeroMean',
        'memLp\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "stochastic_mediation_tilt": (
        'L\\d+ZeroMean',
        'branch\\d+',
        'h\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
        'u\\d+',
    ),
    "trajectory_policy_value": (
        'L\\d+ZeroMean',
        'memLp\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
    ),
    "transported_mediation": (
        'IA\\d+_binary',
        'L\\d+ZeroMean',
        'T\\d+',
        'branch\\d+',
        'h\\d+',
        'memLp\\d+',
        'ring\\d+',
        'toL\\d+ZeroMean',
        'toL\\d+ZeroMean_eq_of_aeEq',
        'u\\d+',
    ),
}


@lru_cache(maxsize=None)
def family_patterns(route: str) -> Tuple[Pattern[str], ...]:
    """The compiled numbered-identifier patterns of ``route``."""
    return tuple(re.compile(p) for p in FAMILIES.get(route, ()))
