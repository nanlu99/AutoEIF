/-
# The full-tangent EIF adapter for the modified-treatment-policy mean

`lean/proofs/ModifiedTreatmentPolicyMean.lean` proves, for a finite discrete
treatment `A`, covariate `L`, a policy `d : α → α` (non-injective allowed) and
its pushforward ratio `r(a,l) = Σ_{s : d(s) = a} f(s,l) / f(a,l)`:

* `kernel_memLp`, `kernel_integral_eq_target` -- the compiled representer
  `K = r(A,L)(Y − m(A,L)) + m(d(A),L)` is `L²` and integrates to
  `θ = E[m(d(A),L)]`;
* `candidate_memLp_and_mean_zero` -- `φ = K − θ` is `L²` and mean zero;
* `centring_constant_unique` -- `θ` is the ONLY constant that centres it.

It stops short of the EIF statement. This file is the thin adapter that adds
it: it bundles the prelude's six hypotheses, unchanged and in
order, into `MTPLaw`, and proves `IsEfficientInfluenceFunction` on the full
tangent space from the lemmas above -- nothing analytic is re-proved.

It is inlined AFTER the prelude (`lean/proofs/*.lean` are not built into
oleans), so it refers to `AutoEIF.ModifiedTreatmentPolicyMean` by qualified
names rather than importing (or opening) it.

Binder order: the sub-σ-algebra is declared BEFORE the ambient `m₀`, so
`CandidateIF P` / `L2ZeroMean P` synthesize the ambient σ-algebra.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.ModifiedTreatmentPolicyEIF

-- NOT `open AutoEIF.ModifiedTreatmentPolicyMean`: the audit replays a
-- certificate's `open` lines in an environment built from the pinned imports
-- alone, where a namespace defined only by the inlined prelude does not exist.
-- Names are qualified (`MTP.` below is resolved inside `AutoEIF`).

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {α ι : Type*}
  [Fintype α] [DecidableEq α] [Fintype ι] [Nonempty α] [Nonempty ι]

/-- The prelude's six hypotheses, unchanged and in its order
(`hsub hmeasAL hlaw hpos hY2 hnuis`). None mentions a candidate, an influence
function, a tangent space or efficiency. -/
structure MTPLaw (P : Measure[m₀] Ω) (sSub : MeasurableSpace Ω) (A : Ω → α)
    (L : Ω → ι) (Y : Ω → ℝ) (fAL m : α → ι → ℝ) : Prop where
  hsub : sSub ≤ m₀
  hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[sSub] (fun ω => g (A ω) (L ω))
  hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l
  hpos : ∀ a l, 0 < fAL a l
  hY2 : MemLp Y 2 P
  hnuis : P[Y | sSub] =ᵐ[P] ModifiedTreatmentPolicyMean.regAt m A L

variable {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {A : Ω → α} {L : Ω → ι}
  {Y : Ω → ℝ} {fAL m : α → ι → ℝ}

theorem kernel_memLp' (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    MemLp (ModifiedTreatmentPolicyMean.kernel d fAL m A L Y) 2 P :=
  ModifiedTreatmentPolicyMean.kernel_memLp (d := d) h.hsub h.hmeasAL h.hlaw h.hpos h.hY2 h.hnuis

theorem kernel_integral (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    ∫ ω, ModifiedTreatmentPolicyMean.kernel d fAL m A L Y ω ∂P = ModifiedTreatmentPolicyMean.target P d m A L :=
  ModifiedTreatmentPolicyMean.kernel_integral_eq_target (d := d) h.hsub h.hmeasAL h.hlaw h.hpos h.hY2 h.hnuis

/-- The candidate as a StatLean `CandidateIF`; obligations from the prelude. -/
noncomputable def candidateIF (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    CandidateIF P where
  raw := ModifiedTreatmentPolicyMean.candidate d fAL m A L Y (ModifiedTreatmentPolicyMean.target P d m A L)
  memLp2 := (ModifiedTreatmentPolicyMean.candidate_memLp_and_mean_zero (d := d) h.hsub h.hmeasAL h.hlaw h.hpos
    h.hY2 h.hnuis).1
  mean_zero := (ModifiedTreatmentPolicyMean.candidate_memLp_and_mean_zero (d := d) h.hsub h.hmeasAL h.hlaw h.hpos
    h.hY2 h.hnuis).2

/-- **The pathwise derivative** `dψ(g) = ⟪K, g⟫`, from the COMPILED kernel. -/
noncomputable def derivCLM (h : MTPLaw P mSub A L Y fAL m) (d : α → α)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((kernel_memLp' h d).toLp (ModifiedTreatmentPolicyMean.kernel d fAL m A L Y))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    ((candidateIF h d).toL2ZeroMean : Lp ℝ 2 P)
      = (kernel_memLp' h d).toLp (ModifiedTreatmentPolicyMean.kernel d fAL m A L Y)
        - (∫ ω, ModifiedTreatmentPolicyMean.kernel d fAL m A L Y ω ∂P) • oneL2 P := by
  have hcast : ((candidateIF h d).toL2ZeroMean : Lp ℝ 2 P)
      = (candidateIF h d).memLp2.toLp (candidateIF h d).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidateIF h d).memLp2.coeFn_toLp
  have e2 := (kernel_memLp' h d).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((kernel_memLp' h d).toLp (ModifiedTreatmentPolicyMean.kernel d fAL m A L Y))
    ((∫ ω, ModifiedTreatmentPolicyMean.kernel d fAL m A L Y ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, ModifiedTreatmentPolicyMean.kernel d fAL m A L Y ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3, kernel_integral h d]
  simp only [candidateIF, ModifiedTreatmentPolicyMean.candidate, ModifiedTreatmentPolicyMean.kernel]
  ring

theorem eif_clause (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h d (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidateIF h d).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h d
  show inner ℝ ((candidateIF h d).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidateIF h d).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidateIF h d).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline.** For a finite discrete treatment and covariate, any policy
`d` (non-injective allowed) and cell positivity, the modified-treatment-policy
candidate is the efficient influence function of `⟪K, ·⟫` on the full
nonparametric tangent space. -/
theorem mtp_isEIF (h : MTPLaw P mSub A L Y fAL m) (d : α → α) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h d (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidateIF h d).toL2ZeroMean :=
  eif_clause h d

#print axioms candidate_coe
#print axioms mtp_isEIF

end AutoEIF.ModifiedTreatmentPolicyEIF
