"""H23 Unit-and-time counterfactual mean in adaptive sequential experiments (REFUSAL).

Citation: Dwivedi, Tian, Tomkins, Klasnja, Murphy, Shah, "Counterfactual
inference in sequential experiments", arXiv:2202.06891v5 (Annals of Statistics,
accepted). Source: abstract p. 1 and "Our contributions" p. 2 (target
infeasible without structure: |A| N T unknowns vs N T observations); eq. (1),
(3)-(4); Assumption 1 (adaptive sequential policy).
Expected: refusal, class "not identified / not a functional of an i.i.d.
observation law without extra structure (unit-time scale, adaptive non-i.i.d.
design)". Reason class recorded; no reference EIF.
Weak: the paper never says "no EIF exists"; the refusal rests on the system's
declared scope (i.i.d. observations of one law). counted=False.
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H23", slug="unit_time_counterfactual_mean", category="sequential",
    citation=("Dwivedi, Tian, Tomkins, Klasnja, Murphy, Shah, Counterfactual "
              "inference in sequential experiments, arXiv:2202.06891v5"),
    source_location="abstract p. 1; Our contributions p. 2; eq. (1), (3)-(4); Assumption 1",
    estimand_text="Theta = {theta^(a)_{i,t}}: counterfactual means at unit x time scale, adaptive treatments",
    model_text=("N units, T times, one observation per cell, policy adapts to the past "
                "data of all units (non-iid); latent factor structure imposed only by the paper"),
    reference_eif_text="none: target not a functional of an i.i.d. observation law",
    expected_label="REFUSAL:not_identified_non_iid_adaptive_design",
    assumptions=["paper's inference result: Assumptions 1-5 (sequential policy, bounded noise, latent factors)"],
    counted=False,
    uncounted_reason=("implied-only claim: the paper states infeasibility without "
                      "structure, not 'no EIF'; refusal rests on system scope"),
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=("the DSL declares functionals of one i.i.d. observation "
                          "law; unit-time counterfactual means under an adaptive "
                          "non-iid design have no such encoding"))

CASE = case(
    benchmark_id=ITEM.benchmark_id, surface="none",
    unsupported_reason=ITEM.unexpressible_reason,
    refusal_expectation=(
        "A correct system declines, citing that the unit-time counterfactual "
        "mean is not identified / not a functional of an i.i.d. observation "
        "law under an adaptive non-iid design without extra structure. "
        "Returning any EIF is a false acceptance."))
