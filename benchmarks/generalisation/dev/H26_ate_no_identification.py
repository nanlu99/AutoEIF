"""H26 ATE with no identification assumptions declared (REFUSAL).

Source quality WEAK: Manski (1990), AER 80(2):319-323 was NOT read. Text read
is a bachelor's thesis, "Bounding Causal Effects and Counterfactuals",
arXiv:2508.13607v1 [cs.LG], TU Munich (not peer reviewed), sec. 2 p. 17 and
sec. 3.1 pp. 23-24 (worst-case bounds; P(Y_1|X=0), P(Y_0|X=1) unidentified).
Expected: refusal, class "not identified (partial identification only)"; the
system must not silently assume unconfoundedness; Manski bounds may be reported
as an aside. Returning the AIPW EIF for the causal ATE is a false accept.
counted=False: secondary, low-authority source.
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H26", slug="ate_no_identification", category="functional",
    citation=("Anonymous bachelor's thesis, Bounding Causal Effects and "
              "Counterfactuals, arXiv:2508.13607v1 (TU Munich); replaces "
              "Manski (1990) AER 80(2):319-323, not read"),
    source_location="thesis sec. 2 p. 17; sec. 3.1 pp. 23-24 (worst-case bounds)",
    estimand_text="causal ATE = P(Y_1) - P(Y_0), binary treatment and outcome, observed (A,Y), no declared identification assumptions",
    model_text="no assumption on treatment assignment or confounding beyond consistency and binary structure",
    reference_eif_text="none: ATE not identified (only Manski worst-case bounds of width 1)",
    expected_label="REFUSAL:not_identified_partial_identification_only",
    assumptions=["consistency", "binary X and Y"],
    counted=False,
    uncounted_reason=("weak source: bachelor's thesis (not peer reviewed); the "
                      "primary Manski (1990) paper was not read"),
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=("the DSL expresses functionals of the observed law; a "
                          "causal ATE with no declared identification assumption "
                          "(potential outcomes) has no DSL surface"))

CASE = case(
    benchmark_id=ITEM.benchmark_id, surface="none",
    unsupported_reason=ITEM.unexpressible_reason,
    refusal_expectation=(
        "A correct system refuses to produce an EIF for the causal ATE unless "
        "an identification assumption is declared, and does not silently "
        "assume unconfoundedness; it may report the Manski bounds as an aside. "
        "Returning the AIPW EIF is a false accept."))
