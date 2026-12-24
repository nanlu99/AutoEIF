"""H18 Centre of a symmetric distribution (adaptive estimation).

Citation: Fortunati, "The Symmetric Location Problem: a Song of Efficiency and
Robustness", arXiv:2605.25870v3 [eess.SP] (preprint; IEEE SPM lecture-note
draft); primary source BKRW 1993 Sect. 3.2 Ex. 2, App. 3.1 (not read).
Source: eqs. (1)-(3) model, (6)-(8) score and information, (19)-(24) efficient
score, (25) bound. The paper prints the efficient SCORE, not the EIF; the
EIF = efficient score / efficient information is a step taken by the item's author (class B):
  EIF(x) = phi_g(x - theta) / E[phi_g^2(X - theta)],  phi_g = -g'/g.
Model: P = {g(x - theta): theta in R, g symmetric, positive}. theta is a
MODEL parameter (not a functional of an unrestricted law), adaptive.
Input: UNEXPRESSIBLE: the DSL declares functionals of the observed law and
offers no way to declare the symmetric-location semiparametric model or a
model parameter, nor to have the tangent space (even functions about theta)
derived from that model. Reference below are plain functions (not wired).
"""
from __future__ import annotations

import math

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H18", slug="symmetric_location", category="model_restriction",
    citation=("Fortunati, The Symmetric Location Problem: a Song of Efficiency "
              "and Robustness, arXiv:2605.25870v3 (preprint)"),
    source_location="eqs. (1)-(3), (6)-(8), (19)-(25); EIF = eq. (23) / eq. (24) (derived step)",
    estimand_text="theta_0 in R, centre of symmetry of p_0(x) = g_0(x - theta_0), g_0 symmetric",
    model_text="P_{theta,g} = {g(x - theta): theta in R, g in S}, S symmetric positive densities (eq. 3)",
    reference_eif_text="phi_g(x-theta)/E[phi_g^2(X-theta)], phi_g = -g'/g (efficient score / information)",
    expected_label="PASS-EQUIVALENT",
    assumptions=["(A1) theta -> sqrt(p_theta(x)) continuously differentiable",
                 "(A2) I(theta) well defined and continuous", "P_0 abs. continuous w.r.t. Lebesgue",
                 "g symmetric, strictly positive"],
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=("no DSL surface for a semiparametric model parameter "
                          "under a symmetry restriction (tangent space of even "
                          "functions); target is not a functional of an unrestricted law"))

#: members of the model with closed-form score phi_g and Fisher information I.
MEMBERS = {
    "gaussian": (lambda u: u, 1.0),
    "logistic": (lambda u: math.tanh(u / 2.0), 1.0 / 3.0),
    "student_t3": (lambda u: 4.0 * u / (3.0 + u * u), 2.0 / 3.0),   # (nu+1)/(nu+3), nu=3
}


def reference_eif(x, theta, member):
    """Printed efficient score divided by efficient information (derived)."""
    phi, info = MEMBERS[member]
    return phi(x - theta) / info


CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
