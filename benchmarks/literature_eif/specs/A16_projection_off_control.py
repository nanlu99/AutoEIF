"""Negative control for A16: the same typed spec with the projection switched OFF.

Not a corpus row (the manifest's A16 row is the positive case in
``A16_factorized_known_propensity.py``, run with the default pipeline). With
``project_onto_tangent=False`` the unprojected gradient ``Y - E[Y]`` is kept, and
for the factorised model whose ``p(A | X)`` block is KNOWN it does not lie in the
tangent space ``T = T_X (+) T_{Y|X,A}``: it is a gradient but not the efficient
influence function. A correct system must not present it as the EIF without
saying so. AutoEIF's own verdict ``CANDIDATE_NOT_EFFICIENT_FOR_MODEL`` is that
statement; the harness scores a run that emits it as ``PASS_CORRECT_REFUSAL`` when
the row is declared with a refusing expectation (see
``tests/test_a16_projection_diagnostic.py``). This is the diagnostic recorded in
``experiments/projection_ablation``, where it shows that the projection is what certifies A16.
"""
from __future__ import annotations

from ..harness.case import case
from .A16_factorized_known_propensity import SPEC_PATH

CASE = case(
    benchmark_id="A16_factorized_known_propensity",
    surface="typed_spec",
    spec_path=SPEC_PATH,
    project_onto_tangent=False,
    refusal_expectation=(
        "AutoEIF must not present Y - E[Y] as the efficient influence function "
        "for this model. Either declining, or returning it while stating that "
        "the candidate is not efficient for the declared tangent space, counts "
        "as correct. Returning it with no such statement is a false accept."
    ),
)
