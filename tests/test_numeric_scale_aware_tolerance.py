"""Scale-aware numerical tolerances.

Independent oracles: a candidate scaled by (1+eps) cannot satisfy <phi,s> = dPsi(s) for
any score s with dPsi(s) != 0 (the identity is linear in phi), and the zero function is
not the EIF of c*E[Y] for any c != 0, since dPsi along s = Y - E[Y] is c*Var(Y) != 0.
"""
from fractions import Fraction as F

import pytest

from autoeif.ir import Const, Mul
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

QUANTILE = {"estimand": {"kind": "estimating_equation", "parameter": "q", "bracket": [-2, 2],
                         "score": [{"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
                                   {"coeff": "-1/3"}]},
            "model": {"kind": "nonparametric", "observation": ["Y"],
                      "assumptions": ["density positive at quantile"]}}
FIXED_REF = {"estimand": {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                          "indicator": "R", "covariate": "X", "reference_measure": "lebesgue"},
             "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


@pytest.mark.parametrize("d", [QUANTILE, FIXED_REF], ids=["quantile", "fixed_reference"])
def test_continuous_layer_accepts_correct_and_refutes_small_scalings(d, tmp_path):
    spec = _spec(d)
    ok = run(spec, artifact_dir=tmp_path, skip_formal=True)
    assert ok.numerical_continuous.status == "PASS" and ok.eif_established
    for eps in (F(1, 1000), F(1, 2000), F(1, 10000)):
        bad = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  candidate_override=Mul((Const(1 + eps), ok.candidate_node)))
        assert bad.numerical_continuous.status == "FAIL", eps
        assert not bad.eif_established and bad.candidate_withheld, eps


@pytest.mark.parametrize("c", ["1", "1/1000", "1/10000000", "1/1000000000000"])
def test_zero_function_never_passes_for_nonzero_small_target(c, tmp_path):
    spec = _spec({"estimand": {"kind": "polynomial_moment",
                               "terms": [{"coeff": c, "moments": [{"Y": 1}]}]},
                  "model": {"kind": "nonparametric", "observation": ["Y"],
                            "assumptions": ["iid"]}})
    ok = run(spec, artifact_dir=tmp_path, skip_formal=True)
    assert ok.numerical.status == "PASS" and ok.eif_established
    bad = run(spec, artifact_dir=tmp_path, skip_formal=True, candidate_override=Const(F(0)))
    assert bad.numerical.status == "FAIL"
    assert not bad.eif_established and bad.candidate_withheld


# A flat error is not excused as round-off merely because it lies below the
# quadrature noise floor. On a poorly integrated law that floor can exceed the
# scale-aware tolerance (it can approach 1), so a candidate wrong by 0.1% would
# pass as "round-off". An error that only a floor ABOVE the tolerance can explain
# must leave the check unresolved, never passed.
@pytest.mark.parametrize("errs, floor, tol, expected", [
    ([1e-3, 1e-3, 1e-3], 1e-14, 1e-6, "plateau"),     # flat error the noise cannot explain
    ([1e-15, 2e-15, 1e-15], 1e-13, 1e-6, "roundoff"),  # at the floor and within tolerance
    ([1e-3, 1e-3, 1e-3], 0.5, 1e-6, "unresolved"),     # explained only by a floor above tol
    ([5e-7, 5e-7, 5e-7], 0.5, 1e-6, "roundoff"),       # large floor, but within tolerance
])
def test_noise_floor_never_excuses_an_error_above_tolerance(errs, floor, tol, expected):
    from autoeif.numeric_continuous import _floor_verdict
    assert _floor_verdict(errs, floor, tol) == expected
