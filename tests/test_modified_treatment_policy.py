"""E01 -- the single-time modified-treatment-policy mean.

The case's policy map with ALL preimages and its pushforward mass
ratio; a thin CandidateIF/full-tangent adapter over the proved
``ModifiedTreatmentPolicyMean.lean`` lemmas; built through the production
interfaces. Audits: non-injective policy
(E01 itself, d⁻¹(2) = {1, 2}), identity policy, nonconstant mass ratio, wrong
intervention, omitted preimage, wrong ratio, one versus two centring
constants; the installed package must not depend on benchmark fixtures.
"""
from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif.formal import mtp_codegen as mc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, EventCondExp, Indicator, Mul, Nuisance, Obs, Pow
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

E01_POLICY = [[0, 1], [1, 2], [2, 2]]


def _d(policy=None):
    return {"estimand": {"kind": "modified_treatment_policy_mean", "outcome": "Y",
                         "treatment": "A", "covariate": "L", "levels": [0, 1, 2],
                         "covariate_levels": [0, 1], "policy": policy or E01_POLICY},
            "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


def _built(spec, *, preimage=None, ratio_inverted=False, centring=1):
    """``K − c·θ`` from the estimand's pieces, with ONE piece optionally broken.

    ``preimage(a, pre)`` may drop preimages; ``ratio_inverted`` uses
    ``f(a,l)/Σ f(s,l)``; ``centring`` multiplies θ.
    """
    n = mc.names(spec)
    y, neg = Obs("Y"), Const(Fraction(-1))

    def f(a, lv):
        return Nuisance(n["fhead"], mc._cell_args(n, a, lv))

    def reg(a, lv):
        return EventCondExp(y, (("A", Const(Fraction(a))), ("L", Const(Fraction(lv)))))
    terms = []
    for a in n["levels"]:
        for lv in n["cov_levels"]:
            ind = Mul((Indicator(Obs("A"), Fraction(a)), Indicator(Obs("L"), Fraction(lv))))
            pre = [s for s in n["levels"] if n["policy"][s] == a]
            if preimage is not None:
                pre = preimage(a, pre)
            parts = [reg(n["policy"][a], lv)]
            if pre:
                num = Add(tuple(f(s, lv) for s in pre)) if len(pre) > 1 else f(pre[0], lv)
                ratio = (Mul((f(a, lv), Pow(num, -1))) if ratio_inverted
                         else Mul((num, Pow(f(a, lv), -1))))
                parts.insert(0, Mul((ratio, Add((y, Mul((neg, reg(a, lv))))))))
            terms.append(Mul((ind, Add(tuple(parts)) if len(parts) > 1 else parts[0])))
    theta = Add(tuple(Mul((f(a, lv), reg(n["policy"][a], lv)))
                      for a in n["levels"] for lv in n["cov_levels"]))
    return Add(tuple(terms) + (Mul((Const(Fraction(-centring)), theta)),))


MUTANTS = {
    "omitted_preimage": dict(preimage=lambda a, pre: pre[1:] if len(pre) > 1 else pre),
    "wrong_ratio": dict(ratio_inverted=True),
    "two_centring_constants": dict(centring=2),
}


# ---------------------------------------------------------------------------
# input surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy,match", [
    ([[0, 1], [1, 2]], "every declared level"),
    ([[0, 1], [1, 2], [2, 3]], "outside the declared support"),
    ([[0, 1], [0, 2], [1, 2], [2, 2]], "twice"),
])
def test_the_policy_table_is_validated(policy, match):
    with pytest.raises(SpecError, match=match):
        _spec(_d(policy))


# ---------------------------------------------------------------------------
# the derived candidate and the exact layer
# ---------------------------------------------------------------------------
def test_the_derived_candidate_passes_and_the_ratio_is_nonconstant():
    from autoeif.numeric import default_laws
    from autoeif.pipeline import _mtp_nuisance_impls

    r = _run(_d())
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    s = _spec(_d())
    mass = _mtp_nuisance_impls(s)["f_A_L"]
    law = default_laws(s)[1]
    ratios = {(mass(0, lv, law=law) + mass(1, lv, law=law)) / mass(2, lv, law=law)
              for lv in (0, 1)} | {mass(0, 0, law=law) / mass(1, 0, law=law), Fraction(0)}
    assert len(ratios) >= 3          # r(0,·) = 0, r(1,·) and r(2,·) differ


def test_the_built_candidate_matches_the_exact_layer():
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _mtp_nuisance_impls

    s = _spec(_d())
    res = verify_candidate(s, _built(s), nuisances=_mtp_nuisance_impls(s))
    assert res.status == "PASS", res.to_dict()


@pytest.mark.parametrize("which", sorted(MUTANTS))
def test_a_broken_piece_is_refuted_by_the_exact_layer(which):
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _mtp_nuisance_impls

    s = _spec(_d())
    res = verify_candidate(s, _built(s, **MUTANTS[which]), nuisances=_mtp_nuisance_impls(s))
    assert res.status == "FAIL", (which, res.to_dict())


def test_the_wrong_intervention_is_refuted():
    """The candidate for a DIFFERENT policy, checked against E01."""
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _mtp_nuisance_impls

    s = _spec(_d())
    other = _built(_spec(_d([[0, 2], [1, 2], [2, 2]])))
    res = verify_candidate(s, other, nuisances=_mtp_nuisance_impls(s))
    assert res.status == "FAIL", res.to_dict()


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def test_e01_lifts_with_its_own_policy_table():
    from autoeif.lift import lift_dsl_estimand

    reset_registry()
    import benchmarks.literature_eif.specs.E01_lmtp_single_time as e01
    lift = lift_dsl_estimand(e01.CASE.build().estimand)
    assert lift.kind == "modified_treatment_policy_mean"
    assert lift.spec_dict["estimand"]["policy"] == E01_POLICY
    reset_registry()


def test_a_covariate_dependent_policy_is_not_lifted():
    from autoeif import RV, Estimand
    from autoeif.lift import LiftRefused, lift_dsl_estimand
    from autoeif.policy_targets import single_time_mtp_target

    reset_registry()
    Y, A, L = RV("Y"), RV("A", continuous=False), RV("L", continuous=False)
    good = single_time_mtp_target(Y, A, L, (0, 1, 2), (0,), lambda a: min(a + 1, 2))
    bad = single_time_mtp_target(Y, A, L, (0, 1, 2), (1,), lambda a: a)
    with pytest.raises(LiftRefused, match="depends on the covariate"):
        lift_dsl_estimand(Estimand(good + bad))
    reset_registry()


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=2400,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("policy", [E01_POLICY, [[0, 0], [1, 1], [2, 2]]],
                         ids=["e01_non_injective", "identity"])
def test_the_certificate_verifies_bound(policy, tmp_path):
    """E01 verifies with a bound result and standard axioms only."""
    s = _spec(_d(policy))
    art = R.ModifiedTreatmentPolicyMeanRoute().generate(s, _run(_d(policy)).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ["correct", "omitted_preimage", "two_centring_constants",
                                   "wrong_intervention"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """The mutants fail as PROOFS; the correct candidate built the same way is
    the positive control."""
    s = _spec(_d())
    node = (_built(_spec(_d([[0, 2], [1, 2], [2, 2]]))) if which == "wrong_intervention"
            else _built(s) if which == "correct" else _built(s, **MUTANTS[which]))
    art = R.ModifiedTreatmentPolicyMeanRoute().generate(s, node)
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "policy"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    s = _spec(_d())
    art = R.ModifiedTreatmentPolicyMeanRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = mc.deriv_binding(s, scale="2")
    else:
        b[3] = "dPol = ![(1 : Fin 3), (2 : Fin 3), (0 : Fin 3)]"
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_e01_reaches_a_bound_certificate_through_the_harness():
    from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case
    from benchmarks.literature_eif.harness.schema import Manifest

    reset_registry()
    row = Manifest.load(Path(MANIFEST)).by_id("E01_lmtp_single_time")
    r = run_case(row, REPO_ROOT, with_profile=False, formal=True)
    f = r.formal or {}
    assert r.severity.value == "PASS_REFERENCE_MATCH"
    assert f.get("route") == "modified_treatment_policy_mean"
    assert f.get("certified_eif_relative_to_compiled_derivative") is True
    assert f.get("candidate_bound") is True and f.get("derivative_bound") is True
    reset_registry()
