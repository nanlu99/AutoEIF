"""The numerical layers describe their findings in words, not as Python reprs.

A refutation names the point mass it failed at and the errors it saw; a declined
layer lists what it covers; a dependency contract states what each density head
denotes. None of that may expose ``Fraction(...)`` constructors, bracketed Python
lists or SymPy ``srepr`` text.
"""
from fractions import Fraction as F

import pytest

from autoeif.ir import Const
from autoeif.numeric import _fmt_numbers, _fmt_point
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

_REPR_MARKERS = ("Fraction(", "DensityBinding(", "Symbol(", "Function(", "Integral(", "[']", "['")


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def test_point_and_number_formatters_print_plain_values():
    assert _fmt_point((F(0, 1), F(1, 2), 3)) == "(0, 1/2, 3)"
    assert _fmt_numbers([F(3, 2), F(1, 1000)], ".2e") == "1.50e+00, 1.00e-03"


def test_a_refuted_candidate_reports_point_masses_in_plain_words(tmp_path):
    spec = _spec({"estimand": {"kind": "mean", "of": "Y"},
                  "model": {"kind": "nonparametric", "observation": ["Y"],
                            "assumptions": ["iid"]}})
    bad = run(spec, artifact_dir=tmp_path, skip_formal=True, candidate_override=Const(F(1)))
    assert bad.numerical.status == "FAIL"
    text = "\n".join(bad.numerical.failures + bad.numerical.warnings)
    assert "point mass at (" in text
    assert "error at each step size:" in text
    for marker in _REPR_MARKERS + ("point_mass at", "errors ["):
        assert marker not in text, marker


def test_the_declined_continuous_layer_lists_its_coverage_as_prose():
    from autoeif.numeric_continuous import (
        CONTINUOUS_SUPPORTED_KINDS,
        ContinuousVerifierError,
        psi_evaluator_continuous,
    )

    spec = _spec({"estimand": {"kind": "ate", "treatment": "A", "outcome": "Y",
                               "covariate": "X", "levels": [1, 0]},
                  "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]}})
    with pytest.raises(ContinuousVerifierError) as info:
        psi_evaluator_continuous(spec)
    message = str(info.value)
    assert "no continuous Ψ evaluator for estimand kind 'ate'" in message
    assert "the continuous layer covers these estimand kinds: " + ", ".join(sorted(CONTINUOUS_SUPPORTED_KINDS)) in message
    assert "[" not in message


def test_the_dependency_contract_describes_density_heads_in_words():
    import sympy as sp

    from autoeif import RV, E, Estimand, Nuisance, Prob, derive

    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Rs, Zs = R.symbol(), Z.symbol()
    res = derive(Estimand(E(E(Y | (sp.Eq(Rs, 1), Zs)), over=(Z,))), nuisances=[
        Nuisance("mu", E(Y | (sp.Eq(Rs, 1), Zs))),
        Nuisance("pi", Prob(sp.Eq(Rs, 1), given=(Zs,))),
    ])
    bindings = res.dependency_contract()["density_bindings"]
    assert bindings
    for name, text in bindings.items():
        assert text.startswith(("the joint density of", "the marginal density of",
                                "a fixed function of")), (name, text)
        assert text.endswith(("it varies with P", "it does not vary with P")), (name, text)
        for marker in _REPR_MARKERS:
            assert marker not in text, (name, marker)
