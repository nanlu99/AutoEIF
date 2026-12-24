"""Ratio certificates over many integral atoms.

A ratio of moment polynomials is closed by `field_simp` and `ring` in three
places: the representer identity `dΨ(s) = ∫ hRepr·s dP`, and the candidate's
pointwise form `raw = hRepr − ∫hRepr` (needed for membership, centring and the
`candidate_coe` equality). Both tactics compare their atoms up to definitional
equality and an atom is an integral of a lambda term, so for a representer with
many integral atoms the plain proof exceeds Lean's default heartbeat limit in a
lemma that precedes the headline, where no proof body can reach it.

What this file pins:

1. above the structural limit the generated text abstracts every integral atom
   to a free variable and states the candidate's pointwise form once;
2. at or below the limit the generated text is the plain single-pass form,
   byte for byte;
3. the rule is uniform: the same text results for a different variable pair,
   and a wrong candidate is still refused in Lean (Lean-gated);
4. an inverse of an expansion of a factor or a power of the declared
   denominator, which `field_simp` cannot clear from the hypothesis alone, gets
   a variable and a proof that it is non-zero, built from the factors of the
   denominator;
5. the integral-linearity lemma of a representer with many summands is stated
   over variables for the coefficients.
"""
from __future__ import annotations

import hashlib
import re

import pytest

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.functional_codegen import (
    GENERALISE_ABOVE,
    denominator_plan,
    functional_block_for,
    generalise_atoms,
    identity_weight,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def poly(*terms):
    return {"terms": [{"coeff": c, "moments": m} for c, m in terms]}


def _cov2(a, b):
    ab = {a: 1, b: 1}
    return poly((1, [ab, ab]), (-2, [ab, {a: 1}, {b: 1}]),
                (1, [{a: 1}, {a: 1}, {b: 1}, {b: 1}]))


def _var(a):
    return [(1, [{a: 2}]), (-1, [{a: 1}, {a: 1}])]


def _squared_correlation(a, b):
    """Cov(a,b)² / (Var(a)·Var(b)), as moment polynomials."""
    den = [(c1 * c2, m1 + m2) for c1, m1 in _var(a) for c2, m2 in _var(b)]
    return {"estimand": {"kind": "ratio_of_polynomials",
                         "numerator": _cov2(a, b), "denominator": poly(*den)},
            "model": {"kind": "nonparametric", "observation": [a, b],
                      "assumptions": ["the denominator is non-zero at P."]}}


def _ratio(num, den, observation):
    return {"estimand": {"kind": "ratio_of_polynomials",
                         "numerator": poly(*num), "denominator": poly(*den)},
            "model": {"kind": "nonparametric", "observation": list(observation),
                      "assumptions": ["the denominator is non-zero at P."]}}


#: Below the limit: the plain form is the text, whatever else changes.
SLOPE = _ratio([(1, [{"X": 1, "Y": 1}]), (-1, [{"X": 1}, {"Y": 1}])], _var("X"), "XY")
VARIANCE_RATIO = _ratio(_var("X"), _var("Y"), "XY")
COV2_OVER_VAR = {"estimand": {"kind": "ratio_of_polynomials",
                              "numerator": _cov2("X", "Y"), "denominator": poly(*_var("X"))},
                 "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                           "assumptions": ["the denominator is non-zero at P."]}}
SQUARED_CORRELATION = _squared_correlation("X", "Y")
SQUARED_CORRELATION_YZ = _squared_correlation("Y", "Z")


def _generated(payload, tmp_path) -> str:
    spec = ProblemSpec.from_dict(payload)
    spec.validate()
    candidate = run(spec, artifact_dir=tmp_path, skip_formal=True,
                    skip_continuous=True).candidate_node
    route = R.select_route(spec, candidate)
    assert route is not None and route.name == "representer_full_tangent"
    return route.generate(spec, candidate).source


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _representer_size(text: str) -> int:
    line = re.search(r"noncomputable def hRepr[^\n]*\n[^\n]*\n  (.*)\n", text)
    assert line is not None
    return identity_weight(line.group(1))


# ---------------------------------------------------------------------------
# The structural criterion
# ---------------------------------------------------------------------------
def test_the_limit_separates_the_squared_correlation_from_the_small_ratios(tmp_path):
    for small in (SLOPE, VARIANCE_RATIO, COV2_OVER_VAR):
        assert _representer_size(_generated(small, tmp_path)) <= GENERALISE_ABOVE
    assert _representer_size(_generated(SQUARED_CORRELATION, tmp_path)) > GENERALISE_ABOVE


def test_generalise_atoms_is_one_rule_applied_to_every_atom():
    atoms = ["(∫ ω, (X ω) ∂P)", "(∫ ω, (X ω) * s ω ∂P)", "(∫ ω, (Y ω) ∂P)"]
    lines = generalise_atoms(atoms, locations=("hd",), clear=("hA0", "hT1")).splitlines()
    assert lines[0] == "  clear hA0 hT1"
    assert lines[1:] == [f"  generalize {a} = ιa{i} at hd ⊢" for i, a in enumerate(atoms)]
    assert generalise_atoms(atoms[:1]).splitlines() == [
        f"  generalize {atoms[0]} = ιa0 at ⊢"]


# ---------------------------------------------------------------------------
# Above the limit: abstracted atoms, one shared form
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [SQUARED_CORRELATION, SQUARED_CORRELATION_YZ])
def test_a_large_representer_is_closed_over_free_variables(payload, tmp_path):
    text = _generated(payload, tmp_path)
    ident = text[text.index("theorem psiFun_representer"):text.index("theorem psiFun_derivative_is_hRepr_inner")]
    # every moment atom of the identity is abstracted, once, by one rule, with the
    # equation kept; each coefficient that mentions an atom becomes a variable too,
    # so that the integrability proofs are terms and carry no statement
    assert len(re.findall(r"\n  generalize ha\d+ : \(∫ ", ident)) == 10
    assert "generalize hg0 :" in ident and "  have hA" not in ident
    assert "integral_add (" in ident and ".fun_add" in ident
    assert ident.index("generalize ha0") < ident.index("generalize hg0") < ident.index("field_simp")
    assert ident.index("try subst hg0") < ident.index("field_simp")


@pytest.mark.parametrize("payload", [SQUARED_CORRELATION, SQUARED_CORRELATION_YZ])
def test_the_candidates_pointwise_form_is_proved_once(payload, tmp_path):
    text = _generated(payload, tmp_path)
    assert text.count("theorem candidate_form") == 1
    form = text[text.index("theorem candidate_form"):text.index("noncomputable def candidate ")]
    assert form.count("field_simp") == 1
    assert form.count("  generalize (∫ ") == 5 and "at hden ⊢" in form
    cand = text[text.index("noncomputable def candidate "):text.index("theorem candidate_coe")]
    # the two uses (membership, centring) cite the lemma; neither repeats the algebra
    assert cand.count("have hform := candidate_form") == 2
    assert "field_simp" not in cand and "funext" not in cand
    coe = text[text.index("theorem candidate_coe"):text.index("noncomputable def deriv")]
    assert "candidate_form" in coe and "field_simp" not in coe


def _expression_ratio(numerator, denominator):
    def moment(body):
        return {"op": "expectation", "body": body, "over": ["X", "Y"], "law": "P"}

    return {"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {},
        "body": {"op": "div", "args": [numerator(moment), denominator(moment)]}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "assumptions": ["the denominator is non-zero at P."]}}


def _e_coord(name):
    return {"op": "coord", "name": name}


def _e_mul(a, b):
    return {"op": "mul", "args": [a, b]}


def _e_sub(a, b):
    return {"op": "sub", "args": [a, b]}


def _e_pow(a, k):
    return {"op": "pow", "base": a, "power": k}


def _e_cov(moment):
    return _e_sub(moment(_e_mul(_e_coord("X"), _e_coord("Y"))),
                _e_mul(moment(_e_coord("X")), moment(_e_coord("Y"))))


def _e_var(moment, name):
    return _e_sub(moment(_e_pow(_e_coord(name), 2)), _e_pow(moment(_e_coord(name)), 2))


EXPRESSION_SQUARED_CORRELATION = _expression_ratio(
    lambda m: _e_pow(_e_cov(m), 2), lambda m: _e_mul(_e_var(m, "X"), _e_var(m, "Y")))
EXPRESSION_SLOPE = _expression_ratio(_e_cov, lambda m: _e_var(m, "X"))
EXPRESSION_RATIO_OF_MEANS = _expression_ratio(
    lambda m: m(_e_coord("X")), lambda m: m(_e_coord("Y")))


def _expression_block_text(payload, tmp_path) -> str:
    spec = ProblemSpec.from_dict(payload)
    spec.validate()
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    block = functional_block_for(spec, "X Y", compiled_derivative=r.derivative_node,
                                 candidate=r.candidate_node)
    assert block is not None
    text = block.source
    return text[text.index("theorem psiFun_representer"):text.index("theorem psiFun_derivative_is_hRepr_inner")]


def test_the_expression_block_follows_the_same_rule(tmp_path):
    large = _expression_block_text(EXPRESSION_SQUARED_CORRELATION, tmp_path)
    assert len(re.findall(r"\n  generalize ha\d+ : \(∫ ", large)) == 10 and "at hden0 ⊢" in large
    assert "generalize hg0 :" in large and "  have hA" not in large
    assert large.index("generalize ha0") < large.index("generalize hg0") < large.index("field_simp")
    small = _expression_block_text(EXPRESSION_RATIO_OF_MEANS, tmp_path)
    assert "generalize" not in small and "clear" not in small


def test_an_expression_inverse_that_is_not_the_denominator_gets_a_variable(tmp_path):
    text = _expression_block_text(EXPRESSION_SLOPE, tmp_path)
    assert "have hfac0" in text and "generalize hbase0 :" in text
    assert text.index("generalize hbase0") < text.index("field_simp") < text.index("try subst hbase0")


# ---------------------------------------------------------------------------
# At or below the limit: the plain text, byte for byte
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("payload", "digest"), [
    (SLOPE, "f9740c6cec21b99c0b75c73c291037e2f5045b5088e0d61bfa58249bc222250d"),
    (VARIANCE_RATIO, "09536137701f47d1574444bcd2fa5aa0bc14474819a94d16304986c174ba073c"),
    (COV2_OVER_VAR, "04928469b926241bac36101ae94c75d98b70ec7bb098826d925eeca78134107f"),
])
def test_a_small_ratio_keeps_the_plain_text(payload, digest, tmp_path):
    text = _generated(payload, tmp_path)
    assert "candidate_form" not in text and "generalize" not in text
    assert text.count("have hform : (") == 2
    assert _sha(text) == digest


# ---------------------------------------------------------------------------
# Inverses that are not the declared denominator
# ---------------------------------------------------------------------------
#: D = E[X²]E[Y] − E[X]²E[Y] has the factor E[Y]; the candidate carries the
#: inverse of the expansion of (E[X²] − E[X]²)².
COMMON_FACTOR = _ratio(
    [(1, [{"X": 1, "Y": 1}, {"X": 1}, {"Y": 1}]), (-1, [{"X": 2}, {"Y": 1}, {"Y": 1}])],
    [(1, [{"X": 2}, {"Y": 1}]), (-1, [{"X": 1}, {"X": 1}, {"Y": 1}])], "XY")
#: D = (Var X)², expanded; the candidate carries the inverse of the expansion of (Var X)³.
SQUARED_DENOMINATOR = _ratio(
    [(1, [{"X": 1, "Y": 1}, {"X": 1, "Y": 1}]), (-2, [{"X": 1, "Y": 1}, {"X": 1}, {"Y": 1}]),
     (1, [{"X": 1}, {"X": 1}, {"Y": 1}, {"Y": 1}])],
    [(1, [{"X": 2}, {"X": 2}]), (-2, [{"X": 2}, {"X": 1}, {"X": 1}]),
     (1, [{"X": 1}, {"X": 1}, {"X": 1}, {"X": 1}])], "XY")


def test_the_denominator_plan_gives_each_inverse_a_variable_and_a_proof(tmp_path):
    for payload, fragments in (
        (COMMON_FACTOR, ("have hfac0", "have hfac1", "generalize hbase0 :", "pow_ne_zero")),
        (SQUARED_DENOMINATOR, ("have hfac0", "generalize hbase0 :", "generalize hbase1 :")),
    ):
        text = _generated(payload, tmp_path)
        form = text[text.index("theorem candidate_form"):text.index("noncomputable def candidate ")]
        assert all(f in form for f in fragments), form[-2500:]
        assert form.index("hfac0") < form.index("generalize hbase0") < form.index("field_simp")
        assert form.index("field_simp") < form.index("try subst hbase0") < form.index("try ring")


def test_a_denominator_power_needs_no_plan(tmp_path):
    # the candidate's own inverse is the expansion of D squared: `field_simp` clears it
    assert "hfac0" not in _generated(COV2_OVER_VAR, tmp_path)
    assert "hfac0" not in _generated(SQUARED_CORRELATION, tmp_path)
    # a numerator that cancels against a monomial denominator is left to the hypothesis
    cancelled = {"estimand": {"kind": "ratio_of_means", "numerator": "Y", "denominator": "Y"},
                 "model": {"kind": "nonparametric", "observation": ["Y"]}}
    assert "hfac0" not in _generated(cancelled, tmp_path)


def test_a_base_outside_the_factors_of_the_denominator_gets_no_plan():
    import sympy as sp

    a, b, c = sp.symbols("ιa0 ιa1 ιa2")
    plan = denominator_plan([("hden", a - b, "(ιa0 - ιa1)")],
                            [(c, "ιa2"), (a - b, "(ιa0 - ιa1)")])
    assert plan is None


def test_the_linearity_lemma_of_a_large_representer_is_stated_over_variables(tmp_path):
    big = _ratio(
        [(1, [{"X": 1, "Y": 1}]), (-1, [{"X": 1}, {"Y": 1}])] and
        [(1, [{"X": 1, "Y": 1}, {"X": 1, "Z": 1}]), (-1, [{"X": 1, "Y": 1}, {"X": 1}, {"Z": 1}]),
         (-1, [{"X": 1}, {"Y": 1}, {"X": 1, "Z": 1}]), (1, [{"X": 1}, {"Y": 1}, {"X": 1}, {"Z": 1}])],
        [(c1 * c2, m1 + m2) for c1, m1 in _var("X") for c2, m2 in _var("Y")], "XYZ")
    text = _generated(big, tmp_path)
    lemma = text[text.index("theorem linint0"):text.index("theorem candidate_form")]
    assert "generalize ha0 :" in lemma and "try simp only [ha0" in lemma
    small = _generated(COV2_OVER_VAR, tmp_path)
    assert "generalize ha0" not in small


# ---------------------------------------------------------------------------
# Lean
# ---------------------------------------------------------------------------
LEAN_CASES = {
    "squared_correlation_XY": SQUARED_CORRELATION,
    "squared_correlation_YZ": SQUARED_CORRELATION_YZ,
    "squared_correlation_scaled": {
        **_squared_correlation("X", "Y"),
        "estimand": {"kind": "ratio_of_polynomials",
                     "numerator": poly(*[(4 * c, m) for c, m in
                                         [(1, [{"X": 1, "Y": 1}, {"X": 1, "Y": 1}]),
                                          (-2, [{"X": 1, "Y": 1}, {"X": 1}, {"Y": 1}]),
                                          (1, [{"X": 1}, {"X": 1}, {"Y": 1}, {"Y": 1}])]]),
                     "denominator": poly(*[(4 * c1 * c2, m1 + m2) for c1, m1 in _var("X")
                                           for c2, m2 in _var("Y")])},
    },
    "common_factor_denominator": COMMON_FACTOR,
    "squared_denominator": SQUARED_DENOMINATOR,
    "covariance_products_over_variances_of_three_variables": _ratio(
        [(1, [{"X": 1, "Y": 1}, {"X": 1, "Z": 1}]), (-1, [{"X": 1, "Y": 1}, {"X": 1}, {"Z": 1}]),
         (-1, [{"X": 1}, {"Y": 1}, {"X": 1, "Z": 1}]), (1, [{"X": 1}, {"Y": 1}, {"X": 1}, {"Z": 1}])],
        [(c1 * c2, m1 + m2) for c1, m1 in _var("X") for c2, m2 in _var("Y")], "XYZ"),
    "covariance_products_over_variances_of_four_variables": _ratio(
        [(c1 * c2, m1 + m2) for c1, m1 in [(1, [{"X": 1, "Y": 1}]), (-1, [{"X": 1}, {"Y": 1}])]
         for c2, m2 in [(1, [{"Z": 1, "W": 1}]), (-1, [{"Z": 1}, {"W": 1}])]],
        [(c1 * c2, m1 + m2) for c1, m1 in _var("X") for c2, m2 in _var("Z")], "XYZW"),
    "numerator_with_the_denominator_as_a_factor": _ratio(
        [(1, [{"X": 8}, {"Y": 1}]), (-1, [{"X": 4}, {"X": 4}, {"Y": 1}])],
        [(1, [{"X": 8}]), (-1, [{"X": 4}, {"X": 4}])], "XY"),
    "partial_covariance_over_variance": _ratio(
        [(1, [{"X": 1, "Y": 1}, {"Z": 2}]), (-1, [{"X": 1, "Y": 1}, {"Z": 1}, {"Z": 1}]),
         (-1, [{"X": 1}, {"Y": 1}, {"Z": 2}]), (1, [{"X": 1}, {"Y": 1}, {"Z": 1}, {"Z": 1}]),
         (-1, [{"X": 1, "Z": 1}, {"Y": 1, "Z": 1}]),
         (1, [{"X": 1, "Z": 1}, {"Y": 1}, {"Z": 1}]),
         (1, [{"X": 1}, {"Z": 1}, {"Y": 1, "Z": 1}]),
         (-1, [{"X": 1}, {"Z": 1}, {"Y": 1}, {"Z": 1}])],
        _var("Z"), "XYZ"),
}


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LEAN_CASES))
def test_a_large_ratio_is_certified_within_the_default_limits(name, tmp_path):
    r = run(ProblemSpec.from_dict(LEAN_CASES[name]), artifact_dir=tmp_path,
            skip_continuous=True)
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == "representer_full_tangent"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    assert "set_option" not in open(r.formal.artifact_path, encoding="utf-8").read()


@lean_available
@pytest.mark.slow
def test_a_wrong_candidate_is_still_refused_over_free_variables(tmp_path):
    from fractions import Fraction

    from autoeif.ir import Add, Const

    spec = ProblemSpec.from_dict(SQUARED_CORRELATION)
    spec.validate()
    good = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    r = run(spec, artifact_dir=tmp_path, skip_continuous=True,
            candidate_override=Add((good, Const(Fraction(1, 7)))))
    assert r.verdict is not Verdict.FORMALLY_VERIFIED
    assert r.formal is None or r.formal.status != "VERIFIED"


@lean_available
@pytest.mark.slow
def test_an_expression_ratio_is_certified_with_its_target_derivative(tmp_path):
    """A slope written as an expression program, with the joined theorem requested."""
    spec = ProblemSpec.from_dict(EXPRESSION_SLOPE)
    r = run(spec, artifact_dir=tmp_path, skip_continuous=True, prove_target_derivative=True)
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == "expression_target_derivative_full_tangent"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
