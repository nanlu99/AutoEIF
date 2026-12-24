"""Case checks for the literature cases A01-A08.

The eight full-law targets derive, pass numerically and receive bound Lean
certificates. This module checks, per case: rejected sign/constant/denominator
mutations at the kernel, bound moment orders, a rejected zero denominator, the
CDF threshold convention at an atom, translated/scaled variables and
nondegenerate test laws. Checks covered elsewhere are not repeated: mean and
variance mutants live in
``test_verification_pipeline.py``, CDF offset/scale/sign mutants in
``test_cdf.py``, covariance mutants in ``test_integral_linearity.py``, the
constant's zero EIF and forced-certificate refusal in
``test_verification_pipeline.py`` / ``test_constant_functional.py``.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
from pathlib import Path

import pytest
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_lean_refused,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Expectation, IRNode, Mul, Obs, Step, StrictStep
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

NP_Y = {"kind": "nonparametric", "observation": ["Y"]}
NP_YZ = {"kind": "nonparametric", "observation": ["Y", "Z"]}
MOMENT2 = {"estimand": {"kind": "moment", "of": "Y", "power": 2}, "model": NP_Y}
MOMENT3 = {"estimand": {"kind": "moment", "of": "Y", "power": 3}, "model": NP_Y}
VARIANCE = {"estimand": {"kind": "variance", "of": "Y"}, "model": NP_Y}
COVARIANCE = {"estimand": {"kind": "covariance", "of": "Y", "other": "Z"}, "model": NP_YZ}
RATIO = {"estimand": {"kind": "ratio_of_means", "numerator": "Y", "denominator": "Z"},
         "model": NP_YZ}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _cdf(at):
    return {"estimand": {"kind": "cdf", "of": "Y", "at": at}, "model": NP_Y}


# ------------------------------------------------- kernel-level mutations

@pytest.fixture(scope="module")
def baselines(tmp_path_factory):
    """Accepted controls: each honest candidate certified AND numerically passed."""
    out = {}
    for label, d in (("moment2", MOMENT2), ("moment3", MOMENT3), ("ratio", RATIO),
                     ("cdf_at_atom", _cdf(1))):
        r = run(_spec(d), artifact_dir=tmp_path_factory.mktemp(f"{label}-ok"))
        assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
        assert r.numerical.status == "PASS", r.numerical.failures
        out[label] = r
    return out


def _sign(g):
    return Mul((Const(Fraction(-1)), g))


def _scale(g):
    return Mul((Const(Fraction(3)), g))


def _offset(g):
    return Add((g, Const(Fraction(1, 5))))


def _ratio_wrong_denominator(g):
    """(Y E[Z] − Z E[Y]) / E[Z] instead of / E[Z]²: still mean-zero."""
    return Mul((Expectation(Obs("Z")), g))


def _strict_threshold(node: IRNode) -> IRNode:
    """Replace every closed threshold 1{x >= 0} by the strict 1{x > 0}."""
    if isinstance(node, Step):
        return StrictStep(_strict_threshold(node.arg))
    if not dataclasses.is_dataclass(node):
        return node
    changes = {}
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        if isinstance(value, IRNode):
            changes[f.name] = _strict_threshold(value)
        elif isinstance(value, tuple) and value and all(isinstance(v, IRNode) for v in value):
            changes[f.name] = tuple(_strict_threshold(v) for v in value)
    return dataclasses.replace(node, **changes) if changes else node


CASES = {
    # case label -> (spec, {mutation: (builder, obligation it breaks)})
    "moment2": (MOMENT2, {"sign": (_sign, DERIVATIVE), "scale": (_scale, DERIVATIVE),
                          "constant": (_offset, MEAN_ZERO)}),
    "moment3": (MOMENT3, {"sign": (_sign, DERIVATIVE), "scale": (_scale, DERIVATIVE),
                          "constant": (_offset, MEAN_ZERO)}),
    "ratio": (RATIO, {"sign": (_sign, DERIVATIVE), "constant": (_offset, MEAN_ZERO),
                      "denominator": (_ratio_wrong_denominator, DERIVATIVE)}),
    "cdf_at_atom": (_cdf(1), {"strict_threshold": (_strict_threshold, DERIVATIVE)}),
}
MUTANTS = [(case, m) for case, (_, ms) in sorted(CASES.items()) for m in sorted(ms)]


@lean_available
@pytest.mark.parametrize("case,mutation", MUTANTS, ids=[f"{c}-{m}" for c, m in MUTANTS])
def test_mutants_are_refused_by_lean_and_by_the_numerical_layer(case, mutation, tmp_path,
                                                                baselines):
    spec_dict, mutations = CASES[case]
    build, violates = mutations[mutation]
    honest = baselines[case]
    mutant = build(honest.candidate_node)
    r = run(_spec(spec_dict), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, honest, f"{case}/{mutation}")
    assert_numerically_refuted(r, honest, f"{case}/{mutation}", violates)


# ------------------------------------------------- bound moment orders

@lean_available
@pytest.mark.parametrize("label,power", [("moment2", 2), ("moment3", 3)])
def test_the_certificate_binds_the_moment_order(label, power, baselines):
    """The theorem's hypothesis is h ∈ L²(P) for h = Y^k, i.e. E[Y^{2k}] < ∞
    (E[Y⁶] for the third moment), not merely a finite k-th moment."""
    r = baselines[label]
    src = Path(r.formal.artifact_path).read_text(encoding="utf-8")
    assert "(hh : MemLp (hRepr P Y) 2 P)" in src
    assert f"fun ω => (((Y ω)) ^ ({power} : ℕ))" in src
    stated = [a for a in r.assumptions if "For this estimand h(O)" in str(a)]
    assert stated and f"^{power}" in stated[0], r.assumptions


# ------------------------------------------------- the ratio's denominator

def _law_yz(cells):
    return DiscreteLaw(coords=("Y", "Z"),
                       support=tuple((Fraction(y), Fraction(z)) for (y, z), _ in cells),
                       probs=tuple(Fraction(p) for _, p in cells), label="E[Z]=0")


ZERO_DENOMINATOR = _law_yz([((0, -1), Fraction(1, 4)), ((1, 1), Fraction(1, 4)),
                            ((2, -1), Fraction(1, 4)), ((2, 1), Fraction(1, 4))])


def test_the_ratio_is_undefined_where_its_denominator_vanishes():
    with pytest.raises(ZeroDivisionError, match="undefined"):
        psi_evaluator(_spec(RATIO))(ZERO_DENOMINATOR)


def test_a_ratio_checked_only_at_a_zero_denominator_is_not_a_pass(tmp_path):
    r = run(_spec(RATIO), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, laws=[ZERO_DENOMINATOR])
    assert r.numerical.status == "ERROR"
    assert "undefined at every law" in r.numerical.reason
    assert r.verdict != Verdict.FORMALLY_VERIFIED


@lean_available
def test_the_ratio_certificate_carries_the_nonzero_denominator(baselines):
    src = Path(baselines["ratio"].formal.artifact_path).read_text(encoding="utf-8")
    assert "hden" in src


# ------------------------------------------------- translated / scaled data

def _shift(law: DiscreteLaw, coord: str, a: Fraction, c: Fraction) -> DiscreteLaw:
    i = law.coords.index(coord)
    support = tuple(tuple(a * v + c if j == i else v for j, v in enumerate(pt))
                    for pt in law.support)
    return DiscreteLaw(coords=law.coords, support=support, probs=law.probs)


BASE_Y = DiscreteLaw(coords=("Y",), support=((Fraction(0),), (Fraction(1),), (Fraction(3),)),
                     probs=(Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)))
BASE_YZ = DiscreteLaw(coords=("Y", "Z"),
                      support=((Fraction(0), Fraction(1)), (Fraction(1), Fraction(1)),
                               (Fraction(2), Fraction(3)), (Fraction(0), Fraction(2))),
                      probs=(Fraction(1, 4), Fraction(1, 4), Fraction(3, 8), Fraction(1, 8)))


def _node(d, tmp_path):
    r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.candidate_node is not None, r.to_dict()
    return r.candidate_node


def test_the_variance_eif_is_translation_invariant_and_scales_quadratically(tmp_path):
    node = _node(VARIANCE, tmp_path)
    c, a = Fraction(7, 3), Fraction(-2)
    for (y,) in BASE_Y.support:
        base = eval_ir(node, {"Y": y}, BASE_Y)
        assert eval_ir(node, {"Y": y + c}, _shift(BASE_Y, "Y", 1, c)) == base
        assert eval_ir(node, {"Y": a * y}, _shift(BASE_Y, "Y", a, 0)) == a * a * base


def test_the_covariance_eif_is_translation_invariant(tmp_path):
    node = _node(COVARIANCE, tmp_path)
    c = Fraction(5, 2)
    shifted = _shift(BASE_YZ, "Y", 1, c)
    for y, z in BASE_YZ.support:
        assert eval_ir(node, {"Y": y + c, "Z": z}, shifted) == \
            eval_ir(node, {"Y": y, "Z": z}, BASE_YZ)


def test_the_cdf_eif_moves_with_its_threshold(tmp_path):
    """φ for P(Y <= 1) under F equals φ for P(Y <= 1 + c) under F shifted by c,
    including at the atom sitting exactly on the threshold."""
    c = Fraction(1, 2)
    node_t = _node(_cdf(1), tmp_path)
    node_tc = _node(_cdf("3/2"), tmp_path)
    shifted = _shift(BASE_Y, "Y", 1, c)
    for (y,) in BASE_Y.support:
        assert eval_ir(node_tc, {"Y": y + c}, shifted) == eval_ir(node_t, {"Y": y}, BASE_Y)


# ------------------------------------------------- nondegenerate test laws

def _corpus_laws(case_id):
    from benchmarks.literature_eif.harness.paths import MANIFEST
    from benchmarks.literature_eif.harness.runner import load_case
    from benchmarks.literature_eif.harness.schema import Manifest

    return load_case(Manifest.load(Path(MANIFEST)).by_id(case_id)).resolved_numeric().laws


def _moment(law, f):
    return sum(m * f(dict(zip(law.coords, atom))) for atom, m in zip(law.atoms, law.masses))


def test_the_variance_laws_have_nonconstant_support():
    for law in _corpus_laws("A05_variance"):
        mean = _moment(law, lambda o: o["Y"])
        assert _moment(law, lambda o: (o["Y"] - mean) ** 2) > 0


def test_the_covariance_laws_are_correlated():
    laws = _corpus_laws("A06_covariance")
    covs = []
    for law in laws:
        ey, ez = _moment(law, lambda o: o["Y"]), _moment(law, lambda o: o["Z"])
        covs.append(_moment(law, lambda o: (o["Y"] - ey) * (o["Z"] - ez)))
    assert all(c != 0 for c in covs), covs


def test_the_ratio_laws_keep_the_denominator_away_from_zero():
    for law in _corpus_laws("A07_ratio_of_means"):
        assert _moment(law, lambda o: o["Z"]) > 0


def test_the_strict_threshold_renders_differently_from_the_closed_one():
    """Without a rendering a strict-threshold candidate could not reach the
    kernel at all; with one, it is a different Lean term from Step's."""
    from autoeif.formal.lean_codegen import lean_expr

    arg = Add((Const(Fraction(1)), Mul((Const(Fraction(-1)), Obs("Y")))))
    closed, strict = lean_expr(Step(arg)), lean_expr(StrictStep(arg))
    assert "≤" in closed and "<" in strict and closed != strict
