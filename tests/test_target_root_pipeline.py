"""Primitive selected roots reuse the compiler without freezing their values.

Expected influence functions below are handwritten. No compiler output supplies
the target evaluator, root values, or expected derivative. Root syntax remains
outside the formal route until its domain and regularity obligations are encoded.
"""
from fractions import Fraction

import pytest
import sympy as sp

from autoeif import pipeline
from autoeif.formal.routes import ExpressionRepresenterFullTangent
from autoeif.ir import Const, Expectation, Mul, Obs, Pow
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars, psi_evaluator
from autoeif.spec import ProblemSpec
from autoeif.symbols import reset_registry
from autoeif.target import TargetError


def const(value):
    return {"op": "const", "value": value}


def coord(name="Y"):
    return {"op": "coord", "name": name}


def parameter(name="theta"):
    return {"op": "parameter", "name": name}


def ref(name):
    return {"op": "ref", "name": name}


def arithmetic(op, *args):
    return {"op": op, "args": list(args)}


def power(body, exponent):
    return {"op": "pow", "base": body, "power": exponent}


def average(body=None, over=("Y",), law="P"):
    return {"op": "expectation", "body": coord() if body is None else body,
            "over": list(over), "law": law}


def root(name="theta", equation=None, bracket=(-10, 10)):
    return {"op": "root", "parameter": name,
            "equation": arithmetic("sub", average(), parameter(name))
            if equation is None else equation,
            "bracket": list(bracket), "law": "P"}


def specification(body, definitions=None, observation=("Y",), laws=None):
    program = {"version": 1, "definitions": definitions or {}, "body": body}
    if laws is not None:
        program["laws"] = laws
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": list(observation)}})


def point_law(reverse=False):
    probabilities = (Fraction(3, 4), Fraction(1, 4)) if reverse else (
        Fraction(1, 4), Fraction(3, 4))
    return DiscreteLaw(("Y",), ((Fraction(1),), (Fraction(3),)), probabilities)


def checked(spec, path, laws=None):
    result = pipeline.run(spec, laws=laws or [point_law()], artifact_dir=path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.numerical.n_directions > 0
    assert result.verdict is pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.derivative_node is not None
    return result


def composite_spec():
    return specification(arithmetic("add", power(ref("location"), 2),
                                    average(power(coord(), 2))),
                         {"location": root()})


def test_linear_root_outer_chain_and_direct_law_term_are_both_present(tmp_path):
    spec = composite_spec()
    laws = [point_law(), point_law(reverse=True)]
    result = checked(spec, tmp_path, laws)
    for law, mu, nu in zip(laws, (Fraction(5, 2), Fraction(3, 2)), (7, 3)):
        assert psi_evaluator(spec)(law) == mu**2 + nu
        assert law_scalars(spec, law)["theta"] == mu
        for (y,) in law.support:
            expected = 2 * mu * (y - mu) + y**2 - nu
            assert eval_ir(result.candidate_node, {"Y": y}, law,
                           params={"theta": mu}) == expected
            assert eval_ir(result.derivative_node, {"Y": y}, law,
                           params={"theta": mu}) == expected


def test_two_roots_keep_separate_parameters_and_chain_contributions(tmp_path):
    definitions = {
        "location": root(),
        "second": root("eta", arithmetic("sub", average(power(coord(), 2)),
                                          parameter("eta")), bracket=(-1, 20)),
    }
    spec = specification(arithmetic("mul", ref("location"), ref("second")), definitions)
    law = point_law()
    result = checked(spec, tmp_path, [law])
    mu, nu = Fraction(5, 2), Fraction(7)
    assert psi_evaluator(spec)(law) == mu * nu
    parameters = law_scalars(spec, law)
    assert parameters["theta"] == mu
    assert parameters["eta"] == nu
    for (y,) in law.support:
        assert eval_ir(result.candidate_node, {"Y": y}, law, params=parameters) == (
            nu * (y - mu) + mu * (y**2 - nu))


@pytest.mark.parametrize("sign, bracket", [(1, (1, 4)), (-1, (-4, -1))])
def test_nonlinear_selected_root_uses_its_own_parameter_jacobian(sign, bracket, tmp_path):
    equation = arithmetic("sub", power(parameter(), 2), power(average(), 2))
    spec = specification(power(root(equation=equation, bracket=bracket), 3))
    law = point_law()
    result = checked(spec, tmp_path, [law])
    mu, theta = Fraction(5, 2), sign * Fraction(5, 2)
    assert psi_evaluator(spec)(law) == theta**3
    assert law_scalars(spec, law)["theta"] == theta
    for (y,) in law.support:
        assert eval_ir(result.candidate_node, {"Y": y}, law,
                       params={"theta": theta}) == sign * 3 * mu**2 * (y - mu)


def test_root_conditional_coefficient_is_not_a_frozen_nuisance(tmp_path):
    conditional = {"op": "conditional_expectation", "body": coord(),
                   "given": ["X"], "law": "P"}
    coefficient = average(power(ref("regression"), 2), over=("X",))
    equation = arithmetic("sub", arithmetic("mul", coefficient, parameter()), const(1))
    spec = specification(root(equation=equation, bracket=(0, 10)),
                         {"regression": conditional}, observation=("X", "Y"))
    law = DiscreteLaw(("X", "Y"), tuple((Fraction(x), Fraction(y)) for x, y in
        ((0, 0), (0, 3), (1, 0), (1, 3))),
        (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 10)))
    result = checked(spec, tmp_path, [law])
    kappa, theta = Fraction(9, 5), Fraction(5, 9)
    assert psi_evaluator(spec)(law) == theta
    assert law_scalars(spec, law)["theta"] == theta
    for x, y in law.support:
        mean = Fraction(9, 5) if x == 0 else Fraction(3, 5)
        expected = -(2 * mean * (y - mean) + mean**2 - kappa) / kappa**2
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law,
                       params={"theta": theta}) == expected


@pytest.mark.parametrize("attack", ["wrong_sign", "frozen_root"])
def test_bad_candidates_cannot_rebind_the_compiled_root_derivative(attack, tmp_path):
    spec = composite_spec()
    good = checked(spec, tmp_path / "good")
    if attack == "wrong_sign":
        candidate = Mul((Const(Fraction(-1)), good.candidate_node))
    else:
        # Differentiate only the explicit E[Y²] term, freezing θ in θ².
        from autoeif.ir import Add

        square = Pow(Obs("Y"), 2)
        candidate = Add((square, Mul((Const(Fraction(-1)), Expectation(square)))))
    bad = pipeline.run(spec, laws=[point_law()], artifact_dir=tmp_path / attack,
                       skip_formal=True, skip_continuous=True, candidate_override=candidate)
    assert bad.numerical is not None, bad.error
    assert bad.numerical.status == "FAIL", bad.numerical.to_dict()
    assert bad.numerical.max_mean_zero_error == 0
    assert bad.derivative_sha == good.derivative_sha
    # The refuted candidate is withheld by the output gate, and with it the
    # derivative's public IR; the retained (private) derivative is unchanged.
    assert bad.candidate_withheld["reason_codes"] == ["NUMERICAL_FAIL"]
    assert bad.derivative_ir == "" and bad._withheld_derivative[1] == good.derivative_ir
    assert bad.candidate_sha != good.candidate_sha
    assert bad.verdict is not pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_root_lowering_reuses_lexical_p_q_scopes_and_one_binder():
    from autoeif.target_lower import lower_target_with_roots

    equation = arithmetic("sub", parameter(), average(arithmetic(
        "add", coord("X"), average(coord("X"), over=("X",))), over=("X",), law="Q"))
    spec = specification(arithmetic("add", ref("r"), ref("r")),
                         {"r": root(equation=equation)}, observation=("X",), laws={
                             "Q": {"kind": "fixed_finite", "coordinates": ["X"],
                                   "support": [[2]], "weights": [1]}})
    reset_registry()
    lowered = lower_target_with_roots(spec.estimand.params["program"], ("X",))
    assert len(lowered.roots) == 1
    binding = lowered.roots[0]
    assert binding.name == "theta"
    assert binding.parameter == sp.Symbol("theta", real=True)
    assert binding.bracket == (Fraction(-10), Fraction(10))
    assert lowered.expression == 2 * binding.parameter
    # E_Q[X + E_P[X]] = 2 + E_P[X], not 4. The P integral remains bound.
    assert binding.equation.has(sp.Integral)
    assert binding.equation.diff(binding.parameter) == 1
    assert "X" not in {str(symbol) for symbol in binding.equation.free_symbols}


def test_root_audit_keeps_equation_jacobian_and_unsimplified_target_identity(tmp_path):
    spec = specification(arithmetic("mul", const(0), root()))
    result = checked(spec, tmp_path / "first")
    contract = result.dependency_contract
    stages = contract["root_stages"]
    assert len(stages) == 1
    assert stages[0]["name"] == "theta"
    assert stages[0]["bracket"] == ["-10", "10"]
    for name in ("equation_sha256", "jacobian_sha256", "derivative_sha256"):
        assert len(stages[0][name]) == 64
    obligations = contract["conditions"]
    assert any(c["origin"] == "target_root_defining_relation" and not c["discharged"]
               for c in obligations)
    assert any(c["origin"] == "target_root_jacobian" and not c["discharged"]
               for c in obligations)
    changed = specification(arithmetic("mul", const(0), root(equation=arithmetic(
        "sub", arithmetic("add", average(), const(1)), parameter()))))
    other = checked(changed, tmp_path / "second")
    assert other.candidate_sha == result.candidate_sha
    assert other.dependency_contract["target"]["sha256"] != contract["target"]["sha256"]
    assert other.dependency_contract["root_stages"][0]["equation_sha256"] != (
        stages[0]["equation_sha256"])


@pytest.mark.parametrize("equation, bracket", [
    (arithmetic("sub", parameter(), const(5)), (0, 1)),  # no root
    (power(parameter(), 3), (-1, 1)),                  # zero Jacobian
    (arithmetic("sub", power(parameter(), 2), const(1)), (-2, 2)),  # two roots
    (parameter(), (0, 1)),                            # endpoint, not interior
])
def test_cancelled_undefined_root_cannot_be_numerically_or_formally_accepted(
        equation, bracket, tmp_path):
    spec = specification(arithmetic("mul", const(0), root(equation=equation, bracket=bracket)))
    route = ExpressionRepresenterFullTangent()
    assert not route.applies(spec, Const(Fraction(0)))
    assert "root" in route.why_not(spec, Const(Fraction(0))).lower()
    result = pipeline.run(spec, laws=[point_law()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY,
                                  pipeline.Verdict.FORMALLY_VERIFIED}
    if result.numerical is not None:
        assert result.numerical.status != "PASS"


def test_formal_admission_rejects_parameter_templates_even_when_root_cancels():
    spec = specification(arithmetic("mul", const(0), root()), {"template": parameter()})
    route = ExpressionRepresenterFullTangent()
    assert not route.applies(spec, Const(Fraction(0)))
    reason = route.why_not(spec, Const(Fraction(0))).lower()
    assert "root" in reason or "parameter" in reason


def test_nonroot_candidate_hash_and_audit_shape_are_unchanged(tmp_path):
    expression = checked(specification(average()), tmp_path / "expression")
    named = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                   "model": {"kind": "nonparametric", "observation": ["Y"]}})
    reference = pipeline.run(named, laws=[point_law()], artifact_dir=tmp_path / "named",
                             skip_formal=True, skip_continuous=True)
    assert reference.numerical.status == "PASS"
    assert expression.candidate_sha == reference.candidate_sha
    assert "root_stages" not in expression.dependency_contract


def test_root_parameter_cannot_shadow_the_outer_target_scalar():
    from autoeif.spec import SpecError

    with pytest.raises((TargetError, SpecError), match="parameter|shadow|reserved"):
        spec = specification(root(name="psi_plug"))
        pipeline._build_and_derive(spec)
