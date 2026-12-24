"""Scalar targets with finite-sum oracles: 50 cases (42 supported, 8 boundary).

The oracle and registry nodes import no AutoEIF code. Production interpreters
are the subjects of the later tests in this file, never sources of target values or derivatives.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction as F

import pytest
from _gate_access import checked_derivative_ir

FAMILIES = ("N", "J", "L", "F", "H", "R")
VARIANTS = ("base", "rename", "reorder", "x_units", "y_units", "definitions", "composition")
POSITIVE_IDS = tuple(f"S{family}_{variant}" for family in FAMILIES for variant in VARIANTS)
BOUNDARY_IDS = ("B_power10", "B_power_minus10", "B_local_fixed_root", "B_fixed_root_law",
                "B_missing_overlap", "B_repeated_root", "B_no_real_root", "B_multiple_roots")
CASE_IDS = POSITIVE_IDS + BOUNDARY_IDS
MUTATION_FAMILIES = ("N", "F", "H")
POINTS = tuple((F(x), F(y)) for x, y in ((-1, 1), (-1, 4), (1, 1), (1, 4), (3, 1), (3, 4)))
WEIGHTS = ((2, 3, 5, 7, 11, 13), (13, 5, 2, 11, 7, 3), (7, 13, 11, 2, 3, 5))
Q = {F(-1): F(1, 5), F(1): F(3, 10), F(3): F(1, 2)}
DIRECTIONS = tuple(tuple(F(int(j == i) - int(j == 5)) for j in range(6)) for i in range(5))
STEPS = (F(1, 4000), F(1, 8000), F(1, 16000))
PAIR_RTOL = F(1, 10**7)
CENTER_ATOL = F(1, 10**10)
CONVERGENCE_ATOL = F(1, 10**18)


@dataclass(frozen=True)
class CellLaw:
    """Test-owned rational table; no dependency on a production law constructor."""

    coords: tuple[str, ...]
    support: tuple[tuple[F, ...], ...]
    probs: tuple[F, ...]
    label: str


def c(value):
    return {"op": "const", "value": str(value)}


def coord(name):
    return {"op": "coord", "name": name}


def ref(name):
    return {"op": "ref", "name": name}


def op(name, *args):
    return {"op": name, "args": list(args)}


def power(body, exponent=2):
    return {"op": "pow", "base": body, "power": exponent}


def avg(body, *over, law="P"):
    return {"op": "expectation", "body": body, "over": list(over), "law": law}


def ce(body, given):
    return {"op": "conditional_expectation", "body": body, "given": [given], "law": "P"}


def parameter(name):
    return {"op": "parameter", "name": name}


def root(name, equation, lo, hi, law="P"):
    return {"op": "root", "parameter": name, "equation": equation,
            "bracket": [str(lo), str(hi)], "law": law}


def _names(case_id):
    return ("Dose", "Response") if case_id.endswith("_rename") else ("X", "Y")


def _route(case_id):
    return "auto" if case_id.startswith("SF_") else "point_mass"


def _fixed_law(case_id, xn):
    return {"kind": "fixed_finite", "coordinates": [xn],
            "support": [[str(2*x + 7 if case_id.endswith("_x_units") else x)] for x in Q],
            "weights": [str(w) for w in Q.values()]}


def frozen_input(case_id):
    """Ordinary primitive compositions; identifiers dispatch only this test builder."""
    assert case_id in CASE_IDS
    xn, yn = _names(case_id)
    x, y = coord(xn), coord(yn)
    if case_id.endswith("_x_units"):
        x = op("div", op("sub", x, c(7)), c(2))
    if case_id.endswith("_y_units"):
        y = op("div", op("add", y, c(5)), c(3))
    ex, ey = avg(x, xn), avg(y, yn)
    ex2, ey2 = avg(power(x), xn), avg(power(y), yn)
    definitions, laws = {}, {}
    family = case_id[1] if case_id in POSITIVE_IDS else "B"
    if family == "N":
        body = op("add", op("div", avg(power(op("add", x, op("mul", c(2), y)), 3), xn, yn),
                                      op("add", c(3), avg(power(op("sub", x, y)), xn, yn))),
                  op("mul", ex2, ey))
    elif family == "J":
        definitions = {"ratio": op("div", ref("mixed"), op("add", c(4), ref("x2"))),
                       "variance": op("sub", ref("y2"), power(ref("mean"))),
                       "mixed": avg(op("mul", x, power(y)), xn, yn),
                       "x2": ex2, "y2": ey2, "mean": ey}
        body = op("mul", ref("ratio"), op("div", ref("variance"), op("add", c(2), ref("y2"))))
    elif family == "L":
        definitions = {"conditional_mean": ce(y, xn), "second": ey2}
        body = op("add", op("div", avg(power(op("sub", ref("conditional_mean"), x), 3), xn),
                                       op("add", c(3), ref("second"))),
                  op("div", ref("second"), op("add", c(4), ex2)))
    elif family == "F":
        definitions = {"variance_cell": op("sub", ref("second_cell"), power(ref("first_cell"))),
                       "second_cell": ce(power(y), xn), "first_cell": ce(y, xn), "second": ey2}
        laws = {"Q": _fixed_law(case_id, xn)}
        body = op("div", avg(op("mul", ref("variance_cell"), op("add", c(1), ref("first_cell"))),
                             xn, law="Q"), op("add", c(3), ref("second")))
    elif family == "H":
        redraw = avg(power(op("add", x, y), 3), xn)
        body = op("div", avg(op("mul", op("add", c(1), power(y)), redraw), xn, yn),
                  op("add", c(5), ex2, ey2))
    elif family == "R":
        definitions = {"moment": op("add", ey2, power(ex)), "coefficient": op("add", c(2), ey),
                       "scale": op("add", c(2), ex2)}
        definitions["ratio_root"] = root("rho", op("sub", op("mul", parameter("rho"),
                                           ref("coefficient")), ref("moment")), 0, 20)
        definitions["positive_root"] = root("sigma", op("sub", power(parameter("sigma")),
                                                     power(ref("scale"))), 1, 20)
        body = op("add", op("div", ref("ratio_root"), op("add", c(1), ref("positive_root"))),
                  op("div", power(ref("ratio_root")), op("add", c(3), ref("positive_root"))))
    elif case_id in {"B_power10", "B_power_minus10"}:
        body = power(op("add", c(1), ey2), 10 if case_id == "B_power10" else -10)
    elif case_id == "B_local_fixed_root":
        laws = {"Q": _fixed_law(case_id, xn)}
        body = avg(root("local", op("sub", parameter("local"), ce(y, xn)), 0, 5), xn, law="Q")
    elif case_id == "B_fixed_root_law":
        laws = {"Q": _fixed_law(case_id, xn)}
        body = root("fixed", op("sub", parameter("fixed"), avg(power(x), xn, law="Q")), 0, 20, law="Q")
    elif case_id == "B_missing_overlap":
        laws = {"Q": {"kind": "fixed_finite", "coordinates": [xn], "support": [["9"]], "weights": ["1"]}}
        body = avg(power(ce(y, xn), 3), xn, law="Q")
    elif case_id == "B_repeated_root":
        body = root("double", power(op("sub", parameter("double"), ey)), 0, 5)
    elif case_id == "B_no_real_root":
        body = root("absent", op("add", power(parameter("absent")), c(1), ex2), -20, 20)
    else:
        assert case_id == "B_multiple_roots"
        body = root("unselected", op("sub", power(parameter("unselected")),
                                    power(op("add", c(2), ex2))), -20, 20)
    if case_id.endswith("_definitions"):
        definitions = dict(reversed(tuple(definitions.items())))
        definitions["whole"] = body
        body = op("div", op("add", ref("whole"), ref("whole")), c(2))
    elif case_id.endswith("_composition"):
        # This changes the scientific target; its oracle is transformed too.
        definitions["whole"] = body
        body = op("div", power(op("add", ref("whole"), c(1))), op("add", c(7), ey2))
    program = {"version": 1, "definitions": definitions, "body": body}
    if laws:
        program["laws"] = laws
    observation = [yn, xn] if case_id.endswith("_reorder") else [xn, yn]
    return {"estimand": {"kind": "expression", "program": program}, "model": {
        "kind": "nonparametric", "observation": observation,
        "structured_assumptions": [{"kind": "iid"}, *(
            {"kind": "discrete", "of": name} for name in observation)]}}


def frozen_laws(case_id):
    xn, yn = _names(case_id)
    points = POINTS
    if case_id.endswith("_x_units"):
        points = tuple((2*x + 7, y) for x, y in points)
    if case_id.endswith("_y_units"):
        points = tuple((x, 3*y - 5) for x, y in points)
    coordinates = (xn, yn)
    if case_id.endswith("_reorder"):
        coordinates, points = (yn, xn), tuple((y, x) for x, y in points)
    return tuple(CellLaw(coordinates, points, tuple(F(w, sum(row)) for w in row),
                         f"{case_id}-law{i}") for i, row in enumerate(WEIGHTS))


def _cells(case_id, law):
    points = law.support
    if case_id.endswith("_reorder"):
        points = tuple((x, y) for y, x in points)
    if case_id.endswith("_x_units"):
        points = tuple(((x-7)/2, y) for x, y in points)
    if case_id.endswith("_y_units"):
        points = tuple((x, (y+5)/3) for x, y in points)
    return tuple((x, y, p) for (x, y), p in zip(points, law.probs))


def original_target_oracle(case_id, law):
    """Direct Fraction cell sums, with all moving P quantities recomputed."""
    cells = _cells(case_id, law)
    ex = sum((p*x for x, _, p in cells), F(0))
    ey = sum((p*y for _, y, p in cells), F(0))
    ex2 = sum((p*x*x for x, _, p in cells), F(0))
    ey2 = sum((p*y*y for _, y, p in cells), F(0))
    masses = {x: sum((p for u, _, p in cells if u == x), F(0)) for x in Q}
    first = {x: sum((p*y for u, y, p in cells if u == x), F(0))/masses[x] for x in Q}
    second = {x: sum((p*y*y for u, y, p in cells if u == x), F(0))/masses[x] for x in Q}
    family = case_id[1] if case_id in POSITIVE_IDS else "B"
    if family == "N":
        value = sum((p*(x+2*y)**3 for x, y, p in cells), F(0)) / (
            3 + sum((p*(x-y)**2 for x, y, p in cells), F(0))) + ex2*ey
    elif family == "J":
        value = sum((p*x*y*y for x, y, p in cells), F(0))/(4+ex2) * (ey2-ey**2)/(2+ey2)
    elif family == "L":
        value = sum((masses[x]*(first[x]-x)**3 for x in Q), F(0))/(3+ey2) + ey2/(4+ex2)
    elif family == "F":
        value = sum((Q[x]*(second[x]-first[x]**2)*(1+first[x]) for x in Q), F(0))/(3+ey2)
    elif family == "H":
        # X redraw uses P_X; outer Y is held, without conditioning or redrawing Y.
        value = sum((p*(1+y*y)*sum((q*(u+y)**3 for u, _, q in cells), F(0))
                     for _, y, p in cells), F(0))/(5+ex2+ey2)
    elif family == "R":
        rho, sigma = (ey2+ex**2)/(2+ey), 2+ex2
        value = rho/(1+sigma) + rho**2/(3+sigma)
    elif case_id == "B_power10":
        return (1+ey2)**10
    elif case_id == "B_power_minus10":
        return (1+ey2)**-10
    elif case_id == "B_local_fixed_root":
        return sum((Q[x]*first[x] for x in Q), F(0))
    elif case_id == "B_fixed_root_law":
        return sum((Q[x]*x*x for x in Q), F(0))
    else:
        raise ValueError("No regular identified selected target on the declared domain")
    return (value+1)**2/(7+ey2) if case_id.endswith("_composition") else value


def _perturb(law, direction, step):
    assert sum(direction) == 0
    probabilities = tuple(p + step*d for p, d in zip(law.probs, direction))
    assert sum(probabilities) == 1 and min(probabilities) > 0
    return CellLaw(law.coords, law.support, probabilities, law.label + "-path")


def _oracle_derivative(case_id, law, direction):
    values = tuple((original_target_oracle(case_id, _perturb(law, direction, h)) -
                    original_target_oracle(case_id, _perturb(law, direction, -h)))/(2*h)
                   for h in STEPS)
    assert abs(values[2]-values[1]) <= F(2, 5)*abs(values[1]-values[0]) + CONVERGENCE_ATOL, (
        case_id, "oracle convergence uncertainty", values)
    return (4*values[2]-values[1])/3, values


def _params(case_id, law, spec):
    out = {spec.estimand.parameter_name: original_target_oracle(case_id, law)}
    if case_id.startswith("SR_"):
        cells = _cells(case_id, law)
        ex = sum((p*x for x, _, p in cells), F(0))
        ey = sum((p*y for _, y, p in cells), F(0))
        ex2 = sum((p*x*x for x, _, p in cells), F(0))
        ey2 = sum((p*y*y for _, y, p in cells), F(0))
        out.update(rho=(ey2+ex**2)/(2+ey), sigma=2+ex2)
    return out


ORACLE_DESCRIPTION = {
    "N": "E_P[(X+2Y)^3]/(3+E_P[(X-Y)^2])+E_P[X^2]E_P[Y]",
    "J": "E_P[XY^2]/(4+E_P[X^2]) * Var_P(Y)/(2+E_P[Y^2])",
    "L": "E_PX[(E_P[Y|X]-X)^3]/(3+E_P[Y^2])+E_P[Y^2]/(4+E_P[X^2])",
    "F": "E_QX[Var_P(Y|X)(1+E_P[Y|X])]/(3+E_P[Y^2]); Q fixed",
    "H": "E_PXY[(1+Y^2)E_PXredraw[(Xredraw+Yheld)^3]]/(5+E_P[X^2]+E_P[Y^2])",
    "R": "rho/(1+sigma)+rho^2/(3+sigma); rho=(E_P[Y^2]+E_P[X]^2)/(2+E_P[Y]), sigma=2+E_P[X^2]",
}
BOUNDARY_REASON = {
    "B_power10": "valid smooth finite scalar (1+E_P[Y^2])^10; grammar power limit is 8",
    "B_power_minus10": "valid smooth finite scalar (1+E_P[Y^2])^-10; positive base; power limit is -8",
    "B_local_fixed_root": "valid X-local simple root E_P[Y|X] in (0,5), averaged under fixed Q; nested/local roots unsupported",
    "B_fixed_root_law": "valid fixed-Q scalar linear root E_Q[X^2]=5; root law selector accepts only P",
    "B_missing_overlap": "Q puts mass at X=9 absent from P; E_P[Y|9] not identified by P",
    "B_repeated_root": "unique real interior root E_P[Y] has zero Jacobian; selector requires simple roots",
    "B_no_real_root": "theta^2+1+E_P[X^2]>0, so no real root exists",
    "B_multiple_roots": "two simple interior roots +/- (2+E_P[X^2]); bracket does not identify one",
}


def full_manifest():
    rows = []
    for case_id in CASE_IDS:
        family = case_id[1] if case_id in POSITIVE_IDS else "B"
        category = "conditionally_supported" if family in {"F", "R"} else "common_supported"
        if case_id in BOUNDARY_IDS:
            category = "valid_deferred" if case_id in BOUNDARY_IDS[:4] else "invalid_domain"
        rows.append({"id": case_id, "family": family, "category": category,
                     "spec": frozen_input(case_id), "public_derivation_path": _route(case_id),
                     "sampling_design": {"kind": "iid", "observation_unit": "one jointly observed pair",
                                         "provenance": "explicit structured_assumptions"},
                     "assumptions": ["exact six-cell joint nonparametric law with positive mass",
                                     "finite moments; explicit outer scalar divisors at least 2; "
                                     "conditional cell masses strictly positive",
                                     "F: Q fixed through every perturbation and Q_X << P_X",
                                     "R: unique simple rational roots rho in (0,20), sigma in (1,20)"],
                     "laws": [{"coordinates": list(law.coords),
                               "support": [[str(v) for v in point] for point in law.support],
                               "weights": [str(p) for p in law.probs]} for law in frozen_laws(case_id)],
                     "paths": {"type": "P_t(cell)=P(cell)+t*d(cell); score=d/P",
                               "directions": [[str(d) for d in direction] for direction in DIRECTIONS],
                               "signed_steps": [str(s*h) for h in STEPS for s in (-1, 1)],
                               "probability_domain": "all masses strictly positive; total mass exactly one"},
                     "oracle": ORACLE_DESCRIPTION.get(family, BOUNDARY_REASON.get(case_id)),
                     "transformation": case_id.split("_", 1)[1],
                     "composition_rule": "(T+1)^2/(7+E_P[Y^2])" if case_id.endswith("_composition") else None,
                     "why_common_or_boundary": "finite smooth primitive composition" if family != "B"
                                                else BOUNDARY_REASON[case_id],
                     "tolerances": {"pair_rtol": str(PAIR_RTOL),
                                                  "center_atol": str(CENTER_ATOL),
                                                  "convergence_atol": str(CONVERGENCE_ATOL)},
                     "complexity": "two coordinates, six cells, three X strata, at most two scalar roots",
                     "auxiliary_mutations": ["sign_flip", "plus_one"] if case_id in (
                         f"S{f}_base" for f in MUTATION_FAMILIES) else []})
    return rows


def test_case_registry_counts():
    """The registry builds one JSON-serialisable row per case with the expected category counts."""
    json.dumps(full_manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert len(CASE_IDS) == 50 and len(set(CASE_IDS)) == 50
    categories = [row["category"] for row in full_manifest()]
    assert {category: categories.count(category) for category in set(categories)} == {
        "common_supported": 28, "conditionally_supported": 14, "valid_deferred": 4, "invalid_domain": 4}


def test_oracle_controls_and_invariance():
    """No production calls: lawful paths, domain proofs, transforms, semantic controls."""
    for family in FAMILIES:
        baseline = f"S{family}_base"
        nonzero = []
        for variant in VARIANTS:
            case_id = f"S{family}_{variant}"
            for law, original_law in zip(frozen_laws(case_id), frozen_laws(baseline)):
                pairs = [(law, original_law)]
                for direction in DIRECTIONS:
                    assert sum(direction) == 0
                    for h in STEPS:
                        pairs.extend((_perturb(law, direction, sign*h),
                                      _perturb(original_law, direction, sign*h)) for sign in (-1, 1))
                    derivative, _ = _oracle_derivative(case_id, law, direction)
                    nonzero.append(abs(derivative))
                for changed, control in pairs:
                    expected = original_target_oracle(baseline, control)
                    if variant == "composition":
                        ey2 = sum((p*y*y for _, y, p in _cells(baseline, control)), F(0))
                        expected = (expected+1)**2/(7+ey2)
                    assert original_target_oracle(case_id, changed) == expected
                    if family == "R":
                        cells = _cells(case_id, changed)
                        ex = sum((p*x for x, _, p in cells), F(0))
                        ey = sum((p*y for _, y, p in cells), F(0))
                        ex2 = sum((p*x*x for x, _, p in cells), F(0))
                        ey2 = sum((p*y*y for _, y, p in cells), F(0))
                        rho, sigma = (ey2+ex**2)/(2+ey), 2+ex2
                        assert 0 < rho < 20 and 1 < sigma < 20
                        assert 2+ey >= 3 and 2*sigma > 0
                assert sum(law.probs) == 1 and min(law.probs) > max(STEPS)
        assert max(nonzero) > F(1, 1000), (family, "zero action would not be discriminating")
    fixed_gaps, held_gaps = [], []
    for law in frozen_laws("SF_base"):
        cells = _cells("SF_base", law)
        ey2 = sum((p*y*y for _, y, p in cells), F(0))
        ex2 = sum((p*x*x for x, _, p in cells), F(0))
        mass = {x: sum((p for u, _, p in cells if u == x), F(0)) for x in Q}
        first = {x: sum((p*y for u, y, p in cells if u == x), F(0))/mass[x] for x in Q}
        second = {x: sum((p*y*y for u, y, p in cells if u == x), F(0))/mass[x] for x in Q}
        wrong_current = sum((mass[x]*(second[x]-first[x]**2)*(1+first[x]) for x in Q), F(0))/(3+ey2)
        fixed_gaps.append(abs(wrong_current-original_target_oracle("SF_base", law)))
        wrong_conditional = sum((p*(1+y*y)*(x+y)**3 for x, y, p in cells), F(0))/(5+ex2+ey2)
        held_gaps.append(abs(wrong_conditional-original_target_oracle("SH_base", law)))
        # A +1 shift is invisible to a zero-mass pairing but violates centering exactly.
        assert sum((p*F(1) for p in law.probs), F(0)) == 1
        assert all(sum((d*F(1) for d in direction), F(0)) == 0 for direction in DIRECTIONS)
        # Fixed-Q overlap remains positive under every declared perturbation.
        for direction in DIRECTIONS:
            for h in STEPS:
                for sign in (-1, 1):
                    changed = _cells("SF_base", _perturb(law, direction, sign*h))
                    assert all(sum((p for u, _, p in changed if u == x), F(0)) > 0 for x in Q)
    assert max(fixed_gaps) > F(1, 1000) and max(held_gaps) > F(1, 1000)


def _production_law(law):
    from autoeif.numeric import DiscreteLaw

    return DiscreteLaw(law.coords, law.support, law.probs, law.label)


def _run(spec, laws, output, case_id, **options):
    from autoeif import pipeline

    return pipeline.run(spec, laws=[_production_law(law) for law in laws], artifact_dir=output,
                        skip_formal=True, skip_continuous=True, derivation_path=_route(case_id), **options)


@pytest.mark.parametrize("case_id", POSITIVE_IDS, ids=POSITIVE_IDS)
def test_supported_case(case_id, tmp_path):
    from autoeif import pipeline
    from autoeif.ir import candidate_hash
    from autoeif.numeric import eval_ir, psi_evaluator
    from autoeif.spec import ProblemSpec

    spec, laws = ProblemSpec.from_dict(frozen_input(case_id)), frozen_laws(case_id)
    result = _run(spec, laws, tmp_path, case_id)
    assert result.candidate_node is not None and result.derivative_node is not None, result.to_dict()
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.formal is None and result.proof_scope is None
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    canonical_target = json.dumps(spec.estimand.params["program"].to_dict(), sort_keys=True,
                                  separators=(",", ":"), ensure_ascii=False)
    assert result.dependency_contract["target"]["sha256"] == hashlib.sha256(canonical_target.encode()).hexdigest()
    assert result.contract_binding["candidate_ir_sha256"] == result.candidate_sha
    assert result.contract_binding["candidate_is_derived"]
    nodes = [result.candidate_node, result.derivative_node]
    if result.raw_candidate_replay:
        replay_spec, replay = pipeline.replay_raw_report(result.to_dict())
        assert replay_spec == spec and candidate_hash(replay) == result.candidate_sha
        nodes.append(replay)
    subject = psi_evaluator(spec)
    for law in laws:
        assert subject(_production_law(law)) == original_target_oracle(case_id, law)
        params = _params(case_id, law, spec)
        node_values = tuple(tuple(eval_ir(node, dict(zip(law.coords, point)), _production_law(law), params=params)
                                  for point in law.support) for node in nodes)
        for values in node_values:
            assert abs(sum((p*v for p, v in zip(law.probs, values)), F(0))) <= CENTER_ATOL
        for direction in DIRECTIONS:
            expected, _ = _oracle_derivative(case_id, law, direction)
            pairings = tuple(sum((d*v for d, v in zip(direction, values)), F(0)) for values in node_values)
            assert all(abs(pairing-expected) <= PAIR_RTOL*(1+abs(expected)) for pairing in pairings), (
                case_id, law.label, direction, pairings, expected)
            for h in STEPS:
                for sign in (-1, 1):
                    changed = _perturb(law, direction, sign*h)
                    assert subject(_production_law(changed)) == original_target_oracle(case_id, changed)


@pytest.mark.parametrize("case_id", BOUNDARY_IDS, ids=BOUNDARY_IDS)
def test_boundary_case(case_id, tmp_path):
    from autoeif import pipeline
    from autoeif.spec import ProblemSpec, SpecError

    try:
        spec = ProblemSpec.from_dict(frozen_input(case_id))
        result = _run(spec, frozen_laws(case_id), tmp_path, case_id)
    except SpecError as exc:
        reason = str(exc)
    else:
        assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, pipeline.Verdict.FORMALLY_VERIFIED}
        assert result.numerical is None or result.numerical.status != "PASS"
        assert result.formal is None and result.proof_scope is None
        reason = result.error + " " + (result.numerical.reason if result.numerical else "")
    keywords = {
        "B_power10": ("power",), "B_power_minus10": ("power",),
        "B_local_fixed_root": ("nested", "root", "scalar", "averaging"),
        "B_fixed_root_law": ("root law", "law must be p", "root"),
        "B_missing_overlap": ("overlap", "conditioning", "cell", "mass", "support"),
        "B_repeated_root": ("jacobian", "simple", "singular", "repeated", "multiplicity"),
        "B_no_real_root": ("no real", "no root", "interior"),
        "B_multiple_roots": ("unique", "multiple", "ambiguous"),
    }[case_id]
    assert any(word in reason.lower() for word in keywords), (case_id, reason)


@pytest.mark.parametrize("family", MUTATION_FAMILIES, ids=MUTATION_FAMILIES)
def test_mutated_candidates_are_refuted(family, tmp_path):
    from autoeif import pipeline
    from autoeif.ir import Add, Const, Mul
    from autoeif.numeric import eval_ir
    from autoeif.spec import ProblemSpec

    case_id = f"S{family}_base"
    spec, laws = ProblemSpec.from_dict(frozen_input(case_id)), frozen_laws(case_id)
    good = _run(spec, laws, tmp_path / "control", case_id)
    assert good.numerical is not None and good.numerical.status == "PASS", good.to_dict()
    assert good.candidate_node is not None
    for label, mutant in (("sign_flip", Mul((Const(F(-1)), good.candidate_node))),
                          ("plus_one", Add((good.candidate_node, Const(F(1)))))):
        bad = _run(spec, laws, tmp_path / label, case_id, candidate_override=mutant)
        assert bad.numerical is not None and bad.numerical.status == "FAIL", bad.to_dict()
        assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
        # The refuted mutant is withheld by the output gate (formula and the
        # derivative IR it shares); the retained derivative is unchanged.
        assert bad.candidate_withheld["reason_codes"] == ["NUMERICAL_FAIL"]
        assert bad.derivative_sha == good.derivative_sha and checked_derivative_ir(bad) == good.derivative_ir
        assert bad.dependency_contract["target"]["sha256"] == good.dependency_contract["target"]["sha256"]
        assert bad.candidate_sha != good.candidate_sha and not bad.contract_binding["candidate_is_derived"]
        assert bad.formal is None and bad.proof_scope is None
        gaps = []
        for law in laws:
            values = tuple(eval_ir(mutant, dict(zip(law.coords, point)), _production_law(law),
                                   params=_params(case_id, law, spec)) for point in law.support)
            center = sum((p*v for p, v in zip(law.probs, values)), F(0))
            if label == "plus_one":
                assert abs(center-1) <= CENTER_ATOL
            else:
                assert abs(center) <= CENTER_ATOL
                gaps.extend(abs(sum((d*v for d, v in zip(direction, values)), F(0)) -
                                _oracle_derivative(case_id, law, direction)[0]) for direction in DIRECTIONS)
        if label == "sign_flip":
            assert max(gaps) > 100*PAIR_RTOL


def test_source_binding_mutation(tmp_path):
    from autoeif import pipeline
    from autoeif.spec import ProblemSpec

    case_id = "SH_base"
    spec, laws = ProblemSpec.from_dict(frozen_input(case_id)), frozen_laws(case_id)
    good = _run(spec, laws, tmp_path, case_id)
    assert good.numerical is not None and good.numerical.status == "PASS", good.to_dict()
    assert good.raw_candidate_replay, "Held-coordinate candidate must retain replayable raw semantics"
    replay_spec, _ = pipeline.replay_raw_report(good.to_dict())
    assert replay_spec == spec
    tampered = copy.deepcopy(good.to_dict())
    tampered["source_spec"]["estimand"]["program"]["body"] = c(0)
    with pytest.raises(ValueError, match="source|hash|binding"):
        pipeline.replay_raw_report(tampered)
