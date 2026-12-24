"""The registered cases of the matrix and sampling regression suite (protocol M2-S2-FROZEN-01).

The three controls import no production code and execute no candidates.
Candidate imports/calls occur only inside the case nodes, which run only when
AUTOEIF_REGRESSION_SUITE=1 (set by run_frozen_array.sh).
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import subprocess
import traceback
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

SUITE = Path(__file__).resolve().parents[1]
REPO = SUITE.parents[1]
MANIFEST = SUITE / "cases/cases.json"
# sha256 of the registered case list; the harness refuses to run on any other file.
FROZEN_MANIFEST_SHA256 = "c74aaf6c09179dd8790c78069c4836504c49d8ac587258d44e9490233380d5e2"
REGISTRATION = json.loads(MANIFEST.read_text(encoding="utf-8"))
CASES = REGISTRATION["cases"]
BY_ID = {case["id"]: case for case in CASES}


def _jsonable(value):
    if type(value) in (F, Decimal):
        return str(value)
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value  # Preserve finite display metrics in actual child reports.
    if type(value) in (tuple, list):
        return [_jsonable(v) for v in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {key: _jsonable(v) for key, v in value.items()}
    raise TypeError(f"unsupported evidence type: {type(value).__name__}")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _normalized(values):
    values = tuple(map(F, values))
    total = sum(values, F(0))
    assert total > 0
    return tuple(v/total for v in values)


def _decimal(value):
    value = F(value)
    return Decimal(value.numerator)/Decimal(value.denominator)


class CaseJournal:
    """Exclusive first-result journal of one case; append, flush, and fsync."""

    def __init__(self, case):
        self.case = case
        root = Path(os.environ["AUTOEIF_REGRESSION_SUITE_OUTPUT"])
        assert root.is_absolute() and root.is_dir() and not root.is_symlink()
        self.directory = root / case["id"]
        self.directory.mkdir(exist_ok=False)
        self.stream = (self.directory / "first-results.jsonl").open("x", encoding="utf-8")
        self.sequence = 0

    def emit(self, event, **details):
        record = {"protocol": REGISTRATION["protocol"], "case_id": self.case["id"],
                  "category": self.case["category"], "sequence": self.sequence,
                  "event": event, **details}
        line = _canonical(_jsonable(record))
        print("M2_S2_RECEIPT " + line, flush=True)
        self.stream.write(line + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.sequence += 1

    def close(self):
        self.stream.close()


def _production_guard(journal):
    """Check the case-list pin and record the modules of the tree under test."""
    observed = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    journal.emit("packet_identity", variable="manifest_sha256",
                 expected=FROZEN_MANIFEST_SHA256, observed=observed)
    assert observed == FROZEN_MANIFEST_SHA256, "registered case list changed"
    journal.emit("packet_identity", variable="harness_sha256", expected=None,
                 observed=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    modules = {}
    for name in ("autoeif.numeric", "autoeif.spec", "autoeif.target", "autoeif.pipeline",
                 "autoeif.matrix_pipeline", "autoeif.sampling_experiment",
                 "autoeif.sampling_finite", "autoeif.sampling_finite_contract"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        relative = "src/" + path.relative_to((REPO / "src").resolve()).as_posix()
        modules[name] = {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    journal.emit("production_modules", modules=modules,
                 source_commit_environment=os.environ.get("AUTOEIF_SOURCE_COMMIT"))


def _matrix_population(case):
    if "support_rule" in case:
        count = case["support_rule"]["count"]
        atoms = tuple((F(k), F(1+k % 3), F(k, 2)) for k in range(count))
        probabilities = (F(1, count),)*count
    else:
        atoms = tuple(tuple(map(F, point)) for point in case["atoms"])
        probabilities = _normalized(case["weights"])
    return atoms, probabilities


def _matrix_original(case, probabilities):
    """Original finite matrix/eigenvector target, with no compiler or DP oracle."""
    atoms, _ = _matrix_population(case)

    def mean(function):
        return sum((p*function(point) for p, point in zip(probabilities, atoms)), F(0))

    x, y, z = [mean(lambda point, i=i: point[i]) for i in range(3)]
    feature = case["feature"]
    if feature in ("mean", "equivalent_mean"):
        a, b, d = x, y, z
    elif feature == "second_moment":
        a, b, d = mean(lambda v: v[0]**2)+1, mean(lambda v: v[0]*v[1]), mean(lambda v: v[1]**2)-2
    elif feature == "nonlinear_mean":
        a, b, d = x*x+z, y/(1+z*z), z-x
    elif feature == "covariance":
        a = mean(lambda v: v[0]**2)-x*x
        b = mean(lambda v: v[0]*v[1])-x*y
        d = mean(lambda v: v[1]**2)-y*y+F(1, 3)
    elif feature == "positive_denominator":
        a, b, d = x/(2+z*z), y, z/(3+x*x)
    elif feature == "coordinate_product":
        a, b, d = mean(lambda v: v[0]*v[2])+2, mean(lambda v: v[1]**2)-F(1, 7), mean(lambda v: v[2]**2)-3
    elif feature == "trace_shift":
        a, b, d = x+x*z, y, z+x*z
    elif feature == "outer_shift":
        a, b, d = x*x-z, x*y+F(1, 5), y*y+1
    else:
        raise AssertionError("unregistered matrix feature")
    matrix = ((a, b), (b, d))
    r, s, denominator = map(F, case["basis"])
    q = ((r/denominator, -s/denominator), (s/denominator, r/denominator))
    scale = F(case["scale"])
    matrix = [[scale*sum((q[i][k]*matrix[k][n]*q[j][n]
                         for k in range(2) for n in range(2)), F(0))
               for j in range(2)] for i in range(2)]
    a, b, d = map(_decimal, (matrix[0][0], matrix[0][1], matrix[1][1]))
    gap = ((a-d)**2+4*b*b).sqrt()
    assert gap > 0, "supported oracle needs a positive external gap"
    eigenvalue = (a+d+case["branch"]*gap)/2
    vector = (b, eigenvalue-a)
    norm = sum(v*v for v in vector)
    assert norm > 0, "registered supported cases must avoid the zero eigenvector chart"
    projector = [[vector[i]*vector[j]/norm for j in range(2)] for i in range(2)]
    result = []
    for i in range(2):
        for j in range(2):
            p, m = projector[i][j], _decimal(matrix[i][j])
            if case["output"] == "projector":
                result.append(p)
            elif case["output"] == "affine":
                result.append(Decimal("1.5")*p+m/4)
            elif case["output"] == "trace_product":
                result.append((a+d)*p)
            elif case["output"] == "square_entries":
                result.append(p*p+m/7)
            else:
                raise AssertionError("unregistered matrix output composition")
    return tuple(result)


def _matrix_oracle(case):
    _, probabilities = _matrix_population(case)
    contract = REGISTRATION["matrix_contract"]
    with localcontext() as context:
        context.prec = contract["decimal_precision"]
        target = _matrix_original(case, probabilities)
        derivatives = []
        for index in range(len(probabilities)):
            estimates = []
            for h in map(F, contract["steps"]):
                high = _matrix_original(case, tuple(p+h*(int(i == index)-p)
                                                    for i, p in enumerate(probabilities)))
                low = _matrix_original(case, tuple(p-h*(int(i == index)-p)
                                                   for i, p in enumerate(probabilities)))
                estimates.append(tuple((a-b)/_decimal(2*h) for a, b in zip(high, low)))
            assert all(abs(a-b) <= Decimal(contract["stabilization_tolerance"])
                       for a, b in zip(*estimates)), "independent finite differences did not stabilize"
            derivatives.append(estimates[-1])
        means = [sum((_decimal(p)*row[i] for p, row in zip(probabilities, derivatives)), Decimal(0))
                 for i in range(4)]
        covariance = [[sum((_decimal(p)*row[i]*row[j] for p, row in zip(probabilities, derivatives)),
                           Decimal(0))-means[i]*means[j] for j in range(4)] for i in range(4)]
        contrast = case["contrast"]
        variance = sum(contrast[i]*covariance[i][j]*contrast[j] for i in range(4) for j in range(4))
        return {"target": target, "candidate": derivatives, "means": means,
                "covariance": covariance, "contrast_variance": variance}


def _matrix_source(case):
    # Construct only existing TargetProgram/Node syntax; the oracle above never reads it.
    from autoeif.numeric import DiscreteLaw
    from autoeif.spec import ProblemSpec
    from autoeif.target import Node, TargetProgram

    def c(value):
        return Node("const", value=F(value))

    def op(kind, *args):
        return Node(kind, args=tuple(args))

    def square(value):
        return Node("pow", args=(value,), power=2)

    names = tuple(case["roles"][i] for i in case["order"])
    coordinates = [Node("coord", name=name) for name in case["roles"]]

    def expectation(value):
        return Node("expectation", args=(value,), over=names)

    x, y, z = [expectation(value) for value in coordinates]
    exx = expectation(square(coordinates[0]))
    exy = expectation(op("mul", coordinates[0], coordinates[1]))
    eyy = expectation(square(coordinates[1]))
    feature = case["feature"]
    if feature == "mean":
        a, b, d = x, y, z
    elif feature == "equivalent_mean":
        a, b, d = [op("sub", expectation(op("add", value, c(5))), c(5)) for value in coordinates]
    elif feature == "second_moment":
        a, b, d = op("add", exx, c(1)), exy, op("sub", eyy, c(2))
    elif feature == "nonlinear_mean":
        a, b, d = op("add", square(x), z), op("div", y, op("add", c(1), square(z))), op("sub", z, x)
    elif feature == "covariance":
        a, b, d = op("sub", exx, square(x)), op("sub", exy, op("mul", x, y)), op("add", op("sub", eyy, square(y)), c(F(1, 3)))
    elif feature == "positive_denominator":
        a, b, d = op("div", x, op("add", c(2), square(z))), y, op("div", z, op("add", c(3), square(x)))
    elif feature == "coordinate_product":
        a = op("add", expectation(op("mul", coordinates[0], coordinates[2])), c(2))
        b, d = op("sub", eyy, c(F(1, 7))), op("sub", expectation(square(coordinates[2])), c(3))
    elif feature == "trace_shift":
        a, b, d = op("add", x, op("mul", x, z)), y, op("add", z, op("mul", x, z))
    elif feature == "outer_shift":
        a, b, d = op("sub", square(x), z), op("add", op("mul", x, y), c(F(1, 5))), op("add", square(y), c(1))
    else:
        raise AssertionError("unregistered matrix source")
    r, s, denominator = map(F, case["basis"])
    q = ((r/denominator, -s/denominator), (s/denominator, r/denominator))
    base = ((a, b), (b, d))
    scale = F(case["scale"])
    transformed = [[op("add", *(op("mul", c(scale*q[i][k]*q[j][n]), base[k][n])
                                for k in range(2) for n in range(2)))
                    for j in range(2)] for i in range(2)]
    a, b, d = transformed[0][0], transformed[0][1], transformed[1][1]

    def ref(name):
        return Node("ref", name=name)

    delta = op("sub", ref("entryA"), ref("entryD"))
    bracket = case.get("bracket", REGISTRATION["matrix_contract"][
        "default_bracket" if case["branch"] == 1 else "negative_bracket"])
    gap = Node("root", name="spectralRoot", bracket=tuple(map(F, bracket)), args=(
        op("sub", square(Node("parameter", name="spectralRoot")),
           op("add", square(delta), op("mul", c(4), square(ref("entryB"))))),))
    diagonal = op("div", delta, op("mul", c(2), ref("gap")))
    off = op("div", ref("entryB"), ref("gap"))
    projector = (op("add", c(F(1, 2)), diagonal), off, off, op("sub", c(F(1, 2)), diagonal))
    trace = op("add", ref("entryA"), ref("entryD"))
    entries = (ref("entryA"), ref("entryB"), ref("entryB"), ref("entryD"))
    if case["output"] == "affine":
        output = tuple(op("add", op("mul", c(F(3, 2)), p), op("mul", c(F(1, 4)), m)) for p, m in zip(projector, entries))
    elif case["output"] == "trace_product":
        output = tuple(op("mul", trace, p) for p in projector)
    elif case["output"] == "square_entries":
        output = tuple(op("add", square(p), op("mul", c(F(1, 7)), m)) for p, m in zip(projector, entries))
    else:
        assert case["output"] == "projector"
        output = projector
    program = TargetProgram(2, (("entryA", a), ("entryB", b), ("entryD", d), ("gap", gap)),
                            Node("stack", args=output, shape=(2, 2)))
    model = {"kind": "nonparametric", "observation": list(names),
             "structured_assumptions": [{"kind": "discrete", "of": name} for name in names]}
    if case.get("boundary") == "factorized_model":
        model.update(kind="factorized", factors=[
            {"of": name, "given": list(names[:i]), "status": "known" if i == 0 else "unrestricted"}
            for i, name in enumerate(names)])
    source = {"estimand": {"kind": "expression", "program": program.to_dict()}, "model": model}
    atoms, probabilities = _matrix_population(case)
    law = DiscreteLaw(names, tuple(tuple(point[i] for i in case["order"]) for point in atoms),
                      probabilities, case["id"])
    return ProblemSpec.from_dict(source), law, source


def _policy(case, history, x):
    xs, actions, ys = case["levels"]
    xi = xs.index(x)
    policy = case["policy"]
    t = len(history)+1
    if policy == "iid":
        t, signal = 0, 0
    elif policy == "reward":
        signal = ys.index(history[-1][2]) if history else 0
    elif policy == "action":
        signal = actions.index(history[-1][1]) if history else 0
    elif policy == "parity":
        signal = sum(xs.index(z[0])+actions.index(z[1])+ys.index(z[2]) for z in history) % 3
    elif policy == "round_context":
        signal = t+xi+(ys.index(history[-1][2]) if history else 0)
    elif policy == "whole_history":
        signal = sum((r+1)*(2*xs.index(z[0])+3*actions.index(z[1])+5*ys.index(z[2]))
                     for r, z in enumerate(history)) % 7
    else:
        raise AssertionError("unregistered predictable policy")
    return _normalized([2+(case["shift"]+j*(xi+1)+signal*(j+1)+t*j) % 5
                        for j in range(len(actions))])


def _sampling_inputs(case, observational=None):
    xs, actions, ys = [tuple(map(F, v)) for v in case["levels"]]
    triples = tuple(product(xs, actions, ys))
    roles = case["roles"]
    behavior, nuisance = [], []
    for t in range(1, case["horizon"]+1):
        for history in product(triples, repeat=t-1):
            past = [list(map(str, row)) for row in history]
            for x in xs:
                behavior.append({"round": t, "history": past, "x": str(x),
                                 "probabilities": list(map(str, _policy(case, history, x)))})
            nuisance.append({"round": t, "history": past, "values": [
                {"x": str(x), "a": str(a), "value": str(F(case["shift"]+t+len(history), 19))}
                for x in xs for a in actions]})
    definition = {"kind": "finite_history_v1", "roles": dict(zip(("context", "action", "outcome"), roles)),
                  "levels": {name: list(map(str, values)) for name, values in zip(
                      ("context", "action", "outcome"), (xs, actions, ys))},
                  "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                  "target_policy": {"id": "eta_frozen_m2s2", "rows": [
                      {"x": str(x), "probabilities": list(map(str, _normalized(weights)))}
                      for x, weights in zip(xs, case["eta"])]},
                  "behavior": behavior, "nuisance": nuisance}
    source = {"estimand": {"kind": "trajectory_policy_value", "stages": [roles],
                           "policy": "eta_frozen_m2s2", "state_measure": "counting"},
              "model": {"kind": "nonparametric", "observation": [roles[i] for i in case["order"]]},
              "sampling_design": {"kind": "iid" if case["policy"] == "iid" else "adaptive",
                                  "reveal_order": roles,
                                  "policy": {"kind": "fixed" if case["policy"] == "iid" else "adaptive",
                                             "predictable": True, "definition": definition},
                                  "propensity": {"knowledge": "known", "recorded": True},
                                  "positivity": {"declared": True, "lower_bound": "1/16"},
                                  "stationarity": "stationary", "horizon": {"kind": "fixed", "value": case["horizon"]},
                                  "stopping": {"kind": "fixed_horizon"}}}
    if case.get("boundary") == "zero_propensity":
        behavior[0]["probabilities"] = ["0", "1"]
    if case.get("boundary") == "population_assumption":
        source["model"]["assumptions"] = ["context probabilities fixed and known to equal 1/2"]
    px = _normalized(case["px"])
    obs = _normalized(case["obs"] if observational is None else observational)
    q = [_normalized(row) for row in case["q"]]
    masses = tuple(px[xs.index(x)]*obs[actions.index(a)]*
                   q[xs.index(x)*len(actions)+actions.index(a)][ys.index(y)] for x, a, y in triples)
    population = {"coords": [roles[i] for i in case["order"]],
                  "support": [tuple(point[i] for i in case["order"]) for point in triples],
                  "probs": masses, "label": case["id"]}
    return source, population


def _multiply(left, right):
    out = [F(0)]*(len(left)+len(right)-1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i+j] += a*b
    return out


def _solve(gram, actions):
    # Standalone elimination, not projection._solve_exact or any candidate helper.
    rows = [list(row)+[a] for row, a in zip(gram, actions)]
    for col in range(len(actions)):
        pivot = next(i for i in range(col, len(rows)) if rows[i][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v/scale for v in rows[col]]
        for i in range(len(rows)):
            if i != col:
                scale = rows[i][col]
                rows[i] = [a-scale*b for a, b in zip(rows[i], rows[col])]
    return [row[-1] for row in rows]


def _sampling_oracle(source, population):
    """Independent original law/target/likelihood; pi is looked up at each path history."""
    d = source["sampling_design"]["policy"]["definition"]
    roles = [d["roles"][k] for k in ("context", "action", "outcome")]
    xs, actions, ys = [tuple(map(F, d["levels"][k])) for k in ("context", "action", "outcome")]
    cells = tuple(product(xs, actions, ys))
    indices = [population["coords"].index(name) for name in roles]
    joint = {tuple(point[i] for i in indices): F(p)
             for point, p in zip(population["support"], population["probs"])}
    px = {x: sum((p for (xx, _, _), p in joint.items() if xx == x), F(0)) for x in xs}
    xa = {(x, a): sum((p for (xx, aa, _), p in joint.items() if (xx, aa) == (x, a)), F(0))
          for x in xs for a in actions}
    q = {cell: joint[cell]/xa[cell[0], cell[1]] for cell in cells}
    eta = {(F(row["x"]), a): F(p) for row in d["target_policy"]["rows"]
           for a, p in zip(actions, row["probabilities"])}
    behavior = {(row["round"], tuple(tuple(map(F, z)) for z in row["history"]), F(row["x"])):
                dict(zip(actions, map(F, row["probabilities"]))) for row in d["behavior"]}
    directions = []
    for x in xs[:-1]:
        directions.append((("context", (x,)), {x: 1/px[x], xs[-1]: -1/px[xs[-1]]}, {}, px[x]))
    for x, a, y in product(xs, actions, ys[:-1]):
        directions.append((("outcome", (x, a, y)), {},
                           {(x, a, y): 1/q[x, a, y], (x, a, ys[-1]): -1/q[x, a, ys[-1]]}, q[x, a, y]))
    target = sum((px[x]*eta[x, a]*q[x, a, y]*y for x, a, y in cells), F(0))
    derivatives, weights, scores = [], {}, {}
    for _, u, v, _ in directions:
        action = F(0)
        for cell in cells:
            x, a, y = cell
            curve = _multiply([px[x], px[x]*u.get(x, 0)], [q[cell], q[cell]*v.get(cell, 0)])
            action += eta[x, a]*y*curve[1]
        derivatives.append(action)
    horizon = source["sampling_design"]["horizon"]["value"]
    for history in product(cells, repeat=horizon):
        columns = []
        for _, u, v, _ in directions:
            likelihood = [F(1)]
            for t, cell in enumerate(history):
                x, a, _ = cell
                # Same fixed mapping at the NEW trajectory history, never frozen realized actions.
                factors = ([px[x], px[x]*u.get(x, 0)], [q[cell], q[cell]*v.get(cell, 0)],
                           [behavior[t+1, history[:t], x][a]])
                for factor in factors:
                    likelihood = _multiply(likelihood, factor)
            weights[history] = likelihood[0]
            columns.append(likelihood[1]/likelihood[0])
        scores[history] = columns
    assert sum(weights.values(), F(0)) == 1
    size = len(directions)
    assert all(sum((weights[h]*scores[h][i] for h in weights), F(0)) == 0 for i in range(size))
    gram = [[sum((weights[h]*scores[h][i]*scores[h][j] for h in weights), F(0))
             for j in range(size)] for i in range(size)]
    beta = _solve(gram, derivatives)
    candidate = {h: sum((b*s for b, s in zip(beta, scores[h])), F(0)) for h in weights}
    variance = sum((weights[h]*candidate[h]**2 for h in weights), F(0))
    return {"target": target, "directions": directions, "weights": weights, "scores": scores,
            "actions": derivatives, "gram": gram, "beta": beta, "candidate": candidate, "variance": variance}


def _oracle_receipt(oracle):
    return {"target": oracle["target"], "gram": oracle["gram"], "actions": oracle["actions"],
            "coefficients": oracle["beta"], "variance": oracle["variance"],
            "basis": [{"kind": key[0], "cell": key[1], "scale_to_runtime": scale}
                      for key, _, _, scale in oracle["directions"]],
            "trajectories": [{"history": h, "probability": p, "scores": oracle["scores"][h],
                              "candidate": oracle["candidate"][h]} for h, p in oracle["weights"].items()]}


def _reject(journal, label, supplied, function, exceptions):
    journal.emit("mutation_input", mutation=label, supplied=supplied)
    try:
        function()
    except exceptions as exc:
        journal.emit("mutation_rejected", mutation=label, exception_type=type(exc).__name__, message=str(exc))
    else:
        journal.emit("mutation_unexpectedly_accepted", mutation=label)
        raise AssertionError(f"required rejection accepted mutation {label}")


def _run_matrix(case, journal, tmp_path):
    from autoeif.ir import Add, Const
    from autoeif.matrix_pipeline import replay_matrix_report, run_matrix

    spec, law, source = _matrix_source(case)
    journal.emit("inputs", source=source, law={"coords": law.coords, "support": law.support, "probs": law.probs})
    if case["category"] == "supported":
        oracle = _matrix_oracle(case)
        journal.emit("independent_oracle", oracle=oracle)
    result = run_matrix(spec, laws=(law,), artifact_dir=tmp_path, fixed_contrast=case["contrast"])
    report = result.to_dict()
    journal.emit("actual_baseline", report=report)
    if case["category"] != "supported":
        assert result.status == case["expected_status"], report
        assert case["expected_reason"] in result.error
        assert not result.components, "boundary refusal must precede component generation"
        journal.emit("expected_boundary", status=result.status, reason=result.error)
        return
    assert result.status == "PASS", report
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert all(report[k] is False for k in ("matrix_efficiency_established", "clt_established",
                                           "confidence_interval_validity_established"))
    row = report["joint_numerical_verification"]["laws"][0]
    tolerance = Decimal(REGISTRATION["matrix_contract"]["tolerance"])
    with localcontext() as context:
        context.prec = REGISTRATION["matrix_contract"]["decimal_precision"]
        assert all(abs(_decimal(a)-b) <= tolerance for a, b in zip(row["target_values"], oracle["target"]))
        for i in range(4):
            assert abs(oracle["means"][i]) <= tolerance
            for actual, expected in zip(row["candidate_values"][i], oracle["candidate"]):
                assert abs(_decimal(actual["value"])-expected[i]) <= tolerance
            assert all(abs(_decimal(row["covariance"][i][j])-oracle["covariance"][i][j]) <= tolerance
                       for j in range(4))
        assert abs(_decimal(row["contrast"]["variance"])-oracle["contrast_variance"]) <= tolerance
    replay_matrix_report(copy.deepcopy(report))
    journal.emit("baseline_replay", outcome="PASS")
    for mutation in case["mutations"]:
        if mutation in ("wrong_candidate", "centering"):
            good = result.components[0].candidate_node
            bad = Const(0) if mutation == "wrong_candidate" else Add((good, Const(1)))
            if mutation == "wrong_candidate":
                assert any(abs(row[0]) > tolerance for row in oracle["candidate"])
            journal.emit("mutation_input", mutation=mutation, candidate=bad.serialize())
            observed = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / mutation,
                                  candidate_overrides=(bad, None, None, None))
            journal.emit("mutation_actual", mutation=mutation, report=observed.to_dict())
            assert observed.status == "FAIL", observed.to_dict()
            continue
        altered = copy.deepcopy(report)
        saved = altered["joint_numerical_verification"]["laws"][0]
        if mutation == "scope":
            altered["matrix_efficiency_established"] = True
        elif mutation == "covariance":
            saved["covariance"][0][0] = str(F(saved["covariance"][0][0])+1)
        elif mutation == "source":
            altered["source_spec"]["model"]["observation"].reverse()
            altered["source_spec_sha256"] = _digest(altered["source_spec"])
        elif mutation == "root_interval":
            saved["target_evaluation"]["roots"][0]["interval"] = ["1", "1"]
        else:
            raise AssertionError("unknown frozen matrix mutation")
        altered["matrix_record_sha256"] = _digest({k: v for k, v in altered.items() if k != "matrix_record_sha256"})
        _reject(journal, mutation, altered, lambda: replay_matrix_report(altered), (ValueError,))


def _compare_sampling(result, oracle):
    assert result.target == oracle["target"]
    assert result.rank == len(result.basis) == len(oracle["directions"])
    assert result.candidate_mean == 0 and not any(result.pairing_residuals)
    assert len(result.trajectories) == len(oracle["weights"])
    assert len({row.history for row in result.trajectories}) == len(result.trajectories)
    mapping = {key: i for i, (key, _, _, _) in enumerate(oracle["directions"])}
    permutation = [mapping[b.kind, b.cell] for b in result.basis]
    for i, direction in enumerate(result.basis):
        j = permutation[i]
        scale = oracle["directions"][j][3]
        assert direction.local_radius > 0
        assert direction.target_action == oracle["actions"][j]*scale
        assert result.coefficients[i] == oracle["beta"][j]/scale
        assert all(result.gram[i][k] == oracle["gram"][j][permutation[k]]*scale*
                   oracle["directions"][permutation[k]][3] for k in range(len(permutation)))
    for row in result.trajectories:
        h = row.history
        assert row.probability == oracle["weights"][h]
        assert row.scores == tuple(oracle["scores"][h][j]*oracle["directions"][j][3] for j in permutation)
        assert row.candidate == oracle["candidate"][h]
    assert result.variance == oracle["variance"]
    assert sum((oracle["weights"][h]*oracle["candidate"][h] for h in oracle["weights"]), F(0)) == 0


def _run_sampling(case, journal):
    from autoeif.numeric import DiscreteLaw
    from autoeif.sampling_experiment import (
        FiniteExperimentBudget,
        FiniteExperimentError,
        evaluate_finite_experiment,
        replay_finite_experiment,
    )
    from autoeif.sampling_finite_contract import (
        FiniteHistoryContractError,
        FiniteHistoryResourceLimit,
    )
    from autoeif.spec import ProblemSpec

    source, population = _sampling_inputs(case)
    journal.emit("inputs", source=source, population=population)
    spec = ProblemSpec.from_dict(source)
    law = DiscreteLaw(tuple(population["coords"]), tuple(population["support"]),
                      tuple(population["probs"]), population["label"])
    budget = FiniteExperimentBudget(**case.get("budget", REGISTRATION["sampling_contract"]["budget"]))
    if case["category"] != "supported":
        exception = {"FiniteExperimentError": FiniteExperimentError,
                     "FiniteHistoryContractError": FiniteHistoryContractError,
                     "FiniteHistoryResourceLimit": FiniteHistoryResourceLimit}[case["expected_exception"]]
        try:
            unexpected = evaluate_finite_experiment(spec, law, budget=budget)
        except exception as exc:
            journal.emit("actual_boundary", exception_type=type(exc).__name__, message=str(exc))
            assert case["expected_reason"] in str(exc)
        else:
            journal.emit("unexpected_boundary_acceptance", report=unexpected.to_dict())
            raise AssertionError("registered boundary was accepted")
        return
    oracle = _sampling_oracle(source, population)
    journal.emit("independent_oracle", oracle=_oracle_receipt(oracle))
    result = evaluate_finite_experiment(spec, law, budget=budget)
    report = result.to_dict()
    journal.emit("actual_baseline", report=report)
    assert result.status == "PASS", report
    assert report["finite_experiment_representation_established"] is True
    assert all(report[key] is False for key in (
        "finite_experiment_canonical_gradient_established", "design_validity_established",
        "sequential_efficiency_established", "universal_geometry_established", "formally_verified",
        "qmd_established", "clt_established", "ci_validity_established", "compiled_dependencies_authenticated"))
    _compare_sampling(result, oracle)
    replay_finite_experiment(copy.deepcopy(report), budget=budget)
    journal.emit("baseline_replay", outcome="PASS")
    for mutation in case["mutations"]:
        if mutation == "observational_mass":
            changed_source, changed_population = _sampling_inputs(case, case["obs_alternative"])
            journal.emit("mutation_input", mutation=mutation, source=changed_source, population=changed_population)
            changed_law = DiscreteLaw(tuple(changed_population["coords"]), tuple(changed_population["support"]),
                                      tuple(changed_population["probs"]), changed_population["label"])
            changed = evaluate_finite_experiment(ProblemSpec.from_dict(changed_source), changed_law, budget=budget)
            journal.emit("mutation_actual", mutation=mutation, report=changed.to_dict())
            assert changed.status == "PASS"
            _compare_sampling(changed, _sampling_oracle(changed_source, changed_population))
            assert (changed.target, changed.basis, changed.gram, changed.coefficients, changed.trajectories) == (
                result.target, result.basis, result.gram, result.coefficients, result.trajectories)
            continue
        altered = copy.deepcopy(report)
        if mutation == "shared_kernel":
            altered["shared_kernels"]["sharing"] = "one independent p/q for each round"
            altered["shared_kernels_sha256"] = _digest(altered["shared_kernels"])
        elif mutation == "propensity":
            definition = altered["sampling_design"]["policy"]["definition"]
            probabilities = definition["behavior"][0]["probabilities"]
            probabilities[0], probabilities[-1] = str(F(probabilities[0])+F(1, 100)), str(F(probabilities[-1])-F(1, 100))
            altered["sampling_design_sha256"] = _digest(altered["sampling_design"])
        elif mutation == "centering":
            altered["trajectories"][0]["candidate"] = str(F(altered["trajectories"][0]["candidate"])+1)
        elif mutation == "scope":
            altered["sequential_efficiency_established"] = True
        elif mutation == "source_target":
            definition = altered["source_spec"]["sampling_design"]["policy"]["definition"]
            probabilities = definition["target_policy"]["rows"][0]["probabilities"]
            probabilities[0], probabilities[-1] = str(F(probabilities[0])+F(1, 100)), str(F(probabilities[-1])-F(1, 100))
            altered["sampling_design"] = copy.deepcopy(altered["source_spec"]["sampling_design"])
            altered["source_spec_sha256"] = _digest(altered["source_spec"])
            altered["sampling_design_sha256"] = _digest(altered["sampling_design"])
        elif mutation == "gram":
            altered["gram"][0][0] = str(F(altered["gram"][0][0])+1)
        else:
            raise AssertionError("unknown frozen experiment mutation")
        _reject(journal, mutation, altered, lambda: replay_finite_experiment(altered, budget=budget),
                (FiniteExperimentError,))


def test_manifest_contract():
    """No candidate/import execution: all denominators, bounds, and literal input domains."""
    expected = [f"M2F{i:02d}" for i in range(1, 21)] + [f"S2F{i:02d}" for i in range(1, 21)]
    assert [c["id"] for c in CASES] == expected and len(BY_ID) == 40
    assert Counter(c["category"] for c in CASES) == {
        "supported": 32, "specifically_invalid": 3, "valid_but_deferred": 3, "engineering_resource": 2}
    assert REGISTRATION["seed"] == 2026101602 and REGISTRATION["random_draws"] == 0
    maxima = [0, 0, 0]
    for c in CASES:
        assert sorted(c["order"]) == [0, 1, 2] and len(set(c["roles"])) == 3
        if c["id"].startswith("M2"):
            r, s, d = c["basis"]
            assert r*r+s*s == d*d and F(c["scale"]) > 0
            atoms, probabilities = _matrix_population(c)
            assert len(atoms) == len(probabilities) and sum(probabilities, F(0)) == 1
            assert all(p > 0 for p in probabilities)
            assert len(c["contrast"]) == 4 and c["branch"] in (-1, 1)
            assert len(atoms) <= 4 or c["boundary"] == "cell_budget"
        else:
            xs, actions, ys = c["levels"]
            assert all(len(set(levels)) == len(levels) for levels in c["levels"])
            assert 1 <= c["horizon"] <= 3 and len(c["q"]) == len(xs)*len(actions)
            assert len(c["px"]) == len(xs) and len(c["eta"]) == len(xs) and len(c["obs"]) == len(actions)
            assert all(len(row) == len(ys) for row in c["q"])
            assert all(len(row) == len(actions) for row in c["eta"])
            assert all(v > 0 for row in [c["px"], c["obs"], *c["eta"]] for v in row)
            assert all(v > 0 or c.get("boundary") == "zero_q" for row in c["q"] for v in row)
            leaves = (len(xs)*len(actions)*len(ys))**c["horizon"]
            basis = len(xs)-1+len(xs)*len(actions)*(len(ys)-1)
            assert leaves <= 2048 and basis <= 16 and leaves*basis*basis <= 1000000
            if c["category"] == "supported":
                maxima = [max(a, b) for a, b in zip(maxima, (leaves, basis, leaves*basis*basis))]
                source, population = _sampling_inputs(c)
                assert sum(population["probs"], F(0)) == 1
                rows = source["sampling_design"]["policy"]["definition"]["behavior"]
                assert all(sum(map(F, row["probabilities"]), F(0)) == 1 and
                           min(map(F, row["probabilities"])) >= F(1, 16) for row in rows)
    assert maxima == [1728, 13, 139968]


def test_matrix_oracle_controls():
    """Analytic eigenvector/zero-derivative controls, no production imports/calls."""
    c = {"atoms": [[3, 4, -3], [3, 4, -3]], "weights": [2, 5], "feature": "mean",
         "basis": [1, 0, 1], "scale": "1", "branch": 1, "output": "projector", "contrast": [1, 2, 3, 4]}
    oracle = _matrix_oracle(c)
    with localcontext() as context:
        context.prec = 96
        assert all(abs(a-_decimal(b)) < Decimal("1e-90") for a, b in zip(
            oracle["target"], (F(4, 5), F(2, 5), F(2, 5), F(1, 5))))
        assert all(value == 0 for row in oracle["candidate"] for value in row)
        assert oracle["contrast_variance"] == 0
        c["branch"] = -1
        lower = _matrix_oracle(c)
        assert all(abs(a+b-_decimal(identity)) < Decimal("1e-90") for a, b, identity in zip(
            oracle["target"], lower["target"], (1, 0, 0, 1)))
        changed = copy.deepcopy(c)
        changed["atoms"][1][1] = 2
        assert _matrix_oracle(changed)["target"] != lower["target"], "oracle control must detect changed source"


def test_sampling_oracle_controls():
    """Analytic iid two-round mean and invariance controls, no production imports/calls."""
    c = {"id": "ORACLE_ONLY", "levels": [[3], [7], [0, 2]], "px": [1], "q": [[1, 3]],
         "eta": [[1]], "obs": [1], "horizon": 2, "policy": "iid", "shift": 23,
         "roles": ["ControlX", "ControlA", "ControlY"], "order": [2, 0, 1]}
    oracle = _sampling_oracle(*_sampling_inputs(c))
    assert oracle["target"] == F(3, 2) and len(oracle["directions"]) == 1
    assert oracle["variance"] == F(3, 8) and len(oracle["weights"]) == 4
    assert all(v == (sum(point[2] for point in h)-3)/2 for h, v in oracle["candidate"].items())
    assert sum((p*(oracle["candidate"][h]+1) for h, p in oracle["weights"].items()), F(0)) == 1
    source, population = _sampling_inputs(BY_ID["S2F15"])
    altered_source, altered_population = _sampling_inputs(BY_ID["S2F15"], BY_ID["S2F15"]["obs_alternative"])
    baseline, changed = _sampling_oracle(source, population), _sampling_oracle(altered_source, altered_population)
    assert baseline == changed and population["probs"] != altered_population["probs"]


def test_wrapper_syntax():
    """Pure shell parsing of the array wrapper; no job or candidate execution."""
    wrapper = SUITE / "runner/run_frozen_array.sh"
    result = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True,
                            text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(os.environ.get("AUTOEIF_REGRESSION_SUITE") != "1",
                    reason="runs only under run_frozen_array.sh (AUTOEIF_REGRESSION_SUITE=1)")
@pytest.mark.parametrize("case_id", [case["id"] for case in CASES])
def test_frozen_variant(case_id, tmp_path):
    case = BY_ID[case_id]
    journal = CaseJournal(case)
    try:
        journal.emit("start", case=case, denominator=REGISTRATION["denominator"],
                     seed=REGISTRATION["seed"], production_commit=REGISTRATION["production_commit"],
                     manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                     harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        _production_guard(journal)
        if case_id.startswith("M2"):
            _run_matrix(case, journal, tmp_path)
        else:
            _run_sampling(case, journal)
    except BaseException as exc:
        journal.emit("exception", outcome="failed_or_interrupted", exception_type=type(exc).__name__,
                     message=str(exc), traceback=traceback.format_exc())
        raise
    else:
        journal.emit("complete", outcome="expected_contract_satisfied")
    finally:
        journal.close()
