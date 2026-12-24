"""The estimator must compute the candidate that was certified.

The failure mode guarded here is subtle and serious:

    Lean certifies φ₁      estimation code computes φ₂

and the report still says FORMALLY_VERIFIED. That can happen whenever the
estimating function is emitted from a different representation than the one the
certificate quotes. These tests require the generated estimator to agree with
the canonical IR pointwise, and require a deliberate divergence to be detected.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.estimator import (
    BindingMismatch,
    check_binding,
    required_inputs,
    to_numpy_source,
)
from autoeif.ir import Add, Const, Expectation, Indicator, Mul, Nuisance, Obs, Pow
from autoeif.numeric import default_laws
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
VARIANCE = {"estimand": {"kind": "variance", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}
MOMENT = {"estimand": {"kind": "moment", "of": "Y", "power": 2},
          "model": {"kind": "nonparametric", "observation": ["Y"]}}
MAR = {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                    "covariate": "Z"},
       "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _canonical(result):
    import sympy as sp

    from autoeif.ir import from_sympy

    raw = result.candidate_sympy
    psi = sp.Symbol("psi_plug", real=True)
    raw = raw.xreplace({it: psi for it in raw.atoms(sp.Integral)})
    return from_sympy(raw, nuisance_names={"mu1", "pi", "fZ"},
                      param_names={"psi_plug"})


@pytest.mark.parametrize("spec_dict", [MEAN, MOMENT, VARIANCE])
def test_generated_estimator_matches_the_canonical_candidate(spec_dict, tmp_path):
    r = run(_spec(spec_dict), artifact_dir=tmp_path, skip_formal=True)
    node = _canonical(r)
    src = to_numpy_source(node, estimand=r.spec.estimand.describe(),
                          sha=r.candidate_sha, ir=r.candidate_ir)
    for law in default_laws(r.spec):
        check_binding(node, src, law=law)


def test_generated_estimator_matches_for_mar_with_nuisances(tmp_path):
    from autoeif.pipeline import _nuisance_impls

    r = run(_spec(MAR), artifact_dir=tmp_path, skip_formal=True)
    node = _canonical(r)
    src = to_numpy_source(node, sha=r.candidate_sha)
    spec = _spec(MAR)
    from autoeif.numeric import psi_evaluator

    psi = psi_evaluator(spec)
    for law in default_laws(spec):
        check_binding(node, src, law=law,
                      params={"psi_plug": psi(law)},
                      nuisances=_nuisance_impls(spec))


def test_binding_check_detects_a_divergent_estimator(tmp_path):
    """If the emitted code computes something else, it must be caught."""
    r = run(_spec(MEAN), artifact_dir=tmp_path, skip_formal=True)
    node = _canonical(r)
    src = to_numpy_source(node)
    # Simulate the exact hazard: estimation code drifts from the certified form.
    doctored = src.replace("out = np.asarray(", "out = 2.0 * np.asarray(", 1)
    assert doctored != src
    with pytest.raises(BindingMismatch, match="diverged"):
        check_binding(node, doctored, law=default_laws(_spec(MEAN))[0])


def test_required_inputs_are_reported():
    node = Add((
        Mul((Indicator(Obs("R"), Fraction(1)), Obs("Y"),
             Pow(Nuisance("pi", (Obs("Z"),)), -1))),
        Nuisance("mu1", (Obs("Z"),)),
    ))
    req = required_inputs(node)
    assert req["columns"] == ["R", "Y", "Z"]
    assert req["nuisances"] == ["mu1", "pi"]


def test_generated_source_states_the_limits_of_the_claim(tmp_path):
    """The estimator must not let 'verified' spread to asymptotic claims."""
    r = run(_spec(MEAN), artifact_dir=tmp_path, skip_formal=True)
    src = to_numpy_source(_canonical(r), sha=r.candidate_sha)
    assert "is NOT" in src or "not" in src.lower()
    assert "regularity conditions" in src
    assert r.candidate_sha in src


def test_one_step_estimator_recovers_a_known_mean():
    """End-to-end sanity: the emitted estimator actually estimates."""
    import numpy as np

    node = Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))
    src = to_numpy_source(node)
    ns: dict = {}
    exec(compile(src, "<gen>", "exec"), ns)
    rng = np.random.default_rng(0)
    y = rng.normal(loc=3.0, scale=1.0, size=20_000)
    est, se = ns["one_step"]({"Y": y}, psi_plugin=float(np.mean(y)))
    assert abs(est - 3.0) < 5 * se


# ---------------------------------------------------------------------------
# The header states the verdict it was written for, and claims nothing
# stronger.
# ---------------------------------------------------------------------------
def test_generated_header_states_the_verdict_and_never_overclaims():
    from autoeif.estimator import verdict_statement

    node = Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))
    for verdict in ("", "NUMERICALLY_VERIFIED_ONLY", "FORMAL_PROOF_FAILED",
                    "FORMAL_VERIFICATION_UNSUPPORTED"):
        src = to_numpy_source(node, verdict=verdict)
        header = src.split('"""', 2)[1]
        assert "proved" not in header
        assert "CERTIFIED" not in header
        assert "machine-checked" not in header
        assert " ".join(verdict_statement(verdict).split()) in " ".join(header.split())
        if verdict:
            assert f"Verdict: {verdict}." in header
    assert "no formal proof" in " ".join(
        verdict_statement("NUMERICALLY_VERIFIED_ONLY").lower().split())
    formal = to_numpy_source(node, verdict="FORMALLY_VERIFIED")
    assert "Verdict: FORMALLY_VERIFIED." in formal
    assert "scope statement" in " ".join(formal.split())


# ---------------------------------------------------------------------------
# check_binding on the estimator.py a shipped bundle actually contains.
# ---------------------------------------------------------------------------
def _shipped_bundles():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples" / "bundles"
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if (d / "estimator.py").is_file() and (d / "spec.json").is_file():
                spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
                out.append(pytest.param(d, spec, id=d.name))
    if not out:
        out.append(pytest.param(None, None, marks=pytest.mark.skip(
            reason="no shipped bundle with an estimator.py under examples/bundles")))
    return out


@pytest.mark.parametrize("bundle,spec_dict", _shipped_bundles())
def test_shipped_bundle_estimator_binds_to_the_canonical_candidate(
        bundle, spec_dict, tmp_path):
    """The bundle's estimator.py computes the candidate the bundle is about.

    The candidate is re-derived from the bundle's own spec.json; its canonical
    IR must be the one the bundle records, and the shipped estimator.py must
    agree with it pointwise at every default test law.
    """
    from autoeif.numeric import psi_evaluator
    from autoeif.pipeline import _nuisance_impls

    spec = _spec(spec_dict)
    r = run(spec, artifact_dir=tmp_path, skip_formal=True)
    node = r.candidate_node
    assert node is not None
    recorded = (bundle / "canonical_ir.txt").read_text(encoding="utf-8").strip()
    assert node.serialize() == recorded, (
        f"{bundle.name}: the bundle records a different canonical IR than the "
        "pipeline derives from its spec.json (stale bundle)")
    source = (bundle / "estimator.py").read_text(encoding="utf-8")
    needs = required_inputs(node)
    psi = psi_evaluator(spec)
    impls = _nuisance_impls(spec) if needs["nuisances"] else None
    for law in default_laws(spec):
        params = {"psi_plug": psi(law)} if "psi_plug" in needs["parameters"] else None
        check_binding(node, source, law=law, params=params, nuisances=impls)


def test_a_constant_candidate_has_one_value_per_row():
    """A candidate reading no column still returns one value per observation,
    so `one_step` gets the right n and `check_binding` compares like with like."""
    import numpy as np

    node = Const(Fraction(0))
    src = to_numpy_source(node)
    ns: dict = {}
    exec(compile(src, "<gen>", "exec"), ns)
    out = ns["compute_eif"]({"Y": np.arange(5.0)})
    assert out.shape == (5,) and not out.any()
    est, se = ns["one_step"]({"Y": np.arange(5.0)}, psi_plugin=1.5)
    assert est == 1.5 and se == 0.0
    check_binding(node, src, law=default_laws(_spec(MEAN))[0])


def _constant_module():
    ns: dict = {}
    src = to_numpy_source(Const(Fraction(0)))
    exec(compile(src, "<gen>", "exec"), ns)
    return src, ns


def test_a_constant_candidate_with_no_data_column_is_refused():
    """With nothing to count rows from, the estimator raises rather than
    silently treating the sample as one observation (n=1, SE=nan)."""
    src, ns = _constant_module()
    assert "still pass at least one data column" in src
    for col in ({}, None):
        with pytest.raises(ValueError, match="at least one data column"):
            ns["compute_eif"](col)
        with pytest.raises(ValueError, match="at least one data column"):
            ns["one_step"](col, psi_plugin=1.0)
    with pytest.raises(ValueError, match="at least one data column"):
        ns["compute_eif"]({"c": 3.0}, {"m": 1.0})


def test_a_constant_candidate_counts_rows_of_column_shaped_input():
    import numpy as np

    _, ns = _constant_module()
    out = ns["compute_eif"]({"Y": np.zeros((6, 1))})
    assert out.shape == (6,)
    est, se = ns["one_step"]({"Y": np.zeros((6, 1))}, psi_plugin=2.0)
    assert est == 2.0 and se == 0.0
    assert ns["compute_eif"]({}, {"m": np.ones(4)}).shape == (4,)
    assert ns["compute_eif"]({"Y": np.arange(3.0)}).shape == (3,)


def test_a_candidate_reading_a_column_is_unchanged():
    import numpy as np

    src = to_numpy_source(Obs("Y"))
    assert "still pass at least one data column" not in src
    ns: dict = {}
    exec(compile(src, "<gen>", "exec"), ns)
    y = np.array([1.0, 2.0, 3.0, 6.0])
    assert np.array_equal(ns["compute_eif"]({"Y": y}), y)
    est, se = ns["one_step"]({"Y": y}, psi_plugin=0.5)
    assert est == 0.5 + 3.0
    assert se == pytest.approx(float(np.std(y, ddof=1) / 2.0))
