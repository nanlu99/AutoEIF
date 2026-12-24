"""Source-bound composition over current-law, full-observation moments.

These controls deliberately supply derivative and candidate as separate objects.
They do not run a derivation or Lean on a shared host; the kernel checks run in the pinned Lean job.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction

import pytest

from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes as R
from autoeif.formal import runner as lean_runner
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import lean_lambda
from autoeif.formal.prelude_pin import pin_source, recording, reference_source
from autoeif.formal.runner import check_artifact
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow
from autoeif.spec import ProblemSpec


def _node(op, *args, **fields):
    return {"op": op, "args": list(args), **fields}


def _const(n):
    return {"op": "const", "value": n}


def _ref(name):
    return {"op": "ref", "name": name}


def _coord(name):
    return {"op": "coord", "name": name}


def _moment(power):
    body = _coord("Y") if power == 1 else {"op": "pow", "base": _coord("Y"), "power": power}
    return {"op": "expectation", "law": "P", "over": ["Y"], "body": body}


def _program(body, definitions=None):
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": definitions or {}, "body": body,
        }},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    spec.validate()
    return spec


def _novel_spec():
    # A reusable P-dependent scalar reference participates in two different
    # branches. This target is not a named scientific kind or a ratio template.
    square = {"op": "pow", "base": _ref("mu"), "power": 2}
    cube = {"op": "pow", "base": _ref("mu"), "power": 3}
    return _program(
        _node("div", _node("add", _moment(2), cube),
              _node("add", _const(1), square)),
        {"mu": _moment(1)},
    )


def _derivative():
    # Deliberately independently supplied; no source visitor may read it.
    mu = Expectation(Obs("Y"))
    m2 = Expectation(Pow(Obs("Y"), 2))
    den = Add((Const(Fraction(1)), Pow(mu, 2)))
    num = Add((m2, Pow(mu, 3)))
    return Add((
        Mul((Add((Pow(Obs("Y"), 2), Mul((Const(Fraction(3)), Pow(mu, 2), Obs("Y"))))), Pow(den, -1))),
        Mul((Const(Fraction(-2)), num, mu, Obs("Y"), Pow(den, -2))),
    ))


def test_recursive_source_keeps_current_measure_and_reusable_reference():
    spec = _novel_spec()
    source = FC.expression_source_for(spec, "Y")
    assert source is not None
    assert "def psiFun" in source.definition
    assert "def psiRef_mu" in source.definition
    assert "psiRef_mu Q" in source.definition
    assert "psiMean" in source.definition
    assert " Q)" in source.definition
    assert "∂P" not in source.definition
    assert source.source_sha256
    assert "body.div" in source.constructor_paths
    assert "definitions.mu.expectation" in source.constructor_paths


def test_forward_reference_definitions_emit_in_dependency_order():
    # TargetProgram accepts either mapping order for this acyclic graph.
    # The generated Lean definitions must have the same meaning in both cases.
    forward = _program(_ref("mu"), {
        "mu": _ref("base"), "base": _moment(1),
    })
    reverse = _program(_ref("mu"), {
        "base": _moment(1), "mu": _ref("base"),
    })
    forward_source = FC.expression_source_for(forward, "Y")
    reverse_source = FC.expression_source_for(reverse, "Y")
    assert forward_source is not None and reverse_source is not None
    assert forward_source.source_sha256 == reverse_source.source_sha256
    assert forward_source.definition == reverse_source.definition
    assert (forward_source.definition.index("def psiRef_base")
            < forward_source.definition.index("def psiRef_mu")
            < forward_source.definition.index("def psiFun"))
    assert "psiRef_base Q Y" in forward_source.definition


def test_compiled_derivative_and_candidate_are_required_separate_inputs():
    spec = _novel_spec()
    d = _derivative()
    c = Add((d, Const(Fraction(-1))))
    assert FC.functional_block_for(spec, "Y", candidate=c) is None
    assert FC.functional_block_for(spec, "Y", compiled_derivative=d) is None
    assert "compiled derivative" in FC.expression_unsupported_reason(spec, None, c)
    assert "candidate" in FC.expression_unsupported_reason(spec, d, None)
    block = FC.functional_block_for(spec, "Y", compiled_derivative=d, candidate=c)
    assert block is not None
    assert block.source_definition == FC.expression_source_for(spec, "Y").definition
    assert "psiFun_hasDerivAt" in block.source
    assert "psiFun_representer" in block.source
    assert "psiFun_derivative_is_hRepr_inner" in block.source
    assert "psiDen" not in block.source_definition
    assert "≠ 0" in block.source  # the denominator condition is in Lean


def test_source_definition_is_independent_of_supplied_ir():
    spec = _novel_spec()
    d = _derivative()
    wrong = Obs("Y")
    c = Add((d, Const(Fraction(-1))))
    good = FC.functional_block_for(spec, "Y", compiled_derivative=d, candidate=c)
    bad = FC.functional_block_for(spec, "Y", compiled_derivative=wrong, candidate=wrong)
    assert good is not None and bad is not None
    assert good.source_definition == bad.source_definition
    assert good.source_sha256 == bad.source_sha256
    assert good.source != bad.source  # bridge targets independently supplied IR


def test_precise_refusals_outside_the_bounded_slice():
    root = _program({"op": "root", "law": "P", "parameter": "theta", "bracket": [0, 2],
                     "equation": _node("sub", {"op": "parameter", "name": "theta"},
                                       _moment(1))})
    assert "root" in FC.expression_unsupported_reason(root, Obs("Y"), Obs("Y"))

    partial = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {},
            "body": {"op": "expectation", "law": "P", "over": ["Y"],
                     "body": _coord("Y")},
        }},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    })
    partial.validate()
    assert "full observation" in FC.expression_unsupported_reason(partial, Obs("Y"), Obs("Y"))

    nested = _program({"op": "expectation", "law": "P", "over": ["Y"],
                       "body": _node("add", _coord("Y"), _moment(1))})
    assert "moving integrand" in FC.expression_unsupported_reason(nested, Obs("Y"), Obs("Y"))

    negative = _program({"op": "pow", "base": _moment(1), "power": -1})
    assert "negative power" in FC.expression_unsupported_reason(negative, Obs("Y"), Obs("Y"))


_REQUIRE_D_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="needs the pinned Lean environment; set REQUIRE_LEAN=1 to run",
)


def _lean_probe(hrepr, spec=None):
    """A fresh standalone host; the source renderer never sees ``hrepr``."""
    if spec is None:
        spec = _novel_spec()
    candidate = Add((hrepr, Const(Fraction(-1))))
    with recording() as rec:
        block = FC.functional_block_for(
            spec, "Y", compiled_derivative=hrepr, candidate=candidate)
        assert block is not None
        prelude = FC.psideriv_prelude(block.extra_imports)
        source = (
            R._header_with(prelude, block.extra_imports)
            + "\nnoncomputable def hRepr (P : Measure Ω) (Y : Ω → ℝ) : Ω → ℝ :=\n"
            + f"  {lean_lambda(hrepr)}\n"
            + block.source
            + "\nend AutoEIF.Generated\n"
            + "\n#print axioms AutoEIF.Generated.psiFun_source_binding\n"
            + "#print axioms AutoEIF.Generated.psiFun_hasDerivAt\n"
        )
    return source, pin_source(source, rec)


# This type is written against the *fixture's original TargetProgram*, not
# copied from ExpressionSource.binding_type. The expected theorem is therefore
# independently elaborated by the hardened runner. The bridge declarations in
# the same file must also compile; a wrong hRepr makes that impossible.
_EXPECTED_SOURCE_BINDING = """∀ {Ω : Type*} [MeasurableSpace Ω]
  (Q : Measure Ω) (Y : Ω → ℝ),
  psiFun Q Y =
    ((AutoEIF.PsiDeriv.psiMean (fun ω => (Y ω) ^ 2) Q
      + (AutoEIF.PsiDeriv.psiMean (fun ω => Y ω) Q) ^ 3)
      / ((1 : ℝ) + (AutoEIF.PsiDeriv.psiMean (fun ω => Y ω) Q) ^ 2))"""


def _check_probe(hrepr, tmp_path, monkeypatch, name, *, spec=None,
                 expected_type=_EXPECTED_SOURCE_BINDING,
                 statement_names=("psiFun", "psiRef_mu")):
    source, pins = _lean_probe(hrepr, spec)
    (tmp_path / f"{name}.reference.lean").write_text(
        reference_source(pins), encoding="utf-8")
    (tmp_path / f"{name}.expected.txt").write_text(
        expected_type, encoding="utf-8")
    audit = lean_runner.audit_built_module

    def record_audit(*args, **kwargs):
        # Observe the real audit without changing its inputs, return value or
        # exception. The public refusal reason keeps only its first line;
        # retain the complete Lean diagnostic for a failed reference replay.
        try:
            return audit(*args, **kwargs)
        finally:
            (tmp_path / f"{name}.audit.txt").write_text(
                "\n\n".join(kwargs.get("diag", ())), encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setattr(lean_runner, "audit_built_module", record_audit)
        result = check_artifact(
            source, "AutoEIF.Generated.psiFun_source_binding",
            tmp_path / f"{name}.lean", timeout=1800,
            expected_type=expected_type,
            required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
            prelude_pins=pins,
            # The runner adds the theorem's namespace. Fully qualified names
            # would become AutoEIF.Generated.AutoEIF.Generated.psiFun and
            # leave the independent reference environment without psiFun.
            statement_names=statement_names,
        )
    (tmp_path / f"{name}.result.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (tmp_path / f"{name}.stdout.txt").write_text(result.stdout, encoding="utf-8")
    (tmp_path / f"{name}.stderr.txt").write_text(result.stderr, encoding="utf-8")
    return result


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_forward_reference_source_and_bridge_kernel_check(tmp_path, monkeypatch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned Lean environment"
    spec = _program(_ref("mu"), {
        "mu": _ref("base"), "base": _moment(1),
    })
    # Independently spell the target's source proposition; this is not copied
    # from ExpressionSource.binding_type or the supplied representer.
    expected = """∀ {Ω : Type*} [MeasurableSpace Ω]
  (Q : Measure Ω) (Y : Ω → ℝ),
  psiFun Q Y = AutoEIF.PsiDeriv.psiMean (fun ω => Y ω) Q"""
    result = _check_probe(
        Obs("Y"), tmp_path, monkeypatch, "d1_forward_reference",
        spec=spec, expected_type=expected,
        statement_names=("psiFun", "psiRef_base", "psiRef_mu"),
    )
    assert result.status == "VERIFIED" and result.type_checked, (
        f"status={result.status} reason={result.reason}\n"
        f"stdout:\n{result.stdout[:12000]}\n"
        f"stderr:\n{result.stderr[:12000]}"
    )
    assert "sorryAx" not in result.axioms


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_novel_composition_source_and_bridge_kernel_check(tmp_path, monkeypatch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned Lean environment"
    result = _check_probe(_derivative(), tmp_path, monkeypatch, "d1_composition")
    assert result.status == "VERIFIED" and result.type_checked, (
        f"status={result.status} reason={result.reason}\n"
        f"stdout:\n{result.stdout[:12000]}\n"
        f"stderr:\n{result.stderr[:12000]}"
    )
    assert "sorryAx" not in result.axioms
    assert result.prelude_reference["constants"]["AutoEIF.Generated.psiFun"][0] == "generated"


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_sign_reversal_rejected_by_source_representer_bridge(tmp_path, monkeypatch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned Lean environment"
    wrong = Mul((Const(Fraction(-1)), _derivative()))
    result = _check_probe(wrong, tmp_path, monkeypatch, "d1_wrong_sign")
    assert result.status == "PROOF_FAILED", (
        f"status={result.status} reason={result.reason}\n"
        f"stdout:\n{result.stdout[:12000]}\n"
        f"stderr:\n{result.stderr[:12000]}"
    )
