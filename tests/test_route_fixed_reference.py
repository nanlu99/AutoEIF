"""The fixed-reference selected-mean route (B01 / B07).

What these tests are for, and what they are NOT for.

They pin the things a reader has to be able to check WITHOUT a Lean toolchain:
which problems the route claims, what its hypothesis set is, that no conclusion
appears among the premises, and that the certificate it writes is bound to the
candidate, the derivative and the run's provenance.

None of this is a certificate, and none of it establishes that the candidate is
the efficient influence function. Only the Lean kernel can do that, and the test
that asks it is at the bottom, marked `slow` and skipped where Lean is absent.
"""
from __future__ import annotations

import json
import os
import re
from fractions import Fraction
from pathlib import Path

import pytest
from _gate_access import checked_candidate

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import (
    FIXED_REFERENCE_HYPOTHESIS_KEYS,
    FixedReferenceSelectedMean,
    fixed_reference_representer_for,
    select_route,
)
from autoeif.formal.runner import restricted_language_violation
from autoeif.ir import (
    Add,
    Const,
    Expectation,
    Indicator,
    Mul,
    Nuisance,
    Obs,
    Pow,
    candidate_hash,
    serialize,
)
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]

#: The recorded B01/B07 fixed-reference run.
#: Both cases share the candidate and differ only in the density table — which
#: is exactly why the certificate has to bind the table as well as the
#: candidate, and why these two constants are written out separately here.
REPORT_CANDIDATE_SHA = (
    "2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e13709f58dd")
B01_TABLE_SHA = (
    "9752cf99b02f6ac98ff62545a667be20e1ec574bd2bb1dae98a39850872bc623")
B07_TABLE_SHA = (
    "730878127e1153b2fbfae614496ceccd36661d0c33b54a012ce30c9262b7ccf4")

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def honest_candidate():
    """The candidate AutoEIF actually produced for B01 and for B07.

    Built here from IR constructors rather than re-derived, and then checked
    against the hash the public report prints, so this file cannot drift from
    that report without a test failing.
    """
    ind = Indicator(Obs("R"), Fraction(1))
    p0 = Nuisance("p_0", (Obs("X"),))
    reg = Nuisance("y", (Obs("X"),))
    den = Pow(Nuisance("f_X_R", (Obs("X"), Const(Fraction(1)))), -1)
    return Mul((Add((Mul((Const(Fraction(-1)), ind, p0, reg)),
                     Mul((ind, p0, Obs("Y"))))), den))


def spec_for(measure="lebesgue", table=B01_TABLE_SHA, model_kind="nonparametric",
             **model_extra):
    model = {"kind": model_kind, "observation": ["X", "R", "Y"]}
    model.update(model_extra)
    estimand = {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                "indicator": "R", "covariate": "X",
                "reference_measure": measure}
    if table is not None:
        estimand["density_table_sha256"] = table
    return ProblemSpec.from_dict({"estimand": estimand, "model": model})


@pytest.fixture
def b01():
    spec = spec_for()
    spec.validate()
    return spec


@pytest.fixture
def b07():
    spec = spec_for(measure="counting", table=B07_TABLE_SHA)
    spec.validate()
    return spec


def generate(spec, candidate=None):
    candidate = honest_candidate() if candidate is None else candidate
    route = select_route(spec, candidate)
    assert route is not None
    return route.generate(spec, candidate)


# ---------------------------------------------------------------------------
# The candidate the route is about
# ---------------------------------------------------------------------------
def test_candidate_matches_the_public_report():
    assert candidate_hash(honest_candidate()) == REPORT_CANDIDATE_SHA


def test_report_json_still_says_what_this_file_assumes():
    """The recorded baseline reports carry the constants this file assumes; a change there needs a change here."""
    runs = REPO / "tests/fixtures/baseline_inputs/fixed_reference"
    for name, table in (("B01_reference_population_mean", B01_TABLE_SHA),
                        ("B07_reference_population_mean_discrete", B07_TABLE_SHA)):
        report = json.loads((runs / f"{name}.json").read_text())
        assert report["verification_ir"]["candidate_sha256"] == REPORT_CANDIDATE_SHA
        assert report["verification_ir"]["density_table_sha256"] == table
        assert serialize(honest_candidate()) == report["verification_ir"]["serialization"]


# ---------------------------------------------------------------------------
# Applicability
# ---------------------------------------------------------------------------
def test_route_is_selected_for_b01_and_b07(b01, b07):
    for spec in (b01, b07):
        route = select_route(spec, honest_candidate())
        assert route is not None
        assert route.name == "fixed_reference_selected_mean"


def test_route_declines_a_restricted_tangent():
    """Item (iv) is `φ ∈ L²₀(P) = T`. Under a proper subspace the canonical
    gradient is a projection, which this route does not compute."""
    spec = spec_for(model_kind="score_span", generator={"of": "Y"})
    spec.validate()
    route = FixedReferenceSelectedMean()
    assert not route.applies(spec, honest_candidate())
    why = route.why_not(spec, honest_candidate())
    assert "tangent" in why and "projection" in why


def test_route_declines_another_estimand_kind():
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                     "covariate": "X"},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}})
    route = FixedReferenceSelectedMean()
    assert not route.applies(spec, honest_candidate())
    assert "mar_mean" in route.why_not(spec, honest_candidate())


def test_mar_mean_route_is_not_reused_for_this_estimand(b01):
    """`MARMeanLibraryAdapter` proves the CURRENT-population target. Reusing it
    here would certify a different functional."""
    assert select_route(b01, honest_candidate()).name != "mar_mean_library_adapter"


def test_applies_does_not_look_at_the_candidate(b01):
    """Candidate correctness is Lean's question, not Python's.

    A route that refused a wrong candidate in `applies` would be deciding the
    thing the certificate exists to decide.
    """
    route = FixedReferenceSelectedMean()
    wrong = Mul((Const(Fraction(-1)), honest_candidate()))
    assert route.applies(b01, wrong)


# ---------------------------------------------------------------------------
# The representer, and its tie to the compiled derivative
# ---------------------------------------------------------------------------
def test_representer_is_built_from_the_estimand_not_the_candidate(b01):
    """Same IR whatever candidate is passed — `fixed_reference_representer_for`
    takes only a spec, and that is the non-circularity in one line."""
    a = fixed_reference_representer_for(b01)
    assert candidate_hash(a) == REPORT_CANDIDATE_SHA


def test_representer_follows_renamed_symbols():
    """The Lean binders are rendered from the spec's symbol names, so a run that
    registered different heads must get a certificate about THOSE heads."""
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                     "indicator": "R", "covariate": "X",
                     "reference_density": "g0", "selected_density": "fsel",
                     "regression": "mu"},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}})
    text = serialize(fixed_reference_representer_for(spec))
    assert "(nuisance g0 (obs X))" in text
    assert "(nuisance mu (obs X))" in text
    assert "(nuisance fsel (obs X) (const 1/1))" in text
    assert candidate_hash(fixed_reference_representer_for(spec)) != REPORT_CANDIDATE_SHA


# ---------------------------------------------------------------------------
# The hypothesis set
# ---------------------------------------------------------------------------
def test_the_route_declares_seven_hypothesis_keys():
    assert len(FIXED_REFERENCE_HYPOTHESIS_KEYS) == 7
    assert len(set(FIXED_REFERENCE_HYPOTHESIS_KEYS)) == 7


def test_every_hypothesis_appears_in_the_generated_assumptions(b01):
    art = generate(b01)
    blob = "\n".join(art.assumptions)
    for key in FIXED_REFERENCE_HYPOTHESIS_KEYS:
        assert f"[{key}]" in blob, f"assumption {key} is not reported"


def test_assumptions_do_not_assert_a_conclusion(b01):
    """No free-text premise may assert a conclusion: a forbidden-phrase guard
    applied to what the certificate reports."""
    forbidden = ("efficient influence", "is the eif", "canonical gradient",
                 "is a valid eif", "candidate is correct")
    for line in generate(b01).assumptions:
        low = line.lower()
        for bad in forbidden:
            if bad in low:
                # The scope note is allowed to NAME the concept while denying
                # it; what is forbidden is asserting it as a premise.
                assert line.startswith("[scope]") or line.startswith("[setting]"), (
                    f"assumption asserts a conclusion: {line!r}")


# ---------------------------------------------------------------------------
# No conclusion smuggled into the Lean statement
# ---------------------------------------------------------------------------
def _binder_block(spec) -> str:
    """Exactly the hypotheses the generated theorems take.

    Read from the route's own binder renderer rather than scraped out of the
    source: scraping also caught the inlined prelude's binders, which are
    hypotheses of reusable lemmas and not of this certificate's theorems, and
    the test then measured the wrong thing.
    """
    from autoeif.formal.routes import _fr_binders
    return _fr_binders(spec)


def test_no_binder_assumes_the_conclusion(b01):
    art = generate(b01)
    binders = _binder_block(b01)
    for bad in ("IsEfficientInfluenceFunction", "IsInfluenceFunction",
                "CandidateIF", "candidate_isEIF"):
        assert bad not in binders, (
            f"a hypothesis mentions {bad}; the conclusion may not be a premise")


def test_l2_and_centring_are_proved_not_assumed(b01):
    """`MemLp (hRepr …) 2 P` and `∫ hRepr = 0` are items (i) and (ii) of the
    theorem. `RepresenterFullTangent` takes the first as a binder `hh`; this
    route must not.
    """
    art = generate(b01)
    assert "theorem hRepr_memLp_and_mean" in art.source
    binders = _binder_block(b01)
    assert "MemLp (hRepr" not in binders
    assert "hRepr P R X Y f_X_R p_0 y ω ∂P = 0" not in binders
    # …and the only MemLp hypothesis is the outcome moment condition.
    memlp_binders = [ln.strip() for ln in binders.splitlines() if "MemLp" in ln]
    assert memlp_binders == ["(hY2 : MemLp (fun ω => R ω * Y ω) 2 P)"], memlp_binders


def test_expected_type_is_the_efficiency_statement(b01):
    t = generate(b01).expected_type
    assert "Pathwise.IsEfficientInfluenceFunction" in t
    assert "(⊤ : Submodule ℝ ↥(L2ZeroMean P))" in t
    assert "(deriv m P" in t and ").toL2ZeroMean" in t
    for bad in ("sorry", "admit", "True"):
        assert bad not in t


# ---------------------------------------------------------------------------
# Structure of the generated source
# ---------------------------------------------------------------------------
def test_generated_source_is_in_the_restricted_language(b01):
    assert restricted_language_violation(generate(b01).source) is None


def test_generated_source_has_no_escape_hatch(b01):
    src = generate(b01).source
    for bad in (r"\bsorry\b", r"\badmit\b", r"^\s*axiom\s", r"^\s*set_option\s"):
        assert not re.search(bad, src, re.M), f"{bad} appears in the certificate"


def test_generated_source_reaches_statlean(b01):
    src = generate(b01).source
    assert "EIF.candidate_isEIF_of_full_tangent" in src
    assert "#print axioms autoeif_certificate" in src
    assert "AutoEIF.FixedReferenceMean.weighted_residual_memLp_and_mean_zero" in src


def test_generated_source_inlines_the_hand_written_prelude(b01):
    """The prelude travels with the certificate: `lean/proofs/*.lean` are not
    built into oleans, so a certificate that merely referenced them would not
    compile anywhere."""
    src = generate(b01).source
    for name in ("weight_abs_le", "memLp2_mul_of_bounded",
                 "resid_condExp_eq_zero",
                 "integral_mul_eq_zero_of_condExp_eq_zero"):
        assert f"theorem {name}" in src
    assert "namespace AutoEIF.FixedReferenceMean" in src
    # The prelude's own `import` lines must NOT survive: `import` has to precede
    # every other command in a Lean file.
    body = src.split("namespace AutoEIF.FixedReferenceMean", 1)[1]
    assert "\nimport " not in body


def test_prelude_never_mentions_the_conclusion():
    text = (REPO / "lean" / "proofs" / "FixedReferenceMean.lean").read_text()
    body = text.split("-/", 1)[1]  # skip the module docstring, which explains
    for bad in ("IsEfficientInfluenceFunction", "CandidateIF",
                "candidate_isEIF"):
        assert bad not in body


def test_certificate_carries_the_candidate_verbatim(b01):
    from autoeif.formal.lean_codegen import lean_lambda
    art = generate(b01)
    assert lean_lambda(honest_candidate()) in art.source
    assert art.candidate_sha == REPORT_CANDIDATE_SHA
    assert REPORT_CANDIDATE_SHA in art.source  # provenance header


# ---------------------------------------------------------------------------
# Bindings: candidate, derivative, and the B01/B07 provenance split
# ---------------------------------------------------------------------------
def test_five_bindings_are_supplied(b01):
    """candidate, hRepr, deriv, then the two provenance strings."""
    art = generate(b01)
    assert len(art.candidate_binding) == 5
    assert all(art.candidate_binding)
    assert "deriv m P" in art.candidate_binding[2]
    assert "_root_.innerSL" in art.candidate_binding[2]


def test_candidate_and_derivative_are_bound_separately(b01):
    cand_eq, repr_eq = generate(b01).candidate_binding[:2]
    assert ".raw =" in cand_eq
    assert "hRepr P" in repr_eq and ".raw" not in repr_eq


def test_a_wrong_candidate_changes_only_the_candidate_binding(b01):
    """Mutating the candidate must not move the derivative: that is what makes
    the certificate's reconciliation a check rather than a definition."""
    good = generate(b01)
    bad = generate(b01, Mul((Const(Fraction(-1)), honest_candidate())))
    assert bad.candidate_binding[0] != good.candidate_binding[0]
    assert bad.candidate_binding[1:3] == good.candidate_binding[1:3]
    assert bad.expected_type == good.expected_type
    assert bad.candidate_sha != good.candidate_sha


def test_b01_and_b07_share_a_candidate_but_not_a_provenance(b01, b07):
    """The reason the density table has to be bound.

    The two cases produce the same candidate, the same candidate hash and the
    same headline proposition. If the certificate bound only the candidate, it
    would be ambiguous between two runs with different declared measures.
    """
    a, b = generate(b01), generate(b07)
    assert a.candidate_sha == b.candidate_sha
    assert a.expected_type == b.expected_type
    assert a.candidate_binding[:3] == b.candidate_binding[:3]
    assert a.candidate_binding[3:] != b.candidate_binding[3:]
    assert 'referenceMeasure = "lebesgue"' in a.candidate_binding
    assert 'referenceMeasure = "counting"' in b.candidate_binding
    assert f'densityTableSha = "{B01_TABLE_SHA}"' in a.candidate_binding
    assert f'densityTableSha = "{B07_TABLE_SHA}"' in b.candidate_binding
    assert B01_TABLE_SHA in a.source and B01_TABLE_SHA not in b.source
    assert B07_TABLE_SHA in b.source


def test_provenance_strings_carry_no_mathematical_weight(b01):
    """`referenceMeasure` and `densityTableSha` must not appear in any theorem:
    they are provenance, and a certificate that used them would be claiming the
    kernel checked something about the dominating measure. It did not."""
    src = generate(b01).source
    after = src.split("noncomputable def hRepr", 1)[1]
    assert "referenceMeasure" not in after
    assert "densityTableSha" not in after


def test_scope_says_the_two_certificates_prove_the_same_proposition(b01):
    notes = " ".join(generate(b01).scope.notes)
    assert "identical" in notes
    assert "point-mass" in notes


def test_scope_does_not_claim_the_functional_derivative_was_reproved(b01):
    s = generate(b01).scope
    assert s.functional_derivative_lean == "NONE"
    assert s.symbolic_derivative == "TRUSTED_COMPILER"


# ---------------------------------------------------------------------------
# Spec-level refusals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("patch,fragment", [
    ({"reference_measure": "poisson"}, "reference_measure"),
    ({"density_table_sha256": "deadbeef"}, "SHA-256"),
    ({"regression": "p_0"}, "distinct"),
    ({"regression": "Y"}, "coordinate"),
])
def test_spec_refuses_malformed_parameters(patch, fragment):
    estimand = {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                "indicator": "R", "covariate": "X"}
    estimand.update(patch)
    with pytest.raises(SpecError) as e:
        ProblemSpec.from_dict({
            "estimand": estimand,
            "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}})
    assert fragment in str(e.value)


def test_spec_refuses_a_coordinate_absent_from_the_observation():
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                     "indicator": "R", "covariate": "W"},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}})
    with pytest.raises(SpecError):
        spec.validate()


# ---------------------------------------------------------------------------
# The real thing
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("AUTOEIF_LEAN_SLOW") != "1",
    reason=(
        "a real Lean run needs an unshared node: it takes minutes on an idle "
        "machine and can exceed runner.py's two 900 s budgets on a heavily "
        "loaded shared host. Set AUTOEIF_LEAN_SLOW=1 on a node that can "
        "finish it."
    ),
)
@pytest.mark.parametrize("measure,table", [("lebesgue", B01_TABLE_SHA),
                                           ("counting", B07_TABLE_SHA)])
def test_kernel_accepts_the_certificate(measure, table, tmp_path):
    from autoeif.formal.runner import check_artifact
    spec = spec_for(measure=measure, table=table)
    spec.validate()
    art = generate(spec)
    res = check_artifact(art.source, art.theorem_name,
                         tmp_path / "AutoEIFCertificate.lean",
                         timeout=1800, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", f"{res.status}: {res.reason}\n{res.stderr[-3000:]}"
    assert res.type_checked
    assert res.candidate_bound and res.derivative_bound
    assert set(res.axioms) == {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("AUTOEIF_LEAN_SLOW") != "1",
    reason="see test_kernel_accepts_the_certificate",
)
@pytest.mark.parametrize("name,mutate", [
    ("sign", lambda c: Mul((Const(Fraction(-1)), c))),
    ("constant", lambda c: Add((c, Const(Fraction(1))))),
    ("augmented", lambda c: Add((c, Nuisance("y", (Obs("X"),)),
                                 Mul((Const(Fraction(-1)),
                                      Expectation(Nuisance("y", (Obs("X"),)))))))),
])
def test_kernel_rejects_a_corrupted_candidate(name, mutate, tmp_path):
    from autoeif.formal.runner import check_artifact
    spec = spec_for()
    spec.validate()
    art = generate(spec, mutate(honest_candidate()))
    res = check_artifact(art.source, art.theorem_name,
                         tmp_path / "AutoEIFCertificate.lean",
                         timeout=1800, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", (
        f"the {name} corruption was CERTIFIED; the route certifies too much")


@lean_available
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("AUTOEIF_LEAN_SLOW") != "1",
    reason="see test_kernel_accepts_the_certificate",
)
def test_kernel_refuses_a_false_deriv_equation(tmp_path):
    """the `deriv` equation discriminates on the honest B01 certificate.

    Its positive sibling is `test_kernel_accepts_the_certificate`, which passes
    the route's full binding tuple, `deriv` equation included.
    """
    from autoeif.formal.routes import fixed_reference_deriv_binding
    from autoeif.formal.runner import check_artifact
    spec = spec_for()
    spec.validate()
    art = generate(spec)
    binding = list(art.candidate_binding)
    assert binding[2] == fixed_reference_deriv_binding(spec)
    binding[2] = fixed_reference_deriv_binding(spec, scale="2")
    res = check_artifact(art.source, art.theorem_name,
                         tmp_path / "AutoEIFCertificate.lean",
                         timeout=1800, expected_type=art.expected_type,
                         candidate_binding=tuple(binding),
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    assert "deriv m" in res.reason, res.reason


# ---------------------------------------------------------------------------
# What is wired, and what remains unsupported
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("measure,table", [("lebesgue", B01_TABLE_SHA),
                                         ("counting", B07_TABLE_SHA)])
def test_public_pipeline_derives_the_certified_candidate_without_overclaiming(
        measure, table, tmp_path):
    """Derivation is wired; without a declared G_0 there is no corroboration.

    A matching
    candidate hash is necessary for reusing the recorded route artifacts, but
    is not a new Lean run and is not numerical corroboration. The public path
    must keep that distinction visible.
    """
    from autoeif.pipeline import Verdict, run

    result = run(spec_for(measure=measure, table=table),
                 artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert not result.error, result.error
    assert result.candidate_sha == REPORT_CANDIDATE_SHA
    # The derivative check is incomplete here (discrete layer inapplicable, the
    # continuous layer skipped), so the output gate withholds the candidate: the
    # public result carries its hash only. The CHECKED candidate is the honest one.
    assert result.candidate_node is None
    assert serialize(checked_candidate(result)) == serialize(honest_candidate())
    assert result.formal is None
    assert result.numerical is not None
    # the independent evaluator exists; without a declared G_0 (counting)
    # or on a Lebesgue reference measure (no finite law has that density) the
    # discrete layer is INAPPLICABLE and says why -- it neither errors nor
    # invents a reference law. tests/test_fixed_reference_selected_mean.py runs the case
    # where G_0 is declared and the layer passes.
    assert result.numerical.status == "UNSUPPORTED"
    assert (("Lebesgue" in result.numerical.reason) if measure == "lebesgue"
            else ("G_0 was not declared" in result.numerical.reason)), \
        result.numerical.reason
    assert result.numerical.n_directions == 0
    # Output gate: an untested candidate is not released.
    assert result.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert result.candidate_withheld["reason_codes"] == ["NUMERICAL_UNSUPPORTED"]
    assert result.candidate_withheld["candidate_sha256"] == REPORT_CANDIDATE_SHA


# ---------------------------------------------------------------------------
# Non-vacuity
# ---------------------------------------------------------------------------
WITNESS = REPO / "lean" / "proofs" / "FixedReferenceMeanWitness.lean"


def _squash(text: str) -> str:
    """Whitespace and parentheses removed.

    A drift detector, not a parser. It is deliberately lossy: what it has to
    catch is a hypothesis being renamed, reshaped, added or dropped on one side
    and not the other, and for strings this long a false match is not a
    realistic worry.
    """
    return (text.replace(" ", "").replace("\n", "")
                .replace("(", "").replace(")", ""))


def _witness_code() -> str:
    """The witness file with its opening module comment removed.

    The comment says in words that the file contains no
    `IsEfficientInfluenceFunction` and no `CandidateIF`; scanning it for those
    names would fail on the sentence that promises their absence.
    """
    return WITNESS.read_text().split("-/", 1)[1]


def _binder_groups(binders: str):
    """`(name : type)` groups, split on TOP-LEVEL parens.

    Splitting on newlines does not work: the route emits
    `(hepsilon : ℝ) (hepos : 0 < hepsilon) (hpos : …)` on one line, and a
    line-based split would drop hypotheses that share a line, so the test would
    check fewer than all twelve.
    """
    out, depth, start = [], 0, None
    for i, ch in enumerate(binders):
        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(" ".join(binders[start:i].split()))
                start = None
    return out


def test_a_witness_file_exists_and_claims_satisfiability():
    code = _witness_code()
    assert "theorem hypotheses_satisfiable" in code
    assert "theorem mX_strictly_intermediate" in code
    assert "theorem candidate_ne_zero" in code
    # It must not smuggle the conclusion in either.
    for bad in ("IsEfficientInfluenceFunction", "CandidateIF", "candidate_isEIF",
                "sorry", "admit"):
        assert bad not in code, f"the witness mentions {bad}"


@pytest.mark.parametrize("hypothesis", [
    "hm", "hRm", "hym", "hwm", "hRbin", "hfact", "hRef", "hepos", "hpos",
    "hratio", "hY2", "hnuis",
])
def test_every_certificate_binder_is_discharged_by_the_witness(hypothesis, b01):
    """The witness's conjuncts must be the certificate's binders.

    Restating them by hand is what makes this test necessary: the witness would
    otherwise be free to drift into proving a *different*, easier premise set
    while still reading as a satisfiability proof. The route's binder text is
    the source of truth; this reads it and looks for each type in the witness,
    with `Ω → Atom` and `P → unif`.
    """
    from autoeif.formal.routes import _fr_binders

    binders = _fr_binders(b01)
    groups = _binder_groups(binders)
    match = [g for g in groups if g.startswith(hypothesis + " :")]
    assert len(match) == 1, (
        f"{hypothesis} is not a binder of this route; it has "
        f"{[g.split(' :', 1)[0] for g in groups]}")
    body = match[0].split(":", 1)[1]
    # Translate to the witness's law. Order matters: the compound spellings of
    # `P` go first, so the bare-token rewrite cannot corrupt them.
    body = (body.replace("∂P", "∂unif").replace("=ᵐ[P]", "=ᵐ[unif]")
                .replace("P[", "unif[").replace("m₀", "mFull"))
    body = re.sub(r"\bP\b", "unif", body)
    assert _squash(body) in _squash(_witness_code()), (
        f"the witness does not discharge {hypothesis}; the route asks for\n"
        f"    {body.strip()}"
    )


def test_the_witness_is_not_degenerate():
    """Satisfiable is not enough: the conditioning must be a real conditioning
    and the candidate must not be zero, or the premise set would be inhabited
    only where there is nothing to certify."""
    code = _witness_code()
    assert "MeasurableSet[m] {ω : Atom | ω.1 = true}" in code
    assert "¬ MeasurableSet[m] {ω : Atom | ω.2 = true}" in code
    assert "≠ 0" in code.split("theorem hypotheses_satisfiable", 1)[1]
