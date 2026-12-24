"""Proof scope: the contract, the gate, and per-route nonvacuity.

A kernel-accepted theorem is not the same thing as "the EIF of the declared
estimand was proved". `formal/scope.py` makes the distinction structural. These tests pin the
three properties that matter.

1. THE VOCABULARY IS CLOSED and the defaults are the weakest values. A route
   that forgets a dimension must understate, never overstate.
2. THE DECISION LIVES IN ONE PLACE.
   `certified_eif_relative_to_compiled_derivative` is the only answer to
   "may we say this candidate was certified?", so interfaces cannot
   disagree. It does NOT require Lean to prove Ψ → DΨ: the core certificate
   starts at the compiled derivative (docs/trust-model.md), and the
   target-derivative certificate, which proves that step, is not part of the
   core verdict.
3. ROUTES ARE NONVACUOUS. Every route's declared scope is checked against what
   its generated Lean actually contains, so a route cannot declare a scope its
   generated Lean does not support (a theorem about a vacuous `PsiDeriv` would
   pass every check that looked only at the proof).
"""
from __future__ import annotations

import pytest

from autoeif.formal import functional_codegen as _functional_codegen
from autoeif.formal import optional_mode
from autoeif.formal import routes as R
from autoeif.formal import span_codegen as _span_codegen
from autoeif.formal.optional_mode import DELEGATES_SCOPE_TO as _DELEGATES_SCOPE_TO
from autoeif.formal.optional_mode import STRONGEST_OPTIONAL_MODE as _OPTIONAL_MODE
from autoeif.formal.optional_mode import (
    UnclassifiedRouteError,
    require_all_classified,
)
from autoeif.formal.scope import (
    SCOPE_CONTRACT_VERSION,
    ProofScope,
    ScopeError,
    require,
)


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------
def test_defaults_are_the_weakest_reading():
    """A route that declares nothing must not thereby claim anything."""
    s = ProofScope()
    assert s.candidate_representation == "UNVERIFIED"
    assert s.tangent_connection == "UNVERIFIED"
    assert s.candidate_membership == "UNVERIFIED"
    assert s.axiom_audit == "FAIL"
    assert s.functional_derivative_lean == "NONE"
    assert s.lean_typechecked is False
    # ... except the trust boundary, which is a constant rather than an
    # outcome: Ψ → DΨ is compiled, and saying so is not a claim about this run
    # (docs/trust-model.md).
    assert s.symbolic_derivative == "TRUSTED_COMPILER"
    assert s.symbolic_derivative_numeric_check == "UNSUPPORTED"
    assert s.certified_eif_relative_to_compiled_derivative is False
    assert s.undischarged()


@pytest.mark.parametrize("field,bad", [
    ("symbolic_derivative", "PROVED"),
    ("symbolic_derivative_numeric_check", "ok"),
    ("candidate_representation", "proven"),
    ("tangent_connection", "assumed"),
    ("candidate_membership", "probably"),
    ("axiom_audit", "CLEAN"),
    ("functional_derivative_lean", "PROVED"),
])
def test_unknown_values_are_refused(field, bad):
    """A closed vocabulary. An invented value is an error, not a new meaning."""
    with pytest.raises(ScopeError):
        ProofScope(**{field: bad})


def test_the_trusted_derivative_can_never_be_labelled_proved():
    """`docs/trust-model.md`: `symbolic_derivative` never records a proof.

    A one-value vocabulary is the structural version of that rule. Anything
    wanting to record "Lean proved the derivative" has to use
    `functional_derivative_lean`, the target-derivative row.
    """
    from autoeif.formal.scope import SYMBOLIC_DERIVATIVE

    assert SYMBOLIC_DERIVATIVE == ("TRUSTED_COMPILER",)


def test_lean_typechecked_must_be_a_bool_not_a_hopeful_string():
    with pytest.raises(ScopeError, match="must be a bool"):
        ProofScope(lean_typechecked="yes")


def _full() -> ProofScope:
    """The strongest scope a run can record without the target-derivative certificate.

    `lean_typechecked` and `axiom_audit` are part of it because every Lean row
    is a proposition *inside* the generated file: with no kernel-checked typed
    witness nothing says the headline theorem states any of them.
    """
    return ProofScope(
        symbolic_derivative_numeric_check="PASS",
        candidate_representation="PROVED",
        tangent_connection="DECLARED",
        candidate_membership="PROVED",
        axiom_audit="PASS",
        lean_typechecked=True,
        # The pipeline also stamps the retained-derivative binding; a
        # certified run records BOUND (certification is strict on it).
        retained_derivative_binding="BOUND",
    )


def test_the_core_decision_does_not_require_lean_to_reprove_the_derivative():
    """The trust boundary, as a test.

    `functional_derivative_lean` is NONE here — Lean did not re-derive Ψ → DΨ —
    and the candidate is still certified: the core verdict does not rest on the
    target-derivative certificate (`docs/trust-model.md`).
    """
    s = _full()
    assert s.functional_derivative_lean == "NONE"
    assert s.certified_eif_relative_to_compiled_derivative is True


def test_the_certified_headline_is_relative_and_says_so():
    s = _full()
    head = s.headline()
    assert "relative to that compiled derivative" in head
    assert "DECLARED tangent space" in head
    # The wording that would be wrong without the target-derivative certificate.
    assert "derivation from the input estimand" not in head
    assert "not proved in Lean on this run" in head


def test_the_optional_stronger_mode_upgrades_the_wording_and_only_then():
    weak = _full()
    strong = ProofScope(**{**weak.__dict__,
                           "functional_derivative_lean": "PROVED_DECLARED_MODEL"})
    assert "chain from the input estimand is closed formally" in strong.headline()
    assert "chain from the input estimand is closed formally" not in weak.headline()
    # It is not what the decision rests on, in either direction.
    assert strong.certified_eif_relative_to_compiled_derivative is True
    assert weak.certified_eif_relative_to_compiled_derivative is True


def test_the_optional_mode_is_never_reported_as_a_blocker():
    """It appears among the open items as not obtained, not as a shortfall."""
    items = " ".join(_full().undischarged())
    assert "TARGET-DERIVATIVE CERTIFICATE NOT OBTAINED" in items
    assert "The core certificate starts at the compiled derivative" in items


def test_route_assumptions_render_ir_terms_without_sympy_repr():
    """The representer in an assumption sentence reads as mathematics: observation
    coordinates by name, E[·], indicator events, ^ and ·; no `_star`,
    `Expectation(`, `Heaviside(`, `KroneckerDelta(` or `**`."""
    from fractions import Fraction

    from autoeif.ir import Add, Const, Expectation, Indicator, Mul, Obs, Pow, Step, StrictStep

    y, z, x = Obs("Y"), Obs("Z"), Obs("X")
    half_minus_y = Add((Const(Fraction(1, 2)), Mul((Const(-1), y))))
    terms = (
        Add((Mul((y, z)), Mul((Const(-1), y, Expectation(z))))),
        Pow(y, 3),
        Add((Step(half_minus_y), Mul((Const(-1), Expectation(Step(half_minus_y)))))),
        StrictStep(half_minus_y),
        Mul((y, Indicator(x, Fraction(1)))),
    )
    texts = [R._readable(t) for t in terms]
    for text in texts:
        for raw in ("_star", "Expectation(", "Heaviside(", "KroneckerDelta(", "**"):
            assert raw not in text, text
    assert "E[Z]" in texts[0] and "Y·Z" in texts[0]
    assert texts[1] == "Y^3"
    assert "≥ 0}" in texts[2] and "E[1{" in texts[2]
    assert "> 0}" in texts[3]
    assert "1{X = 1}" in texts[4]
    assert R._observation_names(terms[0]) == ("Y", "Z")


def test_the_constant_functional_headline_does_not_contradict_itself():
    """PROVED_DECLARED_MODEL says Ψ → DΨ IS proved in Lean; the headline must not
    also say that no target-derivative certificate was obtained."""
    strong = ProofScope(**{**_full().__dict__,
                           "functional_derivative_lean": "PROVED_DECLARED_MODEL"})
    head = strong.headline()
    assert "Ψ → DΨ is proved in Lean on this run" in head
    assert "not proved in Lean" not in head
    assert "No target-derivative certificate was obtained" not in head
    assert "No target-derivative certificate was obtained" in _full().headline()


_OBTAINED_WORDS = ("CERTIFICATE OBTAINED", "HAS T", "no theorem is needed",
                   "proves in Lean, from Ψ itself")


@pytest.mark.parametrize("change", [
    {"tangent_connection": "STRUCTURAL"},
    {"functional_derivative_lean": "PROVED_BOUNDED_SCORE_PATH_CLASS"},
    {"functional_derivative_lean": "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"},
    {"functional_derivative_lean": "PROVED_NAMED_PATH_CLASS"},
    {"tangent_connection": "STRUCTURAL",
     "functional_derivative_lean": "PROVED_BOUNDED_SCORE_PATH_CLASS",
     "functional_derivative_statement_bound": True},
    {"tangent_connection": "STRUCTURAL",
     "functional_derivative_lean": "PROVED_NAMED_PATH_CLASS",
     "functional_derivative_statement_bound": True},
])
def test_an_obtained_result_is_listed_by_its_limit_never_as_an_open_item(change):
    """`undischarged` is derived from each dimension's actual value: a value that is
    a result in its own right appears as what it leaves unproved, not as the
    success sentence of the scope table."""
    scope = ProofScope(**{**_full().__dict__, **change})
    items = scope.undischarged()
    rows = {name: prose for name, _value, prose in scope.explain()}
    for item in items:
        for word in _OBTAINED_WORDS:
            assert word not in item, (change, item)
    for name in change:
        if name in rows:
            # The table row still says what was obtained; the open item does not
            # repeat it.
            assert rows[name] not in items, (name, change)
    if scope.functional_derivative_lean.startswith("PROVED_BOUNDED_SCORE"):
        derivative_item = next(i for i in items if i.startswith("Ψ → DΨ is proved in Lean only"))
        assert "PROVED_DECLARED_MODEL" in derivative_item or "maximality" in derivative_item


def test_the_trusted_step_is_never_listed_as_an_open_item():
    for scope in (ProofScope(), _full()):
        joined = " ".join(scope.undischarged())
        assert "is compiled by AutoEIF's symbolic layer" not in joined


@pytest.mark.parametrize("weaken", [
    {"candidate_representation": "UNVERIFIED"},
    {"candidate_representation": "ASSUMED"},
    {"candidate_membership": "UNVERIFIED"},
    {"candidate_membership": "ASSUMED"},
    {"tangent_connection": "NUMERICALLY_CHECKED"},
    {"tangent_connection": "UNVERIFIED"},
    {"axiom_audit": "FAIL"},
    {"lean_typechecked": False},
])
def test_breaking_any_requirement_breaks_the_core_decision(weaken):
    """Each requirement is load-bearing and independent. Weakening exactly one
    must drop the certified claim — otherwise a dimension is decorative."""
    s = ProofScope(**{**_full().__dict__, **weaken})
    assert s.certified_eif_relative_to_compiled_derivative is False
    assert s.undischarged()
    # Assert the SUBSTANCE, not a form of words: whatever sentence this scope
    # earns, it must not be the one a certified scope earns. Pinning particular
    # phrases is how a guard ends up failing on an honest rewrite.
    head = s.headline()
    assert head != _full().headline()
    assert "formally certified the emitted candidate" not in head


@pytest.mark.parametrize("value", ["FAIL", "UNSTABLE", "UNSUPPORTED"])
def test_the_numerical_check_is_reported_but_does_not_gate_certification(value):
    """It is evidence about the compiled-derivative step (Ψ → DΨ), not a Lean obligation.

    Deliberately not part of the core decision: the numerical layer can refute
    but never prove, so letting it license a formal claim would make a PASS
    read as verification. It is reported, loudly, and the pipeline's verdict
    logic is what escalates a FAIL.
    """
    s = ProofScope(**{**_full().__dict__,
                      "symbolic_derivative_numeric_check": value})
    assert s.certified_eif_relative_to_compiled_derivative is True
    assert any("numerical" in item.lower() or "falsifier" in item.lower()
               for item in s.undischarged())


def test_a_structural_tangent_connection_reads_differently_from_a_declared_one():
    """`STRUCTURAL` and `DECLARED` both license the claim and must not merge.

    A nonparametric model HAS T = L²₀(P); a user-supplied score span is an
    input. They are different statements and the headline
    distinguishes them.
    """
    declared = _full()
    structural = ProofScope(**{**declared.__dict__,
                               "tangent_connection": "STRUCTURAL"})
    assert structural.certified_eif_relative_to_compiled_derivative is True
    assert declared.headline() != structural.headline()
    assert "DECLARED tangent space" in declared.headline()
    assert "model declaration defines" in structural.headline()


def test_a_factorised_structural_tangent_names_its_own_reason():
    """`tangent_derivation` refines STRUCTURAL's gloss only.

    The default reads and serialises exactly as before; the factorisation
    compiler's reading names TANGENT_PROVED and says why the label stays
    STRUCTURAL; it is refused on any other value, survives the round trip and a
    verified-and-bound resolution, and does not survive a rejected proof."""
    structural = ProofScope(**{**_full().__dict__, "tangent_connection": "STRUCTURAL"})
    assert structural.tangent_derivation == "DEFINITIONAL"
    assert "tangent_derivation" not in structural.to_dict()
    assert any("locally nonparametric model has T" in u
               for u in structural.undischarged())

    derived = ProofScope(**{**structural.__dict__,
                            "tangent_derivation": "FACTORISATION_COMPILER"})
    assert derived.certified_eif_relative_to_compiled_derivative is True
    text = " ".join(derived.undischarged())
    assert "locally nonparametric" not in text
    assert "TANGENT_PROVED" in text and "STRUCTURAL, not PROVED" in text
    assert "factorisation compiler derives" in derived.headline()
    assert derived.to_dict()["tangent_derivation"] == "FACTORISATION_COMPILER"
    assert require(derived.to_dict()) == derived

    with pytest.raises(ScopeError, match="STRUCTURAL only"):
        ProofScope(**{**_full().__dict__, "tangent_derivation": "FACTORISATION_COMPILER"})
    with pytest.raises(ScopeError, match="tangent_derivation"):
        ProofScope(**{**structural.__dict__, "tangent_derivation": "PROVED"})

    kept = derived.resolved(kernel_status="VERIFIED", type_checked=True,
                            axioms=STD_AXIOMS, numeric_check="PASS",
                            candidate_bound=True, derivative_bound=True)
    assert kept.tangent_derivation == "FACTORISATION_COMPILER"
    gone = derived.resolved(kernel_status="PROOF_FAILED", type_checked=True,
                            axioms=STD_AXIOMS)
    assert (gone.tangent_connection, gone.tangent_derivation) == (
        "UNVERIFIED", "DEFINITIONAL")


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
def test_a_missing_scope_is_a_hard_failure():
    with pytest.raises(ScopeError, match="no proof scope"):
        require(None)


def test_a_forged_scope_is_refused():
    d = _full().to_dict()
    d["certified_eif_relative_to_compiled_derivative"] = True
    d["spurious"] = "x"
    with pytest.raises(ScopeError, match="unknown proof-scope fields"):
        require(d)


def test_the_derived_flag_is_recomputed_not_trusted():
    """An artifact that asserts its own conclusion must not be believed."""
    d = _full().to_dict()
    d["candidate_membership"] = "UNVERIFIED"
    d["certified_eif_relative_to_compiled_derivative"] = True      # the lie
    assert require(d).certified_eif_relative_to_compiled_derivative is False


def test_recomputing_does_NOT_make_a_forged_payload_safe():
    """Pinned so that the docstring of `from_dict` cannot claim otherwise.

    Supplying the strongest value for every dimension yields `True` from
    `from_dict` with no evidence whatsoever. That is not a bug to fix here — a
    mapping has no certificate to compare against — it is the reason the real
    check lives in `resolved()` in-process and in `verify_bundle.sh` out of it.
    A comment claiming otherwise is the defect.
    """
    forged = {
        "symbolic_derivative": "TRUSTED_COMPILER",
        "symbolic_derivative_numeric_check": "PASS",
        "candidate_representation": "PROVED",
        "tangent_connection": "PROVED",
        "candidate_membership": "PROVED",
        "axiom_audit": "PASS",
        "functional_derivative_lean": "PROVED_DECLARED_MODEL",
        "lean_typechecked": True,
        "contract_version": SCOPE_CONTRACT_VERSION,
    }
    # Without the strongest binding value even a forged payload certifies nothing.
    assert require(forged).certified_eif_relative_to_compiled_derivative is False
    forged["retained_derivative_binding"] = "BOUND"
    assert require(forged).certified_eif_relative_to_compiled_derivative is True

    import inspect

    from autoeif.formal import scope as scope_mod

    doc = " ".join((inspect.getdoc(scope_mod.ProofScope.from_dict) or "").split())
    assert "does not make a scope payload trustworthy" in doc.lower(), (
        "from_dict's docstring must keep stating that recomputation protects "
        "only the derived Boolean; a forged payload can still assert the conclusion"
    )


def test_a_stale_contract_version_is_refused_and_names_the_remedy():
    d = _full().to_dict()
    d["contract_version"] = 1
    with pytest.raises(ScopeError) as excinfo:
        require(d)
    message = str(excinfo.value)
    assert "contract version" in message
    # A refusal that does not say what to do instead gets worked around.
    assert "results_snapshot.py" in message or "capability_table.py" in message


def test_round_trip():
    s = _full()
    assert require(s.to_dict()) == s


# ---------------------------------------------------------------------------
# Per-route nonvacuity: the declared scope must match the generated Lean
# ---------------------------------------------------------------------------
#: The two tables below are DATA ABOUT THE ROUTES, not fixtures of this test.
#: They live in `autoeif.formal.optional_mode`, together with their per-entry
#: rationale and with `require_all_classified`, which refuses an unclassified
#: route at import time; keeping them out of this file means the classification
#: is not editable from inside the file that checks it.


def _route_sources(cls) -> str:
    from _scope_sources import scope_sources

    return scope_sources(cls, _DELEGATES_SCOPE_TO.get(cls, ()))


def test_every_route_is_classified():
    """A route with no classification would slip past every pin below."""
    for route in R.ALL_ROUTES:
        assert type(route) in _OPTIONAL_MODE, f"unclassified route {route.name}"


def test_the_classification_lives_outside_this_file():
    """The table must not be re-creatable here.

    The point of moving it is that the check and the classification are no
    longer the same file. If someone reintroduces a literal dict in this
    module, the import above is shadowed and the pins go back to being
    self-certifying, so pin the provenance itself.
    """
    assert _OPTIONAL_MODE is optional_mode.STRONGEST_OPTIONAL_MODE
    assert _DELEGATES_SCOPE_TO is optional_mode.DELEGATES_SCOPE_TO
    # And the module enforces the invariant on its own, without pytest.
    require_all_classified()


def test_an_unclassified_route_is_refused_and_the_message_names_it():
    """The negative control for `test_every_route_is_classified`.

    A green invariant proves nothing until the red case is exercised: a route
    absent from the table must FAIL, and the failure must say which route, so
    that nobody discharges it by adding whichever entry silences the error.
    """
    class UnregisteredExperimentalRoute(R.Route):
        name = "unregistered_experimental"

    synthetic = UnregisteredExperimentalRoute()

    assert optional_mode.unclassified_routes([synthetic]) == [
        UnregisteredExperimentalRoute
    ]

    with pytest.raises(UnclassifiedRouteError) as excinfo:
        require_all_classified(list(R.ALL_ROUTES) + [synthetic])
    message = str(excinfo.value)
    assert "UnregisteredExperimentalRoute" in message, message
    assert "unregistered_experimental" in message, message
    # The registered routes are classified, so none of them is named.
    for route in R.ALL_ROUTES:
        assert type(route).__name__ not in message, message

    # The same route, once classified, passes — the check is about the entry,
    # not about the class being unfamiliar.
    require_all_classified(
        [synthetic],
        {**optional_mode.STRONGEST_OPTIONAL_MODE,
         UnregisteredExperimentalRoute: "NONE"},
    )


@pytest.mark.parametrize("cls,strongest", sorted(
    _OPTIONAL_MODE.items(), key=lambda kv: kv[0].__name__))
def test_the_optional_mode_a_route_can_declare_is_pinned(cls, strongest):
    from _scope_sources import scope_literals

    src = _route_sources(cls)
    declared = scope_literals(src, "functional_derivative_lean") & {
        "PROVED_DECLARED_MODEL", "PROVED_NAMED_PATH_CLASS"
    }
    if strongest == "NONE":
        assert not declared, (
            f"{cls.__name__} now declares {sorted(declared)} for "
            f"functional_derivative_lean. That is the target-derivative row, "
            f"and PROVED_DECLARED_MODEL in particular licenses 'Lean verified "
            f"the derivation from the input estimand' — a change to what "
            f"AutoEIF claims, not a refactor."
        )
    else:
        assert strongest in declared, (
            f"{cls.__name__} no longer declares {strongest}; the published "
            f"optional-mode state changed"
        )


@pytest.mark.parametrize("cls", sorted(
    [c for c, v in _OPTIONAL_MODE.items() if v == "PROVED_DECLARED_MODEL"],
    key=lambda c: c.__name__))
def test_a_route_claiming_the_full_optional_mode_really_builds_a_derivative(cls):
    """Source-level pin: a route may declare `PROVED_DECLARED_MODEL` only if its
    template actually constructs a pathwise-derivative object. Declaring it in
    metadata while the Lean file contains nothing of the kind is the exact
    failure this module exists to prevent.
    """
    src = _route_sources(cls)
    assert "PathwiseDifferentiableAt" in src or "marMean_pathwise" in src, (
        f"{cls.__name__} claims PROVED_DECLARED_MODEL but its template never "
        f"constructs a pathwise derivative"
    )


def test_no_route_labels_the_compiled_derivative_as_proved():
    """`docs/trust-model.md`: the core certificate does not prove the CAS step.

    Enforced over the route sources rather than only in the vocabulary, because
    the tempting mistake is not an invalid value — that raises — but a route
    quietly recording the symbolic step as if Lean had established it.
    """
    import inspect

    for module in (R, _span_codegen, _functional_codegen):
        src = inspect.getsource(module)
        assert 'symbolic_derivative="PROVED"' not in src
        assert "symbolic_derivative='PROVED'" not in src


#: Every route binds its headline theorem to a DECLARED statement, by passing
#: `expected_type` so the runner can append a kernel-checked typed witness.
#:
#: Every optional-mode route binds. A route that bound nothing would record
#: `lean_typechecked=False` and assert nothing about the candidate. Pinned so
#: that a route silently LOSING its binding (a refactor dropping the argument)
#: shows up as a red test rather than as report rows quietly regaining "PROVED".
_BINDS_STATEMENT = {cls: True for cls in _OPTIONAL_MODE}


@pytest.mark.parametrize("cls,binds", sorted(
    _BINDS_STATEMENT.items(), key=lambda kv: kv[0].__name__))
def test_which_routes_bind_their_statement_is_pinned(cls, binds):
    assert ("expected_type=" in _route_sources(cls)) is binds, (
        f"{cls.__name__}: whether this route binds its headline theorem to a "
        f"declared statement changed. That decides whether any of its runs may "
        f"record a candidate-specific proof status at all, so it is a change "
        f"to what AutoEIF claims, not a refactor."
    )


def test_representer_routes_cannot_claim_the_whole_chain():
    """A representer-only certificate is still certified RELATIVE to the
    compiled derivative — that is the trust model — but the report must say so,
    and `functional_derivative_lean` must stay at NONE so the stronger wording
    is never licensed."""
    partial = ProofScope(
        symbolic_derivative_numeric_check="PASS",
        candidate_representation="PROVED",
        tangent_connection="DECLARED",
        candidate_membership="PROVED",
        axiom_audit="PASS",
        # Bound, so this test isolates the Ψ→DΨ question rather than being
        # answered for free by an unbound artifact.
        lean_typechecked=True,
        # ... and its derivative was SHOWN to be the compiled one.
        retained_derivative_binding="BOUND",
    )
    assert partial.functional_derivative_lean == "NONE"
    assert partial.certified_eif_relative_to_compiled_derivative is True
    head = partial.headline()
    assert "relative to that compiled derivative" in head
    assert "derivation from the input estimand" not in head
    assert "TARGET-DERIVATIVE CERTIFICATE NOT OBTAINED" in " ".join(partial.undischarged())


# ---------------------------------------------------------------------------
# The RUN decides, not the route
# ---------------------------------------------------------------------------
STD_AXIOMS = ["propext", "Classical.choice", "Quot.sound"]


def _declared() -> ProofScope:
    """A route's declared scope, before any run has happened."""
    return ProofScope(
        functional_derivative_lean="PROVED_DECLARED_MODEL",
        candidate_representation="PROVED",
        tangent_connection="DECLARED",
        candidate_membership="PROVED",
    )


def test_a_rejected_proof_collapses_the_declared_scope():
    """A route declares what it intends to prove. If Lean rejects the file,
    none of it is established, and the recorded scope must say so rather than
    keep advertising the intent."""
    got = _declared().resolved(kernel_status="PROOF_FAILED", axioms=[],
                               numeric_check="PASS")
    assert got.certified_eif_relative_to_compiled_derivative is False
    assert got.candidate_representation == "UNVERIFIED"
    assert got.candidate_membership == "UNVERIFIED"
    assert got.functional_derivative_lean == "NONE"
    assert got.axiom_audit == "FAIL"
    assert got.lean_typechecked is False
    assert any("did not accept" in n for n in got.notes)


def test_a_rejected_proof_does_NOT_erase_the_numerical_evidence():
    """The numerical layer checks the compiled-derivative step (Ψ → DΨ) and is independent of Lean.

    Collapsing it along with the Lean rows would throw away a real, separately
    obtained result — and would make a proof-template failure look like a
    problem with the candidate.
    """
    got = _declared().resolved(kernel_status="PROOF_FAILED", axioms=[],
                               numeric_check="PASS")
    assert got.symbolic_derivative_numeric_check == "PASS"
    assert got.symbolic_derivative == "TRUSTED_COMPILER"


def test_an_unavailable_kernel_leaves_everything_unchecked():
    got = _declared().resolved(kernel_status="UNAVAILABLE",
                               numeric_check="UNSUPPORTED")
    assert got.certified_eif_relative_to_compiled_derivative is False
    assert got.candidate_representation == "UNVERIFIED"
    assert got.lean_typechecked is False
    assert got.axiom_audit == "FAIL"


def test_a_verified_and_BOUND_proof_keeps_the_declared_scope():
    declared = _declared()
    # Stated, not defaulted. `resolved` fails closed on both binding flags, so
    # a test named "_BOUND_" that let them default was relying on the gate's
    # default rather than on the fact it claims to be testing.
    got = declared.resolved(kernel_status="VERIFIED", type_checked=True,
                            axioms=STD_AXIOMS, numeric_check="PASS",
                            candidate_bound=True, derivative_bound=True)
    # resolved() records no retained-derivative binding (the pipeline stamps it
    # next), and an unrecorded binding never certifies.
    assert got.certified_eif_relative_to_compiled_derivative is False
    from dataclasses import replace as _replace

    got = _replace(got, retained_derivative_binding="BOUND")
    assert got.certified_eif_relative_to_compiled_derivative is True
    assert got.lean_typechecked is True
    assert got.axiom_audit == "PASS"
    for name in ("candidate_representation", "tangent_connection",
                 "candidate_membership", "functional_derivative_lean"):
        assert getattr(got, name) == getattr(declared, name)


def test_a_non_standard_axiom_fails_the_audit_even_on_a_verified_status():
    """The audit is computed from the axiom LIST, not inherited from the status.

    Defence in depth over the runner: if a status ever said VERIFIED beside an
    axiom the allow-list forbids, the scope must not certify anything.
    """
    got = _declared().resolved(
        kernel_status="VERIFIED", type_checked=True,
        axioms=STD_AXIOMS + ["Lean.ofReduceBool"], numeric_check="PASS")
    assert got.axiom_audit == "FAIL"
    assert got.certified_eif_relative_to_compiled_derivative is False


# ---------------------------------------------------------------------------
# An unbound artifact confers NO candidate-specific status
# ---------------------------------------------------------------------------
#
# Substituting `theorem cert : True := by trivial` into a route, leaving its
# scope metadata untouched, must not produce `candidate_representation="proved"`
# or the headline "The Lean kernel accepted a proof about this exact
# candidate". The scope resolves on more than kernel status: `type_checked=False`
# — the runner's own record that no typed witness was appended — counts.

def test_a_verified_but_UNBOUND_proof_asserts_nothing_about_the_candidate():
    got = _declared().resolved(kernel_status="VERIFIED", type_checked=False,
                               axioms=STD_AXIOMS, numeric_check="PASS")
    assert got.certified_eif_relative_to_compiled_derivative is False
    assert got.lean_typechecked is False
    # Every Lean row, not only the two with "candidate" in the name. Each is a
    # claim about what the headline theorem SAYS, and an unbound artifact has
    # no known statement.
    assert got.candidate_representation == "UNVERIFIED"
    assert got.tangent_connection == "UNVERIFIED"
    assert got.candidate_membership == "UNVERIFIED"
    assert got.functional_derivative_lean == "NONE"


def test_an_unbound_run_preserves_the_generic_compilation_result():
    """Information is not thrown away — it is prevented from conferring status.

    The axiom audit really did pass and the numerical check really did run, so
    both stay; what collapses is every row that would be a statement about this
    candidate.
    """
    got = _declared().resolved(kernel_status="VERIFIED", type_checked=False,
                               axioms=STD_AXIOMS, numeric_check="PASS")
    assert got.axiom_audit == "PASS"
    assert got.symbolic_derivative_numeric_check == "PASS"
    assert "accepted this file" in got.headline()


def test_an_unbound_headline_does_not_claim_a_proof_about_the_candidate():
    head = _declared().resolved(kernel_status="VERIFIED", type_checked=False,
                                axioms=STD_AXIOMS,
                                numeric_check="PASS").headline()
    assert "proof about this exact candidate" not in head
    assert "formally certified the emitted candidate" not in head


def test_an_unbound_scope_keeps_the_route_intent_as_text_only():
    """Information is preserved; it just may not be read as evidence.

    The route's declared values survive in `notes`, which nothing consults to
    decide anything, so they cannot upgrade the claim.
    """
    got = _declared().resolved(kernel_status="VERIFIED", type_checked=False,
                               axioms=STD_AXIOMS, numeric_check="PASS")
    joined = " ".join(got.notes)
    assert "PROVED_DECLARED_MODEL" in joined
    assert "does NOT establish" in joined
    # ... and nowhere among the structured Lean values.
    lean_rows = {name: value for name, value, _ in got.explain()
                 if name in ("candidate_representation", "tangent_connection",
                             "candidate_membership",
                             "functional_derivative_lean")}
    assert set(lean_rows.values()) == {"UNVERIFIED", "NONE"}


def test_omitting_type_checked_reads_as_unbound():
    """The weakest reading is the default. A caller that forgets must understate."""
    got = _declared().resolved(kernel_status="VERIFIED", axioms=STD_AXIOMS)
    assert got.lean_typechecked is False
    assert got.certified_eif_relative_to_compiled_derivative is False


def test_the_unbound_state_is_distinguishable_from_a_rejected_proof():
    """Both establish nothing about the candidate, for different reasons, and
    they must read differently.

    Collapsing them would make "the kernel accepted a file whose statement
    nobody checked" indistinguishable from "the kernel was not available",
    which is the kind of merge this module exists to refuse.
    """
    unbound = _declared().resolved(kernel_status="VERIFIED", type_checked=False,
                                   axioms=STD_AXIOMS, numeric_check="PASS")
    rejected = _declared().resolved(kernel_status="PROOF_FAILED",
                                    numeric_check="PASS")
    unavailable = _declared().resolved(kernel_status="UNAVAILABLE",
                                       numeric_check="PASS")
    assert unbound.axiom_audit != rejected.axiom_audit
    assert unbound.headline() != rejected.headline()
    assert unbound.headline() != unavailable.headline()
