"""The published capability table must equal what the pipeline actually does.

The table and its scoped counts live in docs/capability.md (the helpers below
are named ``_readme_*``).

A verification tool whose documentation overstates it is worse than one with no
documentation: the whole value proposition is that the stated verdict is the
established verdict. A hand-maintained table drifts the moment a route stops
applying or a numerical layer starts declining a family, and nothing would
notice.

So `scripts/capability_table.py` *measures* the table by running the pipeline,
and this module asserts docs/capability.md agrees with it. When a capability genuinely
changes, regenerate and commit — do not edit the table by hand.

The formal claim occupies two columns, not one. "Kernel accepted" is the old
column with its old meaning; "certified vs compiled DΨ" is the strictly stronger
question, and the tests below pin the distinction against synthetic rows so it
survives without a Lean toolchain.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.scope import ProofScope

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capability_table import (  # noqa: E402
    CASES,
    _scope_gap,
    instances,
    measure,
    to_markdown,
)
from results_snapshot import (  # noqa: E402
    CHAIN_CLOSING_CAPABILITIES,
    CHAIN_CLOSING_ROUTES,
    TEMPLATE_DEFINED_ROUTES,
    Instance,
    contract_violations,
    counts_to_markdown,
    scoped_counts,
)

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

#: The page carrying the generated blocks.
README = Path(__file__).resolve().parents[1] / "docs" / "capability.md"
ROOT_README = Path(__file__).resolve().parents[1] / "README.md"
BEGIN = "<!-- BEGIN CAPABILITY TABLE"
END = "<!-- END CAPABILITY TABLE -->"
COUNTS_BEGIN = "<!-- BEGIN CAPABILITY COUNTS"
COUNTS_END = "<!-- END CAPABILITY COUNTS -->"


def _readme_table() -> str:
    text = README.read_text(encoding="utf-8")
    assert BEGIN in text and END in text, (
        "docs/capability.md is missing the generated capability-table markers; it must "
        "contain the output of scripts/capability_table.py between them"
    )
    body = text.split(BEGIN, 1)[1].split("-->", 1)[1].split(END, 1)[0]
    return body.strip()


def _readme_counts() -> str:
    text = README.read_text(encoding="utf-8")
    assert COUNTS_BEGIN in text and COUNTS_END in text, (
        "docs/capability.md is missing the generated capability-counts markers; it must "
        "contain the output of scripts/capability_table.py --counts between them"
    )
    body = text.split(COUNTS_BEGIN, 1)[1].split("-->", 1)[1].split(COUNTS_END, 1)[0]
    return body.strip()


def _cells(line: str):
    r"""Split a markdown row on unescaped pipes.

    `E[E[Y\|Z]]` contains an escaped pipe, so a naive `line.split("|")` cuts a
    cell in half and the guard below reads nonsense.
    """
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


def test_readme_has_the_generated_markers():
    _readme_table()


def test_readme_has_the_generated_counts_block():
    """The scoped counts must be present and measured, not a placeholder.

    Cheap and Lean-free, because the failure it catches is a README shipped
    with the table regenerated and the totals never filled in — which reads as
    "no coverage was claimed" when it means "nobody ran it".
    """
    body = _readme_counts()
    assert "not yet measured" not in body, (
        "docs/capability.md's scoped counts are still the placeholder; regenerate with\n"
        "    PYTHONPATH=src python scripts/capability_table.py --write-docs"
    )
    # Both formal questions must be named, and named DIFFERENTLY, so the
    # block cannot be read as one number. The second is the scope-contract
    # wording: certified relative to the compiled derivative, not
    # "closes the chain to the declared estimand" (docs/trust-model.md).
    assert "Kernel accepted" in body and "Certified vs compiled DΨ" in body
    assert "Declared-estimand EIF" not in body, (
        "that label describes a stronger claim than the count answers; "
        "publishing it beside the compiled-derivative number is an overclaim")


def test_every_readme_row_names_a_real_input_kind():
    """Cheap, Lean-free guard: the table cannot advertise a kind that is gone."""
    from autoeif.spec import SUPPORTED_ESTIMANDS, SUPPORTED_MODELS

    known = set(SUPPORTED_ESTIMANDS) | set(SUPPORTED_MODELS)
    for line in _readme_table().splitlines()[2:]:
        kind_cell = _cells(line)[2].strip("`")
        for part in kind_cell.split("+"):
            assert part.strip() in known, (
                f"docs/capability.md advertises input kind {part.strip()!r}, which the spec "
                f"layer does not support"
            )


def test_readme_row_count_matches_the_measured_cases():
    rows = [ln for ln in _readme_table().splitlines()[2:] if ln.strip()]
    assert len(rows) == len(CASES), (
        f"docs/capability.md lists {len(rows)} capability rows but scripts/capability_table.py "
        f"measures {len(CASES)}; regenerate the table"
    )


def test_readme_publishes_no_unscoped_count_badge():
    r"""The loudest number in the repository must not escape its scope.

    A badge reading "18/18 formally verified" is the merged aggregate the
    evaluation contract forbids: it answers "did the kernel accept" and is read
    as "is this the EIF of my estimand". The counts live only in
    docs/capability.md, inside their breakdown, and the README links there.
    This pins that no count badge (merged or split) creeps back into the
    front page, and that the README still points at the measured page.
    """
    text = ROOT_README.read_text(encoding="utf-8")
    for fragment in ("formally%20verified", "kernel%20accepted",
                     "certified%20vs%20compiled"):
        assert fragment not in text, (
            f"README.md carries a capability-count badge ({fragment!r}); the "
            f"scoped counts belong in docs/capability.md, not in a badge")
    assert "docs/capability.md" in text, (
        "README.md must link the measured capability page docs/capability.md")


def test_no_row_claims_a_verdict_word_reserved_for_lean():
    """`FORMALLY_VERIFIED` is a Lean outcome; the numeric columns must not use it."""
    for line in _readme_table().splitlines()[2:]:
        numeric_cells = _cells(line)[4:6]
        for cell in numeric_cells:
            assert "VERIFIED" not in cell.upper(), (
                f"a numerical column says {cell!r}; numerical passes are "
                f"NUMERICALLY_VERIFIED_ONLY and must never read as proof"
            )


@lean_available
@pytest.mark.slow
def test_readme_table_and_counts_equal_the_measured_run():
    """The real check. Runs every advertised case, Lean included.

    The per-row table and the scoped counts are checked against ONE
    measurement, because they are two views of it. Measuring twice would let
    them agree with different runs, which is how a published total drifts away
    from the rows it is supposedly a total of.
    """
    rows = [measure(c, skip_formal=False) for c in CASES]

    measured = to_markdown(rows)
    assert _readme_table() == measured.strip(), (
        "docs/capability.md's capability table disagrees with what the pipeline does.\n"
        "Regenerate it:\n"
        "    PYTHONPATH=src python scripts/capability_table.py --write-docs\n\n"
        f"measured:\n{measured}\n\npublished:\n{_readme_table()}"
    )

    counts = scoped_counts(instances(rows))
    assert contract_violations(counts) == []
    measured_counts = counts_to_markdown(counts)
    assert _readme_counts() == measured_counts.strip(), (
        "docs/capability.md's scoped evaluation counts disagree with what the pipeline "
        "does. Regenerate them in the same call as the table:\n"
        "    PYTHONPATH=src python scripts/capability_table.py --write-docs"
    )


def test_measured_table_is_deterministic():
    """Two measurements of the same case must agree, Lean aside."""
    a = to_markdown([measure(c, skip_formal=True) for c in CASES[:3]])
    b = to_markdown([measure(c, skip_formal=True) for c in CASES[:3]])
    assert a == b


# --- the two formal columns, pinned without a Lean toolchain -------------
#
# These run against synthetic rows on purpose. The real table costs one Lean
# compilation per case, which is exactly why the *rendering* rule must be
# testable on its own: the distinction between "the kernel accepted a theorem"
# and "that theorem is about the estimand you declared" is the whole point of
# the split, and it must not be verifiable only on a machine with Lean.

#: Genuinely partial: the kernel accepted the file and the
#: axiom audit is clean, but NO typed witness bound the headline theorem to a
#: declared statement — so something was proved and nothing establishes what.
#:
#: A representer route that never defines Ψ in Lean is not partial: the core
#: certificate starts at the compiled derivative (`docs/trust-model.md`), Ψ → DΨ
#: being the compiler's symbolic step.
PARTIAL_SCOPE = ProofScope(
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    lean_typechecked=False,
)

#: Certified relative to the compiled derivative: every link Lean is responsible
#: for is closed, and the statement is bound.
FULL_SCOPE = ProofScope(
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    lean_typechecked=True,
    # ... and its derivative was SHOWN to be the compiled one.
    retained_derivative_binding="BOUND",
)


def _row(name, *, formal="OK", scope=None, **over):
    established = scope is not None and scope.certified_eif_relative_to_compiled_derivative
    row = {
        "name": name, "kind": "mean", "verdict": "FORMALLY_VERIFIED",
        "derivation": "OK", "numeric_discrete": "OK", "numeric_continuous": "OK",
        "formal": formal,
        "declared_eif": "OK" if established else "-",
        "declared_eif_gap": ("" if established or formal != "OK"
                             else _scope_gap(scope)),
        "scope": scope.to_dict() if scope is not None else None,
        "route": "r", "formal_reason": "", "candidate_sha": "",
    }
    row.update(over)
    return row


def _row_cells(table: str, index: int):
    return _cells(table.splitlines()[2 + index])


def test_a_partial_certificate_shows_kernel_yes_and_declared_eif_no():
    table = to_markdown([_row("E[Y]", scope=PARTIAL_SCOPE)])
    kernel, declared = _row_cells(table, 0)[6], _row_cells(table, 0)[7]

    assert kernel == "✅"
    assert declared != "✅"
    # …and it says WHICH link is still open, not just "—". The
    # open link for this fixture is the statement binding: the kernel accepted
    # the file, so "Ψ not defined in Lean" would be the wrong reason as well as
    # the wrong words — that step is the compiler's symbolic step.
    assert "statement not bound" in declared, declared


def test_a_fully_connected_certificate_shows_both_columns_yes():
    table = to_markdown([_row("Ψ = c", scope=FULL_SCOPE)])
    assert _row_cells(table, 0)[6] == "✅"
    assert _row_cells(table, 0)[7] == "✅"


def test_the_kernel_column_is_untouched_by_the_split():
    """Splitting the claim must not move a single value of the kernel column.

    The failure this guards against is a count that grows because a label
    changed: every row whose formal cell is ✅ must read "kernel accepted ✅",
    whatever the second column says.
    """
    rows = [_row("partial", scope=PARTIAL_SCOPE),
            _row("full", scope=FULL_SCOPE),
            _row("none", formal="-", scope=None,
                 formal_reason="no encoded representer for this estimand")]
    table = to_markdown(rows)

    assert _row_cells(table, 0)[6] == "✅"
    assert _row_cells(table, 1)[6] == "✅"
    assert _row_cells(table, 2)[6].startswith("❌")
    # Only one of the three earns the stronger column.
    declared = [_row_cells(table, i)[7] for i in range(3)]
    assert declared.count("✅") == 1


def test_a_row_with_no_recorded_scope_is_not_read_as_established():
    """A missing scope means "unknown", which must never render as proof."""
    table = to_markdown([_row("mystery", scope=None)])
    assert _row_cells(table, 0)[6] == "✅"          # the kernel did accept
    assert _row_cells(table, 0)[7] != "✅"
    assert "no proof scope recorded" in _row_cells(table, 0)[7]


def test_both_formal_columns_are_named_so_neither_reads_as_the_other():
    header = to_markdown([_row("E[Y]", scope=FULL_SCOPE)]).splitlines()[0]
    assert "kernel accepted" in header
    assert "certified vs compiled DΨ" in header


# --- the scoped evaluation contract --------------------------------------
#
# The published numbers are the part of this project most easily inflated,
# because inflating them requires no false statement — only a wider category.
# Call a representer route's theorem "an EIF proof"; call three ratio instances
# "the ratio family"; rename `proved_for_named_path_class` to something that
# reads like the real thing, and every count grows without a line of Lean being
# written. The tests below are the lock on exactly that move: a count may grow
# when a capability is added, never when a label is.
#
# They run without a toolchain on purpose. A guard that only fires on the
# machine with Lean installed is not a guard on the number that gets published.

#: A representer route on a nonparametric model: kernel yes, chain open at the
#: first link.
WEAK = Instance(
    label="E[Y]", family="linear", estimand_kind="mean",
    model_kind="nonparametric", tangent="full",
    route="representer_full_tangent", kernel_accepted=True,
    scope=PARTIAL_SCOPE.to_dict(),
)

#: A route that really does close the chain.
STRONG = Instance(
    label="Ψ = c", family="degenerate", estimand_kind="constant",
    model_kind="nonparametric", tangent="full",
    route="constant_functional_full_tangent", kernel_accepted=True,
    scope=FULL_SCOPE.to_dict(),
)


def test_the_two_formal_questions_are_never_added_together():
    """No aggregate, at any level, may merge the kernel and the chain.

    Checked structurally rather than by reading the prose: every bucket cell
    may carry only the instance count and the two disjoint membership lists, so
    there is nowhere for a combined `n_verified` to live.
    """
    counts = scoped_counts([WEAK, STRONG])

    assert set(counts["certified_eif_relative_to_compiled_derivative"]) <= set(counts["kernel_accepted"])
    assert counts["kernel_accepted"] == ["E[Y]", "Ψ = c"]
    assert counts["certified_eif_relative_to_compiled_derivative"] == ["Ψ = c"]
    for bucket in counts["buckets"].values():
        for cell in bucket.values():
            assert set(cell) == {"n_instances", "kernel_accepted",
                                 "certified_eif_relative_to_compiled_derivative"}


def test_every_published_integer_is_the_length_of_a_membership_list():
    """A count must be auditable back to the instances that produced it.

    If a number were stored as an integer somebody could raise it. Here the
    integer is derived from the labels, so raising it means naming who joined.
    """
    counts = scoped_counts([WEAK, STRONG])
    rendered = counts_to_markdown(counts)

    for bucket in counts["buckets"].values():
        for cell in bucket.values():
            assert cell["n_instances"] >= len(cell["kernel_accepted"])
            assert (set(cell["certified_eif_relative_to_compiled_derivative"])
                    <= set(cell["kernel_accepted"]))
    # The rendered totals repeat both questions; neither is reduced away.
    assert "| **total** | **2** | **2** | **1** |" in rendered


def test_renaming_a_family_a_case_or_a_route_moves_no_instance():
    """The relabelling attack, run end to end.

    Same measurement, every human-readable label rewritten to look like the
    fully connected one. Bucket membership is decided by the five recorded
    scope dimensions, so nothing moves — and the pinned capability set catches
    the instance if it is forced in anyway.
    """
    disguised = Instance(
        label="Ψ = c",                                   # the strong case's name
        family="degenerate",                             # the strong family
        estimand_kind="mean", model_kind="nonparametric", tangent="full",
        route="constant_functional_full_tangent",        # the strong route
        kernel_accepted=True,
        scope=PARTIAL_SCOPE.to_dict(),                   # …but the weak scope
    )
    counts = scoped_counts([disguised])

    assert counts["certified_eif_relative_to_compiled_derivative"] == []
    assert counts["buckets"]["family"]["degenerate"][
        "certified_eif_relative_to_compiled_derivative"] == []
    assert contract_violations(counts) == []


def test_widening_the_decision_rule_is_refused_by_the_capability_pin(monkeypatch):
    """Simulate someone relaxing `certified_eif_relative_to_compiled_derivative` itself.

    This is the scenario the pin exists for: the scope module starts accepting
    `proved_for_named_path_class` — a real weakening dressed as a fix — and the
    strong count silently triples. `CHAIN_CLOSING_CAPABILITIES` records which
    five-tuples a *theorem* exists for, so the newly admitted instances are
    flagged by capability rather than by the flag that was just widened, and
    both publishing scripts refuse to write.
    """
    monkeypatch.setattr(
        ProofScope, "certified_eif_relative_to_compiled_derivative",
        property(lambda self: self.candidate_representation == "PROVED"),
        raising=True,
    )
    counts = scoped_counts([WEAK, STRONG])
    assert counts["certified_eif_relative_to_compiled_derivative"] == ["E[Y]", "Ψ = c"]  # inflated

    problems = contract_violations(counts)
    assert problems, "a widened rule inflated the count and nothing objected"
    assert any("not a pinned chain-closing capability" in p for p in problems)
    assert any("E[Y]" in p for p in problems)
    # …and the instance that genuinely earns it is not collateral damage.
    assert not any(p.startswith("'Ψ = c'") for p in problems)


def test_a_new_route_may_not_be_counted_before_it_is_pinned():
    """A route is where the Lean lives; a new one owes its own witness.

    Reaching an already-known five-tuple is not enough, because the tuple is a
    claim the route makes about itself. Until the route is listed — which is
    when someone looked at its generated proof — its instances stay out of the
    published count.
    """
    newcomer = Instance(
        label="new", family="linear", estimand_kind="mean",
        model_kind="nonparametric", tangent="full",
        route="shiny_new_route", kernel_accepted=True,
        scope=FULL_SCOPE.to_dict(),
    )
    problems = contract_violations(scoped_counts([newcomer]))
    assert any("CHAIN_CLOSING_ROUTES" in p for p in problems)


def _template_instance(route="cox_score_operator", label="tpl"):
    from dataclasses import replace

    scope = replace(FULL_SCOPE, retained_derivative_binding="ESTIMAND_TEMPLATE_BY_DESIGN")
    return Instance(
        label=label, family="cox", estimand_kind="efficient_score",
        model_kind="semiparametric", tangent="derived",
        route=route, kernel_accepted=True, scope=scope.to_dict(),
    )


def test_a_template_defined_instance_is_counted_separately_never_as_compiled():
    counts = scoped_counts([_template_instance()])
    assert counts["certified_eif_relative_to_compiled_derivative"] == []
    assert counts["certified_eif_relative_to_estimand_template"] == ["tpl"]
    assert contract_violations(counts) == []


def test_a_template_count_on_an_unpinned_route_is_refused():
    counts = scoped_counts([_template_instance(route="shiny_new_route")])
    problems = contract_violations(counts)
    assert any("TEMPLATE_DEFINED_ROUTES" in p for p in problems)


@pytest.mark.parametrize("binding", ["NOT_RECORDED", "REFUSED"])
def test_unbound_scopes_enter_neither_count(binding):
    from dataclasses import replace

    inst = Instance(
        label="x", family="linear", estimand_kind="mean",
        model_kind="nonparametric", tangent="full", route="representer_full_tangent",
        kernel_accepted=True,
        scope=replace(FULL_SCOPE, retained_derivative_binding=binding).to_dict(),
    )
    counts = scoped_counts([inst])
    assert counts["certified_eif_relative_to_compiled_derivative"] == []
    assert counts["certified_eif_relative_to_estimand_template"] == []


def test_the_template_routes_are_exactly_the_registered_template_contracts():
    from autoeif.formal.retained_template_bridge import (
        TEMPLATE_DERIVATIVE_CONTRACTS,
        template_contract_key,
    )
    from autoeif.formal.routes import ALL_ROUTES

    registered = {r.name for r in ALL_ROUTES
                  if template_contract_key(r) in TEMPLATE_DERIVATIVE_CONTRACTS}
    assert registered == set(TEMPLATE_DEFINED_ROUTES)
    assert set(TEMPLATE_DEFINED_ROUTES) <= set(CHAIN_CLOSING_ROUTES)


def test_an_instance_with_no_recorded_model_is_not_a_scoped_count():
    """A count with the scope missing is not a scoped count.

    A shard measured before the contract existed has no family or model. It may
    appear in the manifest — unsupported and stale cases are kept — but it may
    not be counted as having proved anything, because nobody can say on what.
    """
    unlocated = Instance(
        label="mystery", family="unknown", estimand_kind="unknown",
        model_kind="unknown", tangent="unknown",
        route="constant_functional_full_tangent", kernel_accepted=True,
        scope=FULL_SCOPE.to_dict(),
    )
    problems = contract_violations(scoped_counts([unlocated]))
    assert any("its model was not recorded" in p for p in problems)


def test_a_malformed_scope_is_not_counted_either_way():
    """An unknown value is not evidence; it must not read as established."""
    broken = Instance(
        label="broken", family="linear", estimand_kind="mean",
        model_kind="nonparametric", tangent="full",
        route="representer_full_tangent", kernel_accepted=True,
        scope=dict(FULL_SCOPE.to_dict(), tangent_connection="totally_proved"),
    )
    counts = scoped_counts([broken])
    assert counts["certified_eif_relative_to_compiled_derivative"] == []
    assert counts["kernel_accepted"] == ["broken"]


def test_the_pins_describe_the_routes_that_actually_close_the_chain():
    """The pinned routes are exactly the ones whose declared scope closes it.

    Read from the route classes rather than restated, so the pin cannot drift
    into fiction: if a route stops closing the chain, or a new one starts, this
    fails and the pin must be revisited deliberately.
    """
    from _scope_sources import scope_literals, scope_sources

    # The mark of a chain-closing route, read out of its own source: no other
    # value of `functional_derivative` lets `certified_eif_relative_to_compiled_derivative` hold, so
    # a route that stops emitting this string has stopped closing the chain and
    # a route that starts emitting it has started.
    #
    # Comment lines are stripped first. Routes mention scope values in prose
    # — "recorded as proved_for_declared_model" — and a pin that counted a
    # comment would be reading the commentary as the claim.
    # A route that hands its scope to a helper is still the route that claims
    # it, so the pin has to follow delegation — `projected_spanned_tangent`
    # builds its certificate in `span_codegen`. Without this the route reads as
    # declaring nothing and silently drops out of the pinned set.
    from autoeif.formal import functional_codegen as _fc
    from autoeif.formal import span_codegen as _sc
    from autoeif.formal.routes import (
        ALL_ROUTES,
        ProjectedSpannedTangent,
        RepresenterFullTangent,
    )

    _DELEGATES_TO = {
        ProjectedSpannedTangent: (_sc, _fc),
        RepresenterFullTangent: (_fc,),
    }

    def _code(cls) -> str:
        return scope_sources(cls, _DELEGATES_TO.get(cls, ()))

    # A route may close the chain when it declares the dimensions
    # Lean is responsible for. `functional_derivative` is not one of them (Ψ → DΨ
    # is the compiler's symbolic step), so grepping for it would pin the empty set
    # and this test would pass by testing nothing.
    #
    # `_code` follows delegation (`projected_spanned_tangent` declares its scope
    # in `span_codegen`), because a route that hands its scope to a helper is
    # still the route that claims it.
    closing = {
        route.name for route in ALL_ROUTES
        if "PROVED" in scope_literals(_code(type(route)), "candidate_representation")
        and "PROVED" in scope_literals(_code(type(route)), "candidate_membership")
        and scope_literals(_code(type(route)), "tangent_connection")
        & {"PROVED", "STRUCTURAL", "DECLARED"}
    }
    assert closing == set(CHAIN_CLOSING_ROUTES), (
        "the set of routes that close the chain to the declared estimand "
        "changed.\nThat is a change to what AutoEIF claims. Update "
        "CHAIN_CLOSING_ROUTES in scripts/results_snapshot.py only after "
        "checking the route's generated Lean.\n"
        f"routes now closing: {sorted(closing)}\n"
        f"pinned:             {sorted(CHAIN_CLOSING_ROUTES)}"
    )


def test_no_chain_closing_scope_is_declared_outside_the_routes_module():
    """Catch a chain-closing scope that arrives somewhere the route test cannot see.

    `RepresenterFullTangent` does not declare its strongest scope inline — it
    adopts whatever `formal/functional_codegen.functional_block_for` returns.
    So a class-source check alone has a blind spot: a helper module could start
    handing out `proved_for_declared_model` and every consuming route would
    close the chain without its own class ever mentioning it. Scanning the
    package for the declaration site closes that hole.
    """
    from pathlib import Path as _Path

    formal_dir = _Path(__file__).resolve().parents[1] / "src" / "autoeif" / "formal"
    declaring = set()
    for path in sorted(formal_dir.rglob("*.py")):
        code = "\n".join(
            ln for ln in path.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("#")
        )
        if 'functional_derivative="proved_for_declared_model"' in code:
            declaring.add(path.name)

    assert declaring <= {"routes.py"}, (
        f"a chain-closing proof scope is now declared in {sorted(declaring)}. "
        f"Routes adopting it would enter the published strong count without "
        f"their own class ever naming it — review CHAIN_CLOSING_ROUTES in "
        f"scripts/results_snapshot.py against the generated Lean before this "
        f"is allowed to count."
    )


def test_the_pinned_capabilities_are_exactly_the_chain_closing_scopes():
    """Every pinned tuple really does close the chain, and none is missing.

    Enumerated against `ProofScope` itself: a tuple that stopped closing the
    chain would keep admitting instances to the strong bucket, and a tuple that
    started closing it would be silently uncountable.
    """
    import itertools

    from autoeif.formal.scope import (
        AXIOM_AUDIT,
        CANDIDATE_MEMBERSHIP,
        CANDIDATE_REPRESENTATION,
        RETAINED_DERIVATIVE_BINDING,
        SYMBOLIC_DERIVATIVE,
        TANGENT_CONNECTION,
    )

    # In `_SCOPE_FIELDS` order. `functional_derivative_lean` is
    # deliberately NOT a factor: the optional Lean proof of Ψ → DΨ plays no part
    # in the decision, and enumerating over it would assert that it does.
    closing = {
        (sd, rep, tc, mem, audit, typed, binding)
        for sd, rep, tc, mem, audit, typed, binding in itertools.product(
            SYMBOLIC_DERIVATIVE, CANDIDATE_REPRESENTATION, TANGENT_CONNECTION,
            CANDIDATE_MEMBERSHIP, AXIOM_AUDIT, (True, False),
            RETAINED_DERIVATIVE_BINDING)
        if ProofScope(
            symbolic_derivative=sd, candidate_representation=rep,
            tangent_connection=tc, candidate_membership=mem,
            axiom_audit=audit, lean_typechecked=typed,
            retained_derivative_binding=binding,
        ).certified_eif_relative_to_compiled_derivative
    }
    assert closing == set(CHAIN_CLOSING_CAPABILITIES), (
        "the set of proof scopes that close the chain changed.\n"
        "That is a change to what AutoEIF claims, not a refactor: update\n"
        "CHAIN_CLOSING_CAPABILITIES in scripts/results_snapshot.py only\n"
        "together with the theorem that earns the new tuple.\n"
        f"now closing: {sorted(closing)}\n"
        f"pinned:      {sorted(CHAIN_CLOSING_CAPABILITIES)}"
    )


def test_measured_counts_obey_the_contract_without_lean():
    """The real cases, measured with Lean skipped, still satisfy the contract.

    Nothing is verified here — that is the point. With no kernel acceptance,
    both published numbers must be zero rather than inheriting a stale claim.
    """
    rows = [measure(c, skip_formal=True) for c in CASES]
    counts = scoped_counts(instances(rows))

    assert contract_violations(counts) == []
    assert counts["kernel_accepted"] == []
    assert counts["certified_eif_relative_to_compiled_derivative"] == []
    assert counts["n_instances"] == len(CASES)
    # …and every instance is locatable: a scoped count has no "unknown" bucket.
    assert "unknown" not in counts["buckets"]["family"]
    assert "unknown" not in counts["buckets"]["model_kind"]
