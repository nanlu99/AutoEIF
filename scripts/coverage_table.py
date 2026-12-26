#!/usr/bin/env python
"""Generate ``docs/coverage.md`` -- what the package covers, by mathematical family.

The measured evaluation set (``results/snapshot/results_snapshot.json``) says
*what was measured end to end*. This page says *what
mathematical families the package can express at all, and at what level* --
including families that are reachable only through the untyped DSL, and
families whose correct answer is a refusal.

THE RULE THIS SCRIPT EXISTS TO ENFORCE: no capability claim is typed by hand.
The only hand-written thing here is the ``FAMILIES`` table below, which is
*taxonomy* -- which estimand belongs to which mathematical family -- and a
reader can audit it against the names it cites. Every status is derived from an
artifact:

* the typed grammar's accepted kinds, read from ``autoeif.spec`` itself, decide
  whether a family has a typed input route at all;
* ``results/snapshot/results_snapshot.json`` (the measured evaluation set) decides
  derivation, both numerical layers, the formal layer and the printed size for
  everything it covers;
* ``tests/fixtures/baseline_inputs/corpus-run/*.json`` (the whole corpus
  measured on one committed tree) is the first source for every corpus case;
* ``tests/fixtures/baseline_inputs/corpus-reaudit/*.json`` (a re-audit of the
  harder literature cases) is the second, and supersedes the frozen
  baseline wherever it has an opinion;
* ``tests/fixtures/baseline_inputs/baseline_735cc50a978c.json`` (the frozen
  corpus baseline) is the fallback for corpus cases that were not re-audited,
  and is marked as older evidence when it is the only source;
* ``results/evidence/a16-projection-01/*.json`` (A16, the mean under a known
  propensity: the formal-lane run of the default pipeline, whose candidate is the
  projection onto the declared tangent space) is the first source for A16;
* ``tests/fixtures/baseline_inputs/formal-lane/*.json`` (the literature corpus
  run with the Lean layer on, on the tree recorded in each file) is the
  newest source for the cases it holds and the only corpus source for the formal
  axis: it records whether the public pipeline produced a Lean certificate, and
  whether the benchmark's DSL or MDP entry reached it directly or only through
  the semantic lift ``autoeif.lift`` to the typed kind;
* ``benchmarks/literature_eif/manifest.yaml`` supplies each case's declared
  entry surface and the behaviour the literature says is correct;
* a family in ``UNRECORDED`` has no recorded run: its specification is derived
  (no Lean) when the page is generated, and ``select_route`` is asked whether a
  registered proof route covers it;
* where no recorded run speaks to the formal axis, the shipped example
  specifications (``examples/specs/*.json``) of the family's typed kinds are
  derived (no Lean) and ``autoeif.formal.routes.select_route`` names the
  registered proof routes that cover them, so a route the code ships is never
  reported as absent.

Where the artifacts do not settle a family, the weaker wording wins. A route
reachable only through the untyped DSL is never described as fully supported.

    PYTHONPATH=src python scripts/coverage_table.py           # rewrite docs/coverage.md
    PYTHONPATH=src python scripts/coverage_table.py --check   # exit 1 if it differs
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
# The size (characters) above which a printed expression is not something a
# reader can compare with a published formula. Any value in 800-8000 gives the same table.
COMPACT_CHAR_LIMIT = 2000

SNAPSHOT = REPO / "results" / "snapshot" / "results_snapshot.json"
RELEASE_RUN = REPO / "tests/fixtures/baseline_inputs/corpus-run"
REAUDIT = REPO / "tests/fixtures/baseline_inputs/corpus-reaudit"
BASELINE = REPO / "tests/fixtures/baseline_inputs/baseline_735cc50a978c.json"
FORMAL_LANE = REPO / "tests/fixtures/baseline_inputs/formal-lane"
PROJECTION_RUN = REPO / "results/evidence/a16-projection-01"
MANIFEST = REPO / "benchmarks" / "literature_eif" / "manifest.yaml"
EXAMPLE_SPECS = REPO / "examples" / "specs"
OUT = REPO / "docs" / "coverage.md"

#: A family without a recorded run is measured on these specifications, one per
#: typed kind, when the page is generated (Lean layer off).
UNRECORDED = {
    "expected_conditional_variance": {
        "estimand": {"kind": "expected_conditional_variance", "of": "Y", "given": "X"},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"]},
    },
}


# ---------------------------------------------------------------- taxonomy
@dataclass(frozen=True)
class Family:
    """One mathematical family.

    ``typed_kinds`` are grammar kinds; a family with none of them has no typed
    input route and is marked DSL-only. ``snapshot_labels`` are rows of the
    measured evaluation set. ``corpus_ids`` are literature-benchmark cases.
    Nothing here is a capability claim: the names are looked up, and a name
    that does not resolve is an error rather than a silent omission.
    """

    name: str
    representatives: str
    typed_kinds: Tuple[str, ...] = ()
    snapshot_labels: Tuple[str, ...] = ()
    corpus_ids: Tuple[str, ...] = ()
    #: Set where the family's correct answer is a refusal rather than a formula,
    #: so that "no compact form" is not a shortfall. Still derived, not assumed:
    #: the manifest's expected_behavior is asserted to agree.
    expects_refusal: bool = False


#: TAXONOMY ONLY -- which estimand belongs to which mathematical family. Every
#: status attached to these rows is computed from artifacts below.
FAMILIES: Tuple[Family, ...] = (
    Family(
        name="Moments and polynomial moment functionals",
        representatives="mean, raw moments, variance, covariance, central moments",
        typed_kinds=("constant", "mean", "moment", "variance", "covariance",
                     "polynomial_moment"),
        snapshot_labels=("constant", "mean", "second_moment", "third_moment",
                         "variance", "covariance", "third_central_moment",
                         "scaled_mean"),
        corpus_ids=("A01_constant", "A02_mean", "A03_second_moment",
                    "A04_third_moment", "A05_variance", "A06_covariance"),
    ),
    Family(
        name="Smooth functions and ratios of moments",
        representatives="ratio of means, OLS projection slope, unconditional Wald/LATE ratio",
        typed_kinds=("ratio_of_means", "ratio_of_polynomials"),
        snapshot_labels=("ratio_of_means", "ols_projection_slope", "wald_late_ratio"),
        corpus_ids=("A07_ratio_of_means",),
    ),
    Family(
        name="Nested conditional means",
        representatives="iterated mean",
        typed_kinds=("iterated_mean",),
        snapshot_labels=("iterated_mean",),
        corpus_ids=("A13_iterated_mean",),
    ),
    Family(
        name="Conditional variances",
        representatives="expected conditional variance",
        typed_kinds=("expected_conditional_variance",),
    ),
    Family(
        name="Distributional functionals",
        representatives="CDF at a fixed point",
        typed_kinds=("cdf",),
        snapshot_labels=("cdf",),
        corpus_ids=("A08_cdf_at_point",),
    ),
    Family(
        name="Missing- and coarsened-data means",
        representatives="MAR / AIPW mean, two-phase sampling mean",
        typed_kinds=("mar_mean",),
        snapshot_labels=("mar_mean",),
        corpus_ids=("A10_mar_mean", "B02_frangakis_mar_mean",
                    "B03_frangakis_mar_mean_typed"),
    ),
    Family(
        name="Causal g-formula means",
        representatives="potential-outcome mean, average treatment effect",
        typed_kinds=("potential_outcome_mean", "ate"),
        snapshot_labels=("potential_outcome_mean", "potential_outcome_mean_control", "ate"),
        corpus_ids=("A11_potential_outcome_mean", "A12_ate"),
    ),
    Family(
        name="Scalar Z- and M-estimands",
        representatives="mean as a root, quantile, expectile, Huber location, "
                        "regression through the origin, nonlinear method of moments",
        typed_kinds=("estimating_equation",),
    ),
    Family(
        name="Restricted models: declared score span",
        representatives="mean in a score-span model",
        typed_kinds=(),  # a model kind, not an estimand kind; handled below
        snapshot_labels=("restricted_mean",),
        corpus_ids=("A15_score_span_mean",),
    ),
    Family(
        name="Restricted models: declared factorisation",
        representatives="known propensity block in a factorised model",
        typed_kinds=(),
        corpus_ids=("A16_factorized_known_propensity",),
    ),
    Family(
        name="Fixed external reference distributions",
        representatives="reference-population-adjusted mean",
        typed_kinds=("fixed_reference_selected_mean",),
        corpus_ids=("B01_reference_population_mean",
                    "B07_reference_population_mean_discrete"),
    ),
    Family(
        name="Nonregular targets",
        representatives="point dose-response under continuous exposure, "
                        "continuous-threshold policy, optimal-rule value at a tie",
        corpus_ids=("E05_lmtp_threshold_negative", "E07_dose_response_point_negative",
                    "B05_optimal_rule_value_exceptional",
                    "B06_max_of_two_means_exceptional"),
        expects_refusal=True,
    ),
    Family(
        name="$P$-dependent implicit estimating equations",
        representatives="Cox partial-likelihood root: hazard ratio $w=e^{\\beta}$ (typed score-root kind; the coefficient $\\beta$ is its log scale and the score-operator kind)",
        typed_kinds=("cox_score_root", "cox_ph_score_operator"),
        corpus_ids=("C01_cox_beta_ift", "C02_cox_beta_score_operator"),
    ),
    Family(
        name="Sequential interventions",
        representatives="one- and two-stage modified treatment policies",
        typed_kinds=("modified_treatment_policy_mean",
                     "modified_treatment_policy_longitudinal"),
        corpus_ids=("E01_lmtp_single_time", "E02_lmtp_longitudinal"),
    ),
    Family(
        name="Incremental propensity-score interventions",
        representatives="single time point, longitudinal two stages",
        typed_kinds=("incremental_propensity_mean",
                     "incremental_propensity_longitudinal"),
        corpus_ids=("D01_ipsi_single", "D02_ipsi_longitudinal", "D03_ipsi_delta_one"),
    ),
    Family(
        name="Mediation and transported interventional effects",
        representatives="stochastic interventional mediation, transported component",
        typed_kinds=("stochastic_mediation_tilt", "transported_mediation"),
        corpus_ids=("E03_stochastic_mediation", "E04_transported_mediation"),
    ),
    Family(
        name="Off-policy value in a Markov decision process",
        representatives="contextual bandit, finite-horizon and discounted OPE",
        typed_kinds=("trajectory_policy_value", "discounted_policy_value"),
        corpus_ids=("F01_bandit_h1", "F02_finite_h2_mdp", "F04_infinite_discounted",
                    "F05_finite_h2_nmdp"),
    ),
)


# ------------------------------------------------------------- the artifacts
@dataclass
class Evidence:
    """What the artifacts say about one family, before it is worded.

    The two numerical layers are kept apart. The discrete layer is exact and
    applies everywhere; the continuous layer declines on laws it cannot
    represent (a coarsened or causal estimand makes the law mixed
    discrete--continuous) and records that as UNSUPPORTED. A decline is not a
    failure, and collapsing the two would report one as the other.

    The formal axis comes from the measured snapshot where a family has
    snapshot rows, and otherwise from the formal-lane run of the literature
    corpus. The ordinary corpus run does not run the Lean layer at all, so its
    NOT_ATTEMPTED is the absence of an attempt rather than evidence about the
    family; a family none of whose cases was run in the formal lane keeps it.
    """

    typed_input: bool = False
    typed_reason: str = ""
    derivation: str = "NOT_ATTEMPTED"
    num_pass: bool = False
    num_fail: bool = False
    num_attempted: bool = False
    continuous_declined: bool = False
    numerical_worst: Optional[float] = None
    formal: str = "NOT_ATTEMPTED"
    #: Corpus cases whose Lean certificate was reached from a DSL or MDP entry
    #: only through ``autoeif.lift`` (the typed kind carries the certificate).
    formal_lifted: Tuple[str, ...] = ()
    #: Corpus cases whose formal-lane run produced no Lean certificate, with
    #: the status the lane recorded.
    formal_template_only: Tuple[str, ...] = ()
    formal_missing: Tuple[Tuple[str, str], ...] = ()
    #: Proof routes ``select_route`` picks for the shipped example specifications
    #: of the family's typed kinds; consulted only where no recorded run speaks
    #: to the formal axis.
    routes: Tuple[str, ...] = ()
    #: Set where the pipeline derives a candidate and no registered route takes it.
    without_route: bool = False
    representation: str = "NOT_APPLICABLE"
    max_chars: int = 0
    surfaces: Tuple[str, ...] = ()
    sources: Tuple[str, ...] = ()
    notes: List[str] = field(default_factory=list)

    @property
    def numerical(self) -> str:
        """The aggregated numerical axis, resolved downward on disagreement."""
        if self.num_pass and self.num_fail:
            return "MIXED"
        if self.num_fail:
            return "FAIL"
        if self.num_pass:
            return "PASS"
        return "NOT_ATTEMPTED"


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def formal_row_path(bid: str) -> Path:
    """The file holding the newest formal-lane row of ``bid`` (A16's projected run
    supersedes the frozen formal-lane fixture; it has no row in the latter)."""
    newer = PROJECTION_RUN / f"{bid}.json"
    return newer if newer.exists() else FORMAL_LANE / f"{bid}.json"


def _formal_record(bid: str):
    """The formal-lane row of ``bid``, or ``None`` when it was not run there."""
    d = _load_json(formal_row_path(bid))
    return None if d is None else (d[0] if isinstance(d, list) else d)


def _formal_axis(rec) -> Tuple[str, bool, bool]:
    """``(axis status, reached through the lift, template-only)`` of one row.

    A certificate counts only when the kernel accepted a theorem bound to the
    candidate and to a derivative: the row's own ``bound_certificate`` (bound to
    the compiled derivative) or ``template_certificate`` (bound to the
    estimand's declared template). Anything else keeps its own status. A
    template-only certificate is flagged: it is not stated against the
    derivative AutoEIF compiled, and the table says so.
    """
    status = rec.get("formal_status", "NOT_ATTEMPTED")
    evidence = rec.get("formal") or {}
    lifted = bool(evidence.get("lifted_from_dsl"))
    if status == "FORMALLY_VERIFIED":
        compiled = bool(evidence.get("bound_certificate"))
        template = bool(evidence.get("template_certificate"))
        return ("VERIFIED" if compiled or template else "NOT_ATTEMPTED"), lifted, (
            template and not compiled)
    if status == "FORMAL_VERIFICATION_UNSUPPORTED":
        return "UNSUPPORTED", lifted, False
    if status == "NOT_ATTEMPTED":
        return "NOT_ATTEMPTED", lifted, False
    return "PROOF_FAILED", lifted, False


def _shard(bid: str):
    """The newest measurement of ``bid``: projected run, formal lane, release run,
    else re-audit."""
    for root in (PROJECTION_RUN, FORMAL_LANE, RELEASE_RUN, REAUDIT):
        d = _load_json(root / f"{bid}.json")
        if d is not None:
            return d[0] if isinstance(d, list) else d
    return None


def _shard_source(bid: str) -> str:
    if (PROJECTION_RUN / f"{bid}.json").exists():
        return "formal-lane"
    if (FORMAL_LANE / f"{bid}.json").exists():
        return "formal-lane"
    if (RELEASE_RUN / f"{bid}.json").exists():
        return "release-run"
    return "re-audit"


@lru_cache(maxsize=None)
def registered_routes(kinds: Tuple[str, ...]) -> Tuple[str, ...]:
    """The proof routes that cover the shipped example specifications of ``kinds``.

    Each example specification under ``examples/specs`` whose estimand kind is in
    ``kinds`` is derived by the pipeline with the Lean layer off (a candidate is
    released only when the numerical layers it requires ran), and
    ``select_route`` is asked which registered route takes the derived
    candidate, exactly as the pipeline asks it. No certificate is claimed: the
    page words the result as a route on record, not as a Lean certificate.
    """
    from autoeif.formal.routes import select_route
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    found = set()
    for path in sorted(EXAMPLE_SPECS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (raw.get("estimand") or {}).get("kind") not in kinds:
            continue
        spec = ProblemSpec.from_dict(raw)
        result = run(spec, skip_formal=True,
                     artifact_dir=REPO / "build" / "coverage-artifacts")
        node = result.candidate_node
        route = select_route(spec, node) if node is not None else None
        if route is not None:
            found.add(route.name)
    return tuple(sorted(found))


def _measure_unrecorded(fam: Family, ev: Evidence) -> None:
    """Derive the family's ``UNRECORDED`` specifications and ask for a proof route."""
    from autoeif.formal.routes import select_route
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    for kind in fam.typed_kinds:
        spec = ProblemSpec.from_dict(UNRECORDED[kind])
        result = run(spec, skip_formal=True, artifact_dir=REPO / "build" / "coverage-artifacts")
        node = result.candidate_node
        if node is None:
            ev.derivation = "FAILED"
            continue
        ev.derivation, ev.num_attempted = "SUCCESS", True
        passed = result.verdict == "NUMERICALLY_VERIFIED_ONLY"
        ev.num_pass, ev.num_fail = ev.num_pass or passed, ev.num_fail or not passed
        ev.max_chars = max(ev.max_chars, len(str(result.candidate_sympy)))
        ev.without_route = ev.without_route or select_route(spec, node) is None


def _worse(a: str, b: str, order: Sequence[str]) -> str:
    """The weaker of two statuses, under an explicit ordering."""
    ia = order.index(a) if a in order else 0
    ib = order.index(b) if b in order else 0
    return order[min(ia, ib)]


FORMAL_ORDER = ("PROOF_FAILED", "NOT_ATTEMPTED", "UNSUPPORTED", "VERIFIED")


def collect(fam: Family, grammar, snapshot, baseline, manifest) -> Evidence:
    ev = Evidence()
    sources: List[str] = []

    # --- typed input: the grammar is authoritative for "can a user say this?"
    est_kinds, model_kinds = grammar
    if fam.typed_kinds:
        missing = [k for k in fam.typed_kinds if k not in est_kinds]
        ev.typed_input = not missing
        ev.typed_reason = ("all kinds accepted" if not missing
                           else f"not accepted: {missing}")
        sources.append("grammar")
    elif fam.name.startswith("Restricted models"):
        # these are model kinds, not estimand kinds
        want = "score_span" if "score span" in fam.name else "factorized"
        ev.typed_input = want in model_kinds
        ev.typed_reason = f"model kind {want!r} accepted" if ev.typed_input else \
            f"model kind {want!r} not accepted"
        sources.append("grammar")
    else:
        ev.typed_input = False
        ev.typed_reason = "no typed estimand kind for this family"

    # --- the measured evaluation set: the only artifact that runs the Lean layer
    snap_by_label = {c["label"]: c for c in snapshot["cases"]}
    seen_formal = False
    for label in fam.snapshot_labels:
        c = snap_by_label[label]  # KeyError here is the point: names must resolve
        sources.append("snapshot")
        ev.derivation = "SUCCESS"
        for key in ("numeric_discrete", "numeric_continuous"):
            status = c[key]["status"]
            if status == "PASS":
                ev.num_pass, ev.num_attempted = True, True
            elif status == "FAIL":
                ev.num_fail, ev.num_attempted = True, True
            elif status == "UNSUPPORTED" and key == "numeric_continuous":
                ev.continuous_declined = True
        fml = c["formal"]["status"]
        ev.formal = fml if not seen_formal else _worse(ev.formal, fml, FORMAL_ORDER)
        seen_formal = True
        ev.max_chars = max(ev.max_chars, len(c["candidate"]))
        ev.surfaces = tuple(sorted(set(ev.surfaces) | {"typed_spec"}))

    # --- the literature corpus: re-audit first, frozen baseline as fallback
    stale = False
    lane: List[Tuple[str, str, bool, bool]] = []  # case, status, via lift, template
    for bid in fam.corpus_ids:
        row = manifest[bid]  # KeyError: the id must exist
        shard = _shard(bid)
        if shard is not None:
            rec = shard
            sources.append(_shard_source(bid))
        else:
            rec = baseline["results"].get(bid)
            if rec is None:
                raise KeyError(f"{bid}: in no artifact")
            stale = True
            sources.append("baseline")
        surface = rec.get("entry_surface") or row["entry_surface"]
        if surface and surface != "none":
            ev.surfaces = tuple(sorted(set(ev.surfaces) | {surface}))

        raw = (rec.get("raw_output") or "").strip()
        err = (rec.get("error") or "").strip()
        if raw and not err:
            ev.derivation = "SUCCESS"
        elif not raw and ev.derivation == "NOT_ATTEMPTED":
            ev.derivation = "REFUSED" if not err else "FAILED"

        num = (rec.get("numerical_status") or "NOT_ATTEMPTED").upper()
        if num == "PASS":
            ev.num_pass, ev.num_attempted = True, True
        elif num == "FAIL":
            ev.num_fail, ev.num_attempted = True, True
        worst = ((rec.get("numerical") or {}).get("max_abs_difference"))
        if isinstance(worst, (int, float)):
            ev.numerical_worst = max(ev.numerical_worst or 0.0, float(worst))

        # The ordinary corpus run does not run the Lean layer, so its formal
        # status is deliberately NOT consulted: absence of an attempt is not
        # evidence. Only a row of the formal lane speaks to the formal axis.
        frec = _formal_record(bid)
        if frec is not None:
            axis, via_lift, template = _formal_axis(frec)
            lane.append((bid, axis, via_lift, template))
        else:
            lane.append((bid, "NOT_ATTEMPTED", False, False))

        chars = (rec.get("expression_size") or {}).get("chars") or len(raw)
        ev.max_chars = max(ev.max_chars, int(chars or 0))

        if fam.expects_refusal:
            # the manifest must agree that a refusal is the correct answer
            assert row["expected_behavior"].startswith("REFUSE"), \
                f"{bid}: family expects a refusal, manifest says {row['expected_behavior']}"
        if rec.get("severity") in ("REFERENCE_MISMATCH", "HARNESS_ERROR"):
            ev.notes.append(f"{bid.split('_')[0]} records a reference mismatch")

    # --- the formal axis from the formal lane, where the snapshot has no row
    if not fam.snapshot_labels and not fam.expects_refusal and any(
            _formal_record(b) is not None for b in fam.corpus_ids):
        worst = "VERIFIED"
        for _bid, axis, _lift, _tmpl in lane:
            worst = _worse(worst, axis, FORMAL_ORDER)
        ev.formal = worst
        ev.formal_lifted = tuple(b for b, a, v, _t in lane if a == "VERIFIED" and v)
        ev.formal_template_only = tuple(b for b, a, _v, t in lane if a == "VERIFIED" and t)
        ev.formal_missing = tuple((b, a) for b, a, _v, _t in lane if a != "VERIFIED")
        sources.append("formal-lane")

    # --- no recorded run at all: measure the family's kinds now
    if fam.typed_kinds and set(fam.typed_kinds) <= set(UNRECORDED):
        _measure_unrecorded(fam, ev)
        sources.append("measured-now")

    # --- a registered proof route, where no recorded run speaks to the formal axis
    if (ev.formal == "NOT_ATTEMPTED" and not ev.formal_missing
            and not fam.expects_refusal and fam.typed_kinds):
        ev.routes = registered_routes(fam.typed_kinds)
        if ev.routes:
            sources.append("example-specs")

    # --- representation, from size, exactly as the re-audit table derives it
    if fam.expects_refusal or ev.derivation != "SUCCESS" or ev.max_chars == 0:
        ev.representation = "NOT_APPLICABLE"
    elif ev.max_chars > COMPACT_CHAR_LIMIT:
        ev.representation = "REFOLDING_INCOMPLETE"
    else:
        ev.representation = "COMPACT_FORM_RECOVERED"

    if stale and "re-audit" not in sources and "snapshot" not in sources:
        ev.notes.append("evidence is the frozen corpus baseline")
    ev.sources = tuple(sorted(set(sources)))
    return ev


# ----------------------------------------------------------------- wording
def phrase(fam: Family, ev: Evidence) -> str:
    """The support cell, composed from the axes -- never typed per family."""
    tail: List[str] = []
    if fam.expects_refusal:
        tail.append("no influence function is claimed")
        tail.append("typed input" if ev.typed_input else "DSL only, no typed input")
        return "Correctly refused: " + "; ".join(tail)

    num = ev.numerical
    if ev.formal == "VERIFIED" and num == "PASS" and ev.typed_input:
        head = "Supported with a Lean certificate"
    elif num == "PASS":
        head = "Numerically verified only"
    elif num == "MIXED":
        head = "Numerically verified in part"
    elif num == "FAIL":
        head = "Derives, and the numerical check refutes it"
    else:
        head = "Structurally supported"

    tail.append("typed input" if ev.typed_input else "DSL only, no typed input")
    n_cases = len(fam.corpus_ids)
    n_missing = len(ev.formal_missing)
    if ev.formal == "VERIFIED":
        if ev.formal_lifted:
            # The certificate is the typed kind's; the benchmark's DSL/MDP entry
            # reaches it only through the semantic lift, and the cell says so.
            tail.append("Lean certificate, reached from the DSL/MDP entry "
                        "through a semantic lift")
        else:
            tail.append("Lean certificate")
        if ev.formal_template_only:
            tail.append(f"{len(ev.formal_template_only)} of {n_cases} certificates "
                        f"relative to the estimand template, not the compiled "
                        f"derivative")
    elif ev.formal_missing and n_missing < n_cases:
        # A Lean route exists for the typed kind, but the benchmark's own entry
        # did not reach it for every case: say how many, never "supported".
        tail.append(f"Lean certificate for {n_cases - n_missing} of {n_cases} "
                    f"corpus cases; the DSL/MDP entry of the others does not "
                    f"reach it")
    elif ev.formal == "UNSUPPORTED":
        tail.append("formal unsupported")
    elif ev.routes:
        names = ", ".join(f"`{r}`" for r in ev.routes)
        plural = len(ev.routes) > 1
        tail.append(f"Lean proof route{'s' if plural else ''} {names} "
                    f"cover{'' if plural else 's'} the shipped example "
                    f"specifications; no formal run is on record")
    elif ev.without_route:
        tail.append("no Lean proof yet")
    else:
        tail.append("formal not attempted")
    if ev.continuous_declined:
        tail.append("continuous layer declines")
    if ev.representation == "REFOLDING_INCOMPLETE":
        tail.append("refolding incomplete")
    elif ev.representation == "COMPACT_FORM_RECOVERED":
        tail.append("compact form")
    if num == "NOT_ATTEMPTED":
        tail.append("not in the measured evaluation set")
    tail.extend(ev.notes)
    return head + ": " + "; ".join(tail)


def _cell(s: str) -> str:
    """One Markdown table cell: a literal ``|`` would end the cell."""
    return str(s).replace("|", "\\|")


#: The page text around the table. It defines the wording ``phrase`` composes
#: and names the artifacts; it makes no claim about any family.
_INTRO = """\
# Coverage by mathematical family

<!-- generated by scripts/coverage_table.py from the recorded artifacts; do not edit -->

This page states what the package covers, family by family: which mathematical
families it can express, through which input route, and what the recorded
artifacts show about each. It answers a different question from the measured
evaluation set, which records what was run end to end case by case
([reproduction](reproduction.md)). Every cell of the table is derived by
`scripts/coverage_table.py` from a recorded artifact; the only hand-written
input is the taxonomy (which estimand belongs to which family), and
`tests/test_coverage_table.py` re-checks every claim against the artifact it
came from and requires this page to be what the generator produces.

The leading words of a support cell mean:

- **Supported with a Lean certificate**: a typed input route, a passing numerical check and
  a Lean certificate are all on record.
- **Numerically verified only**: a passing numerical check is on record, but a
  Lean certificate or a typed input route is not.
- **Numerically verified in part**: both a passing and a failing numerical
  check are on record.
- **Derives, and the numerical check refutes it**: a numerical check on record
  fails and none passes.
- **Structurally supported**: the family has an input route, but no numerical
  check of it is on record (a record-based sense, narrower than the one in
  [structural classes](structural-classes.md)).
- A cell that names a **Lean proof route** says that the registered route
  covers the family's shipped example specifications while no formal run of
  the family is on record.
- **Correctly refused**: the correct answer is a refusal, the manifest says so,
  and no influence function is claimed.

The rest of a cell qualifies the head: whether the input route is typed or
DSL only; how a Lean certificate was reached (directly, or from the
benchmark's DSL or MDP entry through the semantic lift `autoeif.lift` to the
typed kind) and whether it is stated against the compiled derivative or only
against the estimand's template; whether the continuous numerical layer
declines the family's laws (a decline, not a failure); and whether the printed
form is compact (at most {limit} characters) or its refolding is incomplete.
Where the artifacts do not settle a family, the weaker wording is used, and a
route reachable only through the untyped DSL is never called supported with
a Lean certificate.

The artifacts are the typed grammar (`autoeif.spec`), the measured snapshot
(`results/snapshot/results_snapshot.json`), the literature-corpus runs in
`tests/fixtures/baseline_inputs/` (`corpus-run/`, `corpus-reaudit/`,
`formal-lane/` and the frozen corpus baseline), the formal-lane run of the
known-propensity restricted-model case in `results/evidence/a16-projection-01/`,
the corpus manifest `benchmarks/literature_eif/manifest.yaml`
([estimand corpus](estimand-corpus.md)) and, for the proof routes, the example
specifications in `examples/specs/`. The row of the expected conditional variance
has no recorded run: the generator derives it and checks it numerically.

"""


def render(rows: List[Tuple[Family, Evidence]]) -> str:
    lines = [
        _INTRO.replace("{limit}", str(COMPACT_CHAR_LIMIT)).rstrip("\n"),
        "",
        "| Family | Representative estimands | Support |",
        "|---|---|---|",
    ]
    for fam, ev in rows:
        lines.append(f"| {_cell(fam.name)} | {_cell(fam.representatives)} "
                     f"| {_cell(phrase(fam, ev))} |")
    return "\n".join(lines) + "\n"


def build() -> Tuple[str, List[Tuple[Family, Evidence]]]:
    import yaml

    from autoeif import spec

    grammar = (set(spec.SUPPORTED_ESTIMANDS), set(spec.SUPPORTED_MODELS))
    snapshot = _load_json(SNAPSHOT)
    baseline = _load_json(BASELINE)
    manifest = {r["benchmark_id"]: r
                for r in yaml.safe_load(MANIFEST.read_text())["benchmarks"]}
    rows = [(fam, collect(fam, grammar, snapshot, baseline, manifest)) for fam in FAMILIES]
    return render(rows), rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="compare with the committed docs/coverage.md instead of "
                             "rewriting it; exit 1 if it differs")
    args = parser.parse_args(argv)
    page, rows = build()
    if args.check:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == page
        print(f"{OUT.relative_to(REPO)} is {'current' if same else 'STALE'}")
        return 0 if same else 1
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} ({len(rows)} families)")
    for fam, ev in rows:
        print(f"  {fam.name[:44]:46s} {phrase(fam, ev)[:96]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
