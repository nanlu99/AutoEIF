"""Produce results/snapshot/results_snapshot.json — the measured numbers the documentation cites.

Every published number must be reproducible. This script runs the
real pipeline over the evaluation set, records what every layer returned, and
writes a machine-readable snapshot stamped with the commit it was measured at.

    PYTHONPATH=src python scripts/results_snapshot.py [--no-formal]

Each case needs four Lean compilations (one correct candidate, three mutants) at
roughly 40 s each, so measuring the whole set serially takes over half an hour.
`--only LABEL` measures one case and writes a shard; `--merge` combines the
shards, so the cases can be measured in parallel.

Two coverage counts are recorded, never one. `n_formally_verified` counts the
cases whose generated theorem the Lean kernel accepted;
`n_certified_eif_relative_to_compiled_derivative` counts the strictly smaller set whose certificate
also closes the chain from the declared Ψ to the candidate (see
`autoeif.formal.scope`). Reporting only the first would let a representer route
— which never defines Ψ in Lean — read as a full proof.

Both totals are also published *scoped*, under `snapshot["evaluation"]`: broken
down by input family, estimand kind, statistical model, tangent space, proof
route and proof-scope state, with the member labels listed beside every integer.
See "The scoped evaluation contract" below for why a bare total is not a result
and for the pins that stop a count from growing because a label changed.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from _provenance import identity_problems, merged_provenance, source_identity
from _provenance import stamp as stamp_provenance

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.scope import SCOPE_CONTRACT_VERSION, ProofScope, ScopeError
from autoeif.formal.scope import require as require_scope
from autoeif.ir import Add, Const, Mul
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "snapshot" / "results_snapshot.json"

NP = lambda *c: {"kind": "nonparametric", "observation": list(c)}  # noqa: E731

#: The evaluation set. Each entry is (label, family, spec).
CASES = [
    ("constant", "degenerate",
     {"estimand": {"kind": "constant", "value": 1}, "model": NP("Y")}),
    ("mean", "linear",
     {"estimand": {"kind": "mean", "of": "Y"}, "model": NP("Y")}),
    ("second_moment", "polynomial",
     {"estimand": {"kind": "moment", "of": "Y", "power": 2}, "model": NP("Y")}),
    ("third_moment", "polynomial",
     {"estimand": {"kind": "moment", "of": "Y", "power": 3}, "model": NP("Y")}),
    ("variance", "nonlinear",
     {"estimand": {"kind": "variance", "of": "Y"}, "model": NP("Y")}),
    ("covariance", "nonlinear, multivariate",
     {"estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
      "model": NP("Y", "Z")}),
    ("third_central_moment", "polynomial in moments",
     {"estimand": {"kind": "polynomial_moment",
                   "terms": [{"coeff": 1, "moments": [{"Y": 3}]},
                             {"coeff": -3, "moments": [{"Y": 2}, {"Y": 1}]},
                             {"coeff": 2, "moments": [{"Y": 1}, {"Y": 1},
                                                      {"Y": 1}]}]},
      "model": NP("Y")}),
    ("scaled_mean", "algebraic respecification",
     {"estimand": {"kind": "polynomial_moment",
                   "terms": [{"coeff": 2, "moments": [{"Y": 1}]}]},
      "model": NP("Y")}),
    ("iterated_mean", "iterated expectation",
     {"estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
      "model": NP("Y", "Z")}),
    ("cdf", "threshold / CDF",
     {"estimand": {"kind": "cdf", "of": "Y", "at": "1/2"}, "model": NP("Y")}),
    ("mar_mean", "coarsening / AIPW",
     {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                   "covariate": "Z"},
      "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}}),
    ("restricted_mean", "restricted model",
     {"estimand": {"kind": "mean", "of": "Y"},
      "model": {"kind": "score_span", "observation": ["Y", "Z"],
                "generator": {"of": "Y"}}}),
    ("ratio_of_means", "ratio",
     {"estimand": {"kind": "ratio_of_means", "numerator": "Y",
                   "denominator": "Z"},
      "model": NP("Y", "Z")}),
    # The causal family. `potential_outcome_mean` at level 1 goes through
    # StatLean's own MAR theorem; level 0 and the contrast go through the
    # nuisance-carrying representer route, which declares the propensity and
    # outcome regression as Lean binders and carries overlap as a hypothesis.
    ("potential_outcome_mean", "causal / g-formula arm",
     {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                   "treatment": "X", "covariate": "Z", "level": 1},
      "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}),
    ("potential_outcome_mean_control", "causal / g-formula arm",
     {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                   "treatment": "X", "covariate": "Z", "level": 0},
      "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}),
    ("ate", "causal contrast",
     {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                   "covariate": "Z", "levels": [1, 0]},
      "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}),
    # Named estimands from the literature reached as ratios of moment
    # polynomials; see docs/estimand-corpus.md §1.2.
    ("ols_projection_slope", "ratio of moment polynomials",
     {"estimand": {"kind": "ratio_of_polynomials",
                   "numerator": {"terms": [
                       {"coeff": 1, "moments": [{"X": 1, "Y": 1}]},
                       {"coeff": -1, "moments": [{"X": 1}, {"Y": 1}]}]},
                   "denominator": {"terms": [
                       {"coeff": 1, "moments": [{"X": 2}]},
                       {"coeff": -1, "moments": [{"X": 1}, {"X": 1}]}]}},
      "model": NP("Y", "X")}),
    ("wald_late_ratio", "ratio of moment polynomials (IV)",
     {"estimand": {"kind": "ratio_of_polynomials",
                   "numerator": {"terms": [
                       {"coeff": 1, "moments": [{"Y": 1, "W": 1}]},
                       {"coeff": -1, "moments": [{"Y": 1}, {"W": 1}]}]},
                   "denominator": {"terms": [
                       {"coeff": 1, "moments": [{"X": 1, "W": 1}]},
                       {"coeff": -1, "moments": [{"X": 1}, {"W": 1}]}]}},
      "model": NP("Y", "X", "W")}),
]

#: Mutations applied to every case. All must be refuted by both layers, and
#: none may be certified by Lean.
MUTATIONS = {
    "offset": lambda n: Add((n, Const(__import__("fractions").Fraction(1, 5)))),
    "scale": lambda n: Mul((Const(__import__("fractions").Fraction(4, 3)), n)),
    "sign": lambda n: Mul((Const(__import__("fractions").Fraction(-1)), n)),
}


# ---------------------------------------------------------------------------
# The scoped evaluation contract
# ---------------------------------------------------------------------------
#
# A bare "18/18 verified" is not a result; it is a number waiting to be
# misread. The same eighteen runs support very different sentences depending on
# what is being counted, and the differences are exactly where a partial result
# turns into a total claim:
#
#   * eighteen *instances* are not eighteen estimand *families*, and neither is
#     an upper bound on what the input grammar accepts;
#   * "the Lean kernel accepted a theorem" and "that theorem is about the
#     estimand you declared" are different questions with different answers;
#   * an instance measured on a locally nonparametric model says nothing about
#     the same estimand on a restricted one.
#
# So no count is published on its own. Every number below is a *bucket
# membership list* keyed by input family, estimand kind, model, tangent space,
# proof route, or proof-scope state, and the integer is derived from the list
# rather than typed in. A number can therefore always be audited back to the
# instances that produced it, and cannot be raised without naming who joined.
#
# THE ANTI-RELABELLING LOCK. `CHAIN_CLOSING_CAPABILITIES` pins the proof-scope
# tuples that are permitted to close the chain relative to the compiled
# derivative (docs/trust-model.md), and
# `CHAIN_CLOSING_ROUTES` pins the routes that currently reach one. Renaming a
# family, a case, or a route moves nothing between buckets, because membership
# in the strong bucket is decided by the recorded scope dimensions and nothing
# else. Growing the strong count requires adding a capability *and* recording
# it here in the same change — a reviewable act, not a silent one.

EVALUATION_CONTRACT_VERSION = 2

#: `ProofScope` field order, used to build an instance's capability tuple.
#: Spelled out rather than taken from `__dataclass_fields__` so that a renamed
#: dimension fails loudly here instead of yielding a tuple of `None`s that
#: matches no pinned capability and quietly empties the strong bucket.
_SCOPE_FIELDS = (
    # Contract 2 (`docs/trust-model.md`). `symbolic_derivative` leads the tuple
    # even though it is the constant `TRUSTED_COMPILER`, because the capability
    # a row was counted under should record the trust boundary it was counted
    # against, not just the links downstream of it.
    "symbolic_derivative",
    "candidate_representation", "tangent_connection", "candidate_membership",
    # The audit and the binding are not chain links but preconditions for them:
    # without a kernel-checked typed witness the kernel established that
    # *something* was proved and nothing established what, and without a clean
    # axiom list the proof may rest on anything at all. They are in the tuple so
    # that two rows differing only in whether their statement was bound, or
    # their axioms clean, land in different buckets — which is the point of
    # bucketing.
    "axiom_audit", "lean_typechecked",
    # Whether the certificate's derivative was SHOWN to be the compiled one.
    # Certification relative to the compiled derivative is strict on it.
    "retained_derivative_binding",
)

#: Proof-scope tuples that may close the chain, in `_SCOPE_FIELDS` order.
#:
#: Under contract 2 the chain closes *relative to the compiled derivative*
#: (`docs/trust-model.md`): the core certificate starts at the compiled
#: derivative, so `symbolic_derivative` is the constant `TRUSTED_COMPILER` and the optional
#: Lean proof of that step plays no part here — a row is not counted more
#: strongly for carrying it, and not counted less for lacking it.
#:
#: The three entries differ only in how T was obtained: *proved* from the model,
#: *structural* (a locally nonparametric model's tangent space is its
#: definition), or *declared* by the user, in which case every claim is
#: explicitly relative to that geometry and `headline` says so. A fourth tuple
#: is not admissible today. Adding one means a new theorem exists, and it
#: belongs here together with the Lean witness that
#: `tests/test_proof_scope.py::test_route_scope_matches_what_its_lean_contains`
#: checks.
#:
#: Kept as an explicit frozenset of tuples rather than a predicate: the point is
#: that widening the strong bucket is a reviewable diff, and a comprehension
#: over a rule would let a rule change widen it invisibly.
CHAIN_CLOSING_CAPABILITIES = frozenset({
    ("TRUSTED_COMPILER", "PROVED", tc, "PROVED", "PASS", True, "BOUND")
    for tc in ("PROVED", "STRUCTURAL", "DECLARED")
})

#: The routes that reach one of those tuples today. Pinned separately from the
#: capabilities so a *new* route entering the strong bucket is flagged even when
#: it declares an already-known tuple: the route is where the Lean lives, and a
#: new one owes its own witness before its instances may be counted.
#: Every route declares the dimensions Lean is responsible for
#: (`candidate_representation`, `candidate_membership` PROVED, and a
#: chain-closing `tangent_connection`), so each MAY close — and whether it DOES
#: is decided per instance by `lean_typechecked`, i.e. whether a typed witness
#: actually bound that certificate's headline theorem. The step Ψ → DΨ is
#: the compiler's output (`docs/trust-model.md`); the routes prove
#: everything downstream of it.
#:
#: `fixed_reference_selected_mean` is one of these routes; its companion theorem
#: is `docs/formal-verification.md, route fixed_reference_selected_mean`. What it
#: earns is narrow and is stated narrowly:
#:
#: * WHAT IT CERTIFIES. The kernel accepts a headline of type
#:   `Pathwise.IsEfficientInfluenceFunction P ⊤ (deriv …) (candidate …)`: the
#:   candidate is the EIF *relative to the representer of the COMPILED
#:   derivative*, on the FULL tangent space `T = L²₀(P)`, from seven hypotheses
#:   about the law and the model alone — probability law; locally nonparametric
#:   model; fixed dominated reference measure; selection positivity; bounded
#:   density ratio; square-integrable outcome; the selected conditional-mean
#:   identity. Centring, square-integrability, representation and tangent
#:   membership are CONCLUSIONS of the certificate, not premises of it, and no
#:   binder mentions an influence function.
#: * WHAT IT DOES NOT CERTIFY. Ψ → DΨ. The route declares
#:   `functional_derivative_lean="NONE"`; Ψ is never defined in Lean for this
#:   family, and that step is the compiler's (`docs/trust-model.md`).
#:   The tie from the stored compiled derivative to `hRepr` is Python-side and
#:   hash-checked (`autoeif.score_calculus.score_action`) — evidence, not proof.
#:   Domination of the fixed reference measure by the covariate law
#:   (`G_0 ≪ P_X`) is likewise a HYPOTHESIS inside the certificate, never
#:   something the certificate establishes.
#: * EXTERNAL WITNESSES. Three strings the audit elaborates outside the
#:   artifact: the candidate hash, the `referenceMeasure` string and the
#:   density-table hash. The last two are load-bearing rather than decorative.
#:   B01 (continuous covariate) and B07 (discrete) produce the SAME candidate,
#:   hence the same candidate hash, and their certificates are byte-identical
#:   apart from those two strings — the proposition the kernel checks is
#:   identical for the two runs, and only provenance tells them apart.
#:
#: As for every route listed here, MAY close is not DOES close: an instance is
#: counted only when `lean_typechecked` records that a typed witness bound that
#: certificate's own headline theorem.
CHAIN_CLOSING_ROUTES = frozenset({
    "constant_functional_full_tangent",
    "representer_full_tangent",
    "representer_spanned_tangent",
    "projected_spanned_tangent",
    "nuisance_representer_full_tangent",
    "mar_mean_library_adapter",
    "contrast_of_arms",
    "fixed_reference_selected_mean",
    # certified relative to the compiled -L/A; generated Lean checked by
    # the formal route test (bound certificates, kernel-rejected mutants).
    "scalar_estimating_equation_threshold",
    "scalar_estimating_equation_smooth",
    # the optimal-rule value under the DECLARED unique_argmax_almost_surely
    # (the B05/B06 regular control); generated Lean checked VERIFIED with
    # standard axioms and by its formal gate.
    "optimal_rule_value_strict",
    # the incremental propensity mean (D01/D03); generated Lean checked
    # VERIFIED with standard axioms for symbolic δ, δ = 1, δ = 3/2 and
    # through the harness lift.
    "incremental_propensity_mean",
    # the single-time modified-treatment-policy mean (E01) through the
    # existing proved lemmas and the full-tangent adapter; VERIFIED bound with
    # standard axioms (typed probe and through the harness lift).
    "modified_treatment_policy_mean",
    # the two-stage incremental propensity intervention (D02) through the
    # telescoping prelude; VERIFIED bound with standard axioms at δ = 7/4,
    # symbolic δ and δ = 1 by its formal gate.
    "incremental_propensity_longitudinal",
    # the two-stage modified treatment policy (E02, Díaz et al. 2023
    # Theorem 2 at τ = 2) through its telescoping prelude; VERIFIED bound with
    # standard axioms for E02's policy, identity policies and a non-injective
    # stage two, and through the lift, by its formal gate.
    "modified_treatment_policy_longitudinal",
    # the stochastic interventional mediation parameter under an
    # exponential tilt (E03, Díaz & Hejazi 2020 Theorem 2 + Lemma 2) through its
    # prelude; VERIFIED bound with standard axioms by its formal gate.
    "stochastic_mediation_tilt",
    # the transported interventional mediation parameter (E04, Rudolph,
    # Williams & Diaz 2024 Theorem 2) through its prelude (three weighted
    # residuals centred by their regressions, the centring by theta^T's
    # identification formula); VERIFIED bound with standard axioms on default
    # and swapped arms, renamed coordinates and through the lift, by the
    # formal route test.
    "transported_mediation",
    # the continuous shifted-policy mean (E06, Diaz et al. 2023 Theorem 2
    # case (ii) at tau = 1) through its prelude (translation invariance, the ratio
    # bounded by domination, the shifted regression's L2 derived); the candidate
    # bound almost surely; VERIFIED by its formal gate.
    "shifted_policy_mean",
    # the stochastic dose-response surrogate (E08, Kennedy, Ma, McHugh & Small
    # 2017 Theorem 1) through its prelude (domination of the product of the marginals
    # DERIVED from Kennedy et al.'s positivity and a bounded marginal treatment
    # density; both marginal blocks have mean psi, centring iff 2 psi); the candidate
    # bound almost surely; VERIFIED by its formal gate.
    "stochastic_dose_response",
    # the Cox partial-likelihood root w = e^beta (C01) through its prelude
    # (the Jacobian proved from the risk-set definitions, E[kappa] = 0 by Fubini);
    # the candidate bound almost surely; VERIFIED by its formal gate.
    "cox_score_root",
    # the Cox coefficient theta (C02) through the score operator, in van der
    # Vaart's model with the tangent space DERIVED from it (QMD submodel scores, the
    # closed span; the StatLean complement inlined) and in the observed-data form;
    # the candidate bound almost surely, the theta-score and score operator the
    # derivative is specified on bound to the estimand; VERIFIED by its formal route test
    # (see its test).
    "cox_score_operator",
    # the one-stage policy value (F01, Kallus and Uehara 2020 Theorem 3 at one
    # stage) through its prelude, under that paper's Assumption 1 (bounded density
    # ratio) and Assumption 2 (bounded rewards; R in L2 derived); the candidate bound
    # almost surely; VERIFIED by its formal gate. The same route at two
    # stages in the non-Markov model M1 (F05, Theorem 1 at T = 1) through
    # NMDP2Value.lean; VERIFIED by its formal gate. Two stages in the
    # Markov model M2 (F02, Theorem 3): the projection onto T_M2 through
    # MDP2Value.lean; VERIFIED by its formal gate.
    "trajectory_policy_value",
    # the normalised discounted policy value (F04, Kallus and Uehara 2022
    # Theorem 3) in M_3 and M_3b through DiscountedOPE.lean, under that paper's clauses
    # and the overlap bounds; hRepr rendered from the fixed-point derivation's own
    # compiled derivative (bound a.s.), the candidate bound pointwise, the tangent
    # connection proved; VERIFIED by its formal gate.
    "discounted_policy_value",
})

#: The separately named template-defined interpretation
#: (`ProofScope.certified_eif_relative_to_estimand_template`): the same
#: downstream chain, with the derivative a template keyed to the estimand's
#: declarations because the route compiles none. Never counted in the strong
#: (compiled-derivative) bucket; reported as its own list and locked the same
#: way: by capability tuple and by route.
TEMPLATE_DEFINED_CAPABILITIES = frozenset({
    ("TRUSTED_COMPILER", "PROVED", tc, "PROVED", "PASS", True,
     "ESTIMAND_TEMPLATE_BY_DESIGN")
    for tc in ("PROVED", "STRUCTURAL", "DECLARED")
})

#: Routes that may be counted under the template interpretation: exactly those
#: with a registered template contract
#: (`retained_template_bridge.TEMPLATE_DERIVATIVE_CONTRACTS`, checked by
#: `tests/test_capability_table.py`). A subset of CHAIN_CLOSING_ROUTES, which
#: pins the routes whose DECLARED downstream dimensions close the chain; whether
#: an instance is compiled-bound or template-defined is decided at run time by
#: its recorded binding.
TEMPLATE_DEFINED_ROUTES = frozenset({"cox_score_operator"})

#: The only keys a bucket cell may carry. Checked at runtime, because the
#: failure this guards against is a future convenience key — `n_verified`, say —
#: that quietly adds the two formal columns back together.
_BUCKET_KEYS = frozenset({
    "n_instances", "kernel_accepted", "certified_eif_relative_to_compiled_derivative",
})


@dataclass(frozen=True)
class Instance:
    """One measured (estimand, model) pair, with everything a count needs.

    Deliberately flat and JSON-shaped: `results_snapshot.py` and
    `capability_table.py` build these from their own measurements, so the two
    published breakdowns are computed by the same code from the same fields
    rather than by two similar-looking loops that can drift apart.
    """

    label: str
    family: str
    estimand_kind: str
    model_kind: str
    tangent: str            # "full" | "restricted" | "unknown"
    route: str
    kernel_accepted: bool
    scope: Optional[dict]

    @property
    def capability(self) -> Optional[tuple]:
        """The recorded scope dimensions (`_SCOPE_FIELDS`), or ``None`` if none was recorded."""
        if not self.scope:
            return None
        return tuple(self.scope.get(name) for name in _SCOPE_FIELDS)

    @property
    def certified_eif_relative_to_compiled_derivative(self) -> bool:
        """Recomputed from `ProofScope`, never read off the payload.

        The payload carries a convenience copy of this flag. Trusting it would
        let a hand-edited artifact assert a completeness its own recorded dimensions
        contradict, so it is re-derived from the dimensions every time.
        """
        if not self.scope:
            return False
        try:
            return ProofScope.from_dict(self.scope).certified_eif_relative_to_compiled_derivative
        except ScopeError:
            # A malformed scope is not evidence of anything. `contract_violations`
            # reports it rather than it being silently counted either way.
            return False

    @property
    def certified_eif_relative_to_estimand_template(self) -> bool:
        """Recomputed from `ProofScope`, like the compiled-derivative flag."""
        if not self.scope:
            return False
        try:
            return ProofScope.from_dict(self.scope).certified_eif_relative_to_estimand_template
        except ScopeError:
            return False

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "family": self.family,
            "estimand_kind": self.estimand_kind,
            "model_kind": self.model_kind,
            "tangent": self.tangent,
            "route": self.route,
            "kernel_accepted": self.kernel_accepted,
            "certified_eif_relative_to_compiled_derivative": self.certified_eif_relative_to_compiled_derivative,
            "certified_eif_relative_to_estimand_template": self.certified_eif_relative_to_estimand_template,
            "capability": list(self.capability) if self.capability else None,
        }


def _bucket(instances: List[Instance], key) -> dict:
    out: dict = {}
    for inst in instances:
        cell = out.setdefault(key(inst), {"n_instances": 0,
                                          "kernel_accepted": [],
                                          "certified_eif_relative_to_compiled_derivative": []})
        cell["n_instances"] += 1
        if inst.kernel_accepted:
            cell["kernel_accepted"].append(inst.label)
        if inst.certified_eif_relative_to_compiled_derivative:
            cell["certified_eif_relative_to_compiled_derivative"].append(inst.label)
    return dict(sorted(out.items()))


def _refutation_buckets(instances, refutations) -> dict:
    """Refuted mutants, bucketed the same way the successes are.

    Kept in the manifest and scoped rather than collapsed into one
    "54/54 refused": a family where every mutant is caught and a family where
    none is tried look identical in a single total, and the second is the one
    worth knowing about. Absent mutation data gives an empty map, not a zero —
    "not measured" is not "nothing was refused".
    """
    by_family: dict = {}
    for row in refutations or ():
        cell = by_family.setdefault(row["family"], {
            "n_mutants": 0, "n_refused": 0, "accepted": []})
        cell["n_mutants"] += 1
        if row["refused"]:
            cell["n_refused"] += 1
        else:
            cell["accepted"].append(f"{row['label']}/{row['mutation']}")
    return dict(sorted(by_family.items()))


def scoped_counts(instances, refutations=None) -> dict:
    """Every published count, with the scope it is a count *of* attached.

    There is no top-level "n_verified" and there never may be: the two formal
    questions are reported as two disjoint membership lists at every level of
    the breakdown, including the totals.
    """
    instances = list(instances)
    return {
        "refutations_by_family": _refutation_buckets(instances, refutations),
        "evaluation_contract_version": EVALUATION_CONTRACT_VERSION,
        "scope_contract_version": SCOPE_CONTRACT_VERSION,
        "n_instances": len(instances),
        "kernel_accepted": [i.label for i in instances if i.kernel_accepted],
        "certified_eif_relative_to_compiled_derivative": [i.label for i in instances
                                     if i.certified_eif_relative_to_compiled_derivative],
        "certified_eif_relative_to_estimand_template": [
            i.label for i in instances if i.certified_eif_relative_to_estimand_template],
        "buckets": {
            "family": _bucket(instances, lambda i: i.family),
            "estimand_kind": _bucket(instances, lambda i: i.estimand_kind),
            "model_kind": _bucket(instances, lambda i: i.model_kind),
            "tangent": _bucket(instances, lambda i: i.tangent),
            "route": _bucket(instances, lambda i: i.route or "(none)"),
            "scope_state": _bucket(
                instances,
                # `str` because contract 2 puts a bool (`lean_typechecked`)
                # in the tuple; the bucket key is a label, not the tuple.
                lambda i: " / ".join(str(v) for v in i.capability) if i.capability
                else "(no scope recorded)"),
        },
        "instances": [i.to_dict() for i in instances],
    }


def contract_violations(counts: dict):
    """Everything about these counts that breaks the contract, in plain words.

    Returns a list rather than raising, so a caller can print every problem at
    once; the snapshot writer treats a non-empty list as a hard failure.
    """
    problems: List[str] = []
    instances = counts.get("instances", [])
    labels = {i["label"] for i in instances}

    if counts.get("evaluation_contract_version") != EVALUATION_CONTRACT_VERSION:
        problems.append(
            f"counts were produced under evaluation contract "
            f"{counts.get('evaluation_contract_version')!r}, not "
            f"{EVALUATION_CONTRACT_VERSION}; bucket meanings may have changed "
            f"and are not reinterpreted silently")
    if counts.get("scope_contract_version") != SCOPE_CONTRACT_VERSION:
        problems.append(
            f"counts carry proof-scope contract "
            f"{counts.get('scope_contract_version')!r}, not "
            f"{SCOPE_CONTRACT_VERSION}")

    strong = set(counts.get("certified_eif_relative_to_compiled_derivative", []))
    kernel = set(counts.get("kernel_accepted", []))
    if not strong <= kernel:
        problems.append(
            f"{sorted(strong - kernel)} are counted as establishing the "
            f"certified claim although the kernel accepted nothing; "
            f"the stronger set is always a subset of the weaker one")

    template = set(counts.get("certified_eif_relative_to_estimand_template", []))
    if not template <= kernel:
        problems.append(
            f"{sorted(template - kernel)} are counted as template-certified "
            f"although the kernel accepted nothing")
    if template & strong:
        problems.append(
            f"{sorted(template & strong)} are counted both relative to a compiled "
            f"derivative and relative to an estimand template; the two "
            f"interpretations are exclusive")
    for inst in instances:
        if not inst.get("certified_eif_relative_to_estimand_template"):
            continue
        cap = tuple(inst.get("capability") or ())
        if cap not in TEMPLATE_DEFINED_CAPABILITIES:
            problems.append(
                f"{inst['label']!r} is counted as template-certified with proof "
                f"scope {list(cap)}, which is not a pinned template capability")
        if inst.get("route") not in TEMPLATE_DEFINED_ROUTES:
            problems.append(
                f"{inst['label']!r} is counted as template-certified via route "
                f"{inst.get('route')!r}, which is not pinned in "
                f"TEMPLATE_DEFINED_ROUTES")

    for inst in instances:
        label = inst["label"]
        if not inst.get("certified_eif_relative_to_compiled_derivative"):
            continue
        # The empty tuple when no scope was recorded — which is not in the
        # pinned set, so "no scope" fails the next check rather than sliding
        # through it.
        cap = tuple(inst.get("capability") or ())
        if cap not in CHAIN_CLOSING_CAPABILITIES:
            problems.append(
                f"{label!r} is counted in the strong bucket with proof scope "
                f"{list(cap)}, which is not a pinned chain-closing capability. "
                f"A count may not grow because a label moved: add the "
                f"capability to CHAIN_CLOSING_CAPABILITIES together with the "
                f"theorem that earns it")
        if inst.get("route") not in CHAIN_CLOSING_ROUTES:
            problems.append(
                f"{label!r} is counted in the strong bucket via route "
                f"{inst.get('route')!r}, which is not pinned in "
                f"CHAIN_CLOSING_ROUTES. A new route needs its own Lean witness "
                f"before its instances may be counted")
        if "unknown" in (inst.get("tangent"), inst.get("model_kind")):
            problems.append(
                f"{label!r} is counted in the strong bucket but its model was "
                f"not recorded; a count with no model attached is not a scoped "
                f"count")

    for bucket_name, bucket in counts.get("buckets", {}).items():
        for cell_name, cell in bucket.items():
            extra = set(cell) - _BUCKET_KEYS
            if extra:
                problems.append(
                    f"bucket {bucket_name}/{cell_name} carries unexpected "
                    f"key(s) {sorted(extra)}; a bucket may report the two "
                    f"formal questions only separately")
            cell_strong = set(cell.get("certified_eif_relative_to_compiled_derivative", []))
            cell_kernel = set(cell.get("kernel_accepted", []))
            if not cell_strong <= cell_kernel:
                problems.append(
                    f"bucket {bucket_name}/{cell_name} claims "
                    f"{sorted(cell_strong - cell_kernel)} establish the "
                    f"declared EIF without kernel acceptance")
            unknown = (cell_strong | cell_kernel) - labels
            if unknown:
                problems.append(
                    f"bucket {bucket_name}/{cell_name} names "
                    f"{sorted(unknown)}, which are not measured instances")
            if cell.get("n_instances", 0) < len(cell_kernel):
                problems.append(
                    f"bucket {bucket_name}/{cell_name} counts "
                    f"{cell.get('n_instances')} instances but lists "
                    f"{len(cell_kernel)} kernel acceptances")
    return problems


def counts_to_markdown(counts: dict) -> str:
    """The scoped breakdown, as the table a reader actually meets.

    Two columns, always. The left one is "the Lean kernel accepted the theorem
    this route stated"; the right one is "that theorem is about the estimand
    that was declared". They are never added together, and the totals row
    repeats both rather than reducing them to one.
    """
    lines = [
        f"Measured over {counts['n_instances']} evaluation instances — one "
        f"instance is one declared estimand on one declared model, which is "
        f"**not** the same as a general estimand family and is **not** a claim "
        f"about every input the grammar accepts. *Kernel* counts instances "
        f"whose generated theorem the Lean kernel accepted; *declared EIF* "
        f"counts the strictly smaller set whose certificate also closes the "
        f"semiparametric claim relative to the COMPILED derivative and the "
        f"declared tangent geometry — not that Lean proved Ψ → DΨ, "
        f"which is the compiler's symbolic step; the end-to-end certificate, "
        f"which this measurement does not request, proves it where it is "
        f"obtained (docs/trust-model.md). The two are never summed.",
        "",
    ]
    titles = (
        ("family", "By input family"),
        ("estimand_kind", "By estimand kind (spec grammar)"),
        ("model_kind", "By statistical model"),
        ("tangent", "By tangent space"),
        ("route", "By proof route"),
        ("scope_state", f"By proof scope (the {len(_SCOPE_FIELDS)} recorded dimensions)"),
    )
    for name, title in titles:
        bucket = counts["buckets"].get(name) or {}
        lines += [f"**{title}**", "",
                  "| Bucket | Instances | Kernel accepted | "
                  "Certified vs compiled DΨ |",
                  "|---|---|---|---|"]
        for cell_name, cell in bucket.items():
            lines.append(
                "| `%s` | %d | %d | %d |" % (
                    str(cell_name).replace("|", "\\|"),
                    cell["n_instances"],
                    len(cell["kernel_accepted"]),
                    len(cell["certified_eif_relative_to_compiled_derivative"])))
        lines += [
            "| **total** | **%d** | **%d** | **%d** |" % (
                counts["n_instances"],
                len(counts["kernel_accepted"]),
                len(counts["certified_eif_relative_to_compiled_derivative"])),
            "",
        ]

    refuted = counts.get("refutations_by_family") or {}
    if refuted:
        # Scoped for the same reason the successes are: "54/54 refused" cannot
        # distinguish a family whose mutants were all caught from one where
        # none was tried. An ACCEPTED mutant is named, never averaged away.
        lines += ["**Refuted mutants, by input family**", "",
                  "| Bucket | Mutants | Refused | Accepted (must be empty) |",
                  "|---|---|---|---|"]
        for name, cell in refuted.items():
            lines.append("| `%s` | %d | %d | %s |" % (
                str(name).replace("|", "\\|"), cell["n_mutants"],
                cell["n_refused"],
                ", ".join(f"`{a}`" for a in cell["accepted"]) or "—"))
        lines.append("")
    return "\n".join(lines).rstrip()


def refutations_from_snapshot_rows(rows) -> List[dict]:
    """One record per mutated candidate, tagged with the family it attacks."""
    return [
        {"label": r["label"], "family": r.get("family", "unknown"),
         "mutation": name, "refused": bool(m.get("refused"))}
        for r in rows for name, m in (r.get("mutations") or {}).items()
    ]


def instances_from_snapshot_rows(rows) -> List[Instance]:
    """Build the countable instances from this script's measured rows."""
    out = []
    for r in rows:
        formal = r.get("formal") or {}
        tangent = r.get("tangent_is_full")
        out.append(Instance(
            label=r["label"],
            family=r.get("family", "unknown"),
            estimand_kind=r.get("estimand_kind", "unknown"),
            model_kind=r.get("model_kind", "unknown"),
            tangent=("unknown" if tangent is None
                     else ("full" if tangent else "restricted")),
            route=r.get("proof_route") or "",
            kernel_accepted=formal.get("status") == "VERIFIED",
            scope=r.get("proof_scope"),
        ))
    return out


def _scope_of(result):
    """The proof scope recorded beside this result, validated, or ``None``.

    Read from the result — the same field `report.resolve_scope` reads — and
    never inferred from the route name: the snapshot is the published evidence,
    so a coverage claim in it must come from the object that accompanied the
    certificate. A malformed scope raises here rather than becoming a silent
    "not established".
    """
    raw = getattr(result, "proof_scope", None)
    return None if raw is None else require_scope(raw)


def measure(label, family, spec_dict, skip_formal):
    spec = ProblemSpec.from_dict(spec_dict)
    spec.validate()
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        r = run(spec, artifact_dir=tmp, skip_formal=skip_formal)
        elapsed = time.time() - t0
        scope = _scope_of(r)

        row = {
            "label": label,
            "family": family,
            "estimand": spec.estimand.describe(),
            # The *grammar* kind and the *model* kind, recorded beside the
            # prose descriptions. A scoped count needs them as keys, and
            # re-deriving them by parsing `describe()` would make the
            # breakdown depend on wording — which is the one thing a count
            # must never depend on.
            "estimand_kind": spec.estimand.kind,
            "model_kind": spec.model.kind,
            "model": spec.model.describe(),
            "tangent_is_full": spec.model.tangent.is_full,
            "verdict": r.verdict,
            "candidate": str(r.candidate_sympy),
            "candidate_sha256": r.candidate_sha,
            "canonical_ir": r.candidate_ir,
            "numeric_discrete": r.numerical.to_dict() if r.numerical else None,
            "numeric_continuous": (r.numerical_continuous.to_dict()
                                   if r.numerical_continuous else None),
            "formal": r.formal.to_dict() if r.formal else None,
            "proof_route": r.route,
            "formal_unsupported_reason": r.route_unsupported_reason,
            # The proof-scope record of whatever the kernel accepted. Always
            # present as a key (possibly None): its presence tells a
            # scope-aware snapshot from a pre-contract one, and `--merge`
            # refuses the latter rather than reporting a zero that only means
            # "not recorded".
            "proof_scope": scope.to_dict() if scope is not None else None,
            # Recomputed from `ProofScope`, never copied: it is derived data,
            # and the headline count must not be forgeable by editing
            # a JSON field.
            "certified_eif_relative_to_compiled_derivative": bool(
                scope is not None and scope.certified_eif_relative_to_compiled_derivative),
            "n_assumptions": len(r.assumptions),
            "wall_seconds": round(elapsed, 2),
            "mutations": {},
        }

        # Mutation testing: every corrupted candidate must be refused.
        for name, fn in MUTATIONS.items():
            mutant = fn(r.candidate_node)
            with tempfile.TemporaryDirectory() as tmp2:
                bad = run(spec, artifact_dir=tmp2, skip_formal=skip_formal,
                          candidate_override=mutant)
            row["mutations"][name] = {
                "verdict": bad.verdict,
                "numeric_discrete": bad.numerical.status if bad.numerical else None,
                "numeric_continuous": (bad.numerical_continuous.status
                                       if bad.numerical_continuous else None),
                "formal": bad.formal.status if bad.formal else "NOT ATTEMPTED",
                "refused": bad.verdict != Verdict.FORMALLY_VERIFIED,
            }
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-formal", action="store_true")
    ap.add_argument("-o", "--out", default=str(OUT))
    ap.add_argument("--only", help="measure a single case and write a shard")
    ap.add_argument("--merge", action="store_true",
                    help="combine shards written by --only into the snapshot")
    ap.add_argument("--shard-dir", default=None,
                    help="where shards live (default: alongside --out)")
    args = ap.parse_args(argv)

    shard_dir = Path(args.shard_dir or (Path(args.out).parent / "_shards"))

    if args.only:
        match = [c for c in CASES if c[0] == args.only]
        if not match:
            print(f"no case named {args.only!r}; known: "
                  f"{', '.join(c[0] for c in CASES)}")
            return 2
        label, family, spec = match[0]
        print(f"  measuring {label} …", flush=True)
        row = measure(label, family, spec, args.no_formal)
        # Stamped with the source tree it was measured from. `--merge` refuses
        # to combine shards whose identities disagree, so a stale shard can
        # never be republished under a newer commit. See scripts/_provenance.py.
        stamp_provenance(row)
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / f"{label}.json").write_text(json.dumps(row, indent=2),
                                                 encoding="utf-8")
        print(f"wrote shard {shard_dir / (label + '.json')}")
        return 0

    provenance = None
    if args.merge:
        rows = []
        missing = []
        present: List[tuple] = []
        for label, _family, _spec in CASES:
            path = shard_dir / f"{label}.json"
            if path.is_file():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                present.append((label, path))
            else:
                missing.append(label)
        if missing:
            # Never quietly summarise a partial measurement: the counts would
            # understate coverage and nobody would know why.
            print(f"REFUSING to merge: {len(missing)} shard(s) missing: "
                  f"{', '.join(missing)}")
            return 1
        # Same principle, on the other axis. A complete set of shards is still
        # not a measurement of this commit unless every shard WAS measured at
        # this commit: the snapshot below stamps `measured_at_commit` from the
        # current HEAD, so a shard left over from an earlier run would be
        # published as a measurement of work that did not produce it.
        problems = identity_problems(
            present,
            rerun="PYTHONPATH=src python scripts/results_snapshot.py "
                  "--only {label} --shard-dir " + str(shard_dir),
        )
        if problems:
            print("REFUSING to merge: shard provenance disagrees.")
            for p in problems:
                print(f"  {p}" if not p.startswith("  ") else p)
            return 1
        provenance = merged_provenance(present)
    else:
        rows = []
        for label, family, spec in CASES:
            print(f"  measuring {label} …", flush=True)
            rows.append(measure(label, family, spec, args.no_formal))

    verified = [r for r in rows if r["verdict"] == Verdict.FORMALLY_VERIFIED]
    num_only = [r for r in rows
                if r["verdict"] == Verdict.NUMERICALLY_VERIFIED_ONLY]
    mutants = [m for r in rows for m in r["mutations"].values()
               if "refused" in m]
    # The strictly smaller set: the kernel accepted a theorem AND that theorem
    # closes the chain to the declared estimand. Never folded into the count
    # above — a single number reported as "verified" is exactly how a partial
    # result gets read as a total one.
    connected = [r for r in rows if r.get("certified_eif_relative_to_compiled_derivative")]
    # A shard written by an older revision has no `proof_scope` key at all.
    # Summarising it would publish "0 fully connected", which is a claim about
    # coverage rather than about the missing field, so say so instead.
    pre_contract = [r["label"] for r in rows if "proof_scope" not in r]

    # The scoped breakdown. `summary` keeps its two flat totals for continuity;
    # `evaluation` is where a reader finds out what those totals are totals OF,
    # split by family, estimand kind, model, tangent space, route and proof
    # scope, with the member labels beside every integer.
    counts = scoped_counts(instances_from_snapshot_rows(rows),
                           refutations_from_snapshot_rows(rows))

    # One identity for the whole snapshot. When the rows came from shards this
    # is safe to stamp only because `identity_problems` above proved every
    # shard shares it; when they were measured in-process it is simply the tree
    # they were measured from. `tree_digest` is what makes `dirty` actionable:
    # a commit alone does not identify a modified working tree.
    identity = source_identity()
    snapshot = {
        "measured_at_commit": identity["commit"],
        "measured_at_commit_short": identity["commit_short"],
        "git_dirty": identity["dirty"],
        "measured_at_tree_digest": identity["tree_digest"],
        "shard_provenance": provenance,
        "statlean_rev": DEFAULT_CONFIG.statlean_rev,
        "lean_toolchain": DEFAULT_CONFIG.toolchain,
        "mathlib_rev": DEFAULT_CONFIG.mathlib_rev,
        "lean_available": DEFAULT_CONFIG.available(),
        "formal_attempted": not args.no_formal,
        "scope_contract_version": SCOPE_CONTRACT_VERSION,
        "summary": {
            "n_cases": len(rows),
            #: Kernel accepted the generated theorem. Unchanged meaning.
            "n_formally_verified": len(verified),
            #: …and that theorem establishes the EIF of the DECLARED estimand
            #: on the DECLARED model. Always ≤ the count above.
            "n_certified_eif_relative_to_compiled_derivative": len(connected),
            "labels_establishing_declared_eif": [r["label"] for r in connected],
            "n_numerically_verified_only": len(num_only),
            "n_mutations": len(mutants),
            "n_mutations_refused": sum(1 for m in mutants if m["refused"]),
            "all_mutations_refused": all(m["refused"] for m in mutants),
            "axioms_seen": sorted({a for r in verified
                                   for a in (r["formal"] or {}).get("axioms", [])}),
        },
        "evaluation": counts,
        "cases": rows,
    }
    if pre_contract:
        print(f"REFUSING to write: {len(pre_contract)} shard(s) predate the "
              f"proof-scope contract and record no coverage: "
              f"{', '.join(pre_contract)}. Re-measure them.")
        return 1
    # A scoped count that breaks its own contract is worse than no count: it
    # looks like evidence. Refuse to write the snapshot the documentation cites.
    problems = contract_violations(counts)
    if problems:
        print("REFUSING to write: the measured counts break the evaluation "
              "contract.")
        for p in problems:
            print(f"  - {p}")
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps(snapshot["summary"], indent=2))
    print(f"  kernel accepted:  {len(verified)}/{len(rows)}")
    print(f"  fully connected:  {len(connected)}/{len(rows)}  "
          f"(EIF of the declared estimand, chain closed)")
    print()
    print(counts_to_markdown(counts))
    # A mutant that was NOT refused is the loudest possible result, so it is
    # said in prose after the tables rather than left as a `false` in JSON.
    # It is deliberately not a refusal to write: hiding a failed layer is
    # worse than publishing it.
    accepted = [a for cell in counts["refutations_by_family"].values()
                for a in cell["accepted"]]
    if accepted:
        print()
        print(f"!! {len(accepted)} MUTANT(S) WERE NOT REFUSED: "
              f"{', '.join(accepted)}")
        print("   A corrupted candidate survived. Do not publish these counts "
              "as evidence of refutation.")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
