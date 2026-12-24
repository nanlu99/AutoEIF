"""Manifest schema for the literature EIF benchmark corpus.

The manifest (``benchmarks/literature_eif/manifest.yaml``) is the *source of
truth* for what the corpus contains and what each case is supposed to do. It is
deliberately **declarative only**: it records the literature, the encoding and
the expected behaviour, and it never records what AutoEIF actually did. Run
outcomes live in ``results/`` keyed by ``benchmark_id`` and by commit SHA, so a
baseline cannot be quietly edited into agreement with a later run.

A resolved view that joins the two — the "row" shape (``raw_AutoEIF_output``,
``comparison_status`` and friends) filled in — is produced by :func:`resolve_rows` and written to
``results/manifest_resolved_<sha>.yaml``.

Everything here is validated by ``tests/test_manifest_schema.py``; a malformed
manifest is a test failure, not a runtime surprise.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .status import (
    SCORING_FOR_BEHAVIOR,
    Difficulty,
    EntrySurface,
    ExpectedBehavior,
    ScoringMode,
    SourceType,
)

__all__ = [
    "ManifestError",
    "Citation",
    "ReferenceEIF",
    "BenchmarkRow",
    "Manifest",
    "SYMBOLIC_FEATURES",
    "resolve_rows",
]

#: Benchmark ids are ``<FAMILY><NN>_<slug>``; the family letter is one of the
#: families in ``FAMILY_NAMES``.
_ID_RE = re.compile(r"^[A-F]\d{2}_[a-z0-9_]+$")

FAMILY_NAMES = {
    "A": "Classical / calibration",
    "B": "Luedtke-Carone-van der Laan adversarial",
    "C": "Survival",
    "D": "Kennedy incremental propensity score interventions",
    "E": "Modern causal estimands",
    "F": "Reinforcement learning / off-policy evaluation",
}

#: Controlled vocabulary for ``symbolic_features``. The point of the corpus is
#: structural coverage, so this list is what "structurally distinct" is measured
#: against. Adding a feature is a deliberate act: it means the corpus now
#: probes a symbolic capability it did not probe before.
SYMBOLIC_FEATURES = {
    "linear_functional",
    "nonlinear_smooth_functional",
    "ratio",
    "quotient_rule",
    "dirac_sifting",
    "indicator_threshold",
    "density_at_a_point",
    "inverse_density_weight",
    "conditional_expectation_nesting",
    "iterated_expectation_tower",
    "inverse_probability_weight",
    "doubly_robust_structure",
    "parameter_dependent_intervention",
    "stochastic_intervention",
    "sequential_regression_recursion",
    "longitudinal_product_of_ratios",
    "mediation_three_factor_product",
    "implicit_function_theorem",
    "fixed_point_differentiation",
    "adjoint_solve",
    "martingale_integral_representation",
    "hazard_survival_representation",
    "counting_process",
    "stieltjes_integral",
    "spatial_derivative_integration_by_parts",
    "restricted_tangent_projection",
    "occupancy_density_ratio",
    "cumulative_importance_ratio",
    "bellman_recursion",
    "poisson_equation",
    "softmax_policy_derivative",
    "max_operator_nonsmooth",
    "boundary_or_tie_nonregularity",
    "zero_denominator_risk",
    "non_pathwise_differentiable",
    "coarsening_at_random",
    "transport_selection_indicator",
}


class ManifestError(ValueError):
    """The manifest is malformed."""


def _req(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ManifestError(f"{where}: missing required field {key!r}")
    return d[key]


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _str_list(value: Any, where: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raise ManifestError(f"{where}: expected a list of strings, got a bare string")
    if not isinstance(value, (list, tuple)):
        raise ManifestError(f"{where}: expected a list, got {type(value).__name__}")
    return [_str(v, where) for v in value]


def _enum(cls, value: Any, where: str):
    try:
        return cls(value)
    except ValueError:
        allowed = ", ".join(sorted(m.value for m in cls))
        raise ManifestError(f"{where}: {value!r} is not one of: {allowed}") from None


@dataclass(frozen=True)
class Citation:
    """A primary-source citation, precise enough to audit a formula against.

    ``bibkey`` must exist in one of the family files ``refs_*.bib``;
    ``location`` must name the theorem/equation/page, because "see the paper"
    is not a citation for a formula that a benchmark declares to be correct.
    """

    bibkey: str
    text: str
    location: str
    url: str = ""
    #: ``VERIFIED_PRIMARY`` = the extractor read the actual source text.
    #: ``ATTRIBUTED_UNVERIFIED`` = the location is known from citations but the
    #: source text itself could not be read (common for print-only textbooks).
    #: Never silently upgraded.
    verification: str = "ATTRIBUTED_UNVERIFIED"

    @staticmethod
    def parse(d: Mapping[str, Any], where: str) -> "Citation":
        if not isinstance(d, Mapping):
            raise ManifestError(f"{where}: citation must be a mapping")
        verification = d.get("verification", "ATTRIBUTED_UNVERIFIED")
        if verification not in {"VERIFIED_PRIMARY", "ATTRIBUTED_UNVERIFIED"}:
            raise ManifestError(
                f"{where}: verification must be VERIFIED_PRIMARY or "
                f"ATTRIBUTED_UNVERIFIED, got {verification!r}"
            )
        return Citation(
            bibkey=_str(_req(d, "bibkey", where), f"{where}.bibkey"),
            text=_str(_req(d, "text", where), f"{where}.text"),
            location=_str(_req(d, "location", where), f"{where}.location"),
            url=d.get("url", "") or "",
            verification=verification,
        )


@dataclass(frozen=True)
class ReferenceEIF:
    """The published reference formula, as transcribed from the source.

    ``latex`` is the formula exactly as printed (modulo an explicitly recorded
    notation adaptation). ``centered`` records the convention: ``True`` when the
    published formula already has mean zero (i.e. it subtracts Ψ), ``False``
    when the source states an *uncentred* influence curve. Getting this wrong
    manufactures a spurious mismatch of exactly Ψ, so it is a required field.
    """

    latex: str
    centered: bool
    citation: Citation
    #: paper symbol -> canonical benchmark symbol. Layer 1 of the comparison.
    notation_map: Dict[str, str] = field(default_factory=dict)
    #: Free-text note on any adaptation made while transcribing.
    transcription_note: str = ""
    #: Name of the python attribute in ``references/<id>.py`` holding a
    #: machine-comparable form, if one was transcribed. Empty means the
    #: comparison is human-auditable only, and the runner says so.
    machine_readable: str = ""

    @staticmethod
    def parse(d: Mapping[str, Any], where: str) -> "ReferenceEIF":
        if not isinstance(d, Mapping):
            raise ManifestError(f"{where}: reference_eif must be a mapping")
        centered = _req(d, "centered", f"{where}.centered")
        if not isinstance(centered, bool):
            raise ManifestError(
                f"{where}.centered must be a bool (true = published formula "
                f"already has mean zero); got {centered!r}"
            )
        return ReferenceEIF(
            latex=_str(_req(d, "latex", where), f"{where}.latex"),
            centered=centered,
            citation=Citation.parse(_req(d, "citation", where), f"{where}.citation"),
            notation_map=dict(d.get("notation_map") or {}),
            transcription_note=d.get("transcription_note", "") or "",
            machine_readable=d.get("machine_readable", "") or "",
        )


def _required_assumptions(value, expected, where):
    """Parse and validate a row's declared assumption requirements.

    Each entry has ``id``, ``origin``, ``kind`` and a ``target_srepr`` identity, so
    the grader can ask "was THIS record produced?" instead of "did any typed
    record appear?". A ``DERIVE_BUT_REQUIRE_ASSUMPTION`` row that declares none
    is rejected: the whole point of that class is that a specific assumption is
    required, and leaving it unspecified would silently accept any condition.
    """
    entries = []
    for i, item in enumerate(value or []):
        if not isinstance(item, Mapping):
            raise ManifestError(f"{where}[{i}] must be a mapping")
        missing = [k for k in ("id", "origin", "kind", "target_srepr") if not item.get(k)]
        if missing:
            raise ManifestError(f"{where}[{i}]: missing {missing}")
        entries.append({k: str(item[k]) for k in ("id", "origin", "kind", "target_srepr")})
    if expected is ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION and not entries:
        raise ManifestError(
            f"{where}: expected_behavior DERIVE_BUT_REQUIRE_ASSUMPTION requires "
            f"at least one required_assumptions entry naming WHICH assumption "
            f"must be stated; otherwise any condition would satisfy it")
    return entries


@dataclass(frozen=True)
class BenchmarkRow:
    """One declarative benchmark row. Contains no run outcomes by design."""

    benchmark_id: str
    short_name: str
    family: str
    source_type: SourceType
    source_citation: Citation
    source_location: str
    observed_data: str
    statistical_model: str
    estimand: str
    model_restrictions: List[str]
    nuisance_functions: Dict[str, str]
    reference_eif: Optional[ReferenceEIF]
    assumptions: List[str]
    expected_behavior: ExpectedBehavior
    symbolic_features: List[str]
    difficulty: Difficulty
    entry_surface: EntrySurface
    #: The artifact literally handed to AutoEIF — a JSON spec for the typed
    #: surface, or the module that builds the DSL/MDP object. Kept distinct
    #: from ``case_module`` so a reader can see exactly what the system was
    #: asked, without the benchmark's own scaffolding in the way.
    autoeif_input_file: str
    #: The harness wrapper exposing ``CASE`` (import path, dotted).
    case_module: str
    reference_module: str = ""
    #: Which assumption(s) a ``DERIVE_BUT_REQUIRE_ASSUMPTION`` row requires the
    #: derivation to state, as structured predicates rather than prose:
    #:
    #:     required_assumptions:
    #:       - id: fixed_reference_measure
    #:         origin: fixed_measure_detector
    #:         kind: justification_gap
    #:
    #: ``target_srepr`` is a canonical serialized symbolic expression compared
    #: as data, NEVER parsed or evaluated. Matching includes that subject plus
    #: ``origin`` and ``kind`` against the typed
    #: ``DerivationCondition`` records a run produced, so an unrelated condition
    #: cannot satisfy the requirement. Without this the grader only asked
    #: "does SOME typed record exist?", which any open condition answered.
    required_assumptions: List[Dict[str, str]] = field(default_factory=list)
    proof_scope: str = ""
    notes: str = ""
    #: Cases deliberately excluded from the fast CI subset.
    tags: List[str] = field(default_factory=list)
    #: How the verdict is scored (``ScoringMode`` value), declared separately
    #: from whether a reference EIF exists (``reference_eif`` /
    #: ``has_reference_eif``). Validated against ``expected_behavior``.
    scoring: str = ""

    @property
    def is_negative(self) -> bool:
        return self.expected_behavior.is_negative

    @property
    def has_reference_eif(self) -> bool:
        """A published reference EIF is transcribed for this row.

        Independent of how the row is scored: a positive row has one to match,
        a row can have one but be scored on its route, and a row whose parameter has no
        regular EIF (``REFUSE_NOT_PATHWISE_DIFFERENTIABLE``) has none.
        """
        return self.reference_eif is not None

    @staticmethod
    def parse(d: Mapping[str, Any]) -> "BenchmarkRow":
        if not isinstance(d, Mapping):
            raise ManifestError("each benchmark must be a mapping")
        bid = _str(_req(d, "benchmark_id", "<row>"), "benchmark_id")
        where = f"benchmark {bid}"
        if not _ID_RE.match(bid):
            raise ManifestError(
                f"{where}: benchmark_id must match <FAMILY><NN>_<slug> with "
                f"FAMILY in A-F, e.g. 'A01_mean'"
            )
        family = bid[0]

        expected = _enum(ExpectedBehavior, _req(d, "expected_behavior", where), f"{where}.expected_behavior")
        ref_raw = d.get("reference_eif")
        reference = ReferenceEIF.parse(ref_raw, f"{where}.reference_eif") if ref_raw else None
        # A positive case without a reference formula has nothing to be scored
        # against, so the corpus would be measuring its own opinion.
        if reference is None and expected in {
            ExpectedBehavior.DERIVE_AND_MATCH,
            ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION,
        }:
            raise ManifestError(
                f"{where}: expected_behavior {expected.value} requires a "
                f"reference_eif — otherwise there is no published formula to match"
            )

        scoring = d.get("scoring")
        if scoring is None:
            # not declared: the single mode the expected behaviour admits
            scoring = SCORING_FOR_BEHAVIOR[expected][0].value
        else:
            scoring = _enum(ScoringMode, scoring, f"{where}.scoring").value
            if ScoringMode(scoring) not in SCORING_FOR_BEHAVIOR[expected]:
                allowed = ", ".join(m.value for m in SCORING_FOR_BEHAVIOR[expected])
                raise ManifestError(
                    f"{where}: scoring {scoring!r} is not compatible with "
                    f"expected_behavior {expected.value} (allowed: {allowed})")
        # A parameter with no regular EIF has nothing to transcribe.
        if reference is not None and expected is ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE:
            raise ManifestError(
                f"{where}: expected_behavior {expected.value} means the parameter has "
                f"no regular EIF, so the row may not declare a reference_eif")

        features = _str_list(d.get("symbolic_features"), f"{where}.symbolic_features")
        unknown = sorted(set(features) - SYMBOLIC_FEATURES)
        if unknown:
            raise ManifestError(
                f"{where}: unknown symbolic_features {unknown}. Add them to "
                f"SYMBOLIC_FEATURES deliberately — the list defines what "
                f"'structurally distinct' means for this corpus."
            )

        nuis = d.get("nuisance_functions") or {}
        if not isinstance(nuis, Mapping):
            raise ManifestError(f"{where}.nuisance_functions must be a mapping symbol -> meaning")

        return BenchmarkRow(
            benchmark_id=bid,
            short_name=_str(_req(d, "short_name", where), f"{where}.short_name"),
            family=family,
            source_type=_enum(SourceType, _req(d, "source_type", where), f"{where}.source_type"),
            source_citation=Citation.parse(_req(d, "source_citation", where), f"{where}.source_citation"),
            source_location=_str(_req(d, "source_location", where), f"{where}.source_location"),
            observed_data=_str(_req(d, "observed_data", where), f"{where}.observed_data"),
            statistical_model=_str(_req(d, "statistical_model", where), f"{where}.statistical_model"),
            estimand=_str(_req(d, "estimand", where), f"{where}.estimand"),
            model_restrictions=_str_list(d.get("model_restrictions"), f"{where}.model_restrictions"),
            nuisance_functions={str(k): str(v) for k, v in nuis.items()},
            reference_eif=reference,
            assumptions=_str_list(d.get("assumptions"), f"{where}.assumptions"),
            expected_behavior=expected,
            symbolic_features=features,
            difficulty=_enum(Difficulty, _req(d, "difficulty", where), f"{where}.difficulty"),
            entry_surface=_enum(EntrySurface, _req(d, "entry_surface", where), f"{where}.entry_surface"),
            autoeif_input_file=_str(_req(d, "autoeif_input_file", where), f"{where}.autoeif_input_file"),
            case_module=_str(_req(d, "case_module", where), f"{where}.case_module"),
            reference_module=d.get("reference_module", "") or "",
            required_assumptions=_required_assumptions(
                d.get("required_assumptions"), expected, f"{where}.required_assumptions"),
            proof_scope=d.get("proof_scope", "") or "",
            notes=d.get("notes", "") or "",
            tags=_str_list(d.get("tags"), f"{where}.tags"),
            scoring=scoring,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["source_type"] = self.source_type.value
        out["expected_behavior"] = self.expected_behavior.value
        out["difficulty"] = self.difficulty.value
        out["entry_surface"] = self.entry_surface.value
        out["has_reference_eif"] = self.has_reference_eif
        return out


@dataclass(frozen=True)
class Manifest:
    version: int
    description: str
    rows: List[BenchmarkRow]

    @staticmethod
    def parse(d: Mapping[str, Any]) -> "Manifest":
        version = _req(d, "version", "<manifest>")
        if version != 1:
            raise ManifestError(f"unsupported manifest version {version!r}")
        raw_rows = _req(d, "benchmarks", "<manifest>")
        if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
            raise ManifestError("'benchmarks' must be a non-empty list")
        rows = [BenchmarkRow.parse(r) for r in raw_rows]
        seen: Dict[str, int] = {}
        for i, row in enumerate(rows):
            if row.benchmark_id in seen:
                raise ManifestError(f"duplicate benchmark_id {row.benchmark_id!r}")
            seen[row.benchmark_id] = i
        return Manifest(
            version=1,
            description=_str(d.get("description", "literature EIF benchmark"), "description"),
            rows=rows,
        )

    @staticmethod
    def load(path) -> "Manifest":
        import yaml  # deferred: keeps import cost off non-manifest code paths

        with open(path, "r", encoding="utf-8") as fh:
            return Manifest.parse(yaml.safe_load(fh))

    def by_id(self, benchmark_id: str) -> BenchmarkRow:
        for row in self.rows:
            if row.benchmark_id == benchmark_id:
                return row
        raise KeyError(benchmark_id)

    def family(self, letter: str) -> List[BenchmarkRow]:
        return [r for r in self.rows if r.family == letter]


def resolve_rows(
    manifest: Manifest, results: Mapping[str, Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Join declarative rows with run outcomes into the full resolved row.

    Missing outcomes are rendered as ``NOT_RUN`` rather than omitted, so the
    resolved view always has the same columns and a gap is visible.
    """
    out: List[Dict[str, Any]] = []
    for row in manifest.rows:
        merged = row.to_dict()
        res = results.get(row.benchmark_id)
        if res is None:
            merged.update(
                raw_AutoEIF_output="NOT_RUN",
                normalized_AutoEIF_output="NOT_RUN",
                comparison_status="NOT_RUN",
                numerical_status="NOT_RUN",
                Lean_status="NOT_RUN",
                severity="NOT_RUN",
                equivalence_level="NOT_RUN",
                runtime=None,
            )
        else:
            merged.update(
                raw_AutoEIF_output=res.get("raw_output", ""),
                normalized_AutoEIF_output=res.get("normalized_output", ""),
                comparison_status=res.get("comparison_status", "NOT_RUN"),
                numerical_status=res.get("numerical_status", "NOT_RUN"),
                Lean_status=res.get("formal_status", "NOT_RUN"),
                severity=res.get("severity", "NOT_RUN"),
                equivalence_level=res.get("equivalence_level", "NOT_RUN"),
                runtime=res.get("runtime_seconds"),
            )
        out.append(merged)
    return out
