"""Auditable DSL derivation reports (derivation records, not proof certificates).

``derive_report`` executes a caller-provided Python builder in a fresh registry,
restoring the caller's declarations afterwards. Like the underlying DSL, this
API is synchronous and is not thread-safe. Use separate processes for parallel
runs. Executable Python is supplied explicitly, never loaded from report JSON
or reproduction metadata. This route covers explicit ``Estimand`` only.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import sympy as sp

from .dsl import Estimand
from .formal.scope import ProofScope

if TYPE_CHECKING:  # imported lazily at runtime to keep the import graph acyclic
    from ._pipeline.engine import DerivationCondition


@dataclass(frozen=True)
class DSLVariable:
    name: str
    continuous: bool

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("observation names must be nonempty strings")
        if type(self.continuous) is not bool:
            raise TypeError("continuous must be a bool")


#: Tangent-geometry vocabulary. These are *declarations*: the route records what
#: the caller says the model is, and refuses to reason as if a restricted model
#: had unrestricted geometry.
NONPARAMETRIC_JOINT = "nonparametric_joint"
RESTRICTED = "restricted"
UNDECLARED_TANGENT = "UNDECLARED"

#: Regression-version vocabulary. Whether the outcome regression admits a
#: version continuous near the level a target evaluates it at is not readable
#: from an expression: two versions agreeing P-a.e. differ at a P-null point,
#: and which one is meant is part of the target's definition. So it is a
#: caller DECLARATION, from a closed vocabulary, never inferred.
REGRESSION_VERSION_CONTINUOUS = "continuous"
UNDECLARED_REGRESSION_VERSION = "UNDECLARED"

#: Roles a fixed external object can play. A role is not a proof of anything; it
#: says which obligations the object carries.
FIXED_REFERENCE_DENSITY = "fixed_reference_density"
FIXED_KNOWN_FUNCTION = "fixed_known_function"
_FIXED_ROLES = (FIXED_REFERENCE_DENSITY, FIXED_KNOWN_FUNCTION)


@dataclass(frozen=True)
class DSLFixedFunction:
    """An externally supplied object that does NOT vary with the law.

    Example: ``p_0``, the density of a fixed, known reference population
    ``G_0``. The pipeline expresses "fixed" by leaving the atom unregistered, so
    nothing perturbs it -- but an unregistered atom is also indistinguishable
    from an unknown one.

    Declaring it here supplies what the name cannot: which coordinates it is a
    function of, in which order, against which dominating measure, and in what
    role. ``definition`` is the caller's own words and is echoed, never parsed.

    What this does NOT do: it does not establish that the object exists, is
    finite, is bounded, or dominates or is dominated by anything. For a fixed
    reference density, domination is recorded as an open condition; existence,
    finiteness and boundedness are not recorded, and this report discharges
    none of them.
    """

    name: str
    coordinates: tuple
    role: str
    definition: str

    def __post_init__(self):
        object.__setattr__(self, "coordinates", tuple(self.coordinates))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a fixed function needs a nonempty name")
        if not self.coordinates or not all(
                isinstance(c, str) and c for c in self.coordinates):
            raise ValueError(
                f"declare the coordinates {self.name!r} is a function of, in "
                f"order; the order is part of its meaning")
        if len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError(f"{self.name!r} repeats a coordinate")
        if self.role not in _FIXED_ROLES:
            raise ValueError(
                f"unknown fixed-function role {self.role!r}; expected one of "
                f"{_FIXED_ROLES}")
        if not isinstance(self.definition, str) or not self.definition.strip():
            raise ValueError(
                f"state what {self.name!r} is; an undefined fixed object cannot "
                f"be bound")


@dataclass(frozen=True)
class DSLScalarParameter:
    """A scalar the target is indexed by -- a dose level, a shift size.

    Examples: a dose level ``c``, a shift ``delta``. These are
    part of the TARGET's definition, not coordinates of the observation and not
    integration variables, and the candidate legitimately depends on them.

    The verification IR refuses a free symbol it was not told about: an
    unexplained free symbol in a candidate is usually a derivation bug
    (an integration variable that escaped its binder). Declaring the parameter
    is how a caller distinguishes the two cases, and it has to be a declaration
    rather than a guess, because "which symbols are legitimately free" is a
    fact about the target that the expression cannot supply.
    """

    name: str
    definition: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a scalar parameter needs a nonempty name")
        if not isinstance(self.definition, str) or not self.definition.strip():
            raise ValueError(
                f"state what the parameter {self.name!r} is; an undeclared "
                f"scalar cannot be distinguished from an escaped binder")


@dataclass(frozen=True)
class DSLSupportBound:
    """A declared one-sided support bound: ``P(coordinate <= upper) = 1``.

    ``upper`` names a declared scalar parameter (a level of the target), never a
    number or an expression: the only use is the zero-affected-mass control of
    a threshold target, where the level sits at the right edge of the
    exposure support. A declaration, recorded and echoed; not established.
    """

    coordinate: str
    upper: str

    def __post_init__(self):
        if not isinstance(self.coordinate, str) or not self.coordinate:
            raise ValueError("a support bound names an observation coordinate")
        if not isinstance(self.upper, str) or not self.upper:
            raise ValueError("a support bound's upper end names a declared scalar parameter")


@dataclass(frozen=True)
class DSLModelDeclaration:
    """User declarations, not constraints enforced by this derivation route.

    ``description`` and ``assumptions`` are echoed verbatim as supplied premises.
    No text, including a claim of certification, upgrades the verification state.
    Variables/domains are checked against the builder's actual registry.
    """
    observation: tuple[DSLVariable, ...]
    description: str
    assumptions: tuple[str, ...] = ()
    #: Structured tangent geometry. Prose cannot establish a tangent space, so
    #: an undeclared model records ``UNDECLARED`` and no downstream step may
    #: reason as if the tangent space were full. ``RESTRICTED`` is accepted as a
    #: declaration and refused as a basis for full-tangent geometry.
    tangent: str | None = None
    #: Structured regression-version declaration. ``None`` means undeclared, and
    #: an undeclared version leaves a point-evaluation target undefined as a
    #: function of the law, so no downstream step may treat it as a functional.
    #: ``"continuous"`` declares that the outcome regression admits a version
    #: continuous on a neighbourhood of the level the target evaluates it at.
    #: Declaring it does not establish it; it is recorded as an open condition.
    regression_version: str | None = None
    #: Externally supplied objects that do not vary with the law.
    fixed_functions: tuple = ()
    #: Scalars the target is indexed by (a dose level, a shift size).
    scalar_parameters: tuple = ()
    #: Declared one-sided support bounds (``DSLSupportBound``); empty means the
    #: exposure support is unrestricted by declaration.
    supports: tuple = ()
    #: Optional declared full-data model observed through a declared mechanism
    #: (:class:`autoeif.full_data.FullDataModel`, built with
    #: :func:`autoeif.full_data.parse_full_data`). When set,
    #: the builder's RVs are the full-data coordinates (discrete, in order) and
    #: ``observation`` lists the observed coordinates. ``None`` adds nothing to
    #: the declaration record or its hash (:func:`model_record`).
    full_data: object | None = None

    def __post_init__(self):
        object.__setattr__(self, "observation", tuple(self.observation))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "fixed_functions", tuple(self.fixed_functions))
        object.__setattr__(self, "scalar_parameters", tuple(self.scalar_parameters))
        object.__setattr__(self, "supports", tuple(self.supports))
        if not self.observation or not all(isinstance(v, DSLVariable) for v in self.observation):
            raise ValueError("declare at least one DSLVariable")
        names = [v.name for v in self.observation]
        if len(set(names)) != len(names):
            raise ValueError("observation variable names must be unique")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("declare the statistical model explicitly")
        if not all(isinstance(a, str) for a in self.assumptions):
            raise TypeError("assumptions must be strings, not proof objects")
        if self.tangent is not None and self.tangent not in (
                NONPARAMETRIC_JOINT, RESTRICTED):
            raise ValueError(
                f"unknown tangent declaration {self.tangent!r}; expected "
                f"{NONPARAMETRIC_JOINT!r} or {RESTRICTED!r}")
        if self.regression_version is not None and (
                self.regression_version != REGRESSION_VERSION_CONTINUOUS):
            raise ValueError(
                f"unknown regression-version declaration "
                f"{self.regression_version!r}; expected "
                f"{REGRESSION_VERSION_CONTINUOUS!r} or None")
        if not all(isinstance(f, DSLFixedFunction) for f in self.fixed_functions):
            raise TypeError("fixed_functions must be DSLFixedFunction records")
        declared = {v.name for v in self.observation}
        for fixed in self.fixed_functions:
            missing = [c for c in fixed.coordinates if c not in declared]
            if missing:
                raise ValueError(
                    f"{fixed.name!r} is declared a function of {missing}, which "
                    f"are not observation coordinates of this model")
        names = [f.name for f in self.fixed_functions]
        if len(set(names)) != len(names):
            raise ValueError("fixed function names must be unique")
        if not all(isinstance(q, DSLScalarParameter)
                   for q in self.scalar_parameters):
            raise TypeError("scalar_parameters must be DSLScalarParameter records")
        pnames = [q.name for q in self.scalar_parameters]
        if len(set(pnames)) != len(pnames):
            raise ValueError("scalar parameter names must be unique")
        clash = set(pnames) & declared
        if clash:
            raise ValueError(
                f"{sorted(clash)} are declared both as observation coordinates "
                f"and as scalar parameters; a coordinate is not a parameter")
        if not all(isinstance(b, DSLSupportBound) for b in self.supports):
            raise TypeError("supports must be DSLSupportBound records")
        continuous = {v.name for v in self.observation if v.continuous}
        for bound in self.supports:
            if bound.coordinate not in continuous:
                raise ValueError(
                    f"a support bound on {bound.coordinate!r}: only a continuous "
                    f"observation coordinate can carry one")
            if bound.upper not in pnames:
                raise ValueError(
                    f"a support bound's upper end must be a declared scalar "
                    f"parameter; {bound.upper!r} is not")
        if self.full_data is not None:
            from .full_data import FullDataModel

            if not isinstance(self.full_data, FullDataModel):
                raise TypeError("full_data must be an autoeif.full_data.FullDataModel "
                                "(see autoeif.full_data.parse_full_data)")
            observed = tuple(v.name for v in self.observation)
            if observed != self.full_data.observation.coordinates:
                raise ValueError("the full-data observation mechanism must map onto exactly "
                                 "the declared observation coordinates, in order")
            if any(v.continuous for v in self.observation):
                raise ValueError("observed coordinates of a declared full-data model have a "
                                 "finite declared support; declare them continuous=False")

    def tangent_geometry(self) -> str:
        return self.tangent or UNDECLARED_TANGENT

    def declared_regression_version(self) -> str:
        return self.regression_version or UNDECLARED_REGRESSION_VERSION


@dataclass(frozen=True)
class DSLReproduction:
    """Unexecuted replay instructions and optional explicitly supplied source.

    Commands are metadata only. The source snapshot is not a dependency closure;
    replay requires the recorded AutoEIF environment and imported user modules.
    """
    command: tuple[str, ...]
    working_directory: str
    source_file: Path | None = None

    def __post_init__(self):
        if isinstance(self.command, str):
            raise TypeError("command must be an argv sequence, not shell text")
        object.__setattr__(self, "command", tuple(self.command))
        if not self.command or not all(isinstance(c, str) for c in self.command):
            raise ValueError("record a nonempty argv command")
        if not isinstance(self.working_directory, str) or not self.working_directory:
            raise ValueError("record the replay working directory")


def model_record(model: DSLModelDeclaration) -> dict:
    """The declaration as a plain record. ``full_data`` appears only when
    declared (as its canonical record); a declaration without it has no such key."""
    record = asdict(model)
    record.pop("full_data", None)
    full = getattr(model, "full_data", None)
    if full is not None:
        record["full_data"] = full.to_dict()
    return record


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _bytes_hash(value):
    return hashlib.sha256(value).hexdigest()


def _ast(node):
    """Lossless structural description for supported Python DSL containers.

    No repr fallback: opaque callbacks/objects cannot acquire a misleading
    reproducible input identity. SymPy srepr is descriptive, never evaluated.
    """
    if isinstance(node, sp.Basic):
        return {"sympy_srepr": sp.srepr(node)}
    if is_dataclass(node) and type(node).__module__ == "autoeif.dsl":
        return {"type": type(node).__name__, "fields": {
            f.name: _ast(getattr(node, f.name)) for f in fields(node)
            if not f.name.startswith("_")}}
    if isinstance(node, (tuple, list)):
        return [_ast(n) for n in node]
    if node is None or type(node) in (str, int, bool, float):
        return node
    raise TypeError(f"unsupported DSL input container: {type(node).__name__}")


def _expression(expr):
    return {"text": str(expr), "sympy_srepr": sp.srepr(expr), "latex": sp.latex(expr)}



def _bind_fixed_functions(
    model,
) -> tuple[dict, tuple["DerivationCondition", ...]]:
    """Bind each declared fixed external object, and check it really is fixed.

    The check matters: "fixed" is not a label the caller gets to apply to
    whatever it likes. A fixed-reference argument depends on ``G_0`` not moving
    with ``F``, and the pipeline expresses that by leaving ``p_0`` unregistered
    so no perturbation rule touches it. If a caller declares a *registered* atom as
    fixed, the declaration contradicts what the derivation will actually do,
    and the contradiction is refused rather than recorded.

    Domination -- that the reference measure is absolutely continuous with
    respect to the selected measure -- is NOT established here. It is exactly
    the kind of premise a proof must carry, so it is recorded as an open
    condition against the declared object.
    """
    from . import density_binding, symbols
    from ._pipeline.engine import OPEN_CONDITION, DerivationCondition

    perturbed = {f.__name__ for f in symbols.perturbed_atoms()}
    registered = {cls.__name__ for cls in symbols.all_nuisance_atoms()}
    by_name = {v.name: v for v in model.observation}

    out, conditions = {}, []
    for fixed in model.fixed_functions:
        if fixed.name in perturbed or fixed.name in registered:
            raise ValueError(
                f"{fixed.name!r} is declared a fixed function, but this "
                f"derivation registers it as a perturbed/nuisance atom; it "
                f"moves with the law and the declaration is false")
        modality = tuple("continuous" if by_name[c].continuous else "discrete"
                         for c in fixed.coordinates)
        out[fixed.name] = density_binding.DensityBinding(
            name=fixed.name,
            coordinates=tuple(fixed.coordinates),
            modality=modality,
            integrated_out=(),
            role=fixed.role,
            base="declared_by_caller",
            perturbed=False,
            definition_srepr="",
            definition_str=fixed.definition,
        )
        if fixed.role == FIXED_REFERENCE_DENSITY:
            conditions.append(DerivationCondition(
                origin="declared_fixed_function", kind=OPEN_CONDITION,
                statement=(
                    f"{fixed.name} is a density with respect to the declared "
                    f"dominating measure and is absolutely continuous with "
                    f"respect to the law's corresponding (selected) measure; "
                    f"this run records the declaration and does not establish "
                    f"domination"),
                target=fixed.name,
            ))
    return out, tuple(conditions)


@contextmanager
def _fresh_registry():
    # The model snapshot omits the nuisance registry, so preserve both
    # nuisance maps explicitly as well. Clear expression caches on restoration:
    # live caller expressions retain their declarations and can safely recompute.
    from . import symbols
    old = symbols._snapshot_state()
    old_atoms = dict(symbols._NUISANCE_ATOMS)
    old_names = dict(symbols._NUISANCES_BY_NAME)
    symbols.reset_registry()
    try:
        yield
    finally:
        symbols.reset_registry()
        symbols._restore_state(old)
        symbols._NUISANCE_ATOMS.update(old_atoms)
        symbols._NUISANCES_BY_NAME.update(old_names)


def _environment():
    from ._version import __version__
    package = Path(__file__).resolve().parent
    sources = {str(p.relative_to(package)): _bytes_hash(p.read_bytes())
               for p in sorted(package.rglob("*.py"))}
    root = package.parents[1]
    git = {}
    for label, args in (("commit", ["rev-parse", "HEAD"]),
                        ("working_tree", ["status", "--porcelain"])):
        try:
            p = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                               text=True, timeout=5, check=False)
            git[label] = p.stdout.strip() if p.returncode == 0 else "unavailable"
        except (OSError, subprocess.SubprocessError):
            git[label] = "unavailable"
    return {"python": platform.python_version(), "executable": sys.executable,
            "sympy": sp.__version__, "autoeif": __version__,
            "platform": platform.platform(), "git": git,
            "python_sources_sha256": _hash(sources)}


def _identities(payload):
    keys = ("input", "declared_model", "lowered_target", "compiled_derivative",
            "candidate", "conditions", "derivation_assumptions", "regularity")
    identities = {key + "_sha256": _hash(payload[key]) if payload.get(key) is not None else None
                  for key in keys}
    identities["source_snapshot_sha256"] = payload["reproduction"]["source_sha256"]
    identities["run_binding_sha256"] = _hash(identities)
    return identities


@dataclass(frozen=True, init=False)
class DSLReport:
    """Read-only report produced by ``derive_report``; no certification setter."""
    _serialized: str
    _source: bytes | None

    def __init__(self, *args, **kwargs):
        raise TypeError("use derive_report(); reports are derived, not asserted")

    @classmethod
    def _create(cls, payload, source):
        self = object.__new__(cls)
        object.__setattr__(self, "_serialized", _json(payload))
        object.__setattr__(self, "_source", source)
        return self

    def to_dict(self):
        """Detached copy; editing it cannot promote this report's claim."""
        return json.loads(self._serialized)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"

    def to_markdown(self):
        p = self.to_dict()
        # Model prose is quoted, and structured outcomes are generated separately.
        lines = ["# DSL derivation report — verification incomplete", "",
                 f"Outcome: **{p['outcome']}**. Formal verification: **NOT_ATTEMPTED**.", "",
                 "This artifact records a symbolic candidate, not a certified EIF. "
                 "Hashes bind recorded objects; they do not prove mathematical claims.", "",
                 "## Declared input and model", "", "```json",
                 json.dumps({"model": p["declared_model"], "input": p["input"]},
                            ensure_ascii=False, indent=2), "```", "",
                 "Model descriptions and supplied assumptions are user declarations. "
                 "Only observation names and continuous/discrete domains were checked. "
                 "The symbolic route uses the unrestricted joint-density model; "
                 "restrictions in the description are not enforced or proved.", ""]
        for title, key in (("Lowered target", "lowered_target"),
                           ("Compiled functional derivative (symbolic compiler; not proved in Lean)", "compiled_derivative"),
                           ("Actual candidate expression", "candidate")):
            lines.extend(["## " + title, ""])
            if p[key] is None:
                lines.extend(["Not produced.", ""])
            else:
                lines.extend(["$$", p[key]["latex"], "$$", "", "```text", p[key]["text"], "```", ""])
        lines.extend(["## Conditions and regularity", "", "```json",
                      json.dumps({"conditions": p["conditions"], "derivation_assumptions": p["derivation_assumptions"],
                                  "regularity": p["regularity"],
                                  "claim": p["eif_claim"]}, ensure_ascii=False, indent=2), "```", "",
                      "Open conditions are obligations, not established obstructions. "
                      "A singular candidate does not by itself prove that the target has no EIF.", ""])
        # Rendered only when the encoding carried obligations; a report
        # whose IR needs none has no such section.
        _vir = p.get("verification_ir") or {}
        if _vir.get("identification_obligations"):
            lines.extend([
                "## Identification obligations carried by the encoding", "",
                "```json",
                json.dumps(_vir["identification_obligations"],
                           ensure_ascii=False, indent=2), "```", "",
                "These are conditions without which the encoded nodes do not "
                "denote anything at all -- positivity/overlap at a fixed event "
                "level, integrability against a modified measure, domination "
                "under a shift. Translating the candidate into canonical IR "
                "records them; it does not discharge them, and this run has "
                "not discharged them either.", ""])
        # The adjudication of the TARGET and every open
        # condition recorded (denominators, positivity, prose identification).
        if p.get("adjudication"):
            adj = p["adjudication"]
            lines.extend([
                "## Identification adjudication", "",
                f"Verdict: **{adj['verdict']}**; identification: `{adj['identification']}`; "
                f"search complete: `{adj['search_complete']}`.", "",
                f"> {adj['structural_reason']}", ""])
            if adj.get("witness"):
                lines.extend(["```json", json.dumps(adj["witness"], ensure_ascii=False, indent=2),
                              "```", ""])
        if p.get("open_conditions"):
            lines.extend(["## Open conditions (recorded, not discharged)", ""])
            lines.extend(f"- [{c.get('kind')}] {c.get('statement')}" for c in p["open_conditions"])
            lines.append("")
        # Rendered only when a statement exists; a report without one has
        # no such section.
        if p.get("nonregularity_statement"):
            st = p["nonregularity_statement"]
            lines.extend([
                "## Nonregularity statement about the TARGET", "", "```json",
                json.dumps(st, ensure_ascii=False, indent=2), "```", "",
                "This is a separate axis from the claim above. It was selected by the "
                "DECLARED model together with either a RECOGNISED target shape read off "
                "the lowered target or, when no template shape is recognised, the "
                "singular part of the compiled derivative (Theorem C of "
                "docs/nonregularity.md §12, with its hypothesis (D) open); a singular "
                "candidate alone never selects it. See "
                "`selected_by`. It does not "
                "change `eif_claim`, `outcome`, `formal_status` or `certified_eif`, and "
                "it is not a Lean certificate: its listed hypotheses are OPEN conditions "
                "this run recorded, not conditions this run discharged.", ""])
        lines.extend([
                      "## Proof scope", "", "```json",
                      json.dumps(p["proof_scope"], ensure_ascii=False, indent=2), "```", "",
                      "No centering, square-integrability, derivative representation, tangent "
                      "membership, efficiency or nonregularity theorem is established by this route. "
                      "No Lean kernel or axiom audit ran. The scope's audit FAIL means not established, "
                      "not that an executed audit found a bad axiom.", ""])
        if p["error"]:
            lines.extend(["## Failure", "", "```json", json.dumps(p["error"], indent=2), "```", ""])
        lines.extend(["## Identity and reproduction", "", "```json",
                      json.dumps({"identities": p["identities"], "reproduction": p["reproduction"],
                                  "environment": p["environment"]}, ensure_ascii=False, indent=2), "```", "",
                      "Reproduction commands are unexecuted metadata. A copied input source is "
                      "not a self-contained dependency bundle. Replay needs its original imported "
                      "modules and the recorded environment.", ""])
        return "\n".join(lines)

    def compare_replay(self, other: "DSLReport"):
        """Compare recorded objects, never certify either run."""
        left, right = self.to_dict(), other.to_dict()
        changed = [k for k in left["identities"]
                   if left["identities"][k] != right["identities"][k]]
        return {"same_recorded_objects": not changed and left["outcome"] == right["outcome"],
                "changed_identities": changed, "certified_eif": False}

    def write_bundle(self, directory):
        """Write into a NEW directory; never overwrite existing user artifacts."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        files = {"report.json": self.to_json().encode(),
                 "report.md": self.to_markdown().encode()}
        if self._source is not None:
            files["input.py"] = self._source
        for name, contents in files.items():
            (path / name).write_bytes(contents)
        manifest = {"schema": "autoeif.dsl_derivation_bundle.v1",
                    "kind": "DERIVATION_RECORD_NOT_PROOF_CERTIFICATE",
                    "files": {name: _bytes_hash(data) for name, data in files.items()},
                    "identities": self.to_dict()["identities"]}
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return path


class _AdjudicationStop(Exception):
    """Internal: the adjudicator stopped the report before lowering."""


def derive_report(build: Callable[[], Estimand], *, model: DSLModelDeclaration,
                  reproduction: DSLReproduction) -> DSLReport:
    """Derive a fresh explicit DSL input and retain a truthful report on failure.

    ``build`` must declare its RVs/nuisances during the call, not close over
    prebuilt objects. It returns the target, never a candidate or success flag.
    No model prose, assumption text or supplied command is executed/interpreted.
    Numerical/formal verification is NOT_ATTEMPTED in this route.
    """
    if not isinstance(model, DSLModelDeclaration) or not isinstance(reproduction, DSLReproduction):
        raise TypeError("model and reproduction require their typed declarations")
    if not callable(build):
        raise TypeError("build must be a Python callable returning an Estimand")
    source = None
    payload = {"schema": "autoeif.dsl_derivation_report.v1", "outcome": "FAILED",
               "input": None, "declared_model": model_record(model), "lowered_target": None,
               "compiled_derivative": None, "candidate": None, "conditions": [], "derivation_assumptions": [],
               "regularity": None, "eif_claim": "NOT_PRODUCED",
               "nonregularity_statement": None, "error": None,
               "numerical_status": "NOT_ATTEMPTED", "formal_status": "NOT_ATTEMPTED",
               "certified_eif": False, "proof_scope": ProofScope().to_dict(),
               "verification_ir": {"status": "NOT_ATTEMPTED"},
               "environment": _environment(),
               "reproduction": {"command": list(reproduction.command),
                                "working_directory": reproduction.working_directory,
                                "command_executed": False, "source_sha256": None,
                                "source_correspondence": "NOT_VERIFIED"}}
    stage = "input_source"
    try:
        if reproduction.source_file is not None:
            source = Path(reproduction.source_file).read_bytes()
            payload["reproduction"]["source_sha256"] = _bytes_hash(source)
        with _fresh_registry():
            from . import derive, symbols
            from ._pipeline.compiler import check_closed_target, lower
            from ._pipeline.engine import gateaux_diff, obligation_scope
            stage = "input_construction"
            target = build()
            if type(target) is not Estimand:
                raise TypeError("report route supports an explicit Estimand only")
            nuisance_defs = list(symbols.all_nuisance_atoms().values())
            observed = [{"name": rv.name, "continuous": symbols.is_continuous(rv)}
                        for rv in symbols.all_rvs()]
            payload["input"] = {"estimand": _ast(target), "nuisances": [_ast(n) for n in nuisance_defs],
                                "actual_observation": observed}
            stage = "model_validation"
            full = getattr(model, "full_data", None)
            if full is not None:
                if observed != [{"name": n, "continuous": False} for n in full.coordinates]:
                    raise ValueError("with a declared full-data model the built DSL registry must "
                                     "declare exactly the full-data coordinates, in order, as "
                                     "discrete RVs")
            elif observed != [asdict(v) for v in model.observation]:
                raise ValueError("declared observation order/names/domains do not match the built DSL registry")
            # Declaration validation completes before adjudication: a fixed
            # function that moves with the law is refused at model_validation.
            payload["tangent_geometry"] = model.tangent_geometry()
            fixed_bindings, fixed_conditions = _bind_fixed_functions(model)
            payload["fixed_functions"] = [b.to_json() for b in fixed_bindings.values()]
            payload["scalar_parameters"] = [
                {"name": q.name, "definition": q.definition}
                for q in model.scalar_parameters]
            # Adjudicate the TARGET before anything is lowered or
            # differentiated; the record never reads a candidate.
            stage = "adjudication"
            from .adjudication import (
                NOT_IDENTIFIED,
                WITNESS_REPLAY_FAILED,
                adjudicate_dsl,
                candidate_route_limitation,
                merge_open_conditions,
            )
            adjudication = adjudicate_dsl(target, model)
            payload["adjudication"] = adjudication.to_dict()
            if adjudication.verdict in (NOT_IDENTIFIED, WITNESS_REPLAY_FAILED):
                payload["outcome"] = ("ADJUDICATED_REFUSAL" if adjudication.verdict == NOT_IDENTIFIED
                                      else "WITNESS_REPLAY_FAILED")
                payload["open_conditions"] = list(adjudication.open_conditions)
                raise _AdjudicationStop()
            limitation = candidate_route_limitation(adjudication, full)
            if limitation:
                raise NotImplementedError(limitation)
            stage = "lowering"
            with obligation_scope():
                lowered = lower(target.expr)
                payload["lowered_target"] = _expression(lowered)
                check_closed_target(lowered)
                stage = "functional_differentiation"
                derivative = gateaux_diff(lowered)
                payload["compiled_derivative"] = _expression(derivative)
            stage = "candidate_derivation"
            result = derive(target)
            # a declared restricted tangent space is not applied by this route.
            from . import _note_restricted_model
            result = _note_restricted_model(result, model)
            payload["candidate"] = _expression(result.raw)
            payload["conditions"] = [
                {f.name: (_expression(value) if isinstance(value, sp.Basic) else value)
                 for f in fields(c) for value in (getattr(c, f.name),)}
                for c in tuple(result.conditions) + fixed_conditions]
            payload["derivation_assumptions"] = list(result.assumptions or ())
            payload["open_conditions"] = list(merge_open_conditions(
                adjudication.open_conditions, getattr(result, "open_condition_records", ())))
            payload["regularity"] = result.regularity.to_json() if result.regularity else None
            payload["eif_claim"] = result.eif_claim
            # A SEPARATE AXIS. The nonregularity statement is about the TARGET
            # under the DECLARED model; it is selected by that declaration plus
            # either a recognised target shape read off the LOWERED TARGET or,
            # when none is recognised, the singular part of the compiled
            # derivative (Theorem C); a singular candidate alone never selects
            # it. It deliberately leaves eif_claim, outcome, formal_status and
            # certified_eif alone.
            from .nonregularity import recognise
            statement = recognise(model=model, lowered=lowered,
                                  regularity=result.regularity,
                                  candidate=result.raw)
            payload["nonregularity_statement"] = (
                statement.to_json() if statement is not None else None)
            payload["outcome"] = "DERIVED_UNVERIFIED"
            # Reuse the closed verification IR when supported. Its successful
            # translation is only an encoding fact and never upgrades proof_scope.
            from .density_binding import seal
            from .ir import UnsupportedConstruct, candidate_hash, from_sympy
            from .ir import obligations as ir_obligations
            # The generated density heads this derivation made for itself
            # (f_X_R, f_R, f_A_L, ...) are admitted by their recorded binding,
            # never by name. The sealed table travels with the IR so a proof
            # can show WHICH definitions it was carried out against; encoding
            # remains an encoding fact and never upgrades proof_scope.
            bindings = dict(getattr(result, "density_bindings", {}) or {})
            for name, binding in fixed_bindings.items():
                if name in bindings:
                    raise ValueError(
                        f"{name!r} is declared a fixed function but the "
                        f"derivation generated a density head of the same "
                        f"name; one symbol cannot be both fixed and perturbed")
                bindings[name] = binding
            payload["density_bindings"] = seal(bindings)
            try:
                ir = from_sympy(result.raw,
                                nuisance_names=tuple(n.name for n in nuisance_defs),
                                param_names=tuple(q.name for q in
                                                  model.scalar_parameters),
                                density_bindings=bindings)
                # Some IR nodes are not even DEFINED without a side condition:
                # EventCondExp needs positivity/overlap at the fixed level,
                # ModifiedMeasureIntegral needs integrability against the
                # modified measure and domination under any shift. The nodes
                # carry those statements; they are surfaced here as OPEN --
                # encoding never discharges an obligation.
                payload["verification_ir"] = {"status": "ENCODED_NOT_VERIFIED",
                    "serialization": ir.serialize(), "candidate_sha256": candidate_hash(ir),
                    "density_table_sha256": payload["density_bindings"]["table_sha256"],
                    "identification_obligations": list(ir_obligations(ir)),
                    "identification_obligations_discharged": False}
            except UnsupportedConstruct as exc:
                payload["verification_ir"] = {"status": "UNSUPPORTED", "reason": str(exc)}
    except _AdjudicationStop:
        pass
    except Exception as exc:
        payload["outcome"] = "FAILED"
        payload["error"] = {"stage": stage, "exception_type": type(exc).__module__ + "." + type(exc).__name__,
                            "message": str(exc), "traceback": traceback.format_exc()}
    payload["identities"] = _identities(payload)
    return DSLReport._create(payload, source)
