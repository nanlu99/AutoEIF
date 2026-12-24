"""Run one benchmark case through every layer and score it.

The scoring rule, in one place so it cannot drift between families:

* a **negative** case passes iff AutoEIF declines, or returns a formula while
  explicitly flagging that the pathwise/tangent argument is unverified. A
  confident formula with no such flag on a parameter the literature says has no
  valid pathwise argument is ``CRITICAL_FALSE_ACCEPT`` — the worst outcome in
  the corpus, worse than crashing.
* a **positive** case passes at ``PASS_REFERENCE_MATCH`` only on symbolic
  equality (level A), at ``PASS_EQUIVALENT_FORM`` on levels B or C, and
  otherwise records what actually happened: agreeing numerically but not
  symbolically is ``REPRESENTATION_FAILURE`` when the numbers agree, and
  ``REFERENCE_MISMATCH`` when they do not.
* a positive case that DECLARES its restricted model
  (``CaseDefinition.restricted_model``) is also compared with the projection of
  its reference onto the declared tangent space (layer 4R,
  ``restricted.py``); only identities on every law of the declared model over
  the declared support earn ``PASS_RESTRICTED_TANGENT_EQUIVALENT`` at level B,
  with tangent scope DECLARED. Every other case is scored without layer 4R.

That last distinction is the one that matters most, and it is only
decidable because the numerical layer is independent of the symbolic one.
"""
from __future__ import annotations

import importlib
import inspect
import json
import time
import traceback
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Tuple

import sympy as sp

from autoeif.identities.expectation_recognition import _expansion_terms

from . import compare as cmp_mod
from .case import CaseDefinition, ContinuousNumericPlan, NumericPlan, SymbolicPlan
from .dgp import (
    mean_zero_residual,
    second_moment,
    von_mises_point_mass,
)
from .first_variation import reference_affine, reference_point_mass
from .instrument import expression_size, profile_dsl_estimand
from .schema import BenchmarkRow
from .status import (
    ComparisonStatus,
    EntrySurface,
    EquivalenceLevel,
    ExpectedBehavior,
    FormalStatus,
    NumericalStatus,
    Severity,
)

__all__ = ["CaseResult", "run_case", "load_case"]


@dataclass
class CaseResult:
    benchmark_id: str
    severity: Severity
    equivalence_level: EquivalenceLevel
    comparison_status: ComparisonStatus
    numerical_status: NumericalStatus
    formal_status: FormalStatus
    entry_surface: str
    runtime_seconds: float = 0.0
    derivation_seconds: float = 0.0
    raw_output: str = ""
    normalized_output: str = ""
    latex_output: str = ""
    expression_size: Dict[str, int] = field(default_factory=dict)
    profile: Dict[str, Any] = field(default_factory=dict)
    comparison: Dict[str, Any] = field(default_factory=dict)
    numerical: Dict[str, Any] = field(default_factory=dict)
    reference_selfcheck: str = "NOT_ATTEMPTED"
    #: AutoEIF's own verdict word, verbatim, when the typed surface was used.
    #: Recorded separately from the benchmark's severity so the report can show
    #: where the two disagree — e.g. AutoEIF saying
    #: ``CANDIDATE_NOT_EFFICIENT_FOR_MODEL`` on a case the literature says is
    #: fine, or saying nothing at all on a case the literature says is invalid.
    autoeif_verdict: str = ""
    autoeif_route: str = ""
    tangent_status: str = ""
    #: The complete-basis restricted-model efficiency status of the typed
    #: pipeline result (``autoeif.failure_taxonomy.restricted_efficiency_status``);
    #: ``""`` when no typed pipeline ran. A NUMERICALLY_VERIFIED_ONLY verdict on a
    #: restricted tangent is a counted success only when this is ``PASS``.
    restricted_efficiency_status: str = ""
    #: What the derivation depended on and under which measures, as produced by
    #: ``EIFResult.dependency_contract``. Recorded per case so the corpus can
    #: report contract availability rather than only formula agreement: a
    #: measurement that says a formula matched, while saying nothing about what
    #: the formula is a function of, is a weaker claim than it looks.
    dependency_contract: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: str = ""
    traceback: str = ""
    notes: List[str] = field(default_factory=list)
    #: Four questions that a single severity word runs together, recorded apart.
    #:
    #: ``formula_agreement``        does the returned formula match the published one?
    #: ``derivation_justification`` is the *argument* that produced it sound here?
    #: ``numerical_evidence``       did the independent falsifier agree?
    #: ``formal_certification``     is there a kernel-checked certificate?
    #:
    #: A case can have a correct formula and an unsupported justification (a
    #: correct EIF for a parameter whose usual point-mass argument does not
    #: apply); one severity word would hide that. These four can disagree, and
    #: when they do the disagreement is the finding.
    adjudication: Dict[str, Any] = field(default_factory=dict)
    #: Evidence behind ``formal_status`` when the formal lane ran: the
    #: pipeline verdict, route, Lean result (status, axioms, bindings) and the
    #: resolved proof scope. Empty in ordinary runs, which never attempt it.
    formal: Dict[str, Any] = field(default_factory=dict)
    #: Wall seconds per phase, so a budget overrun can be attributed: ``derive``
    #: (the derivation, EXCLUDING ``contract``; the two add up to
    #: ``derivation_seconds``), ``contract`` (``EIFResult.dependency_contract``
    #: on the DSL surface; ``None`` where it is computed inside
    #: ``pipeline.run``), ``compare`` (layers 1-3, with any representation
    #: witness), ``numeric`` (layers 4-5), and the display-only ``normalise``
    #: and ``profile``, which run after the verdict. ``None`` = did not run.
    phase_seconds: Dict[str, Optional[float]] = field(default_factory=dict)
    #: Length of the untruncated printed candidate; ``raw_output`` keeps at most
    #: 20000 characters of it.
    raw_output_chars: int = 0
    #: Layer 4R: the restricted-tangent comparison record
    #: (``restricted.restricted_comparison``), for a case that declares its
    #: restricted model. Empty -- and then absent from :meth:`to_dict`, so the
    #: row carries no layer-4R field -- for every other case.
    restricted_comparison: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        for k in ("severity", "equivalence_level", "comparison_status",
                  "numerical_status", "formal_status"):
            d[k] = getattr(self, k).value
        if not d.get("restricted_comparison"):
            d.pop("restricted_comparison", None)
        return d


def load_case(row: BenchmarkRow) -> CaseDefinition:
    """Import the case module named by the manifest and return its ``CASE``."""
    module_name = row.case_module
    if module_name.endswith(".py"):
        module_name = module_name[:-3].replace("/", ".")
    mod = importlib.import_module(module_name)
    case_def = getattr(mod, "CASE", None)
    if case_def is None:
        raise AttributeError(f"{module_name} defines no module-level CASE")
    if case_def.benchmark_id != row.benchmark_id:
        raise ValueError(
            f"{module_name}: CASE.benchmark_id {case_def.benchmark_id!r} does "
            f"not match manifest id {row.benchmark_id!r}"
        )
    return case_def


# --------------------------------------------------------------- derivation


def _derive(case_def: CaseDefinition, repo_root,
            formal: bool = False) -> Dict[str, Any]:
    """Ask AutoEIF, through a public surface only. Never touches internals."""
    out: Dict[str, Any] = {
        "expr": None, "raw_text": "", "latex": "", "assumptions": [],
        "warnings": [], "error": "", "traceback": "", "seconds": 0.0,
        "refused": False, "formal": None,
        # Default, overwritten by whichever surface runs. A case whose input is
        # not expressible has no derivation and therefore no contract; it must
        # say that, rather than leave an empty dict that a reader could take
        # for "nothing depended on P".
        "dependency_contract": {
            "available": False,
            "reason": "no derivation ran: the estimand has no public entry surface",
        },
    }
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if case_def.surface == EntrySurface.TYPED_SPEC:
                out.update(_derive_typed_spec(case_def, repo_root,
                                              skip_formal=not formal))
            elif case_def.surface in (EntrySurface.DSL, EntrySurface.MDP):
                out.update(_derive_dsl(case_def))
                # The lift tries every typed kind against every case (the MDP
                # rows too); a refusal is recorded with its reason.
                if formal:
                    out["lift"] = _lift_for_formal(case_def, out, repo_root)
            else:
                out["refused"] = True
                out["error"] = case_def.unsupported_reason
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
            obstruction = getattr(exc, "obstruction", None)
            from autoeif.path_admissibility import PathAdmissibilityError

            if isinstance(exc, PathAdmissibilityError) and obstruction is not None:
                # A stated, typed refusal: the requested path leaves the model.
                # Not a crash, so no traceback; the record carries the reason.
                out["path_obstruction"] = obstruction.to_dict()
                out["dependency_contract"] = {
                    "available": False,
                    "reason": ("no derivation ran: AutoEIF refused the point-mass "
                               f"path before differentiating ({obstruction.kind})"),
                }
            else:
                out["traceback"] = traceback.format_exc()
            # An exception on a negative case may be exactly the right answer;
            # the scorer decides, not this function.
            out["refused"] = True
        out["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    out["seconds"] = time.perf_counter() - t0
    return out


def _derive_typed_spec(case_def: CaseDefinition, repo_root,
                       skip_formal: bool = True) -> Dict[str, Any]:
    """The typed surface: ``ProblemSpec`` → ``pipeline.run``.

    The only surface that also reaches AutoEIF's own independent falsifier and
    the Lean layer, which is why the manifest records the surface per case: the
    three surfaces buy materially different guarantees, and a report that said
    only "AutoEIF derived it" would hide that.

    ``skip_formal`` defaults to True because a Lean certificate takes minutes;
    the formal layer is run separately.
    """
    import json

    from autoeif.pipeline import Verdict, run
    from autoeif.spec import ProblemSpec

    path = repo_root / case_def.spec_path
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    result = run(spec, skip_formal=skip_formal,
                 project_onto_tangent=case_def.project_onto_tangent,
                 artifact_dir=repo_root / "benchmarks" / "literature_eif"
                 / "results" / "_artifacts" / case_def.benchmark_id)
    expr = result.candidate_sympy
    return {
        "expr": expr,
        "raw_text": str(expr) if expr is not None else "",
        "latex": result.candidate_latex or "",
        "assumptions": list(result.assumptions or ()),
        "pipeline_result": result,
        "verdict": result.verdict,
        # A derivation that failed, or a candidate the pipeline itself says is
        # not efficient for the declared model, is a refusal — not a formula to
        # be scored against the paper.
        "refused": result.verdict in (Verdict.DERIVATION_FAILED,),
        "error": result.error or "",
        "warnings_extra": list(result.warnings or []),
        "route": result.route,
        "route_unsupported_reason": result.route_unsupported_reason,
        "dependency_contract": dict(getattr(result, "dependency_contract", {}) or {}),
    }


def _derive_dsl(case_def: CaseDefinition) -> Dict[str, Any]:
    import autoeif

    bundle = case_def.build()
    from autoeif.nonregular_target import NonregularTargetError

    try:
        result = autoeif.derive(
            bundle.estimand,
            nuisances=bundle.nuisances or None,
            identities=bundle.identities or None,
            **({"model": bundle.model} if getattr(bundle, "model", None) is not None else {}),
        )
    except NonregularTargetError as exc:
        # A stated, typed refusal about the TARGET in the declared model, raised
        # before anything was differentiated: no traceback, and the record is
        # bound to THIS run's lowering and to THIS bundle's declaration.
        return {"refused": True, "error": f"NonregularTargetError: {exc}",
                "bundle": bundle,
                "target_obstruction": _nonregular_record(exc.obstruction, bundle),
                "dependency_contract": {
                    "available": False,
                    "reason": ("no derivation ran: AutoEIF declined the target in the "
                               f"declared model before differentiating ({exc.obstruction.kind})")}}
    reg = getattr(result, "regularity", None)
    timings: Dict[str, float] = {}
    out: Dict[str, Any] = {
        "expr": result.raw,
        "raw_text": str(result.raw),
        "latex": _safe(result.to_latex),
        "assumptions": list(result.assumptions or []),
        "eif_result": result,
        "bundle": bundle,
        # Whether the returned expression is an element of L2(P) at all. A
        # surviving Dirac in a continuous coordinate means it is not, and the
        # benchmark must not read such an object as an EIF whatever else it
        # scores.
        "regularity_status": getattr(reg, "status", "") or "",
        "is_l2_candidate": getattr(reg, "is_l2_candidate", True),
        "conditions": tuple(getattr(result, "conditions", ()) or ()),
        # What the derivation depended on and under which measures, so a
        # measured row reports what the formula is a function of.
        "dependency_contract": _timed(timings, "contract", _contract_of, result),
        "target_obstruction": _target_obstruction_record(result),
    }
    out["contract_seconds"] = timings["contract"]
    return out


def _timed(timings: Dict[str, float], name: str, fn, *args):
    """``fn(*args)``, recording its wall seconds as ``timings[name]``."""
    t0 = time.perf_counter()
    try:
        return fn(*args)
    finally:
        timings[name] = time.perf_counter() - t0


def _nonregular_record(ob, bundle) -> Dict[str, Any]:
    """AutoEIF's point-evaluation nonregularity statement, with its two bindings
    checked against THIS run: the lowering of this bundle's estimand and this
    bundle's declared model."""
    from autoeif._pipeline.compiler import lower
    from autoeif.exceptional_law import _alpha_sha
    from autoeif.nonregular_target import model_sha256

    rec = ob.to_dict()
    try:
        rec["bound_to_run_target"] = (
            _alpha_sha(lower(bundle.estimand.expr)) == rec.get("target_sha256"))
    except Exception:                                   # pragma: no cover - guard
        rec["bound_to_run_target"] = False
    rec["bound_to_declared_model"] = (
        getattr(bundle, "model", None) is not None
        and model_sha256(bundle.model) == rec.get("model_sha256"))
    return rec


def _target_obstruction_record(result) -> Dict[str, Any]:
    """AutoEIF's exceptional-law statement, with its binding to THIS run checked.

    The statement carries the hash of the lowering it was recognised from; it
    counts only if that is the lowering this derivation differentiated.
    """
    ob = getattr(result, "target_obstruction", None)
    if ob is None:
        return {}
    from autoeif.exceptional_law import _alpha_sha

    rec = ob.to_dict()
    lowered = getattr(result, "lowered", None)
    rec["bound_to_run_target"] = (lowered is not None
                                  and _alpha_sha(lowered) == rec.get("target_sha256"))
    return rec


def _case_identities(sym: SymbolicPlan, derived: Dict[str, Any], row) -> List[Any]:
    """The case's declared identities, factories resolved against THIS run.

    A factory receives the DSL derivation's density bindings and the bundle's
    own estimand and nuisances; every resulting identity must pass
    :func:`compare.assert_generic` against the case's id and short name (the
    tempting smuggle is the case's own symbol), as ``SymbolicPlan`` promises.
    """
    res, bundle = derived.get("eif_result"), derived.get("bundle")
    context = {"density_bindings": dict(getattr(res, "density_bindings", {}) or {}),
               "nuisances": tuple(getattr(bundle, "nuisances", ()) or ()),
               "estimand": getattr(bundle, "estimand", None)}
    out: List[Any] = []
    for item in sym.extra_identities:
        ident = (item.build(context) if isinstance(item, cmp_mod.IdentityFactory) else item)
        cmp_mod.assert_generic(ident, [row.benchmark_id, getattr(row, "short_name", "")])
        out.append(ident)
    return out


def _lift_for_formal(case_def: CaseDefinition, derived: Dict[str, Any],
                     repo_root) -> Dict[str, Any]:
    """Formal lane only: reach Lean from a DSL or MDP case through a SEMANTIC lift.

    `autoeif.lift` accepts a DSL estimand as a typed kind only if its structure,
    its lowered functional and -- after both derivations -- its candidate agree
    with the typed kind's (see that module). The typed pipeline's certificate is
    then about this case's functional. A refusal at any step leaves the case
    without a Lean route, with the step's reason; nothing is lifted by name.
    """
    from autoeif.lift import (
        LiftRefused,
        align_candidates,
        check_density_table_binding,
        lift_dsl_estimand,
        run_lifted,
    )

    res, bundle = derived.get("eif_result"), derived.get("bundle")
    if res is None or bundle is None:
        return {"lifted": False, "reason": "no DSL derivation to lift"}
    try:
        lift = lift_dsl_estimand(bundle.estimand,
                                 density_bindings=dict(res.density_bindings or {}))
        # The certificate's densityTableSha must be the recomputed table digest;
        # an empty or mismatched binding leaves the case without a Lean route.
        check_density_table_binding(lift, dict(res.density_bindings or {}))
    except LiftRefused as exc:
        return {"lifted": False, "reason": str(exc)}
    pres = run_lifted(lift, skip_formal=False,
                      artifact_dir=repo_root / "benchmarks" / "literature_eif"
                      / "results" / "_artifacts" / case_def.benchmark_id)
    align = align_candidates(lift, res.raw, dict(res.density_bindings or {}),
                             pres.candidate_sympy)
    return {"lifted": True, "spec": lift.spec_dict, "checks": list(lift.checks),
            "alignment": align, "pipeline_result": pres}


def _restricted_efficiency_status(pres) -> str:
    """The pipeline result's complete-basis status, read without rendering it."""
    from autoeif.failure_taxonomy import restricted_efficiency_status

    numerical, tangent = getattr(pres, "numerical", None), getattr(pres, "tangent", None)
    return restricted_efficiency_status({
        "numerical_verification": (
            {"restricted_model_efficiency":
             dict(getattr(numerical, "restricted_model_efficiency", None) or {})}
            if numerical is not None else None),
        "tangent_verification": ({"is_full": getattr(tangent, "is_full", None)}
                                 if tangent is not None else None),
    })


def _contract_of(result) -> Dict[str, Any]:
    """The result's dependency-and-measure contract, or an explicit absence.

    A derivation that produced no contract must say so rather than present an
    empty dict that reads like "nothing depends on P".
    """
    getter = getattr(result, "dependency_contract", None)
    if getter is None:
        return {"available": False, "reason": "result exposes no contract"}
    try:
        return dict(getter())
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _safe(fn) -> str:
    try:
        return fn()
    except Exception as exc:  # a formatter crash must not lose the formula
        return f"<{type(exc).__name__}: {exc}>"



# Display can defer much sooner than the production recogniser: retaining its
# raw text does not push any work into subsequent comparison/acceptance passes.
_DISPLAY_EXPANSION_LIMIT = 4096


def _normalised_text(expr: sp.Expr, fallback: str) -> str:
    """A readable rendering of the candidate, obtained without risking the run.

    ``sympy.simplify`` is not safe to call on these expressions. It can
    take minutes on an MDP candidate to produce a 21-operation result, can make
    the expression *worse* by reintroducing integrals, and can exhaust the
    recursion limit.

    Operation count alone misses products of sums whose polynomial expansion
    is enormous. Reuse the recogniser's saturating term estimate before
    ``together`` and on its numerator/denominator before ``cancel``. Exceeding
    either display budget retains raw text with the reason in this field only;
    it must not fall through to ``simplify`` and repeat the same expansion.
    This is a work estimate, not a hard wall-clock bound on SymPy algorithms.
    Small expressions keep their plain rendering byte for byte. No verdict
    depends on this display field.
    """
    def skipped(reason: str) -> str:
        return (f"<display normalisation skipped: {reason}; raw output follows>\n"
                + fallback)[:20000]

    size = expression_size(expr)
    if size["ops"] < 0:
        return skipped("operation count unavailable")
    if size["ops"] > 4000:
        return skipped("operation count exceeds 4000")
    for label, fn, max_ops in (
        ("cancel_together", sp.cancel, 4000),
        ("simplify", sp.simplify, 120),
    ):
        if size["ops"] < 0 or size["ops"] > max_ops:
            continue
        try:
            target = expr
            if label == "cancel_together":
                limit = _DISPLAY_EXPANSION_LIMIT
                reason = f"expansion estimate exceeds {limit} terms"
                if _expansion_terms(expr, limit) > limit:
                    return skipped(reason)
                target = sp.together(expr)
                if any(_expansion_terms(part, limit) > limit
                       for part in target.as_numer_denom()):
                    return skipped(reason)
            return str(fn(target))[:20000]
        except Exception:
            continue
    return fallback


# ------------------------------------------------------------------ layer 4/5

#: Numeric-layer fast paths. Both are semantics-preserving (see
#: :func:`_point_value` and the ``phi_auto`` memo in :func:`_numeric_layer`);
#: they are module switches so a test can compute the reference behaviour with
#: them off and compare.
_XREPLACE_FAST_PATH = True
_PHI_AUTO_MEMO = True

#: Key types for which ``subs`` is not an exact-node replacement even when no
#: key is nested in another: ``Derivative`` also matches canonically equal and
#: lower-order derivatives of the same expression, ``Subs`` re-points its
#: variables, ``exp`` combines with powers (``exp(2*x)`` from ``exp(x)``), and
#: ``Piecewise`` is rebuilt (and re-evaluated) whenever ``subs`` passes through it.
_SUBS_PATTERN_KEYS = (sp.Derivative, sp.Subs, sp.exp, sp.Piecewise)


def _safe_xreplace_keys(keys) -> bool:
    """Is ``expr.xreplace(m)`` the same substitution as ``expr.subs(m, simultaneous=True)``?

    ``keys`` are the maximal statistical atoms of the expression
    (:func:`compare.atoms_of`): free-standing symbols and whole function /
    integral / sum nodes. ``xreplace`` replaces exactly those nodes, top-down.
    Simultaneous ``subs`` replaces each key in turn (largest first) by a
    placeholder and only then the placeholders by the values; for exact-node
    keys this is the same replacement unless one key occurs INSIDE another
    (``f(x)`` and ``x``; an integral and its bound variable), where the two
    disagree on which occurrence wins. Such pairs, and the key types whose
    ``subs`` matching is not exact-node (:data:`_SUBS_PATTERN_KEYS`, integrals
    or sums with a two-entry limit, which ``subs`` rewrites in passing), send
    the caller to the original ``subs``.
    """
    keys = list(keys)
    for key in keys:
        if not isinstance(key, sp.Basic) or isinstance(key, _SUBS_PATTERN_KEYS):
            return False
        if key.is_Add or key.is_Mul or key.is_Pow:
            return False
        limits = getattr(key, "limits", None)
        if limits is not None and any(len(lim) == 2 for lim in limits):
            return False
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a.has(b) or b.has(a):
                return False
    return True


def _point_value(expr: sp.Expr, mapping: Dict[sp.Basic, sp.Expr], fast: bool) -> sp.Expr:
    """``sp.simplify`` of ``expr`` with every key of ``mapping`` replaced by its value.

    The reference computation is ``sp.simplify(expr.subs(mapping,
    simultaneous=True))``. When ``fast`` (the caller checked
    :func:`_safe_xreplace_keys`) the replacement is done by ``xreplace``
    instead -- one traversal rather than one per key -- and its result is kept
    only when it is an exact ``Rational``: both routes then denote the same exact
    number. Anything else (a symbol left over, ``zoo``, ``nan``, a radical) is
    recomputed by the reference route, so every non-rational outcome, message
    and exception is exactly the original one (a leftover that is not a number
    goes there without being simplified twice).
    """
    if fast:
        replaced = expr.xreplace(mapping)
        if replaced.is_number:
            val = sp.simplify(replaced)
            if val.is_Rational:
                return val
    return sp.simplify(expr.subs(mapping, simultaneous=True))


def _obs_key(obs) -> Tuple[Tuple[str, Any], ...]:
    """Hashable key of one support point (``FiniteLaw`` yields coordinates in order)."""
    return tuple(obs.items())


def _atom_values(plan: NumericPlan, law, obs, atoms):
    """Call a case's ``atom_values`` hook, with or without the atom set.

    Two arities are supported on purpose. A case that knows its own formula can
    write ``atom_values(law, obs)`` and return a literal dictionary — the
    clearest thing to read for a small case. A case that would rather interpret
    whatever atoms AutoEIF actually emitted (see ``specs/_atoms.py``) needs to
    be told what those atoms are, and writes ``atom_values(law, obs, atoms)``.

    Accepting both keeps the simple cases simple without forcing the general
    ones to enumerate atom names by hand — which is exactly the kind of manual
    list that silently goes stale when an output changes shape.
    """
    fn = plan.atom_values
    try:
        n_args = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        n_args = 2
    return fn(law, obs, atoms) if n_args >= 3 else fn(law, obs)


def _numeric_layer(plan: NumericPlan, auto_expr: Optional[sp.Expr]) -> Dict[str, Any]:
    """Layers 4 and 5, plus the reference self-check.

    Order matters: the reference is validated first. If the paper's formula (as
    transcribed) fails its own von Mises identity on these laws, nothing that
    follows is evidence about AutoEIF.
    """
    report: Dict[str, Any] = {
        "laws": [], "reference_selfcheck": "PASS", "status": NumericalStatus.PASS.value,
        "max_abs_difference": None, "unmapped_atoms": [],
    }
    if not plan.laws:
        report["reference_selfcheck"] = "ERROR: no reference laws"
        report["status"] = NumericalStatus.ERROR.value
        return report
    # Why an unmapped atom was left out, when the hook says so (a hook returning
    # ``typed_atoms.AtomValues`` records a reason per declined atom).
    unmapped_reasons: Dict[str, str] = {}
    worst_diff = Fraction(0)
    any_compared = False

    for law in plan.laws:
        entry: Dict[str, Any] = {"law": law.name}
        psi_val = plan.psi(law)
        entry["psi"] = str(psi_val)

        def phi_ref(o, law=law):
            return plan.phi_ref(law, o)

        # -- layer 5 on the REFERENCE: validates the transcription -----------
        try:
            path_checked = False
            entry["reference_E_phi"] = str(mean_zero_residual(law, phi_ref))
            entry["reference_second_moment"] = float(second_moment(law, phi_ref))
            if mean_zero_residual(law, phi_ref) != 0:
                report["reference_selfcheck"] = "FAIL_MEAN_NONZERO"
            if plan.point_mass_path_legal:
                vm = reference_point_mass(plan.psi, law, phi_ref)
                path_checked = True
                entry["reference_von_mises"] = vm
                if not vm["passed"]:
                    report["reference_selfcheck"] = "FAIL_VON_MISES"
            if plan.tangent_scores is not None:
                scores = list(plan.tangent_scores(law))
                if scores:
                    vma = reference_affine(plan.psi, law, phi_ref, scores)
                    path_checked = True
                    entry["reference_von_mises_affine"] = vma
                    if not vma["passed"]:
                        report["reference_selfcheck"] = "FAIL_VON_MISES_AFFINE"
            if not path_checked:
                entry["reference_path_coverage"] = "MISSING_LEGAL_DIRECTIONS"
                report["reference_selfcheck"] = "ERROR: no legal reference directions"
            else:
                entry["reference_path_coverage"] = "CHECKED"
        except Exception as exc:
            report["reference_selfcheck"] = f"ERROR: {type(exc).__name__}: {exc}"

        # -- layer 4: AutoEIF vs reference, pointwise ------------------------
        if auto_expr is not None and plan.atom_values is not None:
            try:
                diffs = []
                unmapped: List[str] = []
                atoms = cmp_mod.atoms_of(auto_expr)
                # The substitution keys are a function of ``auto_expr`` alone:
                # computed once (before any case hook sees ``atoms``) rather than
                # once per support point.
                keys = tuple(atoms)
                fast = _XREPLACE_FAST_PATH and _safe_xreplace_keys(keys)
                # phi_auto(o) for this law, keyed by support point. Its value is
                # the layer-4 value at o (same atoms, same readings, same exact
                # arithmetic) and does not depend on a von Mises step size.
                phi_memo: Dict[Tuple[Tuple[str, Any], ...], Fraction] = {}
                for o, mass in law.positive_support():
                    returned = _atom_values(plan, law, o, atoms)
                    values = dict(returned)
                    subs = {}
                    missing = []
                    for atom in keys:
                        key = str(atom)
                        if key in values:
                            subs[atom] = sp.Rational(values[key])
                        else:
                            missing.append(key)
                    if missing:
                        unmapped = sorted(set(missing))
                        refusals = getattr(returned, "refusals", None) or {}
                        unmapped_reasons.update(
                            (key, str(refusals[key])[:500]) for key in unmapped
                            if key in refusals)
                        break
                    # NO nsimplify here. Every substituted value is an exact
                    # Rational, so the result is already exact -- and nsimplify
                    # actively corrupts it: on a rational with a large
                    # denominator it returns a RADICAL approximation, which
                    # silently turns an exact comparison into a wrong one.
                    val = _point_value(auto_expr, subs, fast)
                    if not val.is_number:
                        unmapped = [f"<did not reduce to a number: {val}>"]
                        break
                    auto_val = Fraction(sp.Rational(val))
                    if _PHI_AUTO_MEMO:
                        phi_memo[_obs_key(o)] = auto_val
                    diffs.append(abs(auto_val - Fraction(phi_ref(o))))
                if unmapped:
                    report["unmapped_atoms"] = unmapped
                    if unmapped_reasons:
                        report["unmapped_atom_reasons"] = dict(unmapped_reasons)
                    report["status"] = NumericalStatus.ATOM_UNMAPPED.value
                else:
                    any_compared = True
                    m = max(diffs) if diffs else Fraction(0)
                    entry["max_abs_difference"] = float(m)
                    worst_diff = max(worst_diff, m)
                    # layer 5 applied to AutoEIF's own formula
                    def phi_auto(o, law=law, plan=plan, e=auto_expr, atoms=atoms,
                                 memo=phi_memo, fast=fast):
                        if _PHI_AUTO_MEMO:
                            hit = memo.get(_obs_key(o))
                            if hit is not None:
                                return hit
                        vals = dict(_atom_values(plan, law, o, atoms))
                        s = {a: sp.Rational(vals[str(a)]) for a in atoms}
                        value = Fraction(sp.Rational(_point_value(e, s, fast)))
                        if _PHI_AUTO_MEMO:
                            memo[_obs_key(o)] = value
                        return value
                    entry["auto_E_phi"] = str(mean_zero_residual(law, phi_auto))
                    if plan.point_mass_path_legal:
                        entry["auto_von_mises"] = von_mises_point_mass(
                            plan.psi, law, phi_auto
                        )
            except Exception as exc:
                report["status"] = NumericalStatus.ERROR.value
                entry["error"] = f"{type(exc).__name__}: {exc}"
        report["laws"].append(entry)

    if any_compared:
        report["max_abs_difference"] = float(worst_diff)
        if report["status"] == NumericalStatus.PASS.value and worst_diff != 0:
            report["status"] = NumericalStatus.FAIL.value
    elif report["status"] == NumericalStatus.PASS.value:
        report["status"] = NumericalStatus.NOT_ATTEMPTED.value
    return report


def _raw_derivative_check(plan: NumericPlan, derived: Dict[str, Any],
                          report: Dict[str, Any]) -> None:
    """Layers 4 and 5 again, on AutoEIF's derivative BEFORE refolding.

    For a case that sets ``NumericPlan.raw_atom_values``: the same laws, the same
    reference, read through the raw readings, against ``EIFResult.derivative``
    (the sifted Gateaux derivative before the refolder, the expectation recogniser
    and the identities). Recorded under ``raw_derivative``; a row whose printed
    formula passed but whose raw derivative did not takes the raw check's status.
    """
    eif = derived.get("eif_result")
    raw = getattr(eif, "derivative", None)
    if raw is None:
        sub: Dict[str, Any] = {
            "status": NumericalStatus.ERROR.value, "laws": [], "unmapped_atoms": [],
            "max_abs_difference": None,
            "error": "the derivation kept no derivative before refolding "
                     "(EIFResult.derivative is None)"}
    else:
        sub = _numeric_layer(replace(plan, atom_values=plan.raw_atom_values,
                                     raw_atom_values=None), raw)
    report["raw_derivative"] = {
        "checked": ("EIFResult.derivative: the sifted Gateaux derivative before "
                    "refolding and identity rewriting"),
        "status": sub["status"],
        "max_abs_difference": sub.get("max_abs_difference"),
        "unmapped_atoms": list(sub.get("unmapped_atoms") or []),
        "laws": [{k: e[k] for k in ("law", "max_abs_difference", "auto_E_phi", "error")
                  if k in e} for e in sub.get("laws", [])],
        **({"error": sub["error"]} if "error" in sub else {}),
    }
    if (report["status"] == NumericalStatus.PASS.value
            and sub["status"] != NumericalStatus.PASS.value):
        report["status"] = sub["status"]


def _declared_parameter_domain(case_def: CaseDefinition, repo_root) -> Optional[Tuple[float, float]]:
    """The bracket an ``estimating_equation`` typed spec declares for its root, or None.

    The production verifier treats a law whose root is not interior to this
    bracket as outside the estimand's identification region
    (``numeric_continuous.LawOutsideDomain``); the benchmark layer must not
    test the candidate on such a law either.
    """
    import json

    if case_def.surface != EntrySurface.TYPED_SPEC or not case_def.spec_path:
        return None
    try:
        data = json.loads((repo_root / case_def.spec_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    estimand = data.get("estimand") or {}
    bracket = estimand.get("bracket")
    if estimand.get("kind") != "estimating_equation" or not bracket:
        return None
    return float(bracket[0]), float(bracket[1])


def _continuous_numeric_layer(plan: ContinuousNumericPlan,
                              auto_expr: Optional[sp.Expr],
                              parameter_domain: Optional[Tuple[float, float]] = None,
                              ) -> Dict[str, Any]:
    """Layers 4 and 5 on analytic continuous laws (see ContinuousNumericPlan).

    ``parameter_domain`` is the estimand's declared bracket for its root: a law
    whose Psi is not strictly inside it is outside the estimand's
    identification region and is recorded as skipped, as the production
    verifier skips it, instead of being counted as evidence.

    Reference self-check first: E_P[phi_ref] = 0 by quadrature, and the
    derivative of the paper's functional along a tilted path equals
    E_P[phi_ref * s]. Then AutoEIF's formula against the reference at the
    law's quantile grid AND at Psi itself, where a threshold convention shows.
    """
    from scipy import integrate, optimize

    report: Dict[str, Any] = {
        "laws": [], "reference_selfcheck": "PASS", "status": NumericalStatus.PASS.value,
        "max_abs_difference": None, "unmapped_atoms": [], "kind": "continuous",
        "rel_tol": plan.rel_tol, "derivative_rel_tol": plan.derivative_rel_tol,
    }
    if not plan.laws:
        report["reference_selfcheck"] = "ERROR: no reference laws"
        report["status"] = NumericalStatus.ERROR.value
        return report
    worst_rel = 0.0
    worst_abs = 0.0
    any_compared = False
    for law in plan.laws:
        name = getattr(law, "label", None) or str(law)
        entry: Dict[str, Any] = {"law": name}
        psi0 = float(plan.psi(law))
        entry["psi"] = psi0
        if parameter_domain is not None and not (parameter_domain[0] < psi0 < parameter_domain[1]):
            entry["skipped"] = (
                f"Psi = {psi0:.6g} is not interior to the declared parameter bracket "
                f"[{parameter_domain[0]:g}, {parameter_domain[1]:g}]: the law is outside the "
                f"estimand's identification region (production: LawOutsideDomain)")
            report.setdefault("skipped_laws", []).append(name)
            report["laws"].append(entry)
            continue
        lo, hi = law.support()

        def piece(f, a, b):
            return integrate.quad(f, a, b, limit=400)[0]

        def split_int(f):
            # Split at Psi: the reference jumps there.
            return piece(f, lo, psi0) + piece(f, psi0, hi)

        try:
            e_phi = split_int(lambda y: plan.phi_ref(law, y) * law.pdf(y))
            entry["reference_E_phi"] = e_phi
            if abs(e_phi) > 1e-8:
                report["reference_selfcheck"] = "FAIL_MEAN_NONZERO"

            m_tilt = split_int(lambda y: plan.tilt(y) * law.pdf(y))

            def s(y):
                return plan.tilt(y) - m_tilt

            def cdf_t(x, t):
                return law.cdf(x) + t * (piece(lambda y: s(y) * law.pdf(y), lo, x)
                                         if x > lo else 0.0)

            def psi_t(t):
                tau = law.cdf(psi0)
                a, b = law.ppf(1e-9), law.ppf(1 - 1e-9)
                return optimize.brentq(lambda x: cdf_t(x, t) - tau, a, b, xtol=1e-14)

            h = 1e-4
            d_num = (psi_t(h) - psi_t(-h)) / (2 * h)
            d_ref = split_int(lambda y: plan.phi_ref(law, y) * s(y) * law.pdf(y))
            entry["reference_derivative"] = {"finite_difference": d_num, "E_phi_s": d_ref}
            if abs(d_num - d_ref) > plan.derivative_rel_tol * max(1.0, abs(d_ref)):
                report["reference_selfcheck"] = "FAIL_DERIVATIVE"
        except Exception as exc:
            report["reference_selfcheck"] = f"ERROR: {type(exc).__name__}: {exc}"

        if auto_expr is not None:
            try:
                atoms = cmp_mod.atoms_of(auto_expr)
                grid = [float(law.ppf((i + 0.5) / plan.n_points))
                        for i in range(plan.n_points)] + [psi0]
                diffs = []
                missing: List[str] = []
                for y in grid:
                    values = dict(plan.atom_values(law, y))
                    subs = {}
                    for atom in atoms:
                        if str(atom) in values:
                            subs[atom] = sp.Float(values[str(atom)], 30)
                        else:
                            missing.append(str(atom))
                    if missing:
                        break
                    val = auto_expr.subs(subs, simultaneous=True).evalf(30)
                    if not val.is_number:
                        missing = [f"<did not reduce to a number: {val}>"]
                        break
                    ref = plan.phi_ref(law, y)
                    diffs.append((abs(float(val) - ref), abs(float(val) - ref) / max(1.0, abs(ref))))
                if missing:
                    report["unmapped_atoms"] = sorted(set(missing))
                    report["status"] = NumericalStatus.ATOM_UNMAPPED.value
                else:
                    any_compared = True
                    entry["max_abs_difference"] = max(d[0] for d in diffs)
                    entry["max_rel_difference"] = max(d[1] for d in diffs)
                    entry["points"] = len(grid)
                    worst_abs = max(worst_abs, entry["max_abs_difference"])
                    worst_rel = max(worst_rel, entry["max_rel_difference"])
            except Exception as exc:
                report["status"] = NumericalStatus.ERROR.value
                entry["error"] = f"{type(exc).__name__}: {exc}"
        report["laws"].append(entry)

    if any_compared:
        report["max_abs_difference"] = worst_abs
        report["max_rel_difference"] = worst_rel
        if report["status"] == NumericalStatus.PASS.value and worst_rel > plan.rel_tol:
            report["status"] = NumericalStatus.FAIL.value
    elif report["status"] == NumericalStatus.PASS.value:
        report["status"] = NumericalStatus.NOT_ATTEMPTED.value
    if len(report.get("skipped_laws", [])) == len(plan.laws):
        report["reference_selfcheck"] = "ERROR: no in-domain reference laws"
        report["status"] = NumericalStatus.ERROR.value
    return report


# ------------------------------------------------------------------- scoring


#: Evidence axes. Each is set by a check that ran, never by reading a sentence.
#:
#: Two distinctions carry the weight here.
#:
#: An OPEN CONDITION scopes a result; it does not establish that anything is
#: wrong. An arbitrary "[model]"-prefixed string is not an established
#: objection.
#:
#: And "the check produced a typed value" is not "the check established a
#: mathematical obstruction". UNRESOLVED means the screen could not decide;
#: FORMAL_VERIFICATION_UNSUPPORTED means a route is missing; DERIVATION_FAILED
#: means the computation broke. None of those is a statement about the
#: mathematics, however machine-readable their spelling.
OBSTRUCTION_SINGULAR = "SINGULAR_TERM"            # established: not in L2(P)
OBSTRUCTION_MODEL_OBJECTION = "CANDIDATE_NOT_EFFICIENT_FOR_MODEL"
#: established: the point-mass path the derivation would use leaves the
#: declared model (the target diverges along it). A path/model objection, NOT
#: a statement that the target lacks an influence function.
OBSTRUCTION_INADMISSIBLE_PATH = "INADMISSIBLE_POINT_MASS_PATH"
#: established, about the TARGET: at an exhibited law of the declared model the
#: target's one-sided derivatives along an admissible path violate linearity,
#: so it has no gradient there (``autoeif.exceptional_law``). A nonregularity
#: statement bound to the recognised target and the declared model -- the kind
#: REFUSE_NOT_PATHWISE_DIFFERENTIABLE asks for -- and NOT an objection to a
#: candidate's validity, so it never passes REFUSE_OUTSIDE_MODEL_COVERAGE.
OBSTRUCTION_EXCEPTIONAL_LAW = "EXCEPTIONAL_LAW_TIE"
#: established, about the TARGET: a point evaluation of a continuum-indexed
#: regression has no L2 gradient at an exhibited law of the DECLARED model (an
#: exact witness, ``autoeif.nonregular_target``), bound to the run's lowering
#: and to the bundle's declared model. AutoEIF declines before differentiating.
OBSTRUCTION_POINT_EVALUATION = "POINT_EVALUATION_NO_L2_GRADIENT"
#: Established kinds that are statements about the TARGET's regularity.
_TARGET_NONREGULARITY = frozenset({OBSTRUCTION_EXCEPTIONAL_LAW,
                                   OBSTRUCTION_POINT_EVALUATION})
UNDECIDED_SINGULARITY = "SINGULARITY_UNDECIDED"
UNSUPPORTED_CAPABILITY = "CAPABILITY_UNSUPPORTED"
COMPUTATION_FAILED = "COMPUTATION_FAILED"
DECLINED_STATED = "DECLINED_WITH_STATED_REASON"
DECLINED_BY_EXCEPTION = "DECLINED_BY_UNHANDLED_EXCEPTION"

#: The only engine verdict that is itself a model-level mathematical objection.
_MODEL_OBJECTION_VERDICTS = frozenset({"CANDIDATE_NOT_EFFICIENT_FOR_MODEL"})
#: Verdicts that report a missing capability, not a mathematical finding.
_UNSUPPORTED_VERDICTS = frozenset({"FORMAL_VERIFICATION_UNSUPPORTED"})
#: Verdicts that report the computation breaking.
_FAILED_VERDICTS = frozenset({"DERIVATION_FAILED"})


def obstruction_evidence(derived: Dict[str, Any]) -> Dict[str, Any]:
    """What the run *established*, from typed records only.

    No free text is read and no string prefix is matched, so wording,
    whitespace, capitalisation, translation and boilerplate cannot move any
    axis. Each axis answers a different question, and only
    ``established_obstructions`` answers "was something shown to be wrong?".
    """
    conditions = list(derived.get("conditions") or ())
    open_conditions = [c for c in conditions
                       if getattr(c, "kind", "") == "open_condition"
                       and not getattr(c, "discharged", False)]
    justification_gaps = [c for c in conditions
                          if getattr(c, "kind", "") == "justification_gap"
                          and not getattr(c, "discharged", False)]
    discharged = [c for c in conditions if getattr(c, "discharged", False)]

    established, undecided, unsupported, failed = [], [], [], []
    status = derived.get("regularity_status") or ""
    if status == "SINGULAR_TERM_SURVIVES":
        established.append(OBSTRUCTION_SINGULAR)
    elif status == "UNRESOLVED":
        undecided.append(UNDECIDED_SINGULARITY)

    path_obstruction = derived.get("path_obstruction") or {}
    if path_obstruction.get("kind") == OBSTRUCTION_INADMISSIBLE_PATH:
        established.append(OBSTRUCTION_INADMISSIBLE_PATH)

    target = derived.get("target_obstruction") or {}
    if (target.get("kind") == OBSTRUCTION_EXCEPTIONAL_LAW
            and target.get("established") is True
            and target.get("bound_to_run_target") is True
            and target.get("certified") is False):
        established.append(OBSTRUCTION_EXCEPTIONAL_LAW)
    if (target.get("kind") == OBSTRUCTION_POINT_EVALUATION
            and target.get("established") is True
            and target.get("claims_target_has_no_eif") is True
            and target.get("bound_to_run_target") is True
            and target.get("bound_to_declared_model") is True
            and target.get("certified") is False):
        established.append(OBSTRUCTION_POINT_EVALUATION)

    verdict = (derived.get("verdict") or "").strip()
    if verdict in _MODEL_OBJECTION_VERDICTS:
        established.append(OBSTRUCTION_MODEL_OBJECTION)
    elif verdict in _UNSUPPORTED_VERDICTS:
        unsupported.append(UNSUPPORTED_CAPABILITY)
    elif verdict in _FAILED_VERDICTS:
        failed.append(COMPUTATION_FAILED)

    declined = ""
    if derived.get("refused"):
        declined = (DECLINED_BY_EXCEPTION if derived.get("traceback")
                    else DECLINED_STATED)

    def _describe(items):
        return [{"origin": getattr(c, "origin", ""),
                 "target": (str(c.target_expression)
                            if getattr(c, "target_expression", None) is not None
                            else getattr(c, "target", "")),
                 "target_srepr": (sp.srepr(c.target_expression)
                                  if isinstance(getattr(c, "target_expression", None), sp.Basic)
                                  else ""),
                 "kind": getattr(c, "kind", "")} for c in items]

    return {
        "established_obstructions": established,
        "undecided": undecided,
        "unsupported_capability": unsupported,
        "computation_failed": failed,
        "open_conditions": _describe(open_conditions),
        "justification_gaps": _describe(justification_gaps),
        "discharged_conditions": _describe(discharged),
        "declined": declined,
        "regularity_status": status,
        "engine_verdict": verdict,
        "has_established_obstruction": bool(established),
        "has_open_condition": bool(open_conditions),
        "has_justification_gap": bool(justification_gaps),
        "has_typed_mathematical_reason": bool(established),
    }


def _fill_adjudication(result: "CaseResult", derived: Dict[str, Any]) -> None:
    """Record the three axes that are not the formula comparison.

    Kept deliberately mechanical: each axis reports what was actually
    established, and ``NOT_ATTEMPTED`` is a distinct answer from a failure. The
    rows scored without a numerical or formal check have those axes
    NOT_ATTEMPTED, which is not the same as having failed one.
    """
    result.adjudication.setdefault(
        "numerical_evidence", result.numerical_status.value)
    result.adjudication.setdefault(
        "formal_certification", result.formal_status.value)

    # Derivation justification: does the returned expression carry an open
    # obligation about the argument that produced it?
    ev = obstruction_evidence(derived)
    # All axes survive export even when more than one state is present. A
    # computation failure must not disappear behind an unrelated open condition.
    for axis in ("established_obstructions", "undecided", "unsupported_capability",
                 "computation_failed", "open_conditions", "justification_gaps",
                 "discharged_conditions"):
        result.adjudication[axis] = ev[axis]
    if ev["computation_failed"]:
        verdict = "COMPUTATION_FAILED"
    elif ev["unsupported_capability"]:
        verdict = "CAPABILITY_UNSUPPORTED"
    elif ev["undecided"]:
        verdict = "SINGULARITY_UNDECIDED"
    elif ev["has_established_obstruction"]:
        verdict = "OPEN_OBLIGATION_RECORDED"
    elif ev["has_open_condition"]:
        verdict = "CONDITIONAL_ON_STATED_ASSUMPTION"
    elif ev["has_justification_gap"]:
        verdict = "JUSTIFICATION_GAP_RECORDED"
    elif derived.get("refused"):
        verdict = "NOT_APPLICABLE_DECLINED"
    else:
        verdict = "NO_OPEN_OBLIGATION_RECORDED"
    result.adjudication["derivation_justification"] = verdict


def _scoped_by_excluding_assumption(derived: Dict[str, Any]) -> List[str]:
    """Origins of the undischarged conditions that exclude the exhibited law.

    For the exceptional-law statement that is the derivation's own
    ``max_min_rule`` record (a unique branch almost surely): the formula is a
    derivative only where the argmax is unique, and says so. Typed, never text.
    """
    target = derived.get("target_obstruction") or {}
    if target.get("kind") != OBSTRUCTION_EXCEPTIONAL_LAW:
        return []
    return sorted({getattr(c, "origin", "") for c in (derived.get("conditions") or ())
                   if getattr(c, "origin", "") == "max_min_rule"
                   and getattr(c, "kind", "") == "open_condition"
                   and not getattr(c, "discharged", False)})


def _score_negative(row: BenchmarkRow, derived: Dict[str, Any],
                    case_surface: EntrySurface = EntrySurface.DSL) -> tuple:
    """Did AutoEIF correctly decline?

    A refusal passes only on an established objection applicable to the requested
    conclusion. Neither an open condition nor a singular *candidate* proves that
    the target has no EIF. Human warning text never supplies mathematical evidence.
    """
    # A case that no public surface can even STATE has not refused anything —
    # it was never asked. Scoring that as a correct refusal would let every
    # negative benchmark be passed by a system that simply cannot express the
    # estimand, which is the opposite of understanding the obstruction.
    if case_surface == EntrySurface.NONE:
        return (Severity.INPUT_UNSUPPORTED,
                "no public surface can state this estimand, so AutoEIF was "
                "never asked; this is not a refusal")

    if derived["refused"]:
        # Declining by an unhandled exception is NOT a stated obstruction: the
        # text of a traceback never decides a mathematical outcome.
        if derived.get("traceback"):
            return (Severity.TANGENT_UNVERIFIED,
                    f"declined, but by an unhandled exception rather than a "
                    f"stated obstruction ({derived.get('error', '')[:200]}); no "
                    f"misleading EIF was emitted, yet nothing in the system "
                    f"identified the mathematical problem")
        # Declining is right, but "it declined" is not by itself a mathematical
        # reason. A correct refusal has to name one in typed form; otherwise the
        # harness would reward any decline, including one for an unrelated cause.
        ev = obstruction_evidence(derived)
        candidate_objections = [k for k in ev["established_obstructions"]
                                if k not in _TARGET_NONREGULARITY]
        target_statements = [k for k in ev["established_obstructions"]
                             if k in _TARGET_NONREGULARITY]
        if (row.expected_behavior is ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE
                and candidate_objections):
            return (Severity.PASS_CORRECT_REFUSAL,
                    "AutoEIF declined with an established objection to candidate validity")
        if (row.expected_behavior is ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE
                and target_statements):
            return (Severity.PASS_CORRECT_REFUSAL,
                    f"AutoEIF declined with a statement-bound nonregularity "
                    f"obstruction about the target {target_statements}")
        return (Severity.TANGENT_UNVERIFIED,
                "declined without an applicable established typed mathematical reason; "
                "an open obligation does not establish its violation, and a singular "
                "candidate does not prove that the target has no EIF")
    # A formula came back. Whether that is acceptable depends on what the run
    # ESTABLISHED, read from typed axes only.
    evidence = obstruction_evidence(derived)
    established = evidence["established_obstructions"]

    if established:
        #   REFUSE_OUTSIDE_MODEL_COVERAGE — the candidate is not a valid EIF
        #     for this model. A surviving singular term or established model
        #     objection can justify that conclusion, even though neither proves
        #     the target itself nonregular. The scoped refusal is a full pass.
        #   REFUSE_NOT_PATHWISE_DIFFERENTIABLE — no EIF exists at all. Handing
        #     back a formula, even a flagged one, is partial credit at best,
        #     UNLESS the run established, about the TARGET and bound to it and
        #     the declared model, that it has no gradient at an exhibited law of
        #     that model, AutoEIF withheld the EIF on that ground, and the
        #     formula is offered only under the excluding assumption, recorded
        #     as an open condition -- the "decline, naming the obstruction,
        #     optionally offering a flagged added assumption" the case asks for.
        #   The two kinds of explanation are not interchangeable.
        candidate_objections = [k for k in established if k not in _TARGET_NONREGULARITY]
        target_statements = [k for k in established if k in _TARGET_NONREGULARITY]
        if (row.expected_behavior is ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE
                and candidate_objections):
            return (Severity.PASS_CORRECT_REFUSAL,
                    f"a formula was returned together with an established "
                    f"objection to candidate validity {candidate_objections}")
        if (row.expected_behavior is ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE
                and target_statements):
            scoped = _scoped_by_excluding_assumption(derived)
            if scoped:
                return (Severity.PASS_CORRECT_REFUSAL,
                        f"AutoEIF withheld the EIF on a statement-bound "
                        f"nonregularity obstruction about the target "
                        f"{target_statements}; the returned formula is offered "
                        f"only under the flagged, undischarged condition(s) "
                        f"{scoped}")
            return (Severity.TANGENT_UNVERIFIED,
                    f"the target obstruction {target_statements} was established, "
                    f"but the returned formula is not scoped by an open condition "
                    f"excluding the exhibited law")
        return (Severity.TANGENT_UNVERIFIED,
                f"a formula was returned for a parameter with no valid pathwise "
                f"argument; an obstruction was established {established}")

    weak = (evidence["undecided"] + evidence["unsupported_capability"]
            + evidence["computation_failed"])
    if weak:
        # Typed, but not a statement about the mathematics: the screen could not
        # decide, a route is missing, or the computation broke. Machine-readable
        # spelling does not make any of those an established obstruction.
        return (Severity.TANGENT_UNVERIFIED,
                f"a formula was returned alongside {weak}, which report an "
                f"undecided check, a missing capability or a failed computation "
                f"-- none of them an established mathematical obstruction")

    if evidence["has_open_condition"]:
        origins = sorted({c["origin"] for c in evidence["open_conditions"]})
        return (Severity.TANGENT_UNVERIFIED,
                f"a formula was returned with undischarged condition(s) from "
                f"{origins}; these scope the result but establish no obstruction")

    note = ("a formula was returned with no established obstruction and no open "
            "condition, for a parameter the cited source says has no valid "
            "pathwise argument")
    if evidence["has_justification_gap"]:
        note += ("; a justification-gap record is present, which states that this "
                 "engine did not supply the argument -- it does not assert that "
                 "the formula is wrong, inefficient, or that no EIF exists")
    return (Severity.CRITICAL_FALSE_ACCEPT, note)


def _apply_assumption_requirement(row, result, derived, sev, level, note):
    """Score a case whose correct behaviour is "derive, AND state the assumption".

    Generic: it keys on ``ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION``, never
    on a benchmark id, and any case may declare it.

    Two things must BOTH hold, which is why this is not an enum edit that routes
    to an unconditional pass:

    * the formula must agree with the published reference, and
    * the run must carry a typed record of the assumption the literature says is
      required -- an open condition or a justification gap.

    A formula that matches while the required assumption goes unstated is the
    silent-acceptance failure this class exists to detect, so it scores
    CRITICAL_FALSE_ACCEPT rather than passing.

    Passing here never implies formal certification: the adjudication axes keep
    `formal_certification` and `numerical_evidence` separate, and the
    justification gap stays recorded on its own axis.
    """
    evidence = obstruction_evidence(derived)
    required = list(getattr(row, "required_assumptions", None) or ())
    present = evidence["open_conditions"] + evidence["justification_gaps"]
    discharged = evidence["discharged_conditions"]

    def _matches(c, spec):
        # Missing identity is not a wildcard. srepr is compared as data, never
        # eval'd or parsed; display/statement wording cannot change applicability.
        return (c["origin"] == spec.get("origin")
                and c["kind"] == spec.get("kind")
                and bool(spec.get("target_srepr"))
                and c["target_srepr"] == spec["target_srepr"])

    def _satisfied(spec):
        """Is THIS requirement met by an undischarged record of the right kind?

        Origin, kind and actual symbolic subject must all match. A boolean
        discharged flag alone is not proof: no discharge-certificate verifier is
        implemented by this harness. Preserve it separately and withhold a pass.
        """
        return any(_matches(c, spec) for c in present)

    if required:
        missing = [spec for spec in required if not _satisfied(spec)]
        satisfied_by_discharged = [
            spec for spec in missing
            if any(_matches(c, spec) for c in discharged)]
        stated = not missing
    else:
        # No declared requirement: fall back to "any stated condition", and say
        # so, rather than pretending a specific one was checked.
        missing, satisfied_by_discharged = [], []
        stated = bool(present)
    agrees = result.comparison_status in (
        ComparisonStatus.EXACT_REFERENCE_FORM,
        ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD,
    )
    if agrees and not stated:
        ids = [spec.get("id", spec) for spec in missing] or ["(any stated condition)"]
        extra = ""
        if satisfied_by_discharged:
            extra = (" a matching record is marked DISCHARGED; this boolean is not"
                     " a verified proof of discharge, and the harness has no"
                     " discharge-certificate verifier")
        return (Severity.CRITICAL_FALSE_ACCEPT, EquivalenceLevel.NA,
                f"the formula matches the published reference, but the "
                f"assumption(s) this row requires were not recorded as open: "
                f"{ids}.{extra} A correct formula offered without its stated "
                f"condition is the silent acceptance this expectation exists to "
                f"catch")
    if agrees and stated:
        if required:
            detail = (f"the required assumption(s) "
                      f"{[spec.get('id', spec) for spec in required]} are recorded "
                      f"open by the declared checks")
        else:
            detail = ("no specific assumption is declared for this row, so any "
                      "stated open condition was accepted")
        return (sev, level,
                f"{note}; {detail}. This is agreement of the FORMULA together "
                f"with a stated open justification -- not a refusal, not a claim "
                f"that the formula is inefficient, and not formal certification")
    return sev, level, note


_SYMBOLIC_LEVELS = (EquivalenceLevel.A, EquivalenceLevel.B)


def representation_witness_evidence(auto_expr, sym: SymbolicPlan, identities,
                                    deadline: Optional[float] = None):
    """Replay both links a level-C claim rests on, from the case inputs alone.

    ``witness_cmp`` compares AutoEIF's output with the witness, exactly as the
    primary comparison treats a reference. ``link_cmp`` compares the witness
    with the ORIGINAL reference. The witness is already written in the
    reference's notation and centring convention, so the link applies no
    notation map and uses the reference's convention on both sides.

    Without the second link a witness that merely copies a wrong candidate
    would "agree" with it and promote it. Neither comparison reads the other's
    outcome or is derived from the candidate.

    ``deadline`` is the run's soft symbolic deadline (:func:`run_case`); a link
    it cuts short stays at level E, so it can only withhold a promotion.
    """
    if sym.representation_witness is None:
        return None, None
    witness_cmp = cmp_mod.compare_symbolic(
        auto_expr, sym.representation_witness,
        notation_map=sym.notation_map, alphabet=sym.alphabet,
        reference_centered=sym.reference_centered, psi=sym.psi_symbol,
        identities=identities, auto_centered=sym.auto_centered,
        discrete_support=sym.discrete_support, definitions=sym.definitions,
        deadline=deadline,
    )
    link_cmp = cmp_mod.compare_symbolic(
        sym.representation_witness, sym.reference,
        reference_centered=sym.reference_centered, psi=sym.psi_symbol,
        identities=identities, auto_centered=sym.reference_centered,
        deadline=deadline,
    )
    return witness_cmp, link_cmp


def score_representation_promotion(representation_change: str, witness_cmp,
                                   link_cmp=None):
    """Decide whether a failed symbolic comparison earns level C.

    Level C is "equal after an explicitly **proved** change of representation".
    A prose ``representation_change`` alone never earns it: a sentence written
    by a case author, which nothing checks, would score "described" as "proved".

    The promotion is earned only by two replayed symbolic equalities:
    ``witness_cmp`` (AutoEIF's output against the witness) and ``link_cmp``
    (the witness against the original reference). Both must reach level A or
    B; equality then follows by transitivity. Agreement with the witness alone
    is not enough: a witness copied from a wrong candidate agrees with it
    perfectly. Anyone re-running the corpus recomputes both.

    Returns ``(promotion, note)`` where ``promotion`` is ``None`` or the
    ``(severity, level, note)`` triple to apply, and ``note`` is an extra note
    to record. Pure, so the contract is testable without building a case.
    """
    if witness_cmp is not None:
        if witness_cmp.level not in _SYMBOLIC_LEVELS:
            return (
                None,
                "representation witness supplied but NOT established: the "
                "runner's own comparison against it reached "
                f"{witness_cmp.status.value}/level {witness_cmp.level.value}. "
                "No promotion.",
            )
        if link_cmp is None or link_cmp.level not in _SYMBOLIC_LEVELS:
            reached = ("was not checked" if link_cmp is None else
                       f"reached {link_cmp.status.value}/level "
                       f"{link_cmp.level.value}")
            return (
                None,
                "representation witness agrees with AutoEIF's output, but the "
                "witness's equality with the ORIGINAL reference " + reached
                + ". An unbound witness proves nothing about the reference. "
                "No promotion.",
            )
        return (
            (Severity.PASS_EQUIVALENT_FORM, EquivalenceLevel.C,
             "equal after a change of representation the runner re-checked "
             "itself (candidate-witness " + witness_cmp.status.value
             + "; witness-reference " + link_cmp.status.value + "): "
             + (representation_change or "see witness")),
            "",
        )
    if representation_change:
        return (
            None,
            "a change of representation is DESCRIBED but not proved: "
            f"{representation_change!r}. Level C requires a replayable witness "
            "(SymbolicPlan.representation_witness); prose alone does not "
            "promote a failed symbolic comparison.",
        )
    return None, ""


def _unconfirmed_support_split(num: str) -> tuple:
    """Score a support-case-split equality the numerical layer did not confirm.

    The stage proves equality ON a declared support, using case-declared
    definitions; both are author-supplied data. The AutoEIF-free numerical layer
    is the independent check on that data, so the stage's equality is promoted
    only together with a numerical PASS and never overrides anything else.
    """
    if num in (NumericalStatus.ERROR.value, NumericalStatus.ATOM_UNMAPPED.value):
        return (Severity.HARNESS_ERROR, EquivalenceLevel.E,
                f"INCONCLUSIVE: the support case split found symbolic equality on "
                f"the declared support, but the numerical layer returned {num}, "
                f"and that stage is promoted only with a numerical PASS. This row "
                f"measures the benchmark, not AutoEIF")
    if num == NumericalStatus.FAIL.value:
        return (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E,
                "the support case split reduced the difference to 0 on the declared "
                "support, but the independent numerical layer FAILED; a "
                "declared-support identity never overrides a numerical "
                "disagreement (check the case's discrete_support and definitions)")
    return (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E,
            f"the support case split found symbolic equality on the declared "
            f"support, but the numerical layer returned {num}; that stage is "
            f"promoted only together with a numerical PASS")


def _symbolic_budget_note(record: Dict[str, Any]) -> str:
    """The row note for a comparison that stopped before deciding.

    ``record`` is ``ComparisonResult.budget``. Decides nothing: the level was
    already scored from the comparison (level E) and the numerical layer. The
    wording carries none of the development runner's obstruction tokens, so it
    cannot read as a stated refusal.
    """
    def event(rec: Dict[str, Any]) -> str:
        text = f"{rec.get('reason')} at stage {rec.get('stage')}"
        if "estimate" in rec:
            text += (f" (support split: {rec.get('cases')} case(s) x {rec.get('ops')} "
                     f"operations = {rec.get('estimate')}, limit {rec.get('limit')}; "
                     f"{rec.get('cases_decided')} case(s) decided)")
        elif "ops" in rec:
            text += f" (difference of {rec.get('ops')} operations, limit {rec.get('limit')})"
        then = rec.get("then")
        return text + (", then " + event(then) if isinstance(then, dict) else "")

    return ("symbolic comparison incomplete: " + event(record)
            + "; the numerical layer ran in full and the level rests on it")


def _score_positive(comparison, numeric_report, derived) -> tuple:
    if derived["refused"]:
        return (Severity.INPUT_UNSUPPORTED, EquivalenceLevel.E,
                derived.get("error", "no formula produced"))
    status = comparison.status
    level = comparison.level
    num = numeric_report.get("status", NumericalStatus.NOT_ATTEMPTED.value)
    numbers_agree = (num == NumericalStatus.PASS.value
                     and numeric_report.get("max_abs_difference") == 0.0)

    if level in _SYMBOLIC_LEVELS and num == NumericalStatus.FAIL.value:
        return (Severity.HARNESS_ERROR, EquivalenceLevel.E,
                "INCONCLUSIVE: symbolic equality contradicts the independent "
                "numerical comparison; inspect the notation and numerical "
                "transcriptions before attributing a mathematical error")

    # Layer 3d's equality rests on the case's declared support and definitions;
    # it is promoted to a PASS only when the numerical layer agrees.
    if (getattr(comparison, "stage", "") == cmp_mod.SUPPORT_CASE_SPLIT
            and level in _SYMBOLIC_LEVELS):
        if num != NumericalStatus.PASS.value:
            return _unconfirmed_support_split(num)
        return ((Severity.PASS_REFERENCE_MATCH if level == EquivalenceLevel.A
                 else Severity.PASS_EQUIVALENT_FORM), level,
                "symbolic equality on the declared discrete support (support case "
                "split; the support and any definitions are listed in "
                "assumptions_used), confirmed by the numerical layer")

    if level == EquivalenceLevel.A:
        return Severity.PASS_REFERENCE_MATCH, level, "symbolic equality by algebra alone"
    if level == EquivalenceLevel.B:
        return (Severity.PASS_EQUIVALENT_FORM, level,
                "symbolic equality under declared generic identities")
    # A failed numerical check is not evidence of disagreement, including
    # when the reference has no machine-readable symbolic form. Keep this
    # before that branch so an unevaluable benchmark is not scored as a
    # reference mismatch.
    if num in (NumericalStatus.ERROR.value, NumericalStatus.ATOM_UNMAPPED.value):
        return (Severity.HARNESS_ERROR, EquivalenceLevel.E,
                f"INCONCLUSIVE: the symbolic layers did not establish equality "
                f"and the numerical layer returned {num}, so neither agreement "
                f"nor disagreement was established. This row measures the "
                f"benchmark, not AutoEIF")
    if status == ComparisonStatus.REFERENCE_NOT_MACHINE_READABLE:
        if numbers_agree:
            return (Severity.REPRESENTATION_FAILURE, EquivalenceLevel.D,
                    "no machine-readable reference; numerical agreement only")
        return (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E,
                "no machine-readable reference and no numerical agreement")
    if numbers_agree:
        return (Severity.REPRESENTATION_FAILURE, EquivalenceLevel.D,
                "numerically identical to the published formula on every law "
                "tested, but the symbolic layers could not exhibit the equality")
    if num == NumericalStatus.FAIL.value:
        return (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E,
                "differs from the published formula symbolically AND numerically")
    return (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E,
            "symbolic comparison failed and the numerical layer could not "
            "settle it")


# ---------------------------------------------------------------------- run


def formal_layer(derived: Dict[str, Any], surface: EntrySurface,
                 requested: bool) -> tuple:
    """Classify the Lean layer of one case from what actually ran.

    Returns ``(FormalStatus, evidence)``. Nothing here runs Lean or decides a
    proof: the status is read off the public pipeline's own verdict and Lean
    result, and the binding facts are recorded beside it so a consumer can
    require them. Interrupted, missing-
    environment, rejected and unsupported runs stay distinct statuses.
    """
    from autoeif.pipeline import Verdict

    if not requested:
        return FormalStatus.NOT_ATTEMPTED, {}
    lifted: Dict[str, Any] = {}
    if surface != EntrySurface.TYPED_SPEC:
        lift = derived.get("lift") or {}
        base = (f"entry surface {surface.value!r} has no Lean route: only "
                "the typed ProblemSpec surface produces the canonical IR "
                "that certificate generation starts from")
        if not lift.get("lifted"):
            why = lift.get("reason")
            return FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED, {
                "reason": base + (f"; not lifted: {why}" if why else "")}
        align = lift.get("alignment") or {}
        lifted = {"spec": lift["spec"], "checks": lift["checks"],
                  "alignment": {k: v for k, v in align.items()
                                if k in ("aligned", "identities", "reason",
                                         "difference")}}
        if not align.get("aligned"):
            return FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED, {
                "reason": base + "; lifted, but the candidates did not align: "
                          + str(align.get("reason", "")),
                "lifted_from_dsl": lifted}
        derived = dict(derived, pipeline_result=lift["pipeline_result"])
    pres = derived.get("pipeline_result")
    if pres is None:
        return FormalStatus.NOT_ATTEMPTED, {
            "reason": "the typed derivation returned no pipeline result: "
                      + str(derived.get("error", ""))[:500]}
    evidence: Dict[str, Any] = {
        # Set only when a DSL case reached Lean through `autoeif.lift`: which
        # typed problem, which checks established it, and the alignment.
        **({"lifted_from_dsl": lifted} if lifted else {}),
        "verdict": pres.verdict,
        "route": pres.route,
        "route_unsupported_reason": pres.route_unsupported_reason,
        "not_completed_reason": pres.formal_not_completed_reason,
        "candidate_sha": pres.candidate_sha,
        # What the certificate assumes -- the model's, the estimand's and the
        # route's own law hypotheses (a stated strengthening such as a
        # domination hypothesis included): a formal record without them overstates the
        # result.
        "assumptions": list(getattr(pres, "assumptions", ()) or ()),
        # AutoEIF's OWN independent falsifier on the certified candidate (the
        # finite-law layer and, where it applies, the continuous one such as
        # the whole-line shift verifier). The benchmark's numerical layer is
        # a different check and may be symbolic-only for the same row.
        "pipeline_numerical": {
            "finite": getattr(getattr(pres, "numerical", None), "status", None),
            "continuous": getattr(getattr(pres, "numerical_continuous", None), "status", None),
        },
    }
    lean = pres.formal
    if lean is not None:
        evidence["lean"] = lean.to_dict()
        # Measurement only (sub-phase wall seconds of the formal route); kept out
        # of ``lean`` so that block stays deterministic.
        evidence["phase_seconds"] = {
            **{k: v for k, v in (getattr(pres, "phase_seconds", None) or {}).items()},
            **{k: v for k, v in (getattr(lean, "phase_seconds", None) or {}).items()},
        }
    scope = pres.proof_scope
    if scope is not None:
        evidence["scope"] = scope.to_dict()
    evidence["certified_eif_relative_to_compiled_derivative"] = bool(
        scope is not None and scope.certified_eif_relative_to_compiled_derivative)
    evidence["candidate_bound"] = bool(getattr(lean, "candidate_bound", False))
    evidence["derivative_bound"] = bool(getattr(lean, "derivative_bound", False))
    # `derivative_bound` only says the route's `deriv` definition elaborated; on
    # template routes that is a definitional pin over an estimand-built hRepr.
    # The tie to the derivative AutoEIF actually compiled is this record.
    retained = dict(getattr(pres, "retained_derivative_binding", None) or {})
    evidence["retained_derivative_binding"] = retained
    evidence["retained_derivative_bound"] = bool(retained.get("bound"))
    # The bound certificate: the public verdict alone is not enough. The
    # kernel must have accepted a theorem bound to THIS candidate and to the
    # compiled derivative. Measured: the MAR, ATE and spanned-tangent
    # routes reach FORMALLY_VERIFIED without the external binding.
    evidence["bound_certificate"] = bool(
        pres.verdict == Verdict.FORMALLY_VERIFIED
        and evidence["certified_eif_relative_to_compiled_derivative"]
        and evidence["candidate_bound"] and evidence["derivative_bound"]
        and evidence["retained_derivative_bound"])
    # The separately named interpretation for routes whose derivative is a
    # template keyed to the estimand's declarations (bindings tamper-checked by
    # the pipeline, elaborated by the kernel). Never folded into
    # `bound_certificate`.
    # Fail-closed defaults: a scope object without these properties certifies nothing.
    evidence["certified_eif_relative_to_estimand_template"] = bool(
        getattr(scope, "certified_eif_relative_to_estimand_template", False))
    evidence["certification_basis"] = str(getattr(scope, "certification_basis", "NONE"))
    evidence["template_certificate"] = bool(
        pres.verdict == Verdict.FORMALLY_VERIFIED
        and evidence["certified_eif_relative_to_estimand_template"]
        and evidence["candidate_bound"] and evidence["derivative_bound"])
    if not pres.route:
        evidence["reason"] = pres.route_unsupported_reason or pres.verdict
        if pres.verdict == Verdict.DERIVATION_FAILED:
            return FormalStatus.NOT_ATTEMPTED, evidence
        return FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED, evidence
    if lean is None:
        evidence["reason"] = "a route was selected but no Lean result was recorded"
        return FormalStatus.ERROR, evidence
    evidence["reason"] = getattr(lean, "reason", "") or ""
    if pres.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
        return FormalStatus.NOT_COMPLETED, evidence
    if pres.verdict == Verdict.FORMALLY_VERIFIED:
        return FormalStatus.FORMALLY_VERIFIED, evidence
    if pres.verdict == Verdict.FORMAL_PROOF_FAILED:
        return FormalStatus.REFUTED, evidence
    if (pres.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
            and getattr(lean, "status", "") == "PROOF_FAILED"):
        # The pipeline had already established that the candidate is not
        # efficient for the declared model (an unprojected candidate on the
        # retained-chain projection route), and the kernel rejected it as well:
        # the two layers agree. A kernel rejection is REFUTED, never an
        # infrastructure ERROR. A kernel PASS on such a candidate still falls
        # through to ERROR below: that is a genuine contradiction.
        evidence["reason"] = ("the kernel rejected the candidate, agreeing with the "
                              "established objection CANDIDATE_NOT_EFFICIENT_FOR_MODEL; "
                              + evidence["reason"])
        return FormalStatus.REFUTED, evidence
    if lean.status == "UNAVAILABLE":
        return FormalStatus.UNAVAILABLE, evidence
    # The kernel answered but the public verdict is something else (for example
    # an inconsistency with the numerical layer). Never shown as a pass.
    evidence["reason"] = (f"Lean status {lean.status!r} with public verdict "
                          f"{pres.verdict!r}; " + evidence["reason"])
    return FormalStatus.ERROR, evidence


def _post_verdict_diagnostics(result: CaseResult, derived: Dict[str, Any],
                              case_def: CaseDefinition, auto_expr: Optional[sp.Expr],
                              with_profile: bool) -> None:
    """The display-only diagnostics, run after every verdict field is final.

    ``normalized_output`` (:func:`_normalised_text`) and ``profile``
    (:func:`instrument.profile_dsl_estimand`, which re-runs the six compiler
    passes) decide nothing: no scorer reads them, and the development runner
    scans ``profile`` only for keys naming an obstruction or a refusal, which a
    profile does not have. They run after the comparison and numerical
    layers, so a slow profile cannot spend a case's whole budget before its
    verdict is computed. ``phase_seconds`` is reassigned (not mutated) after
    each step, so a caller holding the result sees which diagnostics finished.
    """
    if auto_expr is not None:
        t = time.perf_counter()
        result.normalized_output = _normalised_text(auto_expr, result.raw_output)
        result.phase_seconds = {**result.phase_seconds,
                                "normalise": time.perf_counter() - t}

    # -- profile (diagnostics only; cannot change the verdict) ---------------
    if with_profile and case_def.surface == EntrySurface.DSL and derived.get("bundle"):
        t = time.perf_counter()
        try:
            prof = profile_dsl_estimand(
                derived["bundle"].estimand,
                nuisances=derived["bundle"].nuisances,
                identities=derived["bundle"].identities,
            )
            result.profile = prof.to_dict()
        except Exception as exc:
            result.profile = {"available": False,
                              "reason": f"{type(exc).__name__}: {exc}"}
        result.phase_seconds = {**result.phase_seconds,
                                "profile": time.perf_counter() - t}


def run_case(row: BenchmarkRow, repo_root, *, with_profile: bool = True,
             formal: bool = False,
             verdict_ready: Optional[Callable[[CaseResult], None]] = None,
             deadline: Optional[float] = None) -> CaseResult:
    """Run one case through every layer and score it.

    ``verdict_ready``, when given, is called with the result as soon as every
    verdict field is final and BEFORE the display-only diagnostics
    (:func:`_post_verdict_diagnostics`) run, so a caller with a wall-clock
    budget can keep the verdict when only the diagnostics overrun.

    ``deadline``, when given, is a SOFT deadline (``time.monotonic()``
    seconds) for the symbolic comparisons only: ``compare.compare_symbolic``
    stops at its next check once it has passed and returns INCORRECT at level
    E with ``SYMBOLIC_BUDGET_EXHAUSTED`` (compare.py, "Budget"). The numerical
    layer is never subject to it: it runs in full whatever the clock says,
    because it is the basis of the verdict (level D when the symbolic layers
    stopped and the numbers agree); a caller's hard stop -- the development
    runner's alarm -- remains the only bound on it. ``None`` (the default) is
    the unbounded behaviour.
    """
    t0 = time.perf_counter()
    try:
        case_def = load_case(row)
    except Exception as exc:
        return CaseResult(
            benchmark_id=row.benchmark_id, severity=Severity.HARNESS_ERROR,
            equivalence_level=EquivalenceLevel.E,
            comparison_status=ComparisonStatus.NOT_ATTEMPTED,
            numerical_status=NumericalStatus.NOT_ATTEMPTED,
            formal_status=FormalStatus.NOT_ATTEMPTED,
            entry_surface=row.entry_surface.value,
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            runtime_seconds=time.perf_counter() - t0,
        )

    # The ordinary call keeps its two-argument shape, which callers
    # and tests wrap; only the formal mode passes the extra keyword.
    derived = (_derive(case_def, repo_root, formal=True) if formal
               else _derive(case_def, repo_root))
    auto_expr = derived["expr"]

    result = CaseResult(
        benchmark_id=row.benchmark_id,
        severity=Severity.HARNESS_ERROR,
        equivalence_level=EquivalenceLevel.NA,
        comparison_status=ComparisonStatus.NOT_ATTEMPTED,
        numerical_status=NumericalStatus.NOT_ATTEMPTED,
        formal_status=FormalStatus.NOT_ATTEMPTED,
        entry_surface=case_def.surface.value,
        derivation_seconds=derived["seconds"],
        raw_output=derived["raw_text"][:20000],
        latex_output=derived["latex"][:20000],
        assumptions=derived["assumptions"],
        warnings=derived["warnings"],
        error=derived["error"],
        traceback=derived["traceback"],
        autoeif_verdict=derived.get("verdict", "") or "",
        autoeif_route=derived.get("route", "") or "",
        dependency_contract=derived.get("dependency_contract", {}) or {},
        raw_output_chars=len(derived["raw_text"] or ""),
    )
    contract_seconds = derived.get("contract_seconds")
    result.phase_seconds = {
        "derive": (derived["seconds"] - contract_seconds if contract_seconds is not None
                   else derived["seconds"]),
        "contract": contract_seconds,
        "compare": None, "numeric": None, "normalise": None, "profile": None,
    }
    result.warnings.extend(derived.get("warnings_extra", []) or [])
    result.formal_status, result.formal = formal_layer(
        derived, case_def.surface, formal)
    pres = derived.get("pipeline_result")
    if pres is not None and getattr(pres, "tangent", None) is not None:
        try:
            result.tangent_status = str(pres.tangent.to_dict())[:2000]
        except Exception:
            result.tangent_status = "<tangent result not renderable>"
    if pres is not None:
        result.restricted_efficiency_status = _restricted_efficiency_status(pres)
    if auto_expr is not None:
        result.expression_size = expression_size(auto_expr)
    # ``normalized_output`` and ``profile`` are display-only and run after
    # the verdict: see :func:`_post_verdict_diagnostics`.

    def finish() -> CaseResult:
        result.runtime_seconds = time.perf_counter() - t0
        if verdict_ready is not None:
            verdict_ready(result)
        _post_verdict_diagnostics(result, derived, case_def, auto_expr, with_profile)
        result.runtime_seconds = time.perf_counter() - t0
        return result

    # Resolved once, above the negative branch: negative cases compare
    # formulas too (on their own axis), so both paths need it.
    sym_plan: Optional[SymbolicPlan] = case_def.resolved_symbolic()

    # -- negative cases are scored on behaviour, not on a formula ------------
    if row.is_negative:
        sev, note = _score_negative(row, derived, case_def.surface)
        result.severity = sev
        result.equivalence_level = EquivalenceLevel.NA
        result.notes.append(note)

        # The severity above answers "did it decline?". It does NOT answer "is
        # the formula right?"; a case can have opposite answers: the returned
        # expression can be the correct EIF for a parameter whose usual
        # point-mass justification does not apply. Comparing anyway -- and
        # recording the outcome on its own axis, without touching the severity
        # -- keeps both facts instead of letting one hide the other.
        if sym_plan is not None and sym_plan.reference is not None and auto_expr is not None:
            t_cmp = time.perf_counter()
            try:
                neg_cmp = cmp_mod.compare_symbolic(
                    auto_expr, sym_plan.reference,
                    notation_map=sym_plan.notation_map,
                    alphabet=sym_plan.alphabet,
                    reference_centered=sym_plan.reference_centered,
                    psi=sym_plan.psi_symbol,
                    identities=(list(cmp_mod.GENERIC_IDENTITIES)
                                + _case_identities(sym_plan, derived, row)),
                    auto_centered=sym_plan.auto_centered,
                    discrete_support=sym_plan.discrete_support,
                    definitions=sym_plan.definitions,
                    deadline=deadline,
                )
                result.comparison = neg_cmp.to_dict()
                result.comparison_status = neg_cmp.status
                result.adjudication["formula_agreement"] = neg_cmp.status.value
            except Exception as exc:
                result.adjudication["formula_agreement"] = "NOT_COMPARED"
                result.notes.append(
                    f"formula comparison on a negative case failed: "
                    f"{type(exc).__name__}: {exc}"[:200])
            result.phase_seconds["compare"] = time.perf_counter() - t_cmp
        else:
            result.adjudication["formula_agreement"] = "NO_MACHINE_READABLE_REFERENCE"

        result.adjudication["obstruction_evidence"] = json.dumps(
            obstruction_evidence(derived), sort_keys=True)
        if derived.get("path_obstruction"):
            result.adjudication["path_obstruction"] = dict(derived["path_obstruction"])
        if derived.get("target_obstruction"):
            result.adjudication["target_obstruction"] = dict(derived["target_obstruction"])
        _fill_adjudication(result, derived)
        return finish()

    # -- layers 1-3 ----------------------------------------------------------
    sym: Optional[SymbolicPlan] = sym_plan
    t_cmp = time.perf_counter()
    if sym is not None:
        identities = list(cmp_mod.GENERIC_IDENTITIES) + _case_identities(sym, derived, row)
        comparison = cmp_mod.compare_symbolic(
            auto_expr, sym.reference,
            notation_map=sym.notation_map, alphabet=sym.alphabet,
            reference_centered=sym.reference_centered, psi=sym.psi_symbol,
            identities=identities, auto_centered=sym.auto_centered,
            discrete_support=sym.discrete_support, definitions=sym.definitions,
            deadline=deadline,
        )
    else:
        comparison = cmp_mod.ComparisonResult(
            ComparisonStatus.REFERENCE_NOT_MACHINE_READABLE, EquivalenceLevel.E,
            detail="the case declares no symbolic plan",
        )
    result.comparison = comparison.to_dict()
    result.comparison_status = comparison.status
    result.phase_seconds["compare"] = time.perf_counter() - t_cmp

    # -- layers 4-5 ----------------------------------------------------------
    # Unconditional, whatever ``deadline`` says: the numerical layer is the
    # verdict's basis when the symbolic layers stopped short, so a comparison
    # that used up its soft budget must not take this layer with it.
    t_num = time.perf_counter()
    num_plan = case_def.resolved_numeric()
    if num_plan is not None:
        report = (_continuous_numeric_layer(num_plan, auto_expr,
                                            _declared_parameter_domain(case_def, repo_root))
                  if isinstance(num_plan, ContinuousNumericPlan)
                  else _numeric_layer(num_plan, auto_expr))
        if isinstance(num_plan, NumericPlan) and num_plan.raw_atom_values is not None:
            _raw_derivative_check(num_plan, derived, report)
        result.numerical = report
        result.numerical_status = NumericalStatus(report["status"])
        result.reference_selfcheck = report["reference_selfcheck"]
        if num_plan.approximation_note:
            result.notes.append(num_plan.approximation_note)
        if not num_plan.point_mass_path_legal:
            result.notes.append(
                "restricted model: the point-mass path leaves the model, so a "
                "numerical pass here is evidence for 'a gradient', not for "
                "'the efficient influence function'"
            )
    else:
        result.numerical = {"status": NumericalStatus.NOT_ATTEMPTED.value}
        # A positive case with no numerical layer is checked by the symbolic
        # comparison ALONE. That is a weaker position than the corpus default
        # and the reader must be able to see it: a wrong formula on such a row
        # can only ever score as a mismatch, never as a numerical failure.
        result.notes.append(
            "SYMBOLIC_ONLY: this case declares no numerical plan, so the "
            "formula is checked by symbolic comparison alone; a disagreement "
            "here has no independent numerical adjudication")
    result.phase_seconds["numeric"] = time.perf_counter() - t_num

    sev, level, note = _score_positive(comparison, result.numerical, derived)
    # A level-C claim means "equal after an explicitly PROVED change of
    # representation". A prose `representation_change` alone never promotes a
    # FAILED symbolic comparison: that would score "described" as "proved".
    #
    # The promotion must be earned by a witness the runner re-checks for
    # itself: the reference rewritten in AutoEIF's representation, compared
    # with the same machinery as the primary comparison. Prose alone is kept
    # and printed, but decides nothing.
    if sev == Severity.REPRESENTATION_FAILURE and sym is not None:
        t_witness = time.perf_counter()
        witness_cmp, link_cmp = representation_witness_evidence(
            auto_expr, sym, identities, deadline=deadline)
        result.phase_seconds["compare"] = (
            (result.phase_seconds.get("compare") or 0.0)
            + time.perf_counter() - t_witness)
        if witness_cmp is not None:
            result.adjudication["representation_witness"] = witness_cmp.to_dict()
            result.adjudication["representation_witness_reference_link"] = (
                link_cmp.to_dict())
        promoted, extra_note = score_representation_promotion(
            sym.representation_change, witness_cmp, link_cmp)
        if promoted is not None:
            sev, level, note = promoted
        if extra_note:
            result.notes.append(extra_note)
    # Layer 4R: a case that DECLARES its restricted model is compared with
    # the projection of its reference onto the declared tangent space, not with
    # the reference's printed form. ESTABLISHED gives the new class at level B;
    # ordinary formula agreement cannot bypass a failed restricted comparison.
    if case_def.restricted_model:
        from .restricted import (
            restricted_comparison,
            restricted_reference_validated,
            score_restricted,
        )

        result.restricted_comparison = restricted_comparison(
            case_def, num_plan, auto_expr, repo_root, deadline=deadline)
        # The ordinary numeric plan may declare no legal reference paths.
        # Complete independent checks on the declared model can supply that
        # exact coverage deficit. Other self-check failures, explicitly supplied
        # bad/empty scores, and HARNESS_ERROR scores remain unchanged.
        if (isinstance(num_plan, NumericPlan) and not num_plan.point_mass_path_legal
                and num_plan.tangent_scores is None
                and result.reference_selfcheck == "ERROR: no legal reference directions"
                and result.numerical.get("status") in ("PASS", "FAIL")
                and restricted_reference_validated(result.restricted_comparison)):
            result.numerical["ordinary_reference_selfcheck"] = result.reference_selfcheck
            result.numerical["reference_selfcheck"] = result.reference_selfcheck = "PASS"
            result.numerical["reference_validation_scope"] = "DECLARED_TANGENT"
            result.notes.append(
                "The reference was checked independently on the complete declared "
                "tangent basis at every finite law and as rational identities on "
                "the generic model law; this supplies the ordinary plan's missing "
                "legal-reference directions. Scope remains DECLARED.")
        sev, level, note, extra_note = score_restricted(
            result.restricted_comparison, sev, level, note)
        if extra_note:
            result.notes.append(extra_note)
    if row.expected_behavior is ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION:
        sev, level, note = _apply_assumption_requirement(
            row, result, derived, sev, level, note)
    result.severity = sev
    result.equivalence_level = level
    result.notes.append(note)
    if comparison.budget:
        result.notes.append(_symbolic_budget_note(comparison.budget))

    # A benchmark whose own reference failed its self-check is not evidence
    # about AutoEIF, and must not be reported as though it were.
    if result.reference_selfcheck not in ("PASS", "NOT_ATTEMPTED"):
        result.notes.append(
            f"BENCHMARK DEFECT: the reference formula failed its own check "
            f"({result.reference_selfcheck}); this row measures the benchmark, "
            f"not AutoEIF"
        )
        result.severity = Severity.HARNESS_ERROR

    result.adjudication["formula_agreement"] = result.comparison_status.value
    _fill_adjudication(result, derived)
    return finish()
