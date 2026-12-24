"""EIFResult — the user-facing result of autoeif.derive()."""
import hashlib
import json
from dataclasses import dataclass, field
from textwrap import wrap as _wrap
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import sympy as sp

from ._printing_guard import undefined_function_numbers_are_not_complex

if TYPE_CHECKING:  # import cycle at runtime; only the name is needed here
    from ._pipeline.engine import DerivationCondition
    from .density_binding import RawContext
    from .density_functional import DensityFunctional
    from .exceptional_law import ExceptionalLawObstruction
    from .path_semantics import PathAssessment
    from .provenance import ProvenanceReport
    from .regularity import RegularityReport
    from .target import TargetProgram
    from .target_implicit import RootStage


def _tex_escape(text: str) -> str:
    """Make an assumption sentence safe to drop into a LaTeX text box."""
    for ch, rep in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                    ("$", r"\$"), ("&", r"\&"), ("#", r"\#"),
                    ("{", r"\{"), ("}", r"\}")):
        text = text.replace(ch, rep)
    return text


@dataclass
class ResidualIntegral:
    """A surviving ``sp.Integral`` node in the post-pipeline EIF.

    Surfaces leftover integrals that the sifter and refolder could not
    eliminate (typically density-bearing residuals or unsifted Diracs).
    The ``hint`` field carries a one-line tip toward a likely fix.
    """
    expr: sp.Expr
    limits: tuple
    hint: str


def _hint_for(integrand: sp.Expr) -> str:
    """Heuristic hint for a single residual integrand."""
    # 1) Unsifted DiracDelta — almost always indicates a sifter miss.
    if integrand.has(sp.DiracDelta):
        return "an unsifted Dirac delta remains: the sifting step did not remove it"
    # 2) Density-bearing residual: any sp.Function whose name is 'f' or
    #    starts with 'f_' (matches JOINT_DENSITY and per-RV
    #    MARGINAL_DENSITY[rv] atoms, named ``f_<rv>``).
    for fcall in integrand.atoms(sp.Function):
        fname = getattr(fcall.func, "__name__", "")
        if fname == "f" or fname.startswith("f_"):
            return (
                "density-bearing residual; consider passing identities= to "
                "derive(), e.g. probability_normalisation() or "
                "score_based_identities()"
            )
    # 3) Default: leftover integral with no obvious diagnosis.
    return "leftover integral; substitute sp.Symbol('psi_plug') by hand to lambdify"


def _join_names(names) -> str:
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def describe_density_binding(binding) -> str:
    """One readable sentence for what a density head denotes.

    The structured record (coordinates, modality, integrated-out coordinates,
    base density, perturbation flag) stays on the :class:`DensityBinding`;
    this is the statement a person reads: which coordinates the head is a
    density of, what it was obtained from, and whether it moves with P.
    """
    coords = tuple(getattr(binding, "coordinates", ()) or ())
    modality = tuple(getattr(binding, "modality", ()) or ())
    integrated = tuple(getattr(binding, "integrated_out", ()) or ())
    base = str(getattr(binding, "base", "") or "")
    moves = bool(getattr(binding, "perturbed", True))
    kinds = []
    for kind in modality:
        if kind not in kinds:
            kinds.append(kind)
    kind_text = " and ".join(kinds)
    subject = ", ".join(str(c) for c in coords)
    if len(coords) > 1:
        subject = f"({subject})"
    if base == "declared_by_caller":
        text = f"a fixed function of {subject}, declared in the model"
        definition = str(getattr(binding, "definition_str", "") or "")
        if definition:
            text += f" as {definition}"
    elif not integrated:
        text = f"the joint density of {subject}"
        if kind_text:
            text += f" ({kind_text})"
    else:
        text = f"the marginal density of {subject}"
        if kind_text:
            text += f" ({kind_text})"
        text += f", the density {base} with {_join_names(integrated)} integrated out"
    text += ("; it varies with P" if moves else "; it does not vary with P")
    return text


STRUCTURAL_STAGE_ENCODING = "autoeif.sympy.srepr.order-none.bound-dummies.v1"


def _canonical_srepr(expr, *, structural_order: str | None = None) -> str:
    """``srepr`` with bound dummies renamed by first appearance.

    Lowering introduces ``Dummy`` integration variables whose printed form
    carries a process-global counter, so the plain ``srepr`` of the same
    estimand differs between two derivations. Renaming them in traversal order
    makes the fingerprint a function of the expression's structure only.
    """
    if structural_order not in (None, "none"):
        raise ValueError("structural_order must be None (default srepr) or 'none' (raw structure)")
    expr = sp.sympify(expr)
    dummies: List[sp.Dummy] = []
    seen: set = set()
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Dummy) and node not in seen:
            seen.add(node)
            dummies.append(node)
    if dummies:
        expr = expr.xreplace({
            d: sp.Symbol(f"_bound{i}_{d.name}", **d.assumptions0)
            for i, d in enumerate(dummies)})
    if structural_order == "none":
        from .score_calculus._algebra import raw_srepr

        return raw_srepr(expr)
    # Printer fast path only: the text (and so every hash of it) is unchanged.
    with undefined_function_numbers_are_not_complex():
        return sp.srepr(expr)


def _fingerprint(expr, *, structural_order: str | None = None) -> Optional[str]:
    """SHA-256 of the canonical form; ``None`` when there is no such stage.

    A stage that exists but cannot be printed is reported as such rather than
    silently omitted or allowed to break the record.
    """
    if structural_order not in (None, "none"):
        raise ValueError("structural_order must be None (default srepr) or 'none' (raw structure)")
    if expr is None:
        return None
    try:
        if isinstance(expr, sp.Basic):
            text = _canonical_srepr(expr, structural_order=structural_order)
        else:
            # DSL objects (``Expectation``, ``RV``) are dataclasses whose repr
            # is structural. A repr carrying a memory address is not, and is
            # refused rather than hashed into a run-dependent value.
            text = f"{type(expr).__qualname__}:{expr!r}"
            if " at 0x" in text:
                return "unfingerprintable:identity-bearing-repr"
    except Exception as exc:  # pragma: no cover - defensive
        return f"unfingerprintable:{type(exc).__name__}"
    payload = text.encode("utf-8")
    if structural_order == "none":
        payload = STRUCTURAL_STAGE_ENCODING.encode("utf-8") + b"\0" + payload
    return hashlib.sha256(payload).hexdigest()


@dataclass
class EIFResult:
    raw: sp.Expr        # post-sift, post-refold symbolic EIF
    estimand: object    # the original DSL Estimand
    nuisances: List
    # Audit list of model assumptions accumulated from user-supplied
    # ``ModelIdentity`` objects passed to ``derive(..., identities=[...])``.
    # Empty when no identities were applied.
    assumptions: Tuple[str, ...] = field(default_factory=tuple)
    #: :class:`autoeif.regularity.RegularityReport` for ``raw``. When its
    #: ``is_l2_candidate`` is False the expression is not square-integrable and
    #: is NOT an efficient influence function, whatever else it may be useful
    #: for. ``None`` only if the analysis was not run.
    regularity: Optional["RegularityReport"] = None
    #: name -> :class:`autoeif.density_binding.DensityBinding` for every density
    #: alias this derivation synthesised (``f_X_R``, ``f_R``, ``f_A_L``, ...).
    #: Verification needs what those heads MEAN -- coordinate order, which
    #: coordinates were integrated out, the base density and the dominating
    #: measure -- and none of that is recoverable from the name. Empty when the
    #: derivation produced no generated density head.
    density_bindings: dict = field(default_factory=dict)
    #: :class:`autoeif.provenance.ProvenanceReport` for the estimand: which
    #: sources it depends on (the law, declared fixed objects, undeclared
    #: heads) and which head contributed each. ``None`` when the estimand had
    #: no lowered expression to analyse.
    provenance: Optional["ProvenanceReport"] = None

    #: Typed ``DerivationCondition`` records produced by the checks that ran.
    #: ``assumptions`` above is their human-readable rendering; graders must use
    #: THESE, because a sentence is not evidence and its formatting is not a
    #: mathematical fact.
    conditions: Tuple["DerivationCondition", ...] = field(default_factory=tuple)

    #: The lowered input (nested integrals of densities) the derivation
    #: differentiated, and the sifted derivative BEFORE refolding and identity
    #: rewriting, kept by reference so the dependency record can fingerprint
    #: the actual stages. ``derivative`` is ``None`` on the implicit and
    #: efficient-score routes, which assemble their output differently.
    lowered: Optional[sp.Expr] = field(default=None, repr=False, compare=False)
    derivative: Optional[sp.Expr] = field(default=None, repr=False, compare=False)
    #: :class:`autoeif.exceptional_law.ExceptionalLawObstruction` when the
    #: target is a recognised selector shape whose declared model does not
    #: exclude ties: a statement about the TARGET at an exhibited law, bound to
    #: the lowering and never read off ``raw``. A separate axis -- it does not
    #: move :attr:`eif_claim` or ``assumptions``. ``None`` otherwise.
    target_obstruction: Optional["ExceptionalLawObstruction"] = field(
        default=None, repr=False, compare=False)
    #: :class:`autoeif.nonregular_target.PointEvaluationObstruction` -- set by
    #: ``derive(model=...)`` when the declared model was assessed. An
    #: established obstruction refuses BEFORE differentiation, so a result that
    #: carries one holds a withheld or not-established statement. ``None`` when no
    #: model was declared or the target is not a recognised shape.
    nonregularity_statement: Optional[Any] = field(
        default=None, repr=False, compare=False)
    #: when the estimand declares a restricted model whose efficient influence
    #: function is a tangent-space PROJECTION of the derived one (the Markov model M2
    #: of the MDP add-on), ``raw`` is the projection, ``unprojected`` the refolded
    #: expression it was projected from, and ``tangent_projection`` the record (stage
    #: weights replaced, new nuisances with their definitions, obligations). ``None``
    #: when nothing was projected.
    unprojected: Optional[sp.Expr] = field(default=None, repr=False, compare=False)
    tangent_projection: Optional[dict] = field(default=None, repr=False, compare=False)
    #: name -> :class:`autoeif.fixed_point.FixedPointBinding` for every object the
    #: fixed-point derivation introduced (the value ``q``, its policy average,
    #: the occupancy and the two ratios): what each name DENOTES, the counterpart of
    #: ``density_bindings``. Empty on every other route.
    fixed_point_bindings: dict = field(default_factory=dict, repr=False, compare=False)
    #: The COMPILED DERIVATIVE (the representer), retained separately from the
    #: checked candidate. The fixed-point route keeps the sifted/refolded derivative before its
    #: definitional renaming; the expression pipeline snapshots the compiler's
    #: post-refold output before any candidate override or tangent projection.
    #: ``None`` on routes that do not retain this separate compiler output.
    compiled_derivative: Optional[sp.Expr] = field(default=None, repr=False, compare=False)
    #: Opt-in dominated route: retain raw score action and independently
    #: centered derivative identities before any checked-candidate replacement.
    compiled_derivative_stages: dict = field(default_factory=dict, repr=False, compare=False)
    #: Explicit dominated-path source/representer bridge; no certificate implied.
    density_functional: Optional["DensityFunctional"] = field(default=None, repr=False)
    density_functional_reason: str = ""
    #: Root compositions retain the immutable input program and the actual
    #: equation/Jacobian/implicit-derivative stages. The fixed-parameter outer
    #: derivative is kept separate from the assembled derivative.
    #: Empty unless a root composition ran.
    target_program: Optional["TargetProgram"] = field(default=None, repr=False, compare=False)
    root_stages: Tuple["RootStage", ...] = field(default_factory=tuple, repr=False, compare=False)
    root_outer_derivative: Optional[sp.Expr] = field(default=None, repr=False, compare=False)
    #: Only no-refold derivations carry this creation-time conversion context.
    #: Raw IR embeds executable declarations; this object is not a replay registry.
    raw_context: Optional["RawContext"] = field(default=None, repr=False, compare=False)
    #: Opt-in source applicability analysis, not a proof or a verification axis.
    #: Absent unless the opt-in analysis ran.
    path_assessment: Optional["PathAssessment"] = field(default=None, repr=False, compare=False)
    #: Every quotient denominator, positivity and domain condition the
    #: derivation uses (lowered target, compiled derivative, returned
    #: expression), plus the adjudicator's own open conditions, as typed records
    #: ``{kind, statement, origin, discharged: False}``. Recorded
    #: unconditionally, never discharged, and outside the dependency contract,
    #: so it moves no fingerprint or verdict. Distinct from the
    #: :attr:`open_conditions` property (undischarged derivation-condition
    #: statements).
    open_condition_records: Tuple[dict, ...] = field(default_factory=tuple, repr=False,
                                                     compare=False)
    #: :class:`autoeif.adjudication.AdjudicationRecord` when ``derive(model=...)``
    #: adjudicated the target before differentiating; ``None`` otherwise.
    adjudication: Optional[Any] = field(default=None, repr=False, compare=False)

    #: Claim vocabulary. These are not booleans: "no obstruction
    #: was found" and "this is an efficient influence function" are different
    #: statements, and only the first is anything this surface can establish.
    NOT_L2 = "NOT_AN_L2_FUNCTION"
    UNDECIDED = "UNDECIDED"
    CONDITIONAL = "CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS"
    NO_OBSTRUCTION = "NO_OBSTRUCTION_FOUND"

    #: Schema version of :meth:`dependency_contract`. Bump it when the shape
    #: changes, so a stored contract cannot be silently compared against a
    #: different one.
    CONTRACT_SCHEMA = 2

    def dependency_contract(self, *, structural_order: str | None = None) -> dict:
        """What this derivation depended on, and under which measures.

        Exposes what the derivation recorded: ``provenance`` records which
        sources the target varies with and which head contributed each,
        ``density_bindings`` records what every generated density head MEANS
        (coordinate order, which coordinates were integrated out, the base
        density and the dominating measure), and ``conditions`` records the
        typed obligations. It computes no new dependence and makes no claim of
        its own.

        What it is NOT: declared provenance is visible bookkeeping, not proved
        exogeneity or independence, and a complete contract here says nothing
        about path admissibility, integrability or model efficiency.
        """
        if structural_order not in (None, "none"):
            raise ValueError("structural_order must be None (default srepr) or 'none' (raw structure)")
        prov = self.provenance
        root = getattr(prov, "root", None)
        sources = sorted(
            f"{getattr(s, 'kind', '?')}:{getattr(s, 'name', '?')}"
            for s in (getattr(root, "sources", ()) or ())
        )
        bindings = {}
        for name, binding in sorted((self.density_bindings or {}).items()):
            bindings[str(name)] = describe_density_binding(binding)
        unresolved = tuple(
            c.statement for c in (self.conditions or ()) if not c.discharged
        )
        # An unavailable contract must say why. Without this a reader sees
        # `available: false` with no sources and has no way to tell "this route
        # does not record dependence" from "this target depends on
        # nothing" -- and the second reading would be badly wrong.
        reason = "" if prov is not None else (
            "no provenance was recorded: the estimand exposes no lowered "
            "expression, which is the case for routes that bypass the ordinary "
            "lowering/differentiation pipeline (the score-operator and "
            "stationary-distribution drivers)"
        )
        record = {
            "schema": self.CONTRACT_SCHEMA,
            "available": prov is not None,
            "reason": reason,
            "varies_with_P": bool(getattr(prov, "varies_with_P", False)),
            "sources": sources,
            "by_head": [list(pair) for pair in (getattr(prov, "by_head", ()) or ())],
            "density_bindings": bindings,
            "conditions": [
                {
                    "origin": getattr(c, "origin", ""),
                    "kind": getattr(c, "kind", ""),
                    "statement": getattr(c, "statement", ""),
                    "target": str(getattr(c, "target", "")),
                    "discharged": bool(getattr(c, "discharged", False)),
                    # Records the exact mathematical subjects
                    # (``target_srepr``/``target_display``) only when the
                    # optional display pass ran; other condition records and
                    # their hashes are unaffected.
                    **({"target_srepr": c.target_srepr,
                        "target_display": c.target_display}
                       if getattr(c, "origin", "") == "conditional_density_pullout" else {}),
                }
                for c in (self.conditions or ())
            ],
            "unresolved_obligations": list(unresolved),
            "assumptions": list(self.assumptions or ()),
        }
        if self.fixed_point_bindings:
            # Only where the fixed-point route ran, so records of other routes
            # carry no such field.
            record["fixed_point_bindings"] = {
                str(k): b.to_json() for k, b in sorted(self.fixed_point_bindings.items())}
        if self.raw_context is not None:
            record["raw_semantics"] = self.raw_context.to_json()
        if self.root_stages:
            record["root_stages"] = [stage.to_json() for stage in self.root_stages]
        if self.path_assessment is not None:
            record["path_semantics"] = self.path_assessment.to_dict()
        if self.compiled_derivative_stages:
            record["compiled_derivative_stages"] = self.compiled_derivative_stages
        if self.target_program is not None:
            from .target import solve_requirements

            domains = [requirement.to_dict() for requirement in solve_requirements(self.target_program)]
            if domains:
                # Finalize source obligations BEFORE fingerprinting the entire
                # contract; adding them afterward would leave a stale binding.
                record["source_domain_requirements"] = domains
        if structural_order == "none":
            # Opt-in diagnostic encoding: never silently transfer an old
            # stage/contract digest or change canonical candidate IR hashes.
            record["stage_fingerprint_encoding"] = STRUCTURAL_STAGE_ENCODING
        try:
            record.update(self._derivation_identity(structural_order=structural_order))
        except Exception as exc:  # the record must never break a derivation
            record["identity_error"] = f"{type(exc).__name__}: {exc}"[:300]
        # Fingerprint of everything above, so a stored record can be compared
        # with a later one without trusting either side's own description.
        record["contract_sha256"] = hashlib.sha256(json.dumps(
            record, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        return record

    def _derivation_identity(self, *, structural_order: str | None = None) -> dict:
        """What was differentiated, and fingerprints of the stages that ran.

        Read from the objects the derivation actually built -- the estimand,
        the lowered integral form, the sifted derivative and the returned
        expression -- never reconstructed from the final candidate.
        """
        def fingerprint(expression):
            return _fingerprint(expression, structural_order=structural_order)

        target_record: dict[str, Any]
        if self.target_program is not None:
            # Hash the UNSIMPLIFIED complete declaration, including equations
            # and brackets, even when SymPy cancels every root from F.
            target_json = json.dumps(self.target_program.to_dict(), sort_keys=True,
                                     separators=(",", ":"), ensure_ascii=False)
            target_record = {
                "kind": "TargetProgram",
                "expression": target_json[:2000],
                "sha256": hashlib.sha256(target_json.encode("utf-8")).hexdigest(),
            }
        else:
            target = getattr(self.estimand, "expr", None)
            if target is None:
                target = getattr(self.estimand, "equation", None)
            target_record = {
                "kind": type(self.estimand).__name__,
                "expression": str(target)[:2000] if target is not None else "",
                "sha256": fingerprint(target),
            }
        lowered = self.lowered
        integration: List[str] = []
        held: List[str] = []
        if lowered is not None:
            for node in sp.preorder_traversal(lowered):
                if isinstance(node, sp.Integral):
                    integration.extend(str(lim[0]) for lim in node.limits)
                elif type(node).__name__ == "Held":
                    held.append(str(node))
        bound = {str(d) for d in (lowered.atoms(sp.Dummy) if lowered is not None else ())}
        return {
            "target": target_record,
            "nuisances": sorted(str(getattr(n, "name", n)) for n in (self.nuisances or ())),
            # Variables integrated over in the lowered form (conditioning
            # appears there as ratios of such integrals), and the remaining free
            # symbols: parameters, held levels and point-mass coordinates.
            "integration_variables": sorted(set(integration)),
            "free_symbols": sorted(
                str(x) for x in (lowered.free_symbols if lowered is not None else ())
                if str(x) not in bound),
            "held_arguments": sorted(set(held)),
            "trace": [
                {"stage": ("outer_lowered_at_fixed_root_parameters" if self.root_stages
                           else "lowered_input"), "sha256": fingerprint(lowered)},
                {"stage": "sifted_derivative_before_refold",
                 "sha256": fingerprint(self.derivative),
                 **({} if self.derivative is not None else {
                     "reason": "this route assembles its output without the "
                               "ordinary lower/differentiate/sift sequence"})},
                *([{"stage": "outer_sifted_derivative_at_fixed_root_parameters",
                    "sha256": fingerprint(self.root_outer_derivative)},
                   {"stage": "assembled_compiled_derivative",
                    "sha256": fingerprint(self.compiled_derivative)}]
                  if self.root_stages else []),
                *([{"stage": "refolded_before_tangent_projection",
                    "sha256": fingerprint(self.unprojected)}]
                  if self.unprojected is not None else []),
                {"stage": "returned_expression", "sha256": fingerprint(self.raw)},
            ],
            **({"tangent_projection": self.tangent_projection}
               if self.tangent_projection is not None else {}),
        }

    @property
    def open_conditions(self) -> Tuple[str, ...]:
        """Assumptions that are acknowledged but neither proved nor enforced.

        These scope the result. ``[model]`` and ``[unverified]`` statements --
        a unique-argmax condition, for instance -- are conditions the caller
        inherits, not footnotes, so every public rendering carries them.
        """
        if self.conditions:
            return tuple(c.statement for c in self.conditions if not c.discharged)
        # Fall back to the rendered strings only when no typed record exists
        # (routes that record no typed conditions).
        return tuple(a for a in (self.assumptions or ())
                     if a.lstrip().startswith(("[model]", "[unverified]",
                                               "[regularity]")))

    @property
    def eif_claim(self) -> str:
        """What is actually established about ``raw`` being an EIF.

        Never affirms. The strongest value is ``NO_OBSTRUCTION_FOUND``, which
        means precisely that a narrow syntactic screen found nothing -- not that
        the expression is square integrable, represents the derivative, lies in
        the tangent space, or is efficient. Establishing those needs the
        numerical falsifier and the formal route, which this surface does not
        run.
        """
        status = getattr(self.regularity, "status", None)
        if status == "SINGULAR_TERM_SURVIVES":
            return self.NOT_L2
        if status == "UNRESOLVED" or status is None:
            return self.UNDECIDED
        if self.open_conditions:
            return self.CONDITIONAL
        return self.NO_OBSTRUCTION

    @property
    def is_efficient_influence_function(self):
        """``False`` when an obstruction is established, else ``None``.

        Never ``True``: unknown is not verified, and a screen that looks for
        one obstruction cannot certify the absence of all of them. Callers
        wanting the detail should read :attr:`eif_claim`.
        """
        return False if self.eif_claim in (self.NOT_L2,) else None

    def _qualification_lines(self, comment: str) -> str:
        """Every condition a reader must carry with the formula, as comments."""
        parts = []
        note = getattr(self.regularity, "qualification", "") or ""
        if note:
            parts.append(note)
        obstruction = self.target_obstruction
        if obstruction is not None and obstruction.established:
            parts.append(obstruction.summary)
        parts.extend(self.open_conditions)
        if not parts:
            return ""
        lines = []
        for part in parts:
            lines.extend(_wrap(part, 74))
        return "\n".join(f"{comment} {line}" for line in lines) + "\n"

    def to_latex(self) -> str:
        """LaTeX for ``raw``, preceded by every condition it depends on.

        A reader copying the formula out of a notebook must not lose the
        sentences that scope it. Every condition that scopes the formula is
        emitted, not only the singularity qualification: a formula with no
        singular term can still carry an undischarged unique-argmax condition.
        """
        from .codegen import to_latex

        body = to_latex(self.raw)
        prefix = []
        note = getattr(self.regularity, "qualification", "") or ""
        if note:
            prefix.append(r"\text{(NOT an EIF: " + note.split(".")[0].strip() + ".)}")
        obstruction = self.target_obstruction
        if obstruction is not None and obstruction.established:
            prefix.append(r"\text{(" + _tex_escape(obstruction.summary) + ")}")
        for cond in self.open_conditions:
            prefix.append(r"\text{(condition: " + _tex_escape(cond) + ")}")
        if not prefix:
            return body
        return "\\\\\n".join(prefix) + "\\\\\n" + body

    def to_python(self) -> str:
        from .codegen import to_python

        return self._qualification_lines("#") + to_python(self.raw)

    def evaluate(
        self,
        df,
        nuisances: Optional[dict] = None,
        psi_plug: Optional[float] = None,
    ):
        """Lambdify the EIF and evaluate it on a DataFrame.

        One-call counterpart to :meth:`to_python`: instead of returning
        Python source the user must ``exec()``, this builds a NumPy
        lambdified callable from ``self.raw`` and applies it directly to
        ``df`` and the user-supplied ``nuisances`` mapping.

        Parameters
        ----------
        df : pandas.DataFrame
            Must contain one column per registered RV referenced by the
            EIF, named after the RV (the ``_star`` suffix of the
            point-mass symbols is stripped — e.g. ``Y_star`` reads from
            ``df['Y']``).
        nuisances : dict[str, np.ndarray], optional
            Mapping ``func_name -> array`` for every named nuisance
            ``Function`` call appearing in ``self.raw`` (e.g. ``"pi"``,
            ``"mu1"``). Each array must be 1-D of length ``len(df)``.
        psi_plug : float, optional
            Scalar plug-in estimate of Ψ used to substitute every
            leftover ``sp.Integral`` Ψ-correction term. Required iff the
            EIF references such residuals; otherwise ignored.

        Returns
        -------
        np.ndarray
            1-D EIF array of length ``len(df)``.

        Raises
        ------
        KeyError
            If ``df`` is missing a required RV column or ``nuisances``
            is missing a required key.
        ValueError
            If the EIF references ``psi_plug`` but the caller did not
            pass one.
        """
        import numpy as np


        # ------------------------------------------------------------------
        # 1) Lazily build (and cache) the lambdified callable. The cache
        #    is keyed on the structural signature of ``self.raw`` so that
        #    if a user mutates ``raw`` in-place (uncommon, but possible —
        #    EIFResult is not frozen) the callable is rebuilt.
        # ------------------------------------------------------------------
        key = sp.srepr(self.raw)
        cache = getattr(self, "_evaluate_cache", None)
        if cache is None or cache.get("key") != key:
            cache = self._build_evaluate_cache(key)
            self._evaluate_cache = cache

        fn = cache["fn"]
        col_names: list[str] = cache["col_names"]
        nuis_names: list[str] = cache["nuis_names"]
        needs_psi: bool = cache["needs_psi"]

        # ------------------------------------------------------------------
        # 2) Collect column arrays from df with explicit error messages.
        # ------------------------------------------------------------------
        missing_cols = [c for c in col_names if c not in df.columns]
        if missing_cols:
            raise KeyError(
                f"evaluate(): df is missing the column(s) {', '.join(map(str, missing_cols))}, "
                f"which the EIF reads"
            )
        col_arrays = [np.asarray(df[c]) for c in col_names]

        # ------------------------------------------------------------------
        # 3) Collect nuisance arrays.
        # ------------------------------------------------------------------
        nuisances = nuisances or {}
        missing_nuis = [n for n in nuis_names if n not in nuisances]
        if missing_nuis:
            raise KeyError(
                f"evaluate(): the nuisances dict is missing {', '.join(map(str, missing_nuis))}"
            )
        nuis_arrays = [np.asarray(nuisances[n]) for n in nuis_names]

        # ------------------------------------------------------------------
        # 4) psi_plug handling.
        # ------------------------------------------------------------------
        if needs_psi and psi_plug is None:
            raise ValueError(
                "evaluate(): EIF references psi_plug; pass "
                "psi_plug=<your plug-in estimate>"
            )
        psi_value = 0.0 if psi_plug is None else float(psi_plug)

        # ------------------------------------------------------------------
        # 5) Call the lambdified function and broadcast the result to the
        #    DataFrame length (lambdify may collapse a constant EIF to a
        #    Python scalar).
        # ------------------------------------------------------------------
        out = fn(*col_arrays, *nuis_arrays, psi_value)
        out = np.asarray(out)
        if out.ndim == 0:
            out = np.full(len(df), float(out))
        return out

    def _build_evaluate_cache(self, key: str) -> dict:
        """Construct the lambdified callable + symbol roster for ``self.raw``.

        Mirrors the substitution scheme used by ``codegen.to_python``:
        leftover ``sp.Integral`` nodes are replaced by ``Symbol('psi_plug')``,
        ``KroneckerDelta(a, b)`` lowers to ``Piecewise``, named nuisance
        ``Function`` calls collapse to plain ``Symbol`` of the same name,
        and ``X_star`` symbols rename to ``X`` (the DataFrame column).
        """
        from .codegen import _named_nuisance_calls, _star_symbols
        from .symbols import Expectation

        expr = self.raw

        # Substitute leftover Ψ-correction Integrals with Symbol('psi_plug')
        # — same contract as ``to_python``, but applied here so the
        # callable is always buildable. ``needs_psi`` records whether such
        # a substitution actually happened.
        psi_sym = sp.Symbol("psi_plug", real=True)
        leftover_int = expr.atoms(sp.Integral)
        leftover_exp = {
            a for a in expr.atoms(sp.Function) if isinstance(a, Expectation)
        }
        leftovers = list(leftover_int) + list(leftover_exp)
        needs_psi = bool(leftovers)
        if needs_psi:
            expr = expr.xreplace({it: psi_sym for it in leftovers})

        # Star symbols become DataFrame columns.
        stars = _star_symbols(expr)
        col_map = {s: sp.Symbol(s.name[: -len("_star")], real=True) for s in stars}
        col_syms = [col_map[s] for s in stars]
        col_names = [c.name for c in col_syms]

        # Named nuisance calls collapse to a same-named Symbol.
        nuis_calls = _named_nuisance_calls(expr)
        nuis_syms = [sp.Symbol(c.func.__name__) for c in nuis_calls]
        nuis_names = [s.name for s in nuis_syms]
        nuis_sub = {call: sym for call, sym in zip(nuis_calls, nuis_syms)}

        # Vectorisable KroneckerDelta lowering (matches to_python).
        expr_pw = expr.replace(
            sp.KroneckerDelta,
            lambda a, b: sp.Piecewise((1, sp.Eq(a, b)), (0, True)),
        )
        expr_lamb = expr_pw.xreplace(nuis_sub).xreplace(col_map)

        # Detect whether psi_plug actually survived all the rewrites
        # (it is possible for a user to pass a raw EIF that already
        # eliminated every Integral, in which case psi_plug is unused).
        needs_psi = needs_psi and (psi_sym in expr_lamb.free_symbols)

        args = col_syms + nuis_syms + [psi_sym]
        fn = sp.lambdify(args, expr_lamb, modules="numpy")
        return {
            "key": key,
            "fn": fn,
            "col_names": col_names,
            "nuis_names": nuis_names,
            "needs_psi": needs_psi,
        }

    def residuals(self) -> List[ResidualIntegral]:
        """Surface every surviving ``sp.Integral`` node in ``self.raw``.

        Returns one :class:`ResidualIntegral` per Integral subtree, with
        a one-line ``hint`` chosen by simple heuristics:

        - integrand contains a ``DiracDelta`` → suspect a sifter miss;
        - integrand contains a registered density atom (``f`` or
          ``f_<rv>``) → suggest passing ``identities=`` to ``derive()``
          (e.g. probability normalisation or score-based identities);
        - otherwise → suggest manually substituting a plug-in symbol
          before lambdifying.

        Pure additive: does not modify the raw EIF or change downstream
        codegen.
        """
        out: list[ResidualIntegral] = []
        for node in sp.preorder_traversal(self.raw):
            if isinstance(node, sp.Integral):
                out.append(
                    ResidualIntegral(
                        expr=node,
                        limits=tuple(node.limits),
                        hint=_hint_for(node.function),
                    )
                )
        return out

    # ------------------------------------------------------------------
    # Inference convenience methods (delegate to ``autoeif.inference``)
    # ------------------------------------------------------------------
    def point_estimate(self, df, nuisance_arrays, psi_plug):
        """One-step estimator ψ_plug + mean(EIF). See ``autoeif.inference.point_estimate``."""
        from .inference import point_estimate
        return point_estimate(self, df, nuisance_arrays, psi_plug)

    def confidence_interval(self, df, nuisance_arrays, psi_plug, alpha: float = 0.05):
        """Asymptotic-normal CI. See ``autoeif.inference.confidence_interval``."""
        from .inference import confidence_interval
        return confidence_interval(self, df, nuisance_arrays, psi_plug, alpha)

    def bootstrap_ci(self, df, nuisance_arrays, psi_plug, B: int = 1000, alpha: float = 0.05, seed=None):
        """Percentile bootstrap CI. See ``autoeif.inference.bootstrap_ci``."""
        from .inference import bootstrap_ci
        return bootstrap_ci(self, df, nuisance_arrays, psi_plug, B, alpha, seed)

    def cross_fit(self, df, nuisance_models, folds: int = 5, seed=None):
        """K-fold cross-fitted nuisance estimation. See ``autoeif.inference.cross_fit``."""
        from .inference import cross_fit
        return cross_fit(self, df, nuisance_models, folds, seed)

    def to_martingale_form(self) -> "EIFResult":
        """Cosmetic rewrite of Cox-style martingale residuals.

        Replaces patterns ``Δ*·δ(T − T*)·g(T)`` (the engine's raw
        Gâteaux emission) by counting-process notation ``g(s)·dN_T(s)``
        — the textbook form. Symbolically equivalent; numerically
        equivalent under the data sigma-algebra. Adds the
        ``"counting-process notation"`` audit assumption.
        """
        from .codegen import to_martingale_form
        return EIFResult(
            raw=to_martingale_form(self.raw),
            estimand=self.estimand,
            nuisances=self.nuisances,
            assumptions=self.assumptions + ("counting-process notation",),
        )
