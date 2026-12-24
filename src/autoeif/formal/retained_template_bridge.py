"""SymPy binding (not a Lean proof) of the retained compiled derivative to a route's
template representer.

Most proof routes render the certificate's ``hRepr`` from a representer written
from the estimand (``representer_for(spec)`` and its per-family siblings), not
from the derivative the derivation retained. Their ``derivative_bound`` flag only
says that the ``deriv`` definition over that template elaborated. Nothing in the
template itself ties it to the derivative AutoEIF actually compiled.

This module supplies that tie as a symbolic step (``docs/trust-model.md``, "Symbolic
layer: the step Ψ → DΨ"): equivalence between the retained compiler IR
and the Lean-renderable expression is a SymPy operation, recorded and never
reported as Lean-proved. The check is

    simplify(expand(to_sympy(retained) - to_sympy(template)))

and it accepts three outcomes:

* ``EQUAL`` -- the difference is zero;
* ``EQUAL_MOD_CONSTANT`` -- the difference contains no observation coordinate
  (no ``<coord>_star`` symbol). Then ``D_h(s) = <h, s>`` is the same functional
  for both on the mean-zero tangent directions the certificate quantifies over,
  because ``<c, s> = c E[s] = 0``;
* ``EQUAL_MOD_CONSTANT_ON_SUPPORT`` -- the route declares a finite support for
  some binary coordinates (``TEMPLATE_SUPPORTS``), and the difference evaluated on
  every cell of it is free of observation coordinates and the same constant in
  every cell; the support is a Lean law hypothesis of the certificate.

Anything else -- a nonzero observation-dependent difference, a template the
route does not render as IR, a conversion failure -- is ``REFUSED`` with its
reason. SymPy's ``simplify`` is a heuristic normaliser, so a refusal says "not
shown equal", never "different"; it fails closed.

Routes that render ``hRepr`` from the retained node themselves
(``takes_compiled_derivative``) are recorded as ``LEAN_RENDERED`` and need no
bridge. The template map is keyed by route name.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import sympy as sp

from ..bounded_symbolic import SymbolicBoundExceeded, ops, run_bounded
from ..ir import IRNode, candidate_hash, to_sympy

__all__ = [
    "BOUND_STATUSES",
    "TEMPLATE_RENDERERS",
    "RetainedBinding",
    "bind_retained_derivative",
    "binding_note",
]

#: Statuses under which the certificate's derivative is the retained one.
BOUND_STATUSES = frozenset({"LEAN_RENDERED", "EQUAL", "EQUAL_MOD_CONSTANT",
                            "EQUAL_MOD_CONSTANT_ON_SUPPORT", "CERTIFIED_CANDIDATE_IDENTITY"})
TRUSTED_STATUSES = frozenset({"EQUAL", "EQUAL_MOD_CONSTANT", "EQUAL_MOD_CONSTANT_ON_SUPPORT",
                              "CERTIFIED_CANDIDATE_IDENTITY"})

#: Reason codes of a REFUSED binding whose symbolic comparison was stopped by
#: AutoEIF's symbolic bound (`autoeif.bounded_symbolic`): the comparison did not finish in
#: time / the expressions exceed the size gate. Recorded as ``reason_code`` on the
#: binding and, by the pipeline, as ``formal_unsupported_code`` of the report.
TEMPLATE_COMPARISON_TIMEOUT = "TEMPLATE_COMPARISON_TIMEOUT"
TEMPLATE_COMPARISON_TOO_LARGE = "TEMPLATE_COMPARISON_TOO_LARGE"

#: Premises every SymPy comparison rests on; recorded on the binding.
COMMON_CONDITIONS = (
    "every tangent direction of the certificate is mean-zero (T is a submodule of "
    "L2_0(P)), so a P-constant difference does not change D_h(s) = <h, s>",
    "SymPy cancellation assumes the denominators it cancels are nonzero; the route's "
    "positivity/overlap hypotheses state them",
)

#: Routes whose headline is the EIF clause on the FULL tangent space T = L2_0(P)
#: and whose hRepr is rendered as Lean text, not IR. For them the kernel-checked
#: clause itself forces candidate = hRepr - E[hRepr] P-a.e.; when the retained
#: derivative IS the certified candidate (same canonical-IR hash: no override,
#: no projection), the certificate binds it. Valid only with a kernel VERIFIED.
FULL_TANGENT_TEXT_ROUTES = frozenset({
    "scalar_estimating_equation_threshold",
    "scalar_estimating_equation_smooth",
})

#: Route name -> "module:function" rendering the route's template ``hRepr`` IR.
#: Several entries for one route are tried in order; the first that renders a
#: template for the spec is compared (the trajectory route chooses its
#: generator by the number of stages, and so does this lookup).
TEMPLATE_RENDERERS: Dict[str, Tuple[str, ...]] = {
    "representer_full_tangent": ("autoeif.formal.routes:representer_for",),
    "representer_spanned_tangent": ("autoeif.formal.routes:representer_for",),
    "projected_spanned_tangent": ("autoeif.formal.routes:representer_for",),
    "mar_mean_library_adapter": ("autoeif.formal.routes:mar_representer_for",),
    "constant_functional_full_tangent": (
        "autoeif.formal.retained_template_bridge:constant_template",),
    "contrast_of_arms": ("autoeif.formal.retained_template_bridge:contrast_template",),
    "nuisance_representer_full_tangent": (
        "autoeif.formal.retained_template_bridge:nuisance_template",),
    "fixed_reference_selected_mean": ("autoeif.formal.routes:fixed_reference_representer_for",),
    "cox_score_root": ("autoeif.formal.cox_codegen:representer_for",),
    "optimal_rule_value_strict": (
        "autoeif.formal.selected_maximum_codegen:optimal_rule_representer_for",),
    "incremental_propensity_mean": (
        "autoeif.formal.incremental_propensity_codegen:incremental_representer_for",),
    "incremental_propensity_longitudinal": (
        "autoeif.formal.incremental_longitudinal_codegen:two_stage_representer_for",),
    "modified_treatment_policy_mean": ("autoeif.formal.mtp_codegen:mtp_representer_for",),
    "modified_treatment_policy_longitudinal": (
        "autoeif.formal.mtp_longitudinal_codegen:mtp2_representer_for",),
    "stochastic_mediation_tilt": ("autoeif.formal.stochastic_mediation_codegen:representer_for",),
    "transported_mediation": ("autoeif.formal.transported_mediation_codegen:representer_for",),
    "shifted_policy_mean": ("autoeif.formal.shifted_policy_codegen:representer_for",),
    "stochastic_dose_response": ("autoeif.formal.stochastic_dose_codegen:representer_for",),
    "trajectory_policy_value": (
        "autoeif.formal.policy_value_codegen:representer_for",
        "autoeif.formal.nmdp2_value_codegen:representer_for",
        "autoeif.formal.mdp3_value_codegen:representer_for",
    ),
}

#: Route class, by fully-qualified name (module.qualname, so a same-named class
#: elsewhere is not registered) -> builder of the template binding equations,
#: rebuilt from the SPEC alone. A route earns the template-derivative
#: interpretation only by being registered here (code, not metadata) AND by its
#: artifact carrying exactly these equations; the `derivative_binding`
#: attribute alone grants nothing. The comparison is a TAMPER check (the builder
#: is the one the route itself calls); what ties the template to the estimand's
#: declarations is the kernel's `rfl` elaboration of those equations.
TEMPLATE_DERIVATIVE_CONTRACTS: Dict[str, str] = {
    "autoeif.formal.routes.CoxScoreOperatorRoute":
        "autoeif.formal.cox_score_operator_codegen:bindings",
}


def template_contract_key(route: Any) -> str:
    """The registry key of ``route``'s class: ``module.qualname``."""
    cls = type(route)
    return f"{cls.__module__}.{cls.__qualname__}"

TEMPLATE_CONDITIONS = (
    "no independently compiled derivative exists on this path: the derivative is the "
    "parameter coordinate on the model's generators, keyed to the estimand's own "
    "declared score and score operator",
    "the score operator is a hand-supplied library model of the declared statistical "
    "model, not discovered automatically",
)

METHOD = ("sympy.simplify(sympy.expand(to_sympy(retained) - to_sympy(template))); "
          "accepted iff zero, free of observation coordinates (<coord>_star), or the same "
          "constant on every cell of a declared binary support")


@dataclass(frozen=True)
class RetainedBinding:
    """How the certificate's derivative relates to the retained compiled one."""

    status: str
    route: str
    reason: str = ""
    derivative_sha: str = ""
    template_sha: str = ""
    template: str = ""
    difference: str = ""
    method: str = METHOD
    #: Always False: this is the symbolic (SymPy) layer, never a Lean-kernel claim.
    lean_proved: bool = False
    conditions: Tuple[str, ...] = field(default_factory=tuple)
    #: Template nuisance -> derivation nuisance, identified by DEFINITION.
    aliases: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    #: Set only when AutoEIF's symbolic bound stopped the comparison.
    reason_code: str = ""

    @property
    def bound(self) -> bool:
        return self.status in BOUND_STATUSES

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "bound": self.bound, "route": self.route,
                "reason": self.reason, "derivative_sha": self.derivative_sha,
                "template_sha": self.template_sha, "template": self.template,
                "difference": self.difference, "method": self.method,
                "trusted_symbolic_step": self.status in TRUSTED_STATUSES,
                "lean_proved": self.lean_proved, "conditions": list(self.conditions),
                "definitional_aliases": [list(pair) for pair in self.aliases],
                **({"reason_code": self.reason_code} if self.reason_code else {})}


#: What each bound status ties to what, in plain words (`binding_note`).
_BOUND_TIES: Dict[str, str] = {
    "LEAN_RENDERED":
        "The certificate's derivative (hRepr) is rendered directly from the derivative "
        "AutoEIF compiled; no symbolic comparison is involved",
    "EQUAL":
        "The certificate's derivative (hRepr) is the route's template; a SymPy "
        "comparison, not a Lean proof, shows it equal to the derivative AutoEIF compiled",
    "EQUAL_MOD_CONSTANT":
        "The certificate's derivative (hRepr) is the route's template; a SymPy "
        "comparison, not a Lean proof, shows it equal to the derivative AutoEIF compiled "
        "up to a constant, which defines the same functional on mean-zero scores",
    "EQUAL_MOD_CONSTANT_ON_SUPPORT":
        "The certificate's derivative (hRepr) is the route's template; a SymPy "
        "comparison, not a Lean proof, shows it equal to the derivative AutoEIF compiled "
        "up to a constant on every cell of the declared binary support",
    "CERTIFIED_CANDIDATE_IDENTITY":
        "The derivative AutoEIF compiled is the certified candidate itself (same "
        "canonical-IR hash); the kernel-checked EIF clause ties it to the certificate's "
        "derivative (hRepr)",
}


def binding_note(binding: Dict[str, Any]) -> str:
    """The proof-scope note for a BOUND retained-derivative binding (``to_dict`` form).

    States what is bound to what, whether a symbolic (SymPy) step makes the tie,
    and the side conditions. The status value itself is quoted unchanged.
    """
    status = str(binding.get("status", ""))
    tie = _BOUND_TIES.get(status) or (
        "The certificate's derivative (hRepr) is bound to the derivative AutoEIF compiled"
        + (" by a SymPy step, not a Lean proof" if binding.get("trusted_symbolic_step") else ""))
    conditions = "; ".join(binding.get("conditions") or ()) or "none"
    return f"{tie} (binding: {status}). Side conditions: {conditions}."


def constant_template(spec: Any) -> IRNode:
    """The constant route's derivative: zero (the route proves it from Psi)."""
    from fractions import Fraction

    from ..ir import Const

    return Const(Fraction(0))


def contrast_template(spec: Any) -> IRNode:
    """``h_1 - h_0`` from the contrast route's own per-arm representers."""
    from fractions import Fraction

    from ..ir import Add, Const, Mul
    from .routes import _contrast_parts

    reps = _contrast_parts(spec)["reps"]
    treated = reps[1][0]
    control = tuple(Mul((Const(Fraction(-1)), term)) for term in reps[0][0])
    return Add(tuple(treated) + control)


def nuisance_template(spec: Any) -> Optional[IRNode]:
    """The nuisance route's representer, without its centering scalar."""
    from .routes import nuisance_representer_for

    pair = nuisance_representer_for(spec)
    return pair[0] if pair is not None else None


def _canon(obj: Any) -> str:
    name = getattr(obj, "name", None)
    if isinstance(name, str) and not isinstance(obj, sp.Basic):
        return name
    symbol = getattr(obj, "symbol", None)
    if callable(symbol):
        return str(symbol())
    return str(obj)


def definition_signature(expr: Any) -> Optional[Tuple[Any, ...]]:
    """A structural key for a nuisance's DEFINITION, or ``None``.

    ``E[target | given]`` and ``P(event | given)`` with the conditioning set
    unordered. Two nuisances are identified only when these keys are equal:
    the alias is definitional, never by name.
    """
    from ..dsl import Expectation, Prob

    if isinstance(expr, Prob):
        return ("P", _canon(expr.event), frozenset(_canon(g) for g in expr.given))
    if isinstance(expr, Expectation) and not expr.over:
        return ("E", _canon(expr.target), frozenset(_canon(g) for g in expr.given))
    return None


def _arm_definitions(out: str, ind: str, cov: str, level: Any) -> Dict[str, Tuple[Any, ...]]:
    """What `routes._arm_representer` means by ``pi<a>`` and ``m<a>``."""
    from fractions import Fraction

    from .routes import _level_tag

    lv = Fraction(level)
    tag = _level_tag(lv)
    event = str(sp.Eq(sp.Symbol(ind), sp.Rational(lv.numerator, lv.denominator)))
    return {f"pi{tag}": ("P", event, frozenset({cov})),
            f"m{tag}": ("E", out, frozenset({event, cov}))}


def _mar_template_definitions(spec: Any) -> Dict[str, Tuple[Any, ...]]:
    from .routes import MARMeanLibraryAdapter, _mar_level

    params = MARMeanLibraryAdapter()._arm_params(spec)
    if params is None:
        return {}
    out, ind, cov = params
    return _arm_definitions(out, ind, cov, _mar_level(spec))


def _contrast_template_definitions(spec: Any) -> Dict[str, Tuple[Any, ...]]:
    p = spec.estimand.params
    out: Dict[str, Tuple[Any, ...]] = {}
    for level in p["levels"]:
        out.update(_arm_definitions(p["outcome"], p["treatment"], p["covariate"], level))
    return out


def _nuisance_template_definitions(spec: Any) -> Dict[str, Tuple[Any, ...]]:
    if spec.estimand.kind not in {"potential_outcome_mean", "ate"}:
        return {}
    p = spec.estimand.params
    levels = p["levels"] if spec.estimand.kind == "ate" else (p["level"],)
    out: Dict[str, Tuple[Any, ...]] = {}
    for level in levels:
        out.update(_arm_definitions(p["outcome"], p["treatment"], p["covariate"], level))
    return out


def _mtp2_support(spec: Any) -> Dict[str, Tuple[int, ...]]:
    from .mtp_longitudinal_codegen import names

    n = names(spec)
    return {n[k]: (0, 1) for k in ("l1", "a1", "l2", "a2")}


def _binary(*keys: str, module: str) -> Callable[[Any], Dict[str, Tuple[int, ...]]]:
    """The coordinates the estimand KIND declares binary (`spec.py` model text)."""
    def support(spec: Any) -> Dict[str, Tuple[int, ...]]:
        n = importlib.import_module(f"autoeif.formal.{module}").names(spec)
        return {n[k]: (0, 1) for k in keys}
    return support


#: Route name -> the finite cell grid its certificate quantifies over: exactly
#: the coordinates the estimand kind declares binary.
TEMPLATE_SUPPORTS: Dict[str, Callable[[Any], Dict[str, Tuple[int, ...]]]] = {
    "modified_treatment_policy_longitudinal": _mtp2_support,
    "stochastic_mediation_tilt": _binary("a", module="stochastic_mediation_codegen"),
    "transported_mediation": _binary("s", "a", module="transported_mediation_codegen"),
    "incremental_propensity_longitudinal": _binary(
        "a1", "a2", module="incremental_longitudinal_codegen"),
    "incremental_propensity_mean": _binary("trt", module="incremental_propensity_codegen"),
}


#: Route name -> definitions of the nuisance atoms its template introduces.
TEMPLATE_DEFINITIONS: Dict[str, Callable[[Any], Dict[str, Tuple[Any, ...]]]] = {
    "mar_mean_library_adapter": _mar_template_definitions,
    "contrast_of_arms": _contrast_template_definitions,
    "nuisance_representer_full_tangent": _nuisance_template_definitions,
}


def _rename_nuisances(node: IRNode, mapping: Dict[str, str]) -> IRNode:
    """``node`` with every ``Nuisance`` atom renamed by ``mapping``."""
    import dataclasses

    from ..ir import Nuisance

    if isinstance(node, Nuisance):
        new_args = tuple(_rename_nuisances(a, mapping) for a in node.args)
        return dataclasses.replace(node, name=mapping.get(node.name, node.name), args=new_args)
    if not dataclasses.is_dataclass(node):
        return node
    changes: Dict[str, Any] = {}
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        if isinstance(value, IRNode):
            changes[f.name] = _rename_nuisances(value, mapping)
        elif isinstance(value, tuple) and value and all(isinstance(v, IRNode) for v in value):
            changes[f.name] = tuple(_rename_nuisances(v, mapping) for v in value)
    return dataclasses.replace(node, **changes) if changes else node


def definitional_aliases(route_name: str, spec: Any,
                         derivation_definitions: Optional[Dict[str, Tuple[Any, ...]]]
                         ) -> Tuple[Dict[str, str], str]:
    """``(template name -> derivation name, refusal reason)``.

    A template atom is renamed only when exactly one nuisance of the
    derivation has the identical definition signature.
    """
    declare = TEMPLATE_DEFINITIONS.get(route_name)
    if declare is None or not derivation_definitions:
        return {}, ""
    mapping: Dict[str, str] = {}
    for name, signature in declare(spec).items():
        if name in derivation_definitions:
            if derivation_definitions[name] == signature:
                continue
            return {}, f"template nuisance {name!r} names a different definition in the derivation"
        matches = [d for d, sig in derivation_definitions.items() if sig == signature]
        if len(matches) > 1:
            return {}, f"template nuisance {name!r} matches several derivation nuisances {matches}"
        if not matches:
            return {}, (f"template nuisance {name!r} has no derivation nuisance with the "
                        f"same definition {signature!r}")
        mapping[name] = matches[0]
    return mapping, ""


def template_contract_reason(spec: Any, route: Any, candidate: IRNode, artifact: Any) -> str:
    """Why ``artifact`` does NOT carry the registered template contract ('' if it does).

    The contract is rebuilt from the spec and the candidate alone and must equal
    the artifact's external binding equations exactly, so a route cannot claim
    the template interpretation with altered or missing bindings.
    """
    path = TEMPLATE_DERIVATIVE_CONTRACTS.get(template_contract_key(route))
    if path is None:
        return "no registered template contract for this route"
    try:
        rendered: Any = _renderer(path)(spec, candidate)
        expected: Tuple[Any, ...] = tuple(rendered or ())
    except Exception as exc:  # the contract does not apply to this spec
        return f"template contract could not be rebuilt: {type(exc).__name__}: {exc}"
    actual = tuple(getattr(artifact, "candidate_binding", ()) or ())
    if actual != expected:
        return ("the artifact's binding equations differ from the template contract rebuilt "
                "from the estimand's declarations")
    return ""


def _nuisance_names(node: IRNode) -> Tuple[str, ...]:
    from ..ir import Nuisance

    seen, stack = set(), [node]
    while stack:
        current = stack.pop()
        if isinstance(current, Nuisance):
            seen.add(current.name)
        stack.extend(current.children())
    return tuple(sorted(seen))


def _renderer(path: str) -> Callable[..., Optional[IRNode]]:
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def _observation_symbols(expr: sp.Expr) -> Tuple[str, ...]:
    return tuple(sorted(s.name for s in expr.free_symbols
                        if getattr(s, "name", "").endswith("_star")))


def compare(retained: IRNode, template: IRNode,
            support: Optional[Dict[str, Tuple[int, ...]]] = None) -> Tuple[str, str]:
    """``(status, difference)`` for the two IR nodes; fails closed.

    ``support`` maps coordinates the route's certificate quantifies over a
    FINITE grid (its cells) to their levels. Then, when the difference is not
    constant as a polynomial (``A**2 != A`` to SymPy), it is evaluated on every
    cell -- nuisances stay symbolic -- and accepted only if no observation
    coordinate survives in any cell and every cell gives the same constant.
    """
    retained_expr, template_expr = to_sympy(retained), to_sympy(template)
    # SymPy's expand/cancel/simplify have no time limit and a wrong or unusual
    # candidate can keep them busy for hours: the comparison runs under the
    # symbolic bound of `autoeif.bounded_symbolic` and, past it, raises `SymbolicBoundExceeded`
    # (the binding turns that into a REFUSED record with a reason code).
    return run_bounded(
        lambda: _compare_sympy(retained_expr, template_expr, support),
        size=ops((retained_expr, template_expr)),
        what="derivative-template comparison",
        timeout_code=TEMPLATE_COMPARISON_TIMEOUT, size_code=TEMPLATE_COMPARISON_TOO_LARGE)


def _compare_sympy(retained_expr: sp.Expr, template_expr: sp.Expr,
                   support: Optional[Dict[str, Tuple[int, ...]]]) -> Tuple[str, str]:
    """The unbounded comparison itself; call it through :func:`compare`."""
    expanded = sp.expand(retained_expr - template_expr)
    if expanded == 0:
        return "EQUAL", "0"
    if not _observation_symbols(expanded):
        return "EQUAL_MOD_CONSTANT", str(expanded)
    # On a declared cell grid, evaluate cells first: cheaper than a global
    # simplify of a polynomial in binary coordinates, and exact on the support.
    observed: Tuple[str, ...] = _observation_symbols(expanded)
    diff: Any = expanded
    if support:
        import itertools

        symbols = {s.name: s for s in expanded.free_symbols
                   if getattr(s, "name", "").endswith("_star")}
        finite = [c for c in support if f"{c}_star" in symbols]
        if finite:
            values = []
            for cell in itertools.product(*(support[c] for c in finite)):
                value = sp.simplify(expanded.xreplace(
                    {symbols[f"{c}_star"]: sp.Integer(v) for c, v in zip(finite, cell)}))
                if _observation_symbols(value):
                    break
                values.append(value)
            else:
                if all(sp.simplify(v - values[0]) == 0 for v in values[1:]):
                    return ("EQUAL_MOD_CONSTANT_ON_SUPPORT",
                            f"{len(values)} cells of {finite}; common difference {values[0]}")
    diff = sp.simplify(expanded)
    if diff == 0:
        return "EQUAL", "0"
    observed = _observation_symbols(diff)
    if not observed:
        return "EQUAL_MOD_CONSTANT", str(diff)
    return "REFUSED", f"difference depends on {list(observed)}: {diff}"


def _bound_refusal(route_name: str, exc: SymbolicBoundExceeded, derivative_sha: str,
                   conditions: Tuple[str, ...]) -> "RetainedBinding":
    """The REFUSED binding for a comparison AutoEIF's symbolic bound stopped."""
    return RetainedBinding(
        "REFUSED", route_name,
        f"the retained derivative was not shown equal to the template: {exc.summary} "
        f"[{exc.code}]", derivative_sha=derivative_sha, conditions=conditions,
        reason_code=exc.code)


def bind_retained_derivative(spec: Any, route: Any, derivative: Optional[IRNode],
                             conditions: Tuple[str, ...] = (),
                             derivation_definitions: Optional[Dict[str, Tuple[Any, ...]]] = None,
                             candidate: Optional[IRNode] = None,
                             derivation_nuisances: Optional[Tuple[str, ...]] = None,
                             path_legality: Optional[Dict[str, Any]] = None,
                             ) -> RetainedBinding:
    """The retained-derivative binding of ``route``'s certificate for ``spec``.

    ``derivation_definitions`` maps the derivation's nuisance names to their
    `definition_signature`; it lets a template written in a route's own
    vocabulary be compared after a DEFINITIONAL renaming (recorded).
    """
    name = getattr(route, "name", "") or ""
    conditions = tuple(conditions)
    if not getattr(route, "takes_compiled_derivative", False):
        conditions += COMMON_CONDITIONS
    if getattr(route, "derivative_binding", "") == "estimand_template":
        if template_contract_key(route) not in TEMPLATE_DERIVATIVE_CONTRACTS:
            return RetainedBinding(
                "REFUSED", name, "the route declares a template-defined derivative but has no "
                "registered template contract; a missing compiled derivative is not an exemption",
                conditions=conditions)
        if derivative is not None:
            return RetainedBinding(
                "REFUSED", name, "a compiled derivative was retained on this path; a template "
                "derivative cannot stand in for it", derivative_sha=candidate_hash(derivative),
                conditions=conditions)
        return RetainedBinding(
            "ESTIMAND_TEMPLATE_BY_DESIGN", name,
            "the route's derivative is the estimand template keyed to the declared model "
            "generators; no compiled derivative exists on this path to bind (pending "
            "validation of the artifact's template bindings against the estimand)",
            template=TEMPLATE_DERIVATIVE_CONTRACTS[template_contract_key(route)],
            conditions=conditions + TEMPLATE_CONDITIONS)
    if derivative is None:
        return RetainedBinding("REFUSED", name, "no compiled derivative was retained")
    der_sha = candidate_hash(derivative)
    if path_legality is not None:
        # The derivation recorded that its point-mass path is not legal for this
        # target; the derivative may be bound only if it agrees with the
        # derivative along legal paths.
        if not path_legality.get("agrees"):
            return RetainedBinding(
                "REFUSED", name, "the compiled derivative was obtained on a point-mass path "
                "that is not legal for this target and was not shown to agree with the "
                "legal-path derivative: " + str(path_legality.get("reason", "")),
                derivative_sha=der_sha, conditions=conditions)
        conditions = conditions + (
            "the compiled derivative agrees with the derivative along legal affine density "
            "paths (" + str(path_legality.get("status")) + "; shown by a SymPy "
            "computation, not by Lean): "
            + "; ".join(path_legality.get("conditions") or ()),)
    if getattr(route, "takes_compiled_derivative", False):
        return RetainedBinding("LEAN_RENDERED", name,
                               "the route renders hRepr from the retained derivative node",
                               derivative_sha=der_sha, conditions=conditions,
                               method="direct IR-to-Lean rendering of the retained derivative "
                                      "as hRepr; no symbolic template comparison")
    paths = TEMPLATE_RENDERERS.get(name)
    if not paths and name in FULL_TANGENT_TEXT_ROUTES:
        if candidate is not None and candidate_hash(candidate) == der_sha:
            return RetainedBinding(
                "CERTIFIED_CANDIDATE_IDENTITY", name,
                "the retained derivative is the certified candidate (same canonical-IR "
                "hash); on the full tangent space the kernel-checked EIF clause forces "
                "candidate = hRepr - E[hRepr] P-a.e., so D_hRepr = D_retained on L2_0(P). "
                "Holds only together with a kernel VERIFIED verdict.",
                derivative_sha=der_sha, template_sha=der_sha,
                conditions=conditions + (
                    "the retained derivative is the compiler's implicit-function "
                    "output -φ_U/A (φ_U the influence function of P ↦ E_P[U(θ)] at fixed θ, "
                    "A = ∂_θ E_P[U(θ)] at the root); the hash check only excludes "
                    "overrides/projections",
                    "binding requires the kernel's VERIFIED EIF clause on the full tangent space",
                ))
        if candidate is not None:
            # A candidate that is not hash-identical to the retained derivative
            # (an override written in another arrangement) is bound only when the
            # SAME SymPy comparison used for every template route
            # shows it equal to the retained derivative, up to a constant. The
            # Lean clause is still about the SUBMITTED candidate; only the tie
            # to the compiled derivative goes through this recorded CAS step.
            try:
                status, difference = compare(derivative, candidate)
            except SymbolicBoundExceeded as bound_exc:
                return _bound_refusal(name, bound_exc, der_sha, conditions)
            except Exception:  # conversion outside the comparable fragment
                status, difference = "REFUSED", ""
            if status in ("EQUAL", "EQUAL_MOD_CONSTANT"):
                return RetainedBinding(
                    status, name,
                    "the submitted candidate is not hash-identical to the retained "
                    "derivative, but a SymPy comparison shows them equal"
                    + (" up to a constant" if status == "EQUAL_MOD_CONSTANT" else "")
                    + "; on the full tangent space the kernel-checked EIF clause forces "
                    "candidate = hRepr - E[hRepr] P-a.e. Holds only together with a "
                    "kernel VERIFIED verdict.",
                    derivative_sha=der_sha, template_sha=candidate_hash(candidate),
                    template="submitted candidate", difference=difference[:2000],
                    conditions=conditions + (
                        "the retained derivative is the compiler's implicit-function "
                        "output -φ_U/A (φ_U the influence function of P ↦ E_P[U(θ)] at "
                        "fixed θ, A = ∂_θ E_P[U(θ)] at the root); equality with the "
                        "submitted candidate is shown "
                        "by a SymPy comparison, not proved in Lean",
                        "binding requires the kernel's VERIFIED EIF clause on the full tangent space",
                    ))
        return RetainedBinding(
            "REFUSED", name, "the retained derivative was not shown equal to the certified "
            "candidate",
            derivative_sha=der_sha, conditions=conditions)
    if not paths:
        return RetainedBinding(
            "REFUSED", name, "the route's hRepr is not rendered from IR this bridge can compare",
            derivative_sha=der_sha, conditions=conditions)
    if name in TEMPLATE_DEFINITIONS and not derivation_definitions:
        return RetainedBinding(
            "REFUSED", name, "the route identifies nuisances by definition, but the "
            "derivation supplied no nuisance definitions", derivative_sha=der_sha,
            conditions=conditions)
    aliases, alias_error = definitional_aliases(name, spec, derivation_definitions)
    if alias_error:
        return RetainedBinding("REFUSED", name, alias_error, derivative_sha=der_sha,
                               conditions=conditions)
    errors = []
    for path in paths:
        try:
            template = _renderer(path)(spec)
        except Exception as exc:  # the template does not apply to this spec
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        if template is None:
            errors.append(f"{path}: no template for this spec")
            continue
        if aliases:
            template = _rename_nuisances(template, aliases)
        extra: Tuple[str, ...] = ()
        if aliases:
            extra += ("nuisances identified by identical definition: "
                      + ", ".join(f"{a}->{b}" for a, b in sorted(aliases.items())),)
        named = tuple(n for n in _nuisance_names(template) if n not in aliases.values())
        if named and name not in TEMPLATE_DEFINITIONS:
            if derivation_nuisances is not None:
                # Registered = what the derivation declared, plus every atom its
                # own retained derivative contains (symbolic closures such as the
                # Cox and mediation definitional steps introduce named atoms).
                produced = set(derivation_nuisances) | set(_nuisance_names(derivative))
                missing = [n for n in named if n not in produced]
                if missing:
                    errors.append(f"{path}: template nuisances {missing} are not registered "
                                  f"by the derivation")
                    continue
            extra += ("nuisance atoms " + ", ".join(named) + " identified BY NAME within the "
                      "typed kind's builder vocabulary (no definition check for this route)",)
        support_of = TEMPLATE_SUPPORTS.get(name)
        if support_of is not None:
            extra += ("cells of the binary coordinates " + ", ".join(sorted(support_of(spec)))
                      + " declared by the estimand kind and stated as Lean law hypotheses",)
        try:
            status, difference = compare(derivative, template,
                                         support_of(spec) if support_of else None)
        except SymbolicBoundExceeded as bound_exc:
            # One bounded refusal ends the binding: trying the remaining template
            # paths would multiply the wait by their number.
            return _bound_refusal(name, bound_exc, der_sha, conditions)
        except Exception as exc:  # conversion outside the comparable fragment
            errors.append(f"{path}: comparison failed: {type(exc).__name__}: {exc}")
            continue
        return RetainedBinding(
            status, name,
            "" if status != "REFUSED" else "the retained derivative was not shown equal to the template",
            derivative_sha=der_sha, template_sha=candidate_hash(template), template=path,
            difference=difference[:2000], conditions=conditions + extra,
            aliases=tuple(sorted(aliases.items())))
    return RetainedBinding("REFUSED", name, "; ".join(errors)[:2000],
                           derivative_sha=der_sha, conditions=conditions)
